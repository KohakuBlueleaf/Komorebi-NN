// Plans what is made of an image's pixels, all channels alike (window/window.h): sums
// of them by weights, one factor a dimension, and the largest of a window.
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>

#include "../window/window.h"
#include "contract.hpp"
#include "map.hpp"

namespace nn::plan {

    // What each of a dimension's `out` places takes: `taps` places of `in`, -1 for one
    // outside, and what each weighs.
    struct WindowAxis {
        int64_t in = 1, out = 1, taps = 1;
        std::vector<int32_t> from{0};
        std::vector<float> weight{1};
        // Of so many places side by side each lies in another plane of the channels.
        int64_t in_planes = 1, out_planes = 1;

        int32_t at(int64_t place, int64_t tap) const {
            return from[place * taps + tap];
        }
    };

    // Three dimensions, the last the width.
    using WindowAxes = std::array<WindowAxis, 3>;

    // The windows of a pooling as axes.
    inline WindowAxes pool_axes(
        const std::vector<int64_t>& in,
        const std::vector<int64_t>& out,
        const std::vector<int64_t>& kernel,
        const Window& window
    ) {
        WindowAxes axes;
        const size_t missing = 3 - in.size();
        for (size_t d = 0; d < in.size(); ++d) {
            WindowAxis& axis = axes[missing + d];
            axis = {in[d], out[d], kernel[d], {}, {}};
            for (int64_t i = 0; i < out[d]; ++i) {
                for (int64_t t = 0; t < kernel[d]; ++t) {
                    const int64_t at = (
                        i * window.stride[d] - window.before[d] + t * window.dilation[d]
                    );
                    axis.from.push_back(at >= 0 && at < in[d] ? int32_t(at) : -1);
                }
            }
        }
        return axes;
    }

    // What the cores of any image of the same height and width are told: its rows, and
    // the patterns that several of them share. On the host until a card has it.
    struct WindowTable {
        nn::Window p{};  // what holds for all images
        std::vector<WindowRow> lines;
        std::vector<std::vector<uint8_t>> patterns;
        uint32_t count = 0;               // of patterns
        uint32_t most = 0;                // tile rows of the image a result's rows hold
        uint32_t fill = 0xFF80FF80;       // what a place takes from outside: -inf
        double sources = 0, moves = 0;    // of a result tile row: tiles brought; runs
        std::vector<uint32_t> run_sizes;  // runs of 1, 2, .. rows, of all rows
        bool fits = false;
        uint32_t address = 0;
    };

    class WindowMaker {
        static constexpr uint32_t kTile = kWindowPage;
        static constexpr int64_t kMostMoved = 255;  // taps
        // Of two dims and more at once: a table of more rows, or of more taps in rows
        // unlike all others, takes longer to make than one of each dim.
        static constexpr int64_t kMostRows = 1 << 15;     // moved
        static constexpr int64_t kMostSums = 1 << 14;     // weighed
        static constexpr int64_t kMostRead = 1 << 14;     // moved
        static constexpr int64_t kMostWeighed = 1 << 12;  // tiles of weights, not words
        static constexpr uint32_t kMostTiles = 128;  // of a pattern, in a core's L1

    public:
        // `strides`, `before`, `dilation`: of a pooling, for the places; else empty.
        // `card`: asked now and then whether to go on. `firsts`: where each window over
        // the last dim, the only one, begins, if not as `pool` says.
        WindowMaker(
            const WindowAxes& axes,
            WindowWay way,
            const Window* pool,
            const Card& card,
            const std::vector<int64_t>* firsts = nullptr
        ) :
            axes_(axes), way_(way), pool_(pool), firsts_(firsts), card_(card) {
            for (const bool out : {false, true}) {
                const auto planes = [&](int d) {
                    return out ? axes[d].out_planes : axes[d].in_planes;
                };
                const int64_t wide = (out ? axes[2].out : axes[2].in) / planes(2);
                const int64_t count = planes(0) * planes(1) * planes(2);
                const bool whole = count > 1 && wide % 32 == 0 && wide / 32 <= 0xFFFF;
                (out ? out_ : in_) = WindowPlanes{
                    uint16_t(count),
                    uint16_t(planes(2)),
                    uint16_t(whole ? wide / 32 : 1),
                    0
                };
            }
        }

        WindowTable make() {
            const int64_t source = axes_[0].in * axes_[1].in * axes_[2].in;
            const int64_t pixels = axes_[0].out * axes_[1].out * axes_[2].out;
            WindowTable all;
            all.p.way = way_;
            all.p.located = pool_ != nullptr;
            all.p.from_planes = in_;
            all.p.to_planes = out_;
            all.p.rows = up(pixels / out_.count, 32) * out_.count;
            all.p.tall = up(source / in_.count, 32) * in_.count;
            all.p.fill_page = kNoFill;
            all.p.from_step = all.p.to_step = 1;
            all.run_sizes.assign(17, 0);
            const int64_t taps = axes_[0].taps * axes_[1].taps * axes_[2].taps;
            all.p.taps = std::min<int64_t>(taps, 255);
            if (
                pixels == 0 || source > INT32_MAX ||
                (way_ == kMoves && taps > kMostMoved) || (pool_ && !reaches()) ||
                (pool_ && farthest() > 0xFFFF)
            ) {
                return all;
            }
            if (way_ == kMoves) {
                all.fill = taps == 1 && !pool_ ? 0 : all.fill;
                std::tie(all.p.to_step, all.p.from_step) = steps(all.p.rows);
            }
            std::map<std::vector<uint32_t>, uint32_t> known;
            const bool repeats = in_.count == 1 && out_.count == 1;
            std::vector<Part> parts;
            if (repeats) {
                const auto wide = [](const WindowAxis& axis) {
                    return axis.in > 1 || axis.out > 1;
                };
                const bool several = (
                    std::count_if(axes_.begin(), axes_.end(), wide) > 1
                );
                const bool sums = way_ == kWeighs;
                if (several && all.p.rows > (sums ? kMostSums : kMostRows)) {
                    return all;
                }
                const int64_t most = sums ? kMostWeighed : kMostRead;
                for (int64_t row = 0; row < all.p.rows; ++row) {
                    card_.look();
                    parts.push_back(part_of(row));
                    if (several && rows_.count() * 32 * taps > most) {
                        return all;
                    }
                }
            }
            std::vector<std::optional<Seen>> seen(rows_.count());
            for (int64_t row = 0; row < all.p.rows; ++row) {
                card_.look();
                if (repeats && seen[parts[row].like]) {
                    const Seen& one = *seen[parts[row].like];
                    const int64_t further = parts[row].base - one.tile;
                    WindowRow line = one.line;
                    line.base += further;
                    line.place += further * 32;
                    sources_ += one.sources;
                    runs_ += one.runs;
                    all.lines.push_back(line);
                    continue;
                }
                const double sources = sources_, runs = runs_;
                std::vector<uint32_t> words;
                WindowRow line{};
                if (way_ == kWeighs) {
                    weighs(row * 32, row * 32 + count_of(row), line, words);
                } else {
                    moves(row * 32, row * 32 + count_of(row), line, words, all);
                }
                if (words.empty()) {
                    return all;
                }
                const auto [found, fresh] = known.emplace(words, known.size());
                if (fresh && known.size() > 0xFFFF) {
                    return all;
                }
                line.pattern = found->second;
                all.lines.push_back(line);
                if (repeats) {
                    seen[parts[row].like] = Seen{
                        line, parts[row].base, sources_ - sources, runs_ - runs
                    };
                }
            }
            uint32_t low = all.p.tall;
            for (size_t row = all.lines.size(); row-- > 0;) {
                WindowRow& line = all.lines[row];
                line.base = line.ahead == 0 ? low : line.base;  // it takes nothing
                low = std::min(low, line.base);
                line.low = low;
                all.most = std::max(all.most, line.base + line.ahead - low);
            }
            std::vector<const std::vector<uint32_t>*> order(known.size());
            for (const auto& [words, id] : known) {
                order[id] = &words;
            }
            lay(order, all);
            all.count = order.size();
            all.sources = sources_ / double(all.p.rows);
            all.moves = runs_ / double(all.p.rows);
            all.fits = true;
            return all;
        }

    private:
        // A tile row that was made, and the image's tile it was counted from.
        struct Seen {
            WindowRow line;
            int64_t tile;
            double sources, runs;
        };

        // What a line of the result takes, or up to 32 places side by side of one: a
        // number, the same for those that are alike but for `base`, and that.
        struct Part {
            int64_t like = -1, base = 0;
        };

        // Numbers what is the same.
        class Numbers {
        public:
            int64_t of(const std::vector<int64_t>& what) {
                const std::string_view key(
                    reinterpret_cast<const char*>(what.data()), what.size() * 8
                );
                const auto found = known_.find(key);
                if (found != known_.end()) {
                    return found->second;
                }
                return known_.emplace(key, known_.size()).first->second;
            }

            int64_t count() const {
                return known_.size();
            }

        private:
            struct Hash {
                using is_transparent = void;

                size_t operator()(std::string_view key) const {
                    return std::hash<std::string_view>()(key);
                }
            };

            std::unordered_map<std::string, int64_t, Hash, std::equal_to<>> known_;
        };

        static int64_t bits(float w) {
            return std::bit_cast<uint32_t>(w);
        }

        // Of line `line` of the result: `base` is the first line of the image it takes.
        Part part_of_line(int64_t line) {
            lines_.resize(axes_[0].out * axes_[1].out);
            Part& part = lines_[line];
            if (part.like >= 0) {
                return part;
            }
            const int64_t z = line / axes_[1].out, y = line % axes_[1].out;
            int64_t base = -1;
            std::vector<int64_t> all;
            for (int64_t a = 0; a < axes_[0].taps; ++a) {
                for (int64_t b = 0; b < axes_[1].taps; ++b) {
                    const int64_t za = axes_[0].at(z, a), yb = axes_[1].at(y, b);
                    const bool there = za >= 0 && yb >= 0;
                    const int64_t at = za * axes_[1].in + yb;
                    base = base < 0 && there ? at : base;
                    all.push_back(there ? at - base : INT64_MIN);
                    if (way_ == kWeighs) {
                        all.push_back(bits(
                            axes_[0].weight[z * axes_[0].taps + a] *
                            axes_[1].weight[y * axes_[1].taps + b]
                        ));
                    }
                }
            }
            part.base = std::max<int64_t>(base, 0);
            if (pool_) {
                all.push_back(first_of({z, y, 0}) - part.base * axes_[2].in);
            }
            part.like = numbers_.of(all);
            return part;
        }

        // Of `count` places of a line from `first` on: `base` is the first one taken.
        Part part_of_columns(int64_t first, int64_t count) {
            const WindowAxis& columns = axes_[2];
            columns_.resize(columns.out);
            Part& part = columns_[first];
            if (part.like >= 0) {
                return part;
            }
            const int64_t begin = first * columns.taps;
            const int64_t end = begin + count * columns.taps;
            const auto found = std::find_if(
                columns.from.begin() + begin,
                columns.from.begin() + end,
                [](int32_t at) {
                    return at >= 0;
                }
            );
            part.base = found == columns.from.begin() + end ? 0 : *found;
            std::vector<int64_t> all;
            for (int64_t at = begin; at < end; ++at) {
                const int32_t from = columns.from[at];
                all.push_back(from < 0 ? INT64_MIN : from - part.base);
                if (way_ == kWeighs) {
                    all.push_back(bits(columns.weight[at]));
                }
            }
            for (int64_t i = first; pool_ && i < first + count; ++i) {
                all.push_back(first_of({0, 0, i}) - first_of({0, 0, 0}) - part.base);
            }
            part.like = numbers_.of(all);
            return part;
        }

        // All that row `row` follows from but where in the image it lies: rows with one
        // number have one pattern, `base`, a tile row of the image, further on.
        Part part_of(int64_t row) {
            const int64_t from = row * 32, count = count_of(row);
            const int64_t wide = axes_[2].out, last = (from + count - 1) / wide;
            const Part first = part_of_line(from / wide);
            int64_t pixel = first.base * axes_[2].in;
            std::vector<int64_t>& all = row_;
            all.assign({count, 0, first.like});
            if (from / wide == last) {  // one line: where in it is no matter
                const Part columns = part_of_columns(from % wide, count);
                pixel += columns.base;
                all.push_back(columns.like);
            } else {
                all.push_back(-1 - from % wide);
            }
            all[1] = pixel % 32;
            for (int64_t line = from / wide + 1; line <= last; ++line) {
                const Part next = part_of_line(line);
                all.insert(all.end(), {next.like, next.base - first.base});
            }
            return {rows_.of(all), pixel / 32};
        }

        // Whether every place takes something.
        bool reaches() const {
            for (const WindowAxis& axis : axes_) {
                for (int64_t i = 0; i < axis.out; ++i) {
                    bool any = false;
                    for (int64_t t = 0; t < axis.taps; ++t) {
                        any = any || axis.at(i, t) >= 0;
                    }
                    if (!any) {
                        return false;
                    }
                }
            }
            return true;
        }

        // The pixels from `pixel` on, a step apart, that one run brings: of one half of
        // a tile to one half of the result's. `source(i)`: what pixel i of 32 takes.
        template <typename Source>
        static int64_t run_from(int64_t i, int64_t to, int64_t from, Source source) {
            const int64_t first = source(i), in = first < 0 ? 0 : first % 32;
            int64_t n = 1;
            while (
                i % 16 + n * to < 16 && in % 16 + n * from < 16 &&
                source(i + n * to) == (first < 0 ? -1 : first + n * from)
            ) {
                ++n;
            }
            return n;
        }

        // Each run of a tile row of `count` pixels: each(first pixel, source, length).
        template <typename Source, typename Each>
        static void runs(
            int64_t count, int64_t to, int64_t from, Source source, Each each
        ) {
            uint32_t done = 0;
            const auto left = [&](int64_t i) {
                return i < count && !(done >> i & 1) ? source(i) : -2;
            };
            for (int64_t i = 0; i < count; ++i) {
                if (done >> i & 1) {
                    continue;
                }
                const int64_t n = run_from(i, to, from, left);
                each(i, source(i), n);
                for (int64_t k = 0; k < n; ++k) {
                    done |= 1u << (i + k * to);
                }
            }
        }

        // The rows between a run's pixels in the result and in the image with which
        // the first tap takes the fewest runs, by some of the result's tile rows.
        std::pair<uint8_t, uint8_t> steps(int64_t rows) const {
            constexpr int64_t kLooked = 16;
            const int64_t looked = std::min(rows, kLooked);
            std::vector<std::vector<int64_t>> takes(looked);
            for (int64_t k = 0; k < looked; ++k) {
                const int64_t row = k * rows / looked;
                for (int64_t i = 0; i < count_of(row); ++i) {
                    takes[k].push_back(taken(place_of(row * 32 + i), 0, 0, 0));
                }
            }
            std::pair<uint8_t, uint8_t> best{1, 1};
            int64_t fewest = INT64_MAX;
            for (int64_t to = 1; to < 16; ++to) {
                std::array<int64_t, 16> times{};
                for (const auto& row : takes) {
                    for (size_t i = 0; i + to < row.size(); ++i) {
                        const int64_t apart = row[i + to] - row[i];
                        if (row[i] >= 0 && apart >= 0 && apart < 16) {
                            ++times[apart];
                        }
                    }
                }
                const int64_t most = (
                    std::max_element(times.begin(), times.end()) - times.begin()
                );
                for (const int64_t from : {most, int64_t(0)}) {
                    int64_t count = 0;
                    for (const auto& row : takes) {
                        runs(
                            row.size(),
                            to,
                            from,
                            [&](int64_t i) {
                                return row[i];
                            },
                            [&](int64_t, int64_t, int64_t) {
                                ++count;
                            }
                        );
                    }
                    if (count < fewest) {
                        fewest = count;
                        best = {uint8_t(to), uint8_t(from)};
                    }
                }
            }
            return best;
        }

        int64_t offset_of(int64_t a, int64_t b, int64_t c) const {
            const auto& far = pool_->dilation;
            const size_t n = far.size();
            const int64_t z = n > 2 ? a * far[n - 3] : 0;
            const int64_t y = n > 1 ? b * far[n - 2] : 0;
            return (z * axes_[1].in + y) * axes_[2].in + c * far[n - 1];
        }

        int64_t farthest() const {
            return offset_of(axes_[0].taps - 1, axes_[1].taps - 1, axes_[2].taps - 1);
        }

        // The place of a result's first tap, outside the image too.
        int64_t first_of(const std::array<int64_t, 3>& at) const {
            if (firsts_) {
                return (*firsts_)[at[2]];
            }
            const size_t n = pool_->stride.size(), missing = 3 - n;
            int64_t place = 0;
            for (size_t d = 0; d < 3; ++d) {
                const int64_t low = (
                    d < missing
                        ? 0
                        : at[d] * pool_->stride[d - missing] -
                            pool_->before[d - missing]
                );
                place = place * axes_[d].in + low;
            }
            return place;
        }

        // The pixels of the result's tile row `row`.
        int64_t count_of(int64_t row) const {
            const int64_t pixels = axes_[0].out * axes_[1].out * axes_[2].out;
            return std::min<int64_t>(32, pixels / out_.count - out_.at(row).row * 32);
        }

        // Of pixel `pixel` % 32 of tile row `pixel` / 32.
        std::array<int64_t, 3> place_of(int64_t pixel) const {
            const WindowPlanes::Row at = out_.at(pixel / 32);
            std::array<int64_t, 3> place{};
            int64_t rest = int64_t(at.row) * 32 + pixel % 32, plane = at.plane;
            for (int d = 2; d >= 0; --d) {
                const int64_t planes = axes_[d].out_planes;
                const int64_t size = axes_[d].out / planes;
                place[d] = rest % size * planes + plane % planes;
                rest /= size;
                plane /= planes;
            }
            return place;
        }

        // The pixel of the image, by its planes' tile rows, that a tap of `at` takes;
        // -1: none.
        int64_t taken(
            const std::array<int64_t, 3>& at, int64_t a, int64_t b, int64_t c
        ) const {
            const std::array<int64_t, 3> from{
                axes_[0].at(at[0], a), axes_[1].at(at[1], b), axes_[2].at(at[2], c)
            };
            int64_t pixel = 0, plane = 0;
            for (int d = 0; d < 3; ++d) {
                if (from[d] < 0) {
                    return -1;
                }
                const int64_t planes = axes_[d].in_planes;
                pixel = pixel * (axes_[d].in / planes) + from[d] / planes;
                plane = plane * planes + from[d] % planes;
            }
            return int64_t(in_.of(pixel / 32, plane)) * 32 + pixel % 32;
        }

        template <typename Each>
        void taps(Each each) const {
            for (int64_t a = 0; a < axes_[0].taps; ++a) {
                for (int64_t b = 0; b < axes_[1].taps; ++b) {
                    for (int64_t c = 0; c < axes_[2].taps; ++c) {
                        each(a, b, c);
                    }
                }
            }
        }

        struct Tap {
            uint32_t tile, place;  // of the image, in M
            float weight;
        };

        // Sorts taps by tile and place.
        static void by_tile(std::vector<Tap>& taps) {
            const auto before = [](const Tap& a, const Tap& b) {
                return std::pair(a.tile, a.place) < std::pair(b.tile, b.place);
            };
            if (!std::is_sorted(taps.begin(), taps.end(), before)) {
                std::sort(taps.begin(), taps.end(), before);
            }
        }

        // A row's weights: three words each, source tile, place in M, bits; none: they
        // are of more tiles than a core holds.
        void weighs(
            int64_t from, int64_t to, WindowRow& line, std::vector<uint32_t>& words
        ) {
            std::vector<Tap> all;
            all.reserve((to - from) * axes_[0].taps * axes_[1].taps * axes_[2].taps);
            for (int64_t pixel = from; pixel < to; ++pixel) {
                const auto at = place_of(pixel);
                taps([&](int64_t a, int64_t b, int64_t c) {
                    const int64_t p = taken(at, a, b, c);
                    const float w = (
                        axes_[0].weight[at[0] * axes_[0].taps + a] *
                        axes_[1].weight[at[1] * axes_[1].taps + b] *
                        axes_[2].weight[at[2] * axes_[2].taps + c]
                    );
                    if (p >= 0 && w != 0) {
                        const uint32_t place = (pixel - from) * 32 + p % 32;
                        all.push_back({uint32_t(p / 32), place, w});
                    }
                });
            }
            if (all.empty()) {
                all.push_back({0, 0, 0});
            }
            by_tile(all);
            line.base = all.front().tile;
            line.ahead = all.back().tile - line.base + 1;
            uint32_t tiles = 0;
            words.reserve(3 * all.size());
            for (size_t i = 0; i < all.size();) {
                const Tap& tap = all[i];
                tiles += i == 0 || tap.tile != all[i - 1].tile;
                float w = 0;
                for (
                    ; i < all.size() && all[i].tile == tap.tile &&
                    all[i].place == tap.place;
                    ++i
                ) {
                    w += all[i].weight;
                }
                words.push_back(tap.tile - line.base);
                words.push_back(tap.place);
                words.push_back(std::bit_cast<uint32_t>(w));
            }
            if (tiles > kMostTiles) {
                words.clear();
            }
        }

        // A row's moves: the words of its pattern, then its tiles' of places.
        void moves(
            int64_t from,
            int64_t to,
            WindowRow& line,
            std::vector<uint32_t>& words,
            WindowTable& table
        ) {
            struct Piece {
                int64_t source;
                std::vector<uint16_t> runs;
            };

            std::vector<std::vector<Piece>> all;
            int64_t low = INT64_MAX, high = 0;
            bool edges = false;
            taps([&](int64_t a, int64_t b, int64_t c) {
                std::vector<Piece>& pieces = all.emplace_back();
                const auto source = [&](int64_t i) {
                    return taken(place_of(from + i), a, b, c);
                };
                runs(
                    to - from,
                    table.p.to_step,
                    table.p.from_step,
                    source,
                    [&](int64_t i, int64_t first, int64_t n) {
                        const int64_t tile = first < 0 ? -1 : first / 32;
                        auto piece = std::find_if(
                            pieces.begin(), pieces.end(), [&](const Piece& p) {
                                return p.source == tile;
                            }
                        );
                        if (piece == pieces.end()) {
                            pieces.push_back({tile, {}});
                            piece = pieces.end() - 1;
                        }
                        piece->runs.push_back(
                            window_run(i, first < 0 ? 0 : first % 32, n)
                        );
                        ++table.run_sizes[n];
                        ++runs_;
                        if (tile >= 0) {
                            low = std::min(low, tile);
                            high = std::max(high, tile + 1);
                        }
                        edges = edges || tile < 0;
                    }
                );
            });
            if (edges) {
                table.p.fill_page = 0;  // which one: lay()
            }
            low = std::min(low, high);
            line.base = low;
            line.ahead = high - low;
            std::vector<uint16_t> halves(2);
            for (int64_t t = 0; t < table.p.taps + table.p.taps % 2; ++t) {
                halves.push_back(0);
            }
            if (pool_) {
                size_t t = 2;
                taps([&](int64_t a, int64_t b, int64_t c) {
                    halves[t++] = offset_of(a, b, c);
                });
            }
            uint32_t count = 0;
            std::vector<uint16_t> moved;
            for (const std::vector<Piece>& pieces : all) {
                for (const Piece& piece : pieces) {
                    const bool last = &piece == &pieces.back();
                    halves.push_back(piece.source < 0 ? kFillTile : piece.source - low);
                    halves.push_back(piece.runs.size() | last << 8);
                    moved.insert(moved.end(), piece.runs.begin(), piece.runs.end());
                    ++count;
                }
            }
            sources_ += count;
            halves[0] = count;
            halves[1] = pool_ && edges;
            halves.insert(halves.end(), moved.begin(), moved.end());
            halves.resize(up(halves.size(), 2) * 2);
            const auto* of = reinterpret_cast<const uint32_t*>(halves.data());
            words.push_back(halves.size() / 2);
            words.insert(words.end(), of, of + halves.size() / 2);
            if (pool_ && !places(from, to, edges, line, words)) {
                words.clear();
            }
        }

        // Each pixel's first place, and with `edges` its first one inside, less the
        // least of them; false: they are too far from each other.
        bool places(
            int64_t from,
            int64_t to,
            bool edges,
            WindowRow& line,
            std::vector<uint32_t>& words
        ) const {
            std::vector<int64_t> all;
            for (int64_t pixel = from; pixel < to; ++pixel) {
                all.push_back(first_of(place_of(pixel)));
            }
            for (int64_t pixel = from; pixel < to && edges; ++pixel) {
                int64_t inside = -1;
                taps([&](int64_t a, int64_t b, int64_t c) {
                    const int64_t p = taken(place_of(pixel), a, b, c);
                    inside = inside < 0 ? p : inside;
                });
                all.push_back(inside);
            }
            const auto [least, most] = std::minmax_element(all.begin(), all.end());
            line.place = *least;
            // 32 words a list; the pixels of a row that ends an image are fewer
            const int64_t count = to - from;
            for (size_t i = 0; i < all.size(); ++i) {
                words.push_back(all[i] - *least);
                if (int64_t(i + 1) % count == 0) {
                    words.resize(words.size() + 32 - count);
                }
            }
            return *most - *least <= 0xFFFF;
        }

        static size_t element_of(uint32_t row, uint32_t column) {
            return (row / 16 * 2 + column / 16) * 256 + row % 16 * 16 + column % 16;
        }

        // The patterns' bytes, all of one size.
        void lay(
            const std::vector<const std::vector<uint32_t>*>& order, WindowTable& all
        ) {
            if (way_ == kWeighs) {
                lay_weights(order, all);
            } else {
                lay_moves(order, all);
            }
            uint32_t page = up(all.lines.size() * sizeof(WindowRow), kTile);
            if (all.p.fill_page != kNoFill) {
                all.p.fill_page = page++;
            }
            all.p.patterns = page;
        }

        // A weight in two parts of seven bits, which HiFi2 multiplies whole.
        void lay_weights(
            const std::vector<const std::vector<uint32_t>*>& order, WindowTable& all
        ) {
            struct Made {
                std::vector<uint16_t> source;
                std::vector<std::array<uint16_t, 1024>> tiles;
            };

            std::vector<Made> made;
            size_t most = 1;
            for (const auto* words : order) {
                card_.look();
                Made& one = made.emplace_back();
                for (size_t i = 0; i < words->size();) {
                    const uint32_t source = (*words)[i];
                    std::array<uint16_t, 1024> high{}, low{};
                    bool rest = false;
                    for (; i < words->size() && (*words)[i] == source; i += 3) {
                        const float w = std::bit_cast<float>((*words)[i + 2]);
                        const float a = rounded(w), b = rounded(w - a);
                        const uint32_t at = (*words)[i + 1];
                        high[element_of(at / 32, at % 32)] = half_of(a);
                        low[element_of(at / 32, at % 32)] = half_of(b);
                        rest = rest || b != 0;
                    }
                    for (int part = 0; part < 1 + rest; ++part) {
                        one.source.push_back(source);
                        one.tiles.push_back(part ? low : high);
                    }
                }
                most = std::max(most, one.source.size());
            }
            all.p.header = up(offsetof(WeighPattern, source) + 2 * most, 64) * 64;
            all.p.pattern_pages = up(all.p.header + most * kTile, kTile);
            for (const Made& one : made) {
                std::vector<uint8_t>& bytes = (
                    all.patterns.emplace_back(all.p.pattern_pages * kTile, 0)
                );
                const uint32_t count = one.source.size();
                std::memcpy(bytes.data(), &count, 4);
                std::memcpy(bytes.data() + 4, one.source.data(), 2 * count);
                for (uint32_t k = 0; k < count; ++k) {
                    const auto& tile = one.tiles[k];
                    std::memcpy(
                        bytes.data() + all.p.header + k * kTile, tile.data(), kTile
                    );
                }
            }
            for (const WindowRow& line : all.lines) {
                sources_ += made[line.pattern].source.size();
            }
        }

        static float rounded(float w) {
            int power = 0;
            const float size = std::frexp(w, &power);
            return std::ldexp(std::round(size * 128), power - 7);
        }

        static uint16_t half_of(float w) {
            return std::bit_cast<uint32_t>(w) >> 16;
        }

        void lay_moves(
            const std::vector<const std::vector<uint32_t>*>& order, WindowTable& all
        ) {
            size_t most = 0, tiles = 0;
            for (const auto* words : order) {
                const size_t count = (*words)[0];
                most = std::max(most, count);
                tiles = std::max(tiles, (words->size() - 1 - count) / 32);
            }
            all.p.header = up(4 * most, 64) * 64;
            all.p.pattern_pages = up(all.p.header + tiles * kTile, kTile);
            for (const auto* words : order) {
                std::vector<uint8_t>& bytes = (
                    all.patterns.emplace_back(all.p.pattern_pages * kTile, 0)
                );
                const size_t count = (*words)[0], places = words->size() - 1 - count;
                std::memcpy(bytes.data(), words->data() + 1, 4 * count);
                for (size_t i = 0; i < places; ++i) {
                    const size_t row = i % 32, tile = i / 32;
                    const uint16_t place = (*words)[1 + count + i];
                    for (uint32_t column = 0; column < 32; ++column) {
                        std::memcpy(
                            bytes.data() + all.p.header + tile * kTile +
                                2 * element_of(row, column),
                            &place,
                            2
                        );
                    }
                }
            }
        }

        const WindowAxes& axes_;
        const WindowWay way_;
        const Window* const pool_;
        const std::vector<int64_t>* const firsts_;
        const Card& card_;
        WindowPlanes in_, out_;
        double sources_ = 0, runs_ = 0;
        std::vector<Part> lines_, columns_;  // those asked for so far
        Numbers numbers_, rows_;
        std::vector<int64_t> row_;  // part_of()'s, kept for its memory
    };

    // The windows a card has planned; their tables stay in its memory.
    class Windows {
    public:
        using Keep = Products::Keep;
        using Key = std::vector<int64_t>;

        explicit Windows(Keep keep) : keep_(std::move(keep)) {
        }

        bool clear() {
            return made_.clear();
        }

        // As Products::dropped().
        std::vector<uint32_t> dropped() {
            std::vector<uint32_t> tables;
            for (const auto& generation : made_.dropped()) {
                for (const auto& [key, held] : generation) {
                    if (held.value.address != 0) {
                        tables.push_back(held.value.address);
                    }
                }
            }
            return tables;
        }

        // The table that `make` makes, once a key.
        template <typename Make>
        WindowTable& of(const Key& key, Make make) {
            if (WindowTable* const found = made_.find(key)) {
                return *found;
            }
            WindowTable table = make();
            Weight weight{sizeof(table) + table.lines.size() * sizeof(WindowRow)};
            for (const auto& pattern : table.patterns) {
                weight.card += pattern.size();
            }
            return made_.put(key, std::move(table), weight);
        }

        // Puts a table into the card's memory, where it is not there yet.
        void send(WindowTable& table) {
            if (table.address != 0) {
                return;
            }
            const size_t each = table.p.pattern_pages * kWindowPage;
            const size_t end = table.p.patterns * size_t(kWindowPage);
            std::vector<uint32_t> words((end + table.patterns.size() * each) / 4, 0);
            auto* bytes = reinterpret_cast<uint8_t*>(words.data());
            std::memcpy(
                bytes, table.lines.data(), table.lines.size() * sizeof(WindowRow)
            );
            if (table.p.fill_page != kNoFill) {
                auto* fill = words.data() + table.p.fill_page * kWindowPage / 4;
                std::fill_n(fill, kWindowPage / 4, table.fill);
            }
            for (size_t i = 0; i < table.patterns.size(); ++i) {
                std::memcpy(bytes + end + i * each, table.patterns[i].data(), each);
            }
            table.address = keep_(words);
            table.patterns.clear();
            table.patterns.shrink_to_fit();
        }

    private:
        Keep keep_;
        static constexpr Weight kEach{32 << 20, 128 << 20};  // of a generation
        Recent<Key, WindowTable> made_{kEach};
    };

    // Whether a core holds what a row of a channel tile needs, whatever the cut.
    inline bool holds(const WindowTable& table, uint32_t arena) {
        const uint64_t tiles = uint64_t(table.most) + table.p.pattern_pages + 1 + 8 * 3;
        const uint64_t rows = uint64_t(table.p.rows) * sizeof(WindowRow);
        return table.fits && tiles * kWindowPage + rows + 256 <= arena;
    }

    // The cores and what each holds, for p's images and channel tiles.
    inline void cut_window(
        nn::Window& p, const WindowTable& table, uint32_t patterns, const Card& card
    ) {
        const uint64_t all = uint64_t(p.images) * p.rows;
        // where more goes out than in, mover A writes so much that both send as much
        const double out = p.rows * (p.located ? 3.0 : 1.0);
        const uint32_t share = out > p.tall ? kTurns * (1 - p.tall / out) / 2 + 0.5 : 0;
        constexpr uint32_t kFewTiles = 4;  // of a core: tokens cost more than is won
        double best = 1e300;
        nn::Window found = p;
        for (uint32_t across = 1; across <= std::min(p.columns, card.cores); ++across) {
            nn::Window q = p;
            q.across = across;
            q.bands = std::min<uint64_t>(all, card.cores / across);
            const uint32_t rows = up(all, q.bands);
            const uint32_t columns = up(p.columns, across);
            q.share = rows * columns < kFewTiles ? 0 : share;
            const bool alone = p.way == kMoves && (p.taps > 1 || p.located);
            q.wide = alone ? 1 : std::min(columns, 4u);
            const uint32_t group = q.wide * kWindowPage * (p.located ? 3 : 1);
            const uint32_t pattern = p.pattern_pages * kWindowPage;
            const uint64_t line = uint64_t(columns) * kWindowPage;
            uint64_t at = 0;
            const auto place = [&](uint32_t& here, uint64_t bytes) {
                here = at;
                at += up(bytes, 64) * 64;
            };
            place(
                q.at_rows,
                p.inlined
                    ? 0
                    : (std::min(rows, p.rows) + 2 * WindowRows::kInLine) *
                        sizeof(WindowRow)
            );
            place(q.at_sent, 64);
            place(q.at_fill, p.fill_page == kNoFill ? 0 : kWindowPage);
            const uint32_t groups = up(columns, q.wide);
            q.made = std::min(rows, std::max(2u, up(8, groups)));
            place(q.at_made, uint64_t(q.made) * groups * group);
            const uint64_t left = card.arena - std::min<uint64_t>(at, card.arena);
            if (left < table.most * line + pattern) {
                continue;
            }
            // half of what a row does not need for patterns, the rest for the image
            const uint64_t spare = left - table.most * line - pattern;
            q.held = std::min<uint64_t>({patterns, 64, 1 + spare / 2 / pattern});
            place(q.at_patterns, uint64_t(q.held) * pattern);
            q.ring = (
                std::min<uint64_t>(
                    (card.arena - at) / line, uint64_t(p.images) * p.tall
                )
            );
            q.at_ring = at;
            // cycles: a core's units, its reads, the memory for all
            const double tiles = double(rows) * columns;
            const double lines = (
                std::min<double>(
                    double(p.images) * p.tall,
                    double(rows) * p.tall / p.rows + table.most
                )
            );
            const double made = (
                p.way == kWeighs
                    ? 40 * table.sources + 80
                    : p.taps *
                            (p.located        ? 560.0
                                 : p.taps > 1 ? 360.0
                                              : 0.0) +
                        70 * table.sources + 6 * table.moves + 150
            );
            // what a row's tokens cost each CPU, and a group's
            const double told = rows * (500.0 + 400.0 * up(columns, q.wide));
            const double reads = lines * columns * 90;
            const double memory = (
                (lines * columns * q.bands * across + double(all) * p.columns) *
                kWindowPage / 340
            );
            const double time = std::max({tiles * made + told, reads, memory}) +
                0.05 * (reads + memory);
            if (time < best) {
                best = time;
                found = q;
            }
        }
        p = found;
    }

    // [N, C, ..] as [N, pixels, C]; false: its pixels are not one dimension.
    inline bool joined_pixels(const View& image, View& joined) {
        const size_t rank = image.sizes.size();
        int64_t pixels = 1, step = image.strides[rank - 1];
        for (size_t d = rank; d-- > 2;) {
            if (image.sizes[d] == 1) {
                continue;
            }
            if (pixels == 1) {
                step = image.strides[d];
            } else if (image.strides[d] != step * pixels) {
                return false;
            }
            pixels *= image.sizes[d];
        }
        joined = {
            image.store,
            {image.sizes[0], pixels, image.sizes[1]},
            {image.strides[0], step, image.strides[1]},
            image.offset
        };
        return true;
    }

    inline bool image_pages(const View& image, ImagePages& pages) {
        View joined;
        Pages found{};
        if (
            !joined_pixels(image, joined) || !whole_pages(joined, found) || found.turned
        ) {
            return false;
        }
        pages = {
            found.address,
            found.first,
            found.loops ? found.steps[0] : 0,
            found.row,
            found.column
        };
        return true;
    }

    // An image as tiles of its own.
    inline View in_pixel_tiles(const View& image, const Card& card) {
        int64_t pixels = 1;
        for (size_t d = 2; d < image.sizes.size(); ++d) {
            pixels *= image.sizes[d];
        }
        const int64_t channels = image.sizes[1];
        View tiles{
            {0, image.store.type, true, {image.sizes[0], pixels, channels}},
            image.sizes,
            image.sizes,
            0
        };
        tiles.store.address = scratch_of(tiles.store, card);
        int64_t step = channels;
        for (size_t d = image.sizes.size(); d-- > 2;) {
            tiles.strides[d] = step;
            step *= image.sizes[d];
        }
        tiles.strides[0] = step;
        tiles.strides[1] = 1;
        return tiles;
    }

    // `out` [N, C, ..] of `in` as `table` says, which a core holds(), and the places
    // where it has them.
    inline void plan_window(
        const View& in,
        const View& out,
        const View* places,
        int64_t each,  // channels of a plane that lie together; 0: all
        WindowTable& table,
        Windows& windows,
        const Card& card,
        std::vector<Command>& commands
    ) {
        nn::Window p = table.p;
        p.images = in.sizes[0];
        const int64_t channels = in.sizes[1] / p.from_planes.count;
        p.columns = up(channels, 32);
        p.from_planes.each = p.to_planes.each = up(each ? each : channels, 32);
        p.inlined = p.rows <= kInlineRows;
        cut_window(p, table, table.count, card);
        windows.send(table);
        p.table = table.address;
        if (!image_pages(in, p.from)) {
            const View tiles = in_pixel_tiles(in, card);
            plan_move(in.sizes, in, tiles, card, commands);
            image_pages(tiles, p.from);
        }
        std::vector<std::pair<View, View>> after;
        const auto made = [&](const View& to, ImagePages& pages) {
            if (!image_pages(to, pages)) {
                const View tiles = in_pixel_tiles(to, card);
                image_pages(tiles, pages);
                after.push_back({tiles, to});
            }
        };
        made(out, p.values);
        if (places) {
            made(*places, p.places);
        }
        Command command;
        command.kernel = Kernel::window;
        command.cores = p.bands * p.across;
        command.reads = {p.from.address, p.table};
        command.writes = {p.values.address};
        if (places) {
            command.writes.push_back(p.places.address);
        }
        command.block = bytes_of(p);
        if (p.inlined) {
            append(command.block, table.lines.data(), table.lines.size());
        }
        commands.push_back(std::move(command));
        for (const auto& [tiles, to] : after) {
            plan_move(to.sizes, tiles, to, card, commands);
        }
    }

}  // namespace nn::plan

// The rows a product's gathered operand is read from: output row i and tap t read row
// i * stride + t * dilation - padding of a storage, in each dimension, or zeros.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../contract/product.h"
#include "plan.hpp"

namespace nn::plan {

    // A dimension of the output's rows and of the taps: position i * stride + t *
    // dilation - before of the storage, `step` rows each, inside 0 .. extent - 1.
    struct RowAxis {
        int64_t size = 1;  // output rows; those from size to room - 1 are padding
        int64_t room = 1;
        int64_t taps = 1, stride = 1, dilation = 1, before = 0;
        int64_t extent = 1, step = 1;

        // Whether it takes every position in turn.
        bool plain() const {
            return taps == 1 && stride == 1 && before == 0 && size == extent;
        }
    };

    class RowSource {
    public:
        std::vector<RowAxis> axes;  // the outer first
        int64_t first = 0;          // the storage's row at position 0 of every axis
        int64_t matrix = 0;  // output rows padded to whole tiles together; 0: all

        // With the padding.
        int64_t rows() const {
            return matrix ? held() / matrix * padded() : held();
        }

        // Without that between matrices.
        int64_t held() const {
            int64_t n = 1;
            for (const RowAxis& axis : axes) {
                n *= axis.room;
            }
            return n;
        }

        // The rows from one matrix to the next.
        int64_t padded() const {
            return (matrix + 31) / 32 * 32;
        }

        int64_t taps() const {
            int64_t n = 1;
            for (const RowAxis& axis : axes) {
                n *= axis.taps;
            }
            return n;
        }

        // Joins axes that together are one: the outer steps over the whole inner.
        void join() {
            if (matrix % 32 == 0 || matrix == held()) {
                matrix = 0;  // nothing is padded, or only the end
            }
            std::vector<RowAxis> kept;
            for (const RowAxis& axis : axes) {
                if (
                    axis.size == 1 && axis.room == 1 && axis.plain() && axes.size() > 1
                ) {
                    continue;
                }
                if (!kept.empty()) {
                    RowAxis& outer = kept.back();
                    if (
                        axis.plain() && axis.room == axis.size && outer.taps == 1 &&
                        outer.stride == 1 && outer.before == 0 &&
                        outer.step == axis.step * axis.extent
                    ) {
                        outer.size *= axis.size;
                        outer.room *= axis.size;
                        outer.extent *= axis.extent;
                        outer.step = axis.step;
                        continue;
                    }
                }
                kept.push_back(axis);
            }
            if (kept.empty()) {
                kept.push_back({});
            }
            axes = kept;
            if (matrix && axes.back().room == matrix) {
                axes.back().room = padded();
                matrix = 0;
            }
        }

        // emit(to, from, n) for the rows begin + to .. + n of tap `tap`, to counted
        // from `begin`; from -1: zeros. Rows of padding are left out.
        template <typename Emit>
        void runs(int64_t begin, int64_t end, int64_t tap, Emit emit) const {
            const RowAxis& inner = axes.back();
            const int64_t inner_tap = tap % inner.taps, outer_tap = tap / inner.taps;
            int64_t to = -1, from = -1, n = 0;  // the run being joined
            const auto add = [&](int64_t at, int64_t row, int64_t count) {
                if (
                    n != 0 && to + n == at &&
                    (row < 0 ? from < 0 : from >= 0 && from + n == row)
                ) {
                    n += count;
                    return;
                }
                if (n != 0) {
                    emit(to, from, n);
                }
                to = at;
                from = row;
                n = count;
            };
            for (int64_t i = begin; i < end;) {
                int64_t at_row = i, last = end;  // i without the padding of matrices
                if (matrix) {
                    const int64_t k = i / padded(), in = i - k * padded();
                    if (in >= matrix) {
                        i = (k + 1) * padded();
                        continue;
                    }
                    at_row = k * matrix + in;
                    last = std::min(end, i + matrix - in);
                }
                const int64_t line = at_row / inner.room;
                const int64_t x = at_row - line * inner.room;
                const int64_t next = std::min(last, i + inner.room - x);
                const int64_t count = std::min(next - i, inner.size - x);
                int64_t row = first, outer = line, taps = outer_tap;
                bool inside = true, padding = count <= 0;
                for (size_t d = axes.size() - 1; d-- > 0;) {
                    const RowAxis& axis = axes[d];
                    const int64_t place = outer % axis.room;
                    const int64_t at = (
                        place * axis.stride + taps % axis.taps * axis.dilation -
                        axis.before
                    );
                    outer /= axis.room;
                    taps /= axis.taps;
                    padding = padding || place >= axis.size;
                    inside = inside && at >= 0 && at < axis.extent;
                    row += at * axis.step;
                }
                padding = padding || outer != 0;
                if (!padding) {
                    const int64_t at = (
                        x * inner.stride + inner_tap * inner.dilation - inner.before
                    );
                    if (!inside) {
                        add(i - begin, -1, count);
                    } else if (inner.stride == 1 && inner.step == 1) {
                        const int64_t low = std::clamp<int64_t>(-at, 0, count);
                        const int64_t high = (
                            std::clamp<int64_t>(inner.extent - at, low, count)
                        );
                        if (low != 0) {
                            add(i - begin, -1, low);
                        }
                        if (high != low) {
                            add(i - begin + low, row + at + low, high - low);
                        }
                        if (high != count) {
                            add(i - begin + high, -1, count - high);
                        }
                    } else {
                        for (int64_t j = 0; j < count; ++j) {
                            const int64_t place = at + j * inner.stride;
                            const bool valid = place >= 0 && place < inner.extent;
                            add(
                                i - begin + j, valid ? row + place * inner.step : -1, 1
                            );
                        }
                    }
                }
                i = next;
            }
            if (n != 0) {
                emit(to, from, n);
            }
        }
    };

    // What was worked out for chunks of `count` tile rows and `taps` taps. A search
    // asks for the same few a million times: those asked for lately are found at once.
    template <typename T>
    class OfChunks {
    public:
        // And whether it is new, to be worked out.
        std::pair<T&, bool> at(uint32_t count, uint32_t taps) {
            const std::pair key{count, taps};
            auto& [lately, found] = lately_[(count * 31 + taps) % std::size(lately_)];
            if (found != nullptr && lately == key) {
                return {*found, false};
            }
            const auto [place, added] = all_.try_emplace(key);
            lately = key;
            found = &place->second;
            return {*found, added};
        }

    private:
        std::map<std::pair<uint32_t, uint32_t>, T> all_;
        std::pair<std::pair<uint32_t, uint32_t>, T*> lately_[128] = {};
    };

    // A table of copies that is longer, in bytes, is written as an index and its parts
    // that differ where that is under half as long (Product::indexed).
    inline size_t whole_table = 1 << 20;

    // The table of copies of a source, and what its chunks take. Lines of an image, and
    // whole images, are as those some tile rows before, with other source rows: only
    // the first of them are gone through, so that a large image takes no longer.
    class Copies {
    public:
        explicit Copies(const RowSource& source) :
            source_(source), tiles_((source.rows() + 31) / 32), taps_(source.taps()) {
            find_images();
            find_lines();
            starts_.push_back(0);
            spans_at_.push_back(0);
            for (size_t n = 0, told = 0; n <= lines_.size(); ++n) {
                const bool more = n < lines_.size();
                const int64_t end = more ? lines_[n].begin : image_;
                for (; int64_t(told) < end; ++told) {
                    const int64_t again = (
                        more && int64_t(told) >= end - period_
                            ? (lines_[n].end - 1 - int64_t(told)) / period_
                            : 0
                    );
                    go_through(told, again);
                }
                if (more) {
                    told = lines_[n].end;
                }
            }
            if (part_) {
                go_through(tiles_ - 1, 0);
            }
            held_.resize(most_ + 1);
        }

        // The copies of a tile's side, on average.
        double runs() const {
            return double(total_) / double(tiles_ * taps_);
        }

        // The source tile rows that the chunks of a block row of `count` tile rows read,
        // of `taps` taps each, on average over all places of the block row.
        double read(uint32_t count, uint32_t taps) {
            if (reads_of_.empty()) {
                reads_of_.resize(taps_ + 1);
            }
            std::vector<uint64_t>& all = reads_of_[taps];
            if (count > tiles_) {
                count = tiles_;  // one place, with fewer rows
            }
            if (count >= all.size()) {
                count_reads(taps, std::min<int64_t>(std::bit_ceil(count | 255), tiles_));
            }
            return double(all[count]) / (tiles_ - count + 1);
        }

        // Of chunks of `count` tile rows and `taps` taps: the most source tile rows and
        // table pages of one, and its words where rows lie in any places. `picks`: the
        // words of a part of the table of a product that selects: of all pieces, and
        // with a part for each.
        struct Need {
            uint32_t rows = 1, pages = 0, words = 0;
            uint32_t picks[2] = {};
        };

        const Need& need(uint32_t count, uint32_t taps) {
            const auto [need, added] = needs_.at(count, taps);
            if (!added) {
                return need;
            }
            const Places& places = places_of(count);
            const Lists& lists = lists_of(0, taps);
            const size_t many = told_.size(), blocks = places.first.size();
            const uint32_t pieces = up(taps_, taps);
            std::vector<uint32_t> rows_in(blocks);  // of all pieces of each block row
            uint32_t most_cuts = 0;
            for (uint32_t piece = 0; piece < pieces; ++piece) {
                const uint32_t* const starts = &lists.starts[piece * many];
                const uint32_t* const cuts_of = &lists.cuts[piece * many];
                const uint32_t wide = std::min<uint32_t>(taps, taps_ - piece * taps);
                uint32_t rows = 0, cuts = 0;
                const auto count_in = [&](const Row& row, int by) {
                    cuts += by * int(cuts_of[row.number]);
                    const uint32_t end = starts[row.number + 1];
                    for (uint32_t r = starts[row.number]; r < end; ++r) {
                        uint32_t& times = held_[lists.values[r] + row.moved];
                        rows += by > 0 ? times == 0 : -(times == 1);
                        times += by;
                    }
                };
                slide(places, count_in, [&](size_t n, uint32_t high) {
                    need.rows = std::max(need.rows, rows);
                    most_cuts = std::max(most_cuts, cuts);
                    need.picks[1] = (
                        std::max(need.picks[1], 2 + rows + high * wide + cuts)
                    );
                    rows_in[n] += rows;
                });
            }
            uint32_t runs = 0, cuts = 0, most = 0;
            const auto count_in = [&](const Row& row, int by) {
                runs += by * int(all_runs_[row.number]);
                cuts += by * int(starts_[row.at + taps_] - starts_[row.at]);
            };
            slide(places, count_in, [&](size_t n, uint32_t high) {
                const uint32_t lists = 2 * pieces + rows_in[n];
                most = std::max(most, lists + runs);
                need.picks[0] = (
                    std::max(need.picks[0], lists + high * uint32_t(taps_) + cuts)
                );
            });
            need.pages = (most * 4 + kTablePage - 1) / kTablePage;
            need.words = most + most_cuts;
            return need;
        }

        // The same of a product that selects: source tile rows of a chunk, the words of
        // a part of the table, and its patterns. `apart`: each piece has a part.
        struct Picks {
            uint32_t rows = 1, words = 0, patterns = 0;
        };

        const Picks& picks(uint32_t count, uint32_t taps, bool apart) {
            const auto [most, added] = picks_[apart].at(count, taps);
            if (!added) {
                return most;
            }
            find_patterns();
            const Need& all = need(count, taps);
            most.rows = all.rows;
            most.words = all.picks[apart];
            const Places& places = places_of(count);
            const uint32_t together = apart ? taps : uint32_t(taps_);
            const Lists& lists = lists_of(1, together);
            const size_t many = told_.size();
            std::vector<uint32_t> times(patterns_.size());  // each is in the block
            for (uint32_t part = 0; part < up(taps_, together); ++part) {
                const uint32_t* const starts = &lists.starts[part * many];
                uint32_t patterns = 0;
                const auto count_in = [&](const Row& row, int by) {
                    const uint32_t end = starts[row.number + 1];
                    for (uint32_t r = starts[row.number]; r < end; ++r) {
                        uint32_t& met = times[lists.values[r]];
                        patterns += by > 0 ? met == 0 : -(met == 1);
                        met += by;
                    }
                };
                slide(places, count_in, [&](size_t, uint32_t) {
                    most.patterns = std::max(most.patterns, patterns);
                });
            }
            return most;
        }

        // Source tiles that a tile is a sum of, on average.
        double summed() const {
            return double(summed_) / double(tiles_ * taps_);
        }

        // Of a gathered b: the channel tiles that a block of the columns meets, the
        // most and on average.
        struct Touched {
            uint32_t most;
            double mean;
        };

        const Touched& touched(const Product& p) {
            const uint32_t bands = column_bands(p);
            const auto [at, added] = touched_.try_emplace({bands, p.block_n});
            if (added) {
                uint64_t sum = 0, blocks = 0;
                uint32_t most = 0;
                for (uint32_t b = 0; b < bands; ++b) {
                    const Band all = band(p.columns, bands, b);
                    for (uint32_t in = 0; in < all.count; in += p.block_n) {
                        const Band some = ProductBlock::cut(all, false, in, p.block_n);
                        const uint32_t last = (some.first + some.count - 1) / p.fan;
                        const uint32_t wide = last - some.first / p.fan + 1;
                        most = std::max(most, wide);
                        sum += wide;
                        ++blocks;
                    }
                }
                at->second = {most, double(sum) / blocks};
            }
            return at->second;
        }

        // The words of `p`'s table: for each block row where each piece's part begins;
        // a part is a count, that many source tile rows and places, the tiles' runs.
        // With `indexed`, which is set here, these parts stand behind an index, each
        // once: {its first page of the table, tiles to add to its source rows}.
        std::vector<uint32_t> table(Product& p) const {
            if (most_ >> kRowBits) {
                throw std::invalid_argument(
                    "conv: x has over 2^21 tile rows of positions; convolve it in parts"
                );
            }
            Parts parts = (
                p.selects ? parts_of_picks(p) :
                p.gather == kOfB ? parts_of_walks(p) : parts_of_rows(p)
            );
            const size_t each = parts.each, many = parts.parts.size();
            const size_t index = parts.index, whole = many * each;
            p.indexed = whole * 4 > whole_table && parts.words.size() * 2 < whole;
            if (p.indexed) {
                for (size_t i = 0; i < many; ++i) {
                    const auto [number, moved] = parts.parts[i];
                    parts.words[i * 2] = (
                        index / (kTablePage / 4) + number * p.table_pages
                    );
                    parts.words[i * 2 + 1] = moved;
                }
                return std::move(parts.words);
            }
            std::vector<uint32_t> words(whole);
            for (size_t i = 0; i < many; ++i) {
                const auto [number, moved] = parts.parts[i];
                uint32_t* const to = &words[i * each];
                std::copy_n(&parts.words[index + number * each], each, to);
                for (uint32_t k = 0; k < parts.lists && moved != 0; ++k) {
                    uint32_t* const list = to + to[k];
                    for (uint32_t r = 1; to[k] != 0 && r <= list[0]; ++r) {
                        list[r] = moved_row(list[r], moved);
                    }
                }
            }
            return words;
        }

    private:
        // The parts of a table that differ, `each` words long, and for each part of the
        // table which one it is and how many tiles its source rows lie behind those. A
        // part begins with where its `lists` of source rows do; 0: it has no such one.
        struct Parts {
            size_t each;
            uint32_t lists;
            size_t index;  // words before the first one, for an index of whole pages
            std::vector<uint32_t> words;
            std::vector<std::pair<uint32_t, uint32_t>> parts;

            Parts(const Product& p, uint32_t lists, size_t many) :
                each(size_t(p.table_pages) * kTablePage / 4),
                lists(lists),
                index((many * 8 + kTablePage - 1) / kTablePage * (kTablePage / 4)) {
                parts.reserve(many);
                words.reserve(index + many * each);  // what is not used costs nothing
                words.resize(index);
            }
        };

        // A word of a list of source rows (Gather::read_row).
        static uint32_t moved_row(uint32_t word, uint32_t moved) {
            constexpr uint32_t kRows = (1u << kRowBits) - 1;
            return (word & ~kRows) | ((word + moved) & kRows);
        }

        // Writes words `at` of the part begun last, or throws: a longer one would go on
        // in the next part, and cores would copy other rows.
        void put(
            const std::vector<uint32_t>& part, Parts& parts, size_t at, size_t end
        ) const {
            const size_t room = end - at;
            if (part.size() <= room) {
                std::copy(part.begin(), part.end(), parts.words.end() - parts.each + at);
                return;
            }
            std::string said = (
                "conv: a part of the table of copies has " +
                std::to_string(part.size()) + " words where " + std::to_string(room) +
                " were planned; by dimension (rows, taps, stride, dilation, padding, "
                "source rows):"
            );
            for (const RowAxis& axis : source_.axes) {
                said += " (";
                for (
                    const int64_t n :
                    {axis.size, axis.taps, axis.stride, axis.dilation, axis.before}
                ) {
                    said += std::to_string(n) + ", ";
                }
                said += std::to_string(axis.extent) + ")";
            }
            throw std::logic_error(said);
        }

        // Numbers of parts, by which of the like blocks each is of.
        class Known {
        public:
            // The number of (block, piece), and whether it is new.
            std::pair<uint32_t, bool> at(const Band& block, uint32_t piece) {
                const std::array<uint32_t, 3> key{block.first, block.count, piece};
                auto& [lately, number] = (
                    lately_[(block.first + piece * 31) % std::size(lately_)]
                );
                if (number != 0 && lately == key) {
                    return {number - 1, false};
                }
                const auto [found, added] = all_.try_emplace(key, all_.size());
                lately = key;
                number = found->second + 1;
                return {found->second, added};
            }

        private:
            std::map<std::array<uint32_t, 3>, uint32_t> all_;
            std::pair<std::array<uint32_t, 3>, uint32_t> lately_[256] = {};
        };

        // The first block that is as this one, and how many tiles that one's source
        // rows lie before this one's.
        std::pair<Band, uint32_t> like(const Band& block) const {
            if (block.count == 0) {
                return {{0, 0}, 0};
            }
            int64_t first = block.first;
            const int64_t count = block.count;
            uint32_t moved = 0;
            if (first >= image_ && first + count <= whole()) {
                const int64_t image = first / image_;
                first -= image * image_;
                moved = image * moved_;
            }
            if (first >= images_.begin && first + count <= images_.end) {
                const int64_t times = (first - images_.begin) / images_period_ + 1;
                first -= times * images_period_;
                moved += times * moved_;
            }
            const auto at = line_at(first);
            if (at != lines_.end() && first >= at->begin && first + count <= at->end) {
                const int64_t times = (first - at->begin) / period_ + 1;
                first -= times * period_;
                moved += times * moves_;
            }
            return {{uint32_t(first), block.count}, moved};
        }

        // For each block row of each band: of each piece its rows, then the runs.
        Parts parts_of_rows(const Product& p) const {
            const uint32_t bands = row_bands(p);
            Parts parts(p, p.pieces, size_t(bands) * p.down);
            Known known;
            for (uint32_t b = 0; b < bands; ++b) {
                const Band rows = band(p.rows, bands, b);
                for (uint32_t d = 0; d < p.down; ++d) {
                    const auto [block, moved] = (
                        like(ProductBlock::cut(rows, false, d * p.block_m, p.block_m))
                    );
                    const auto [number, added] = known.at(block, 0);
                    parts.parts.push_back({number, moved});
                    if (!added) {
                        continue;
                    }
                    std::vector<uint32_t> part(p.pieces);
                    const Band all{0, p.taps};
                    std::vector<uint32_t> held;  // rows in L1, in order
                    std::vector<bool> read;
                    for (uint32_t piece = 0; piece < p.pieces; ++piece) {
                        part[piece] = part.size();
                        const Band taps = ProductBlock::cut(
                            {0, p.taps}, false, piece * p.block_t, p.block_t
                        );
                        if (piece == 0 || !p.keeps_rows) {
                            held = sources(block, p.keeps_rows ? all : taps);
                            read.assign(held.size(), false);
                        }
                        const auto place = [&](uint32_t row) -> uint32_t {
                            return (
                                std::lower_bound(held.begin(), held.end(), row) -
                                held.begin()
                            );
                        };
                        std::vector<uint32_t> reads;
                        for (const uint32_t row : sources(block, taps)) {
                            if (!read[place(row)]) {
                                read[place(row)] = true;
                                reads.push_back(row);
                            }
                        }
                        fill(block, taps, reads, place, part);
                    }
                    parts.words.resize(parts.words.size() + parts.each);
                    put(part, parts, 0, parts.each);
                }
            }
            return parts;
        }

        static uint32_t up(int64_t n, int64_t of) {
            return static_cast<uint32_t>((n + of - 1) / of);
        }

        // Of each of a tile's rows the row of a source tile that it is; kNoRow: none.
        using Pattern = std::array<uint8_t, 32>;
        static constexpr uint8_t kNoRow = 0xFF;

        // Which pattern each of reads_ is met by.
        void find_patterns() {
            if (!picked_.empty() || reads_.empty()) {
                return;
            }
            picked_.resize(reads_.size());
            std::map<Pattern, uint32_t> known;
            std::vector<Pattern> of;
            for (size_t k = 0; k < told_.size(); ++k) {
                for (int64_t t = 0; t < taps_; ++t) {
                    const size_t at = k * taps_ + t, first = starts_[at];
                    const size_t count = starts_[at + 1] - first;
                    Pattern none;
                    none.fill(kNoRow);
                    of.assign(count, none);
                    size_t in = 0;
                    for (uint32_t k = spans_at_[at]; k < spans_at_[at + 1]; ++k) {
                        int32_t from = spans_[k].from;
                        for (uint32_t j = 0; from >= 0 && j < spans_[k].count; ++j) {
                            const uint32_t row = from / 32;
                            while (reads_[first + in] != row) {
                                in = in + 1 == count ? 0 : in + 1;
                            }
                            of[in][spans_[k].to + j] = from++ % 32;
                        }
                    }
                    for (size_t j = 0; j < count; ++j) {
                        const auto [found, added] = (
                            known.try_emplace(of[j], patterns_.size())
                        );
                        if (added) {
                            patterns_.push_back(of[j]);
                        }
                        picked_[first + j] = found->second;
                    }
                }
            }
        }

        // `pattern` as a tile of bfp4: ones share the exponent of their row of a face.
        static void put_pattern(const Pattern& pattern, uint32_t* words) {
            auto* const bytes = reinterpret_cast<uint8_t*>(words);
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t from = pattern[row];
                if (from == kNoRow) {
                    continue;
                }
                const uint32_t line = (row & 16) * 2 + (from & 16) + (row & 15);
                bytes[line] = 127;
                bytes[64 + line * 8 + (from & 15) / 2] = from & 1 ? 0x40 : 0x04;
            }
        }

        // For each block row of a band, or b's chunk of a share: where its pieces
        // begin; of each its source rows, then its tiles' sources (pattern << 16 |
        // place). In turns each piece has a part of its own.
        Parts parts_of_picks(const Product& p) const {
            const bool of_b = p.gather == kOfB;
            const uint32_t bands = (
                of_b ? uint32_t(p.split_x) * p.split_y : row_bands(p)
            );
            const uint32_t all = of_b ? p.channels : p.rows;
            const uint32_t blocks = of_b ? p.groups : p.down;
            const uint32_t high = of_b ? p.block_c : p.block_m;
            const uint32_t some = of_b ? p.fan : p.block_t;
            const size_t each = size_t(p.table_pages) * kTablePage / 4;
            const uint32_t apart = takes_turns(p) ? p.pieces : 1;
            const uint32_t many = p.pieces / apart;
            Parts parts(p, many, size_t(bands) * blocks * apart);
            Known known;
            for (uint32_t part = 0; part < bands * blocks * apart; ++part) {
                const uint32_t row = part / apart;
                const Band lines = band(all, bands, row / blocks);
                const auto [block, moved] = (
                    like(ProductBlock::cut(lines, false, row % blocks * high, high))
                );
                const auto [number, added] = known.at(block, part % apart);
                parts.parts.push_back({number, moved});
                if (!added) {
                    continue;
                }
                std::vector<uint32_t> list(many), tiles;
                std::map<uint32_t, uint32_t> held;  // patterns, their places
                for (uint32_t i = 0; i < many; ++i) {
                    const uint32_t piece = part % apart + i;
                    list[i] = list.size();
                    const Band taps = ProductBlock::cut(
                        {0, uint32_t(taps_)}, false, piece * some, some
                    );
                    const std::vector<uint32_t> read = sources(block, taps);
                    list.push_back(read.size());
                    for (uint32_t k = 0; k < read.size(); ++k) {
                        list.push_back(read[k] | k << kRowBits);
                    }
                    for (
                        uint32_t line = block.first; line < block.first + block.count;
                        ++line
                    ) {
                        const Row row = row_of(line);
                        for (
                            uint32_t t = taps.first; t < taps.first + taps.count; ++t
                        ) {
                            const size_t at = row.at + t;
                            list.push_back(starts_[at + 1] - starts_[at]);
                            for (size_t r = starts_[at]; r < starts_[at + 1]; ++r) {
                                const auto [found, added] = (
                                    held.try_emplace(picked_[r], held.size())
                                );
                                if (added) {
                                    tiles.resize(held.size() * (kPatternBytes / 4));
                                    put_pattern(
                                        patterns_[picked_[r]],
                                        tiles.data() + tiles.size() - kPatternBytes / 4
                                    );
                                }
                                const auto place = (
                                    std::lower_bound(
                                        read.begin(), read.end(), reads_[r] + row.moved
                                    )
                                );
                                list.push_back(
                                    found->second << 16 | uint32_t(place - read.begin())
                                );
                            }
                        }
                    }
                }
                const size_t before = p.patterns / 4;
                parts.words.resize(parts.words.size() + each);
                put(list, parts, 0, before);
                put(tiles, parts, before, each);
            }
            return parts;
        }

        // Of a gathered b: a part for each chunk of each share, in the channels' order.
        // A walk's next chunk finds in their places the rows that this one held.
        Parts parts_of_walks(const Product& p) const {
            const uint32_t shares = uint32_t(p.split_x) * p.split_y;
            const uint32_t many = shares * p.groups, walks = walkers(p);
            Parts parts(p, p.table_each, (many + p.table_each - 1) / p.table_each);
            const size_t each = parts.each;

            struct Chunk {
                std::vector<uint32_t> words;
                uint32_t held;  // the number, in `helds`, of what it leaves in L1
            };

            constexpr uint32_t kNone = ~0u;
            std::map<std::array<uint32_t, 4>, uint32_t> met;  // of `chunks`, by what
                                                              // is held and the block
            std::vector<Chunk> chunks;
            std::map<std::vector<uint32_t>, uint32_t> numbers;  // of `helds`
            std::vector<std::vector<uint32_t>> helds;
            std::map<std::vector<uint32_t>, uint32_t> known;  // parts, by their chunks
            std::vector<uint32_t> key;
            uint32_t begins = 0;  // the source rows of the part's first chunk
            for (uint32_t share = 0; share < shares; ++share) {
                const Band channels = band(p.channels, shares, share);
                uint32_t held = kNone, was = 0;  // what is held, behind how many tiles
                uint32_t next = 0;               // the walk that begins next
                for (uint32_t group = 0; group < p.groups; ++group) {
                    if (next < walks && group == walked(p, next)) {
                        held = kNone;
                        was = 0;
                        ++next;
                    }
                    const auto [block, moved] = (
                        like(ProductBlock::cut(
                            channels, false, group * p.block_c, p.block_c
                        ))
                    );
                    const uint32_t behind = held == kNone ? 0 : was - moved;
                    const auto [found, added] = (
                        met.try_emplace(
                            {held, behind, block.first, block.count}, chunks.size()
                        )
                    );
                    if (added) {
                        std::vector<uint32_t> rows(p.raw_rows, kFree);
                        for (size_t i = 0; held != kNone && i < rows.size(); ++i) {
                            const uint32_t row = helds[held][i];
                            rows[i] = row == kFree ? row : row + behind;
                        }
                        Chunk chunk;
                        walk_on(block, {0, p.fan}, rows, chunk.words);
                        const auto [number, fresh] = (
                            numbers.try_emplace(rows, helds.size())
                        );
                        if (fresh) {
                            helds.push_back(rows);
                        }
                        chunk.held = number->second;
                        chunks.push_back(std::move(chunk));
                    }
                    held = chunks[found->second].held;
                    was = moved;
                    const uint32_t number = share * p.groups + group;
                    const uint32_t in = number % p.table_each;
                    if (in == 0) {
                        key.clear();
                        begins = moved;
                    }
                    key.push_back(found->second);
                    key.push_back(moved - begins);
                    if (in + 1 != p.table_each && number + 1 != many) {
                        continue;
                    }
                    const auto [part, other] = known.try_emplace(key, known.size());
                    parts.parts.push_back({part->second, begins});
                    if (!other) {
                        continue;
                    }
                    std::vector<uint32_t> words(p.table_each);
                    for (size_t i = 0; i < key.size(); i += 2) {
                        const size_t at = words.size();
                        words[i / 2] = at;
                        const std::vector<uint32_t>& more = chunks[key[i]].words;
                        words.insert(words.end(), more.begin(), more.end());
                        for (uint32_t r = 1; r <= more[0]; ++r) {
                            words[at + r] = moved_row(words[at + r], key[i + 1]);
                        }
                    }
                    parts.words.resize(parts.words.size() + each);
                    put(words, parts, 0, each);
                }
            }
            return parts;
        }

        static constexpr uint32_t kFree = ~0u;

        // A walk's next chunk: the rows that it needs take the places in `held` that it
        // does not need any more; `words`: its part of the table.
        void walk_on(
            const Band& block,
            const Band& taps,
            std::vector<uint32_t>& held,
            std::vector<uint32_t>& words
        ) const {
            const std::vector<uint32_t> rows = sources(block, taps);
            const auto place = [&](uint32_t row) -> uint32_t {
                return std::find(held.begin(), held.end(), row) - held.begin();
            };
            for (uint32_t& row : held) {
                if (!std::binary_search(rows.begin(), rows.end(), row)) {
                    row = kFree;
                }
            }
            std::vector<uint32_t> reads;
            for (const uint32_t row : rows) {
                if (place(row) == held.size()) {
                    // behind the row before it, for runs that go on into it
                    const size_t next = row == 0 ? 0 : place(row - 1) + 1;
                    const bool open = next < held.size() && held[next] == kFree;
                    held[open ? next : place(kFree)] = row;
                    reads.push_back(row);
                }
            }
            fill(block, taps, reads, place, words);
        }

        // A tile row: which of told_ it is as, that one's first of runs_ and starts_,
        // and how far its source rows, in tiles, lie behind those told there.
        struct Row {
            uint32_t number;
            size_t at;
            uint32_t moved;
        };

        // The tile rows begin .. end - 1, each as the one a period before.
        struct Again {
            int64_t begin = 0, end = 0;
            int64_t before = 0;  // such tile rows in those before these
        };

        // The ones that tile row i is of, or the last before it; end: none.
        std::vector<Again>::const_iterator line_at(int64_t i) const {
            auto at = lines_.end();
            for (size_t few = lines_.size(), from = 0; few != 0;) {
                const size_t half = few / 2;
                if (lines_[from + half].begin <= i) {
                    at = lines_.begin() + from + half;
                    from += half + 1;
                    few -= half + 1;
                } else {
                    few = half;
                }
            }
            return at;
        }

        Row row_of(int64_t i) const {
            uint32_t moved = 0;
            int64_t number = told_.size() - 1;  // of the last one, which rows end in
            if (i < whole()) {
                if (i >= image_) {
                    const int64_t image = i / image_;
                    i -= image * image_;
                    moved = image * moved_;
                }
                number = i;
                const auto at = line_at(i);
                if (at != lines_.end() && i < at->end) {
                    const int64_t times = (i - at->begin) / period_ + 1;
                    number = i - times * period_ - at->before;
                    moved += times * moves_;
                } else if (at != lines_.end()) {
                    number = i - at->before - (at->end - at->begin);
                }
            }
            return {uint32_t(number), size_t(number * taps_), moved};
        }

        // Tells of tile row i, as which `again` more are, each a period behind: its
        // runs and its source tile rows.
        void go_through(int64_t i, int64_t again) {
            uint64_t all = 0;
            int64_t last = -1;
            const size_t begin = reads_.size();
            for (int64_t t = 0; t < taps_; ++t) {
                uint32_t runs = 0;
                const size_t first = reads_.size();
                each(i, t, [&](uint32_t to, int64_t from, uint32_t n) {
                    ++runs;
                    spans_.push_back({int32_t(from), uint16_t(to), uint16_t(n)});
                    for (
                        int64_t row = from / 32;
                        from >= 0 && row <= (from + n - 1) / 32;
                        ++row
                    ) {
                        if (reads_.size() == first || reads_.back() != row) {
                            reads_.push_back(row);
                        }
                    }
                });
                std::sort(reads_.begin() + first, reads_.end());
                reads_.erase(
                    std::unique(reads_.begin() + first, reads_.end()), reads_.end()
                );
                starts_.push_back(reads_.size());
                spans_at_.push_back(spans_.size());
                runs_.push_back(std::max(runs, 1u));
                all += runs;
                if (reads_.size() != first) {
                    last = std::max<int64_t>(last, reads_.back());
                }
            }
            told_.push_back(i);
            all_runs_.push_back(
                std::accumulate(runs_.end() - taps_, runs_.end(), uint32_t(0))
            );
            const Times times{*this, 1};
            const uint64_t many = i < whole() ? times.sum(i, period_, again + 1) : 1;
            total_ += many * all;
            summed_ += many * (reads_.size() - begin);
            if (last < 0) {
                return;
            }
            // Behind lie the last one in its image and that of the last image.
            most_ = std::max(most_, last);
            if (i < whole()) {
                const int64_t few = times.low(i, period_, again + 1);
                for (const int64_t k : {few - 1, again}) {
                    if (k >= 0) {
                        const int64_t images = times.at(i + k * period_) - 1;
                        most_ = std::max(most_, last + k * moves_ + images * moved_);
                    }
                }
            }
        }

        // The tile rows that are as those of an image.
        int64_t whole() const {
            return tiles_ - part_;
        }

        // In how many images a block of `count` tile rows at a place of the first one
        // is, all of its rows whole.
        struct Times {
            Times(const Copies& of, int64_t count) {
                const int64_t last = of.whole() - count;
                if (last + 1 >= of.image_) {
                    images = last / of.image_;
                    split = last % of.image_;
                }
            }

            uint64_t at(int64_t place) const {
                return images + (place <= split);
            }

            // Of the n places from `place` on, `step` apart, those at most at `split`.
            int64_t low(int64_t place, int64_t step, int64_t n) const {
                return place > split ? 0 : std::min(n, (split - place) / step + 1);
            }

            uint64_t sum(int64_t place, int64_t step, int64_t n) const {
                return uint64_t(n) * images + low(place, step, n);
            }

            // One more of each place up to `split`; a block longer than the images but
            // for the last has one.
            int64_t images = 0, split = INT64_MAX;
        };

        // The positions of an axis whose taps all lie inside it: first .. second - 1.
        static std::pair<int64_t, int64_t> inside(const RowAxis& axis) {
            const int64_t room = (
                axis.extent - 1 + axis.before - (axis.taps - 1) * axis.dilation
            );
            if (room < 0 || (axis.stride == 0 && axis.before > 0)) {
                return {0, 0};
            }
            if (axis.stride == 0) {
                return {0, axis.size};
            }
            return {
                axis.before > 0 ? (axis.before - 1) / axis.stride + 1 : 0,
                std::min(axis.size, room / axis.stride + 1)
            };
        }

        // Finds the tile rows after which images lie the same in their tiles and
        // source rows: where no tap leaves an image, those of the first tell all.
        void find_images() {
            const RowAxis& images = source_.axes.front();
            image_ = tiles_;
            if (source_.axes.size() == 1) {
                return;
            }
            const int64_t held = source_.held() / images.room, matrix = source_.matrix;
            if (matrix != 0 && held % matrix != 0) {
                return;
            }
            const int64_t rows = matrix ? held / matrix * source_.padded() : held;
            int64_t many = 32 / std::gcd<int64_t>(rows, 32);
            many *= 32 / std::gcd<int64_t>(many * images.stride * images.step, 32);
            const int64_t period = many * rows / 32;
            moved_ = many * images.stride * images.step / 32;
            if (
                images.taps == 1 && images.before == 0 && images.size == images.room &&
                (images.size - 1) * images.stride < images.extent
            ) {
                image_ = std::min(period, tiles_);
                part_ = image_ < tiles_ && source_.rows() % 32 != 0;
                return;
            }
            const auto [first, end] = inside(images);
            const Again all{period + (first * rows + 31) / 32, end * rows / 32};
            if (all.begin < all.end) {
                images_ = all;
                images_period_ = period;
            }
        }

        // Finds after how many tile rows an image's lines lie the same in their tiles
        // and source rows, how many source tile rows lie between, and for which tile
        // rows that is so: both are of one image, no tap leaves it, and no padding is
        // in them.
        void find_lines() {
            const RowAxis& inner = source_.axes.back();
            const bool lone = source_.axes.size() == 1;  // rows, each a line
            const RowAxis& outer = lone ? inner : source_.axes[source_.axes.size() - 2];
            const int64_t wide = lone ? 1 : inner.room;
            int64_t lines = 32 / std::gcd<int64_t>(wide, 32);
            lines *= 32 / std::gcd<int64_t>(lines * outer.stride * outer.step, 32);
            period_ = lines * wide / 32;
            moves_ = lines * outer.stride * outer.step / 32;
            const auto [first, last] = inside(outer);
            const int64_t held = source_.held(), least = (period_ + 1) * 32;
            const int64_t matrix = source_.matrix ? source_.matrix : held;
            if ((last - first) * wide < least || matrix < least) {
                return;
            }
            const int64_t padding = source_.matrix ? source_.padded() - matrix : 0;
            const int64_t image = outer.room * wide;
            int64_t before = 0;
            for (int64_t from = first * wide; from < held; from += image) {
                const int64_t end = from + (last - first) * wide;
                for (int64_t n = from / matrix; n * matrix < end; ++n) {
                    const int64_t low = std::max(from, n * matrix) + n * padding;
                    const int64_t high = std::min(end, (n + 1) * matrix) + n * padding;
                    Again all{period_ + (low + 31) / 32, high / 32, before};
                    all.end = std::min(all.end, image_);
                    if (all.begin < all.end) {
                        lines_.push_back(all);
                        before += all.end - all.begin;
                    }
                }
                if (from / 32 >= image_) {
                    break;
                }
            }
        }

        // Of each tile row that was gone through and each `taps` taps, those of a piece,
        // what its source tiles are (`kind` 0: their rows, 1: their patterns), each once
        // and in order, and how many there were. By the pieces, then the tile rows.
        struct Lists {
            std::vector<uint32_t> starts, values, cuts;
        };

        const Lists& lists_of(int kind, uint32_t taps) {
            const auto [found, added] = lists_[kind].try_emplace(taps);
            Lists& lists = found->second;
            if (!added) {
                return lists;
            }
            const std::vector<uint32_t>& of = kind == 0 ? reads_ : picked_;
            const size_t many = told_.size();
            lists.starts.reserve(many * up(taps_, taps) + 1);
            lists.starts.push_back(0);
            for (int64_t first = 0; first < taps_; first += taps) {
                const int64_t end = std::min<int64_t>(first + taps, taps_);
                for (size_t n = 0; n < many; ++n) {
                    const uint32_t from = starts_[n * taps_ + first];
                    const uint32_t to = starts_[n * taps_ + end];
                    const size_t at = lists.values.size();
                    for (uint32_t r = from; r < to; ++r) {
                        if (lists.values.size() == at || lists.values.back() != of[r]) {
                            lists.values.push_back(of[r]);
                        }
                    }
                    std::sort(lists.values.begin() + at, lists.values.end());
                    lists.values.erase(
                        std::unique(lists.values.begin() + at, lists.values.end()),
                        lists.values.end()
                    );
                    lists.starts.push_back(lists.values.size());
                    lists.cuts.push_back(to - from);
                }
            }
            return lists;
        }

        // Places of a block row that are all there are: the others are as one of these,
        // some periods on. The tile rows of all, and of each the first of these.
        struct Places {
            std::vector<Row> rows;
            std::vector<uint32_t> first, high;
        };

        const Places& places_of(uint32_t count) {
            const auto [found, added] = places_.try_emplace(count);
            Places& places = found->second;
            if (!added) {
                return places;
            }
            const int64_t all = std::max<int64_t>(tiles_ - count, 0) + 1;
            const int64_t first = std::min(all, image_);  // those in the first image
            std::vector<int64_t> at;
            int64_t next = 0;
            const auto take = [&](int64_t end) {
                for (; next < end; ++next) {
                    at.push_back(next);
                }
            };
            for (const Again& lines : lines_) {
                // The blocks at begin .. end - 1 are as those a period before.
                const int64_t end = std::min(lines.end - count + 1, first);
                if (end > lines.begin) {
                    take(lines.begin);
                    next = end;
                }
            }
            take(first);
            if (images_.end - count >= images_.begin) {
                const int64_t from = images_.begin - images_period_;
                for (int64_t& place : at) {
                    if (place >= images_.begin && place + count <= images_.end) {
                        place = from + (place - from) % images_period_;
                    }
                }
                std::sort(at.begin(), at.end());
                at.erase(std::unique(at.begin(), at.end()), at.end());
            }
            if (part_ && all > first) {  // it ends in the last tile row
                at.push_back(all - 1);
            }
            int64_t told = 0;  // the tile rows up to it
            for (const int64_t place : at) {
                const int64_t end = std::min<int64_t>(place + count, tiles_);
                told = std::max(told, place);
                places.first.push_back(places.rows.size() - (told - place));
                places.high.push_back(end - place);
                for (; told < end; ++told) {
                    places.rows.push_back(row_of(told));
                }
            }
            return places;
        }

        // Some tile rows in order, each for `times` ones; 0: it is there for those behind
        // it alone, which meet the same source tile rows.
        struct Walked {
            Row row;
            uint32_t at, times;
        };

        // All tile rows in order but those that, with the `most` before them, are as
        // others before: these have their times.
        std::vector<Walked> walk(int64_t most) const {
            std::vector<Walked> rows;
            int64_t next = 0;
            const auto take = [&](int64_t end, auto times) {
                for (; next < end; ++next) {
                    rows.push_back({row_of(next), uint32_t(next), uint32_t(times(next))});
                }
            };
            const auto jump = [&](int64_t to) {
                next = std::max(next, to - most);
                take(to, [](int64_t) {
                    return 0;
                });
            };
            // Of the images those behind `most` tile rows are as the one before.
            const bool again = whole() > image_ + most;
            const int64_t last = again ? image_ + most : whole();
            const auto images = [&](int64_t i) {
                return again && i >= most ? (whole() - 1 - i) / image_ + 1 : 1;
            };
            for (int64_t image = 0; image < last; image += image_) {
                for (const Again& lines : lines_) {
                    const int64_t begin = image + lines.begin + most;
                    const int64_t end = std::min(image + lines.end, last);
                    if (end <= begin) {
                        continue;
                    }
                    take(begin - period_, images);
                    take(begin, [&](int64_t i) -> int64_t {
                        if (!again) {
                            return (end - 1 - i) / period_ + 1;
                        }
                        int64_t times = 0;
                        for (; i < end; i += period_) {
                            times += images(i);
                        }
                        return times;
                    });
                    jump(end);
                }
            }
            take(last, images);
            if (part_) {
                jump(whole());
                take(tiles_, images);
            }
            return rows;
        }

        // Tells read() of blocks of up to `most` tile rows and `taps` taps, all at once.
        // A source tile row that tile row i reads and that was read last g tile rows
        // before is read anew by the min(g, count) blocks that begin in between. Of
        // these, those that begin before the first tile row or end behind the last one
        // are none: they read what the first, or the last, few tile rows do.
        void count_reads(uint32_t taps, int64_t most) {
            if (walked_.empty() || walked_most_ != most) {
                walked_ = walk(most);
                walked_most_ = most;
            }
            const Lists& lists = lists_of(0, taps);
            const size_t many = told_.size();
            std::vector<uint64_t> gaps(most + 2), ends(most + 1);  // of g; of blocks at
                                                                   // the ends, by rows
            std::vector<Row> last;
            for (int64_t i = tiles_; i-- > tiles_ - most;) {
                last.push_back(row_of(i));
            }
            for (uint32_t piece = 0; piece < up(taps_, taps); ++piece) {
                const uint32_t* const starts = &lists.starts[piece * many];
                const auto sources = [&](const Row& row, auto met) {
                    const uint32_t end = starts[row.number + 1];
                    for (uint32_t r = starts[row.number]; r < end; ++r) {
                        met(lists.values[r] + row.moved);
                    }
                };
                // when each was met last, later than all of the walk before
                if (seen_.empty() || seen_from_ > UINT32_MAX - 4 * (tiles_ + 1)) {
                    seen_.assign(most_ + 1, 0);
                    seen_from_ = 1;
                }
                for (const Walked& walked : walked_) {
                    const uint32_t now = seen_from_ + walked.at;
                    sources(walked.row, [&](uint32_t source) {
                        uint32_t& seen = seen_[source];
                        const bool first = seen < seen_from_;
                        const int64_t gap = first ? most + 1 : now - seen;
                        gaps[std::min(gap, most + 1)] += walked.times;
                        ends[std::min<int64_t>(walked.at, most)] += first;
                        seen = now;
                    });
                }
                seen_from_ += tiles_ + 1;
                for (size_t i = 0; i < last.size(); ++i) {
                    sources(last[i], [&](uint32_t source) {
                        ends[i] += seen_[source] < seen_from_;
                        seen_[source] = seen_from_;
                    });
                }
                seen_from_ += tiles_ + 1;
            }
            std::vector<uint64_t>& all = reads_of_[taps];
            all.assign(most + 1, 0);
            uint64_t behind = std::accumulate(gaps.begin(), gaps.end(), uint64_t(0));
            uint64_t whole = 0, outside = 0, end = 0;
            for (int64_t count = 1; count <= most; ++count) {
                whole += behind;  // those with g >= count
                behind -= gaps[count];
                all[count] = whole - outside;
                end += ends[count - 1];
                outside += end;
            }
        }

        // Goes over the places of block rows: `step(row, by)` counts a tile row in (1)
        // or out (-1), then `met(n, high)` sees the block row at place n, of so many.
        template <typename Step, typename Met>
        static void slide(const Places& places, Step step, Met met) {
            uint32_t from = 0, to = 0;  // the tile rows counted in
            for (size_t n = 0; n < places.first.size(); ++n) {
                const uint32_t begin = places.first[n], end = begin + places.high[n];
                for (; from < std::min(begin, to); ++from) {
                    step(places.rows[from], -1);
                }
                from = begin;
                for (to = std::max(to, begin); to < end; ++to) {
                    step(places.rows[to], 1);
                }
                met(n, places.high[n]);
            }
            for (; from < to; ++from) {
                step(places.rows[from], -1);
            }
        }

        // The runs of tile row i for tap t, each inside one face of the tile.
        template <typename Emit>
        void each(int64_t i, int64_t t, Emit emit) const {
            source_.runs(
                i * 32, i * 32 + 32, t, [&](int64_t to, int64_t from, int64_t n) {
                    while (n > 0) {
                        const int64_t part = std::min<int64_t>(n, 16 - to % 16);
                        emit(to, from, part);
                        from += from >= 0 ? part : 0;
                        to += part;
                        n -= part;
                    }
                }
            );
        }

        // The source tile rows of some taps of a block's rows, in order.
        std::vector<uint32_t> sources(const Band& block, const Band& taps) const {
            std::vector<uint32_t> rows;
            for (uint32_t i = block.first; i < block.first + block.count; ++i) {
                const Row row = row_of(i);
                const size_t at = row.at + taps.first;
                for (size_t r = starts_[at]; r < starts_[at + taps.count]; ++r) {
                    rows.push_back(reads_[r] + row.moved);
                }
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            return rows;
        }

        // One piece's part of the table: the rows it `reads`, then the runs of its
        // tiles; `place` tells where a row is in L1.
        template <typename Place>
        void fill(
            const Band& block,
            const Band& taps,
            const std::vector<uint32_t>& reads,
            const Place& place,
            std::vector<uint32_t>& words
        ) const {
            words.push_back(reads.size());
            for (const uint32_t row : reads) {
                words.push_back(row | place(row) << kRowBits);
            }
            uint32_t known = kFree, where = 0;  // the row that was asked for last
            const auto place_of = [&](uint32_t row) {
                if (row != known) {
                    known = row;
                    where = place(row);
                }
                return where;
            };
            for (uint32_t i = block.first; i < block.first + block.count; ++i) {
                const Row row = row_of(i);
                for (uint32_t t = taps.first; t < taps.first + taps.count; ++t) {
                    const size_t begin = words.size();
                    const uint32_t end = spans_at_[row.at + t + 1];
                    for (uint32_t k = spans_at_[row.at + t]; k < end; ++k) {
                        const auto [from, to, n] = spans_[k];
                        if (from < 0) {
                            words.push_back(to << 16 | (n - 1) << 21 | Span::kZero);
                            continue;
                        }
                        const uint32_t tile = from / 32 + row.moved, line = from % 32;
                        const uint32_t here = place_of(tile), left = 32 - line;
                        if (n > left && place_of(tile + 1) != here + 1) {
                            words.push_back(
                                to << 16 | (left - 1) << 21 | (here * 32 + line)
                            );
                            words.push_back(
                                (to + left) << 16 | (n - left - 1) << 21 |
                                place_of(tile + 1) * 32
                            );
                            continue;
                        }
                        words.push_back(to << 16 | (n - 1) << 21 | (here * 32 + line));
                    }
                    if (words.size() == begin) {  // a tile of padding
                        words.push_back(Span::kZero);
                    }
                    words.back() |= Span::kLast;
                }
            }
        }

        // A run of a tile's rows: of the source rows `from` on; below 0: of zeros.
        struct Copied {
            int32_t from;
            uint16_t to, count;
        };

        const RowSource source_;
        const int64_t tiles_, taps_;
        // The tile rows that were gone through, in order: those of the first image that
        // are not as others before them, and a last one that rows end in.
        std::vector<int64_t> told_;
        std::vector<uint32_t> starts_, runs_;  // by these and tap; of reads_, copies
        std::vector<uint32_t> all_runs_;       // of all taps
        std::vector<uint32_t> reads_;          // source tile rows
        std::vector<Copied> spans_;            // by spans_at_, as reads_ by starts_
        std::vector<uint32_t> spans_at_;
        std::vector<uint32_t> picked_;         // of each of reads_ the pattern
        std::vector<Pattern> patterns_;
        std::map<uint32_t, Lists> lists_[2];
        OfChunks<Picks> picks_[2];
        std::vector<uint32_t> held_;  // times each is in the block; all 0
        std::vector<std::vector<uint64_t>> reads_of_;  // by taps, then tile rows
        std::vector<Walked> walked_;
        int64_t walked_most_ = 0;
        std::vector<uint32_t> seen_;  // of each source tile row, when
        uint32_t seen_from_ = 0;
        std::map<uint32_t, Places> places_;
        OfChunks<Need> needs_;
        std::map<std::pair<uint32_t, uint32_t>, Touched> touched_;
        int64_t most_ = 0;
        std::vector<Again> lines_;         // of the first image
        int64_t period_ = 1, moves_ = 0;  // tile rows of such lines, their source's
        // The same of images, where their taps leave them; then image_ is tiles_.
        Again images_;
        int64_t images_period_ = 1;
        int64_t image_ = 0, moved_ = 0;  // tile rows of images, and their source's
        bool part_ = false;  // the last tile row, which rows end in, lies behind them
        uint64_t total_ = 0, summed_ = 0;
    };

}  // namespace nn::plan

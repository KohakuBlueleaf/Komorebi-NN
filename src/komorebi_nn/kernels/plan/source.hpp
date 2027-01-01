// The rows a product's gathered operand is read from: output row i and tap t read row
// i * stride + t * dilation - padding of a storage, in each dimension, or zeros.
#pragma once

#include <algorithm>
#include <array>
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

    // The table of copies of a source, and what its chunks take.
    class Copies {
    public:
        explicit Copies(const RowSource& source) :
            source_(source), tiles_((source.rows() + 31) / 32), taps_(source.taps()) {
            find_image();
            const int64_t moves = find_lines();
            const int64_t kept = image_ + part_;
            rows_.reserve(kept);
            starts_.push_back(0);

            struct Sum {
                uint64_t runs;
                int64_t last;
            };

            std::vector<Sum> sums;  // of the tile rows that were gone through
            for (int64_t k = 0; k < kept; ++k) {
                const int64_t i = k < image_ ? k : tiles_ - 1;
                const uint64_t times = k < image_ ? (whole() - 1 - k) / image_ + 1 : 1;
                if (k < image_ && repeats_a_line(i)) {
                    const Row& before = rows_[k - periods_[0]];
                    rows_.push_back({before.at, before.moved + uint32_t(moves)});
                } else {
                    rows_.push_back({runs_.size(), 0});
                    sums.push_back({0, -1});
                    go_through(i, sums.back().runs, sums.back().last);
                }
                const Row& row = rows_.back();
                const Sum& sum = sums[row.at / taps_];
                total_ += times * sum.runs;
                summed_ += times * (starts_[row.at + taps_] - starts_[row.at]);
                if (sum.last >= 0) {
                    const int64_t last = sum.last + row.moved;
                    most_ = std::max(most_, last + int64_t(times - 1) * moved_);
                }
            }
            held_.resize(most_ + 1);
            find_periods();
        }

        // The copies of a tile's side, on average.
        double runs() const {
            return double(total_) / double(tiles_ * taps_);
        }

        // Of chunks of `count` tile rows and `taps` taps: the most source tile rows and
        // table pages of one, its words where rows lie in any places, and the rows the
        // chunks of a block row read on average.
        struct Need {
            uint32_t rows = 1, pages = 0, words = 0;
            double read = 0;
        };

        const Need& need(uint32_t count, uint32_t taps) {
            const auto [need, added] = needs_.at(count, taps);
            if (!added) {
                return need;
            }
            const Places& places = places_of(count);
            std::vector<uint32_t> words(places.at.size());  // of the block row at each
            uint32_t most_cuts = 0;
            uint64_t read = 0;
            for (int64_t first = 0; first < taps_; first += taps) {
                const int64_t end = std::min<int64_t>(first + taps, taps_);
                uint32_t rows = 0, runs = 0, cuts = 0;
                const auto count_in = [&](int64_t i, int by) {
                    const Row row = row_of(i);
                    for (int64_t t = first; t < end; ++t) {
                        const size_t at = row.at + t;
                        runs += by * int(runs_[at]);
                        cuts += by * int(starts_[at + 1] - starts_[at]);
                        for (uint32_t r = starts_[at]; r < starts_[at + 1]; ++r) {
                            uint32_t& times = held_[reads_[r] + row.moved];
                            rows += by > 0 ? times == 0 : -(times == 1);
                            times += by;
                        }
                    }
                };
                slide(places, count, count_in, [&](size_t n) {
                    need.rows = std::max(need.rows, rows);
                    most_cuts = std::max(most_cuts, cuts);
                    words[n] += 2 + rows + runs;
                    read += uint64_t(rows) * places.times[n];
                });
            }
            const uint32_t most = *std::max_element(words.begin(), words.end());
            need.pages = (most * 4 + kTablePage - 1) / kTablePage;
            need.words = most + most_cuts;
            need.read = double(read) / (std::max<int64_t>(tiles_ - count, 0) + 1);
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
            most.rows = need(count, taps).rows;
            const Places& places = places_of(count);
            std::vector<uint32_t> times(patterns_.size());  // each is in the block
            std::vector<uint32_t> words(places.at.size());
            const uint32_t pieces = up(taps_, taps), many = apart ? 1 : pieces;
            for (uint32_t part = 0; part < pieces; part += many) {
                std::fill(words.begin(), words.end(), many);
                uint32_t patterns = 0;
                const Band all = ProductBlock::cut(
                    {0, uint32_t(taps_)}, false, part * taps, many * taps
                );
                const auto count_patterns = [&](int64_t i, int by) {
                    const size_t at = row_of(i).at + all.first;
                    for (uint32_t r = starts_[at]; r < starts_[at + all.count]; ++r) {
                        uint32_t& met = times[picked_[r]];
                        patterns += by > 0 ? met == 0 : -(met == 1);
                        met += by;
                    }
                };
                slide(places, count, count_patterns, [&](size_t) {
                    most.patterns = std::max(most.patterns, patterns);
                });
                for (uint32_t piece = part; piece < part + many; ++piece) {
                    const Band some = ProductBlock::cut(
                        {0, uint32_t(taps_)}, false, piece * taps, taps
                    );
                    uint32_t rows = 0, cuts = 0, tiles = 0;
                    const auto count_in = [&](int64_t i, int by) {
                        const Row row = row_of(i);
                        const uint32_t begin = starts_[row.at + some.first];
                        const uint32_t end = starts_[row.at + some.first + some.count];
                        for (uint32_t r = begin; r < end; ++r) {
                            uint32_t& met = held_[reads_[r] + row.moved];
                            rows += by > 0 ? met == 0 : -(met == 1);
                            met += by;
                        }
                        cuts += by * int(end - begin);
                        tiles += by * int(some.count);
                    };
                    slide(places, count, count_in, [&](size_t n) {
                        words[n] += 1 + rows + tiles + cuts;
                    });
                }
                most.words = (
                    std::max(most.words, *std::max_element(words.begin(), words.end()))
                );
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
        std::vector<uint32_t> table(const Product& p) const {
            if (most_ >> kRowBits) {
                throw std::invalid_argument(
                    "conv: x has over 2^21 tile rows of positions; convolve it in parts"
                );
            }
            if (p.selects) {
                return table_of_picks(p);
            }
            if (p.gather == kOfB) {
                return table_of_walks(p);
            }
            const uint32_t bands = row_bands(p);
            const size_t each = size_t(p.table_pages) * kTablePage / 4;
            std::vector<uint32_t> words(bands * p.down * each);
            Known known;
            for (uint32_t b = 0; b < bands; ++b) {
                const Band rows = band(p.rows, bands, b);
                for (uint32_t d = 0; d < p.down; ++d) {
                    const Band block = (
                        ProductBlock::cut(rows, false, d * p.block_m, p.block_m)
                    );
                    const size_t to = (b * p.down + d) * each;
                    if (again(known, block, 0, p.pieces, words, to, each)) {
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
                    put(part, words, to, each);
                }
            }
            return words;
        }

    private:
        // Copies a part of a table to its room there, or throws: a longer one would go
        // on in the next part, and cores would copy other rows.
        void put(
            const std::vector<uint32_t>& part,
            std::vector<uint32_t>& table,
            size_t at,
            size_t room
        ) const {
            if (part.size() <= room && at + part.size() <= table.size()) {
                std::copy(part.begin(), part.end(), table.begin() + at);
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

        // The parts of a table that are made, by what tells them apart but for where
        // their source rows begin: that row, and where the part lies.
        using Known = std::map<std::vector<uint32_t>, std::pair<uint32_t, size_t>>;

        // Makes the part at `to` from one of a block whose rows are as this one's: its
        // `pieces` lists of source rows are moved. False: the block is the first such.
        bool again(
            Known& known,
            const Band& block,
            uint32_t piece,
            uint32_t pieces,
            std::vector<uint32_t>& table,
            size_t to,
            size_t room
        ) const {
            const uint32_t begins = row_of(block.first).moved;
            std::vector<uint32_t> key{piece};
            for (uint32_t i = block.first; i < block.first + block.count; ++i) {
                const Row row = row_of(i);
                key.push_back(row.at);
                key.push_back(row.moved - begins);
            }
            const auto [found, added] = known.try_emplace(std::move(key), begins, to);
            if (added) {
                return false;
            }
            const auto [other, from] = found->second;
            const uint32_t moved = begins - other;
            std::copy_n(table.begin() + from, room, table.begin() + to);
            for (uint32_t i = 0; i < pieces; ++i) {
                uint32_t* const list = &table[to + table[to + i]];
                for (uint32_t k = 1; k <= list[0]; ++k) {
                    list[k] += moved;
                }
            }
            return true;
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
            size_t told = 0;  // of runs_; the rows that were gone through, in order
            for (size_t k = 0; k < rows_.size(); ++k) {
                const int64_t i = int64_t(k) < image_ ? k : tiles_ - 1;
                if (rows_[k].at != told) {
                    continue;  // as one before
                }
                told += taps_;
                for (int64_t t = 0; t < taps_; ++t) {
                    const size_t at = rows_[k].at + t, first = starts_[at];
                    const size_t count = starts_[at + 1] - first;
                    Pattern none;
                    none.fill(kNoRow);
                    of.assign(count, none);
                    size_t in = 0;
                    each(i, t, [&](uint32_t to, int64_t from, uint32_t n) {
                        for (uint32_t j = 0; from >= 0 && j < n; ++j, ++from) {
                            const uint32_t row = from / 32;
                            while (reads_[first + in] != row) {
                                in = in + 1 == count ? 0 : in + 1;
                            }
                            of[in][to + j] = from % 32;
                        }
                    });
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
            // Tile rows of the same sources can take other rows of them, at an edge.
            for (int n = 0; n < 2 && periods_[n] != 0; ++n) {
                for (int64_t i = periods_[n]; i < tiles_; ++i) {
                    const size_t at = row_of(i).at, was = row_of(i - periods_[n]).at;
                    repeats_[n][i] = (
                        repeats_[n][i] &&
                        (
                            at == was ||
                            std::equal(
                                picked_.begin() + starts_[at],
                                picked_.begin() + starts_[at + taps_],
                                picked_.begin() + starts_[was]
                            )
                        )
                    );
                }
            }
            places_.clear();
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
        std::vector<uint32_t> table_of_picks(const Product& p) const {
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
            std::vector<uint32_t> words(bands * blocks * apart * each);
            Known known;
            for (uint32_t part = 0; part < bands * blocks * apart; ++part) {
                const uint32_t row = part / apart;
                const Band lines = band(all, bands, row / blocks);
                const Band block = (
                    ProductBlock::cut(lines, false, row % blocks * high, high)
                );
                if (again(known, block, part % apart, many, words, part * each, each)) {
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
                put(list, words, part * each, before);
                put(tiles, words, part * each + before, each - before);
            }
            return words;
        }

        // Of a gathered b: a part for each chunk of each share, in the channels' order.
        // A walk's next chunk finds in their places the rows that this one held.
        std::vector<uint32_t> table_of_walks(const Product& p) const {
            const uint32_t shares = uint32_t(p.split_x) * p.split_y;
            const uint32_t many = shares * p.groups, walks = walkers(p);
            const size_t each = size_t(p.table_pages) * kTablePage / 4;
            std::vector<uint32_t> words(
                (many + p.table_each - 1) / p.table_each * each
            );
            const Band taps{0, p.fan};
            constexpr uint32_t kFree = ~0u;
            std::vector<uint32_t> part;
            for (uint32_t share = 0; share < shares; ++share) {
                const Band channels = band(p.channels, shares, share);
                std::vector<uint32_t> held;  // the row at each place
                uint32_t next = 0;           // the walk that begins next
                for (uint32_t group = 0; group < p.groups; ++group) {
                    if (next < walks && group == walked(p, next)) {
                        held.assign(p.raw_rows, kFree);
                        ++next;
                    }
                    const uint32_t number = share * p.groups + group;
                    const uint32_t in = number % p.table_each;
                    if (in == 0) {
                        part.assign(p.table_each, 0);
                    }
                    part[in] = part.size();
                    const Band block = (
                        ProductBlock::cut(channels, false, group * p.block_c, p.block_c)
                    );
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
                    fill(block, taps, reads, place, part);
                    if (in + 1 == p.table_each || number + 1 == many) {
                        put(part, words, number / p.table_each * each, each);
                    }
                }
            }
            return words;
        }

        // The places where a block row is counted, each for `times` places: itself and
        // those some periods on.
        struct Places {
            std::vector<int64_t> at;
            std::vector<uint32_t> times;
        };

        // A tile row's first of runs_ and starts_, and how far its source rows, in
        // tiles, lie behind those told there.
        struct Row {
            size_t at;
            uint32_t moved;
        };

        Row row_of(int64_t i) const {
            if (i < image_) {
                return rows_[i];
            }
            if (i >= whole()) {
                return rows_[image_];
            }
            const int64_t image = i / image_;
            const Row& row = rows_[i - image * image_];
            return {row.at, row.moved + uint32_t(image * moved_)};
        }

        // Adds the runs and the source tile rows of tile row i to what is told.
        void go_through(int64_t i, uint64_t& all, int64_t& last) {
            for (int64_t t = 0; t < taps_; ++t) {
                uint32_t runs = 0;
                const size_t first = reads_.size();
                each(i, t, [&](uint32_t, int64_t from, uint32_t n) {
                    ++runs;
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
                runs_.push_back(std::max(runs, 1u));
                all += runs;
                if (reads_.size() != first) {
                    last = std::max<int64_t>(last, reads_.back());
                }
            }
        }

        // Sets after how many tile rows an image's lines lie the same in their tiles
        // and source rows, and returns how many source tile rows lie between.
        int64_t find_lines() {
            const RowAxis& inner = source_.axes.back();
            if (source_.axes.size() == 1) {  // rows alone: one tile row is a period
                periods_[0] = 1;
                return inner.stride * inner.step;
            }
            const RowAxis& outer = source_.axes[source_.axes.size() - 2];
            int64_t lines = 32 / std::gcd<int64_t>(inner.room, 32);
            lines *= 32 / std::gcd<int64_t>(lines * outer.stride * outer.step, 32);
            periods_[0] = lines * inner.room / 32;
            return lines * outer.stride * outer.step / 32;
        }

        // Whether tile row i surely is as that a period before: both are of one image,
        // no tap leaves it, and no padding is in them.
        bool repeats_a_line(int64_t i) const {
            if (i < periods_[0]) {
                return false;
            }
            int64_t first = (i - periods_[0]) * 32, last = i * 32 + 31;
            if (const int64_t matrix = source_.matrix) {
                const int64_t rows = source_.padded(), at = first / rows;
                if (last / rows != at || last % rows >= matrix) {
                    return false;
                }
                first -= at * (rows - matrix);
                last -= at * (rows - matrix);
            }
            const RowAxis* axis = &source_.axes.back();
            if (source_.axes.size() > 1) {  // the lines they are of
                first /= axis->room;
                last /= axis->room;
                --axis;
            }
            const int64_t image = first / axis->room;
            first -= image * axis->room;
            last -= image * axis->room;
            return (
                last < axis->size && first * axis->stride >= axis->before &&
                last * axis->stride + (axis->taps - 1) * axis->dilation - axis->before <
                    axis->extent
            );
        }

        // The tile rows that are as those of an image.
        int64_t whole() const {
            return tiles_ - part_;
        }

        // Finds the tile rows after which images lie the same in their tiles and
        // source rows: where no tap leaves an image, those of the first tell all.
        void find_image() {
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
            periods_[1] = many * rows / 32;
            moved_ = many * images.stride * images.step / 32;
            if (
                images.taps == 1 && images.before == 0 && images.size == images.room &&
                (images.size - 1) * images.stride < images.extent
            ) {
                image_ = std::min(periods_[1], tiles_);
                part_ = image_ < tiles_ && source_.rows() % 32 != 0;
            }
        }

        // Sets which rows repeat those a period before.
        void find_periods() {
            mark(0, find_lines());
            if (source_.axes.size() > 1 && periods_[1] != 0) {
                mark(1, moved_);
            }
        }

        // repeats_[n][i]: tile row i is as i - periods_[n], `moved` source tiles on.
        void mark(int n, int64_t moved) {
            const int64_t period = periods_[n];
            repeats_[n].assign(tiles_, false);
            for (int64_t i = period; i < tiles_; ++i) {
                repeats_[n][i] = (
                    i >= image_ + period && i < whole()
                        ? repeats_[n][i - image_]
                        : same(row_of(i), row_of(i - period), moved)
                );
            }
        }

        bool same(const Row& row, const Row& before, int64_t moved) const {
            const int64_t more = moved + before.moved - row.moved;
            if (row.at == before.at) {
                return more == 0;
            }
            for (int64_t t = 0; t < taps_; ++t) {
                const size_t at = row.at + t, was = before.at + t;
                const uint32_t n = starts_[at + 1] - starts_[at];
                if (runs_[at] != runs_[was] || n != starts_[was + 1] - starts_[was]) {
                    return false;
                }
                for (uint32_t r = 0; r < n; ++r) {
                    if (reads_[starts_[at] + r] != reads_[starts_[was] + r] + more) {
                        return false;
                    }
                }
            }
            return true;
        }

        const Places& places_of(uint32_t count) {
            const auto [found, added] = places_.try_emplace(count);
            Places& places = found->second;
            if (!added) {
                return places;
            }
            const int64_t all = std::max<int64_t>(tiles_ - count, 0) + 1;
            const int64_t first = std::min(all, image_);  // those in the first image
            const int64_t last = whole() - count;         // that is as one of these
            std::vector<uint32_t> times(first, 1);
            for (int64_t place = 0; place < std::min(first, last + 1); ++place) {
                times[place] = (last - place) / image_ + 1;
            }
            const int64_t end = std::min<int64_t>(first - 1 + count, tiles_);
            for (int n = 0; n < 2 && periods_[n] != 0; ++n) {
                const std::vector<uint8_t>& repeats = repeats_[n];
                int64_t alike = 0;
                for (int64_t i = end; i-- > first - 1;) {  // tile rows from the place
                                                           // on
                    alike = repeats[i] ? alike + 1 : 0;
                }
                for (int64_t place = first - 1; place > 0; --place) {
                    if (
                        times[place] != 0 &&
                        alike >= std::min<int64_t>(count, tiles_ - place)
                    ) {
                        times[place - periods_[n]] += times[place];
                        times[place] = 0;
                    }
                    alike = repeats[place - 1] ? alike + 1 : 0;
                }
            }
            for (int64_t place = 0; place < first; ++place) {
                if (times[place] != 0) {
                    places.at.push_back(place);
                    places.times.push_back(times[place]);
                }
            }
            if (part_ && all > first) {  // it ends in the last tile row
                places.at.push_back(all - 1);
                places.times.push_back(1);
            }
            return places;
        }

        // Goes over the places of blocks of `count` tile rows: `step(i, by)` counts
        // tile row i in (1) or out (-1), then `met(n)` sees the block at place n.
        template <typename Step, typename Met>
        void slide(const Places& places, uint32_t count, Step step, Met met) const {
            int64_t from = 0, to = 0;  // the tile rows counted in
            for (size_t n = 0; n < places.at.size(); ++n) {
                const int64_t begin = places.at[n];
                const int64_t next = std::min<int64_t>(begin + count, tiles_);
                for (; from < std::min(begin, to); ++from) {
                    step(from, -1);
                }
                from = begin;
                for (to = std::max(to, begin); to < next; ++to) {
                    step(to, 1);
                }
                met(n);
            }
            for (; from < to; ++from) {
                step(from, -1);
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
            for (uint32_t i = block.first; i < block.first + block.count; ++i) {
                for (uint32_t t = taps.first; t < taps.first + taps.count; ++t) {
                    const size_t begin = words.size();
                    each(i, t, [&](uint32_t to, int64_t from, uint32_t n) {
                        if (from < 0) {
                            words.push_back(to << 16 | (n - 1) << 21 | Span::kZero);
                            return;
                        }
                        const uint32_t row = from / 32, line = from % 32;
                        const uint32_t here = place(row), left = 32 - line;
                        if (n > left && place(row + 1) != here + 1) {
                            words.push_back(
                                to << 16 | (left - 1) << 21 | (here * 32 + line)
                            );
                            words.push_back(
                                (to + left) << 16 | (n - left - 1) << 21 |
                                place(row + 1) * 32
                            );
                            return;
                        }
                        words.push_back(to << 16 | (n - 1) << 21 | (here * 32 + line));
                    });
                    if (words.size() == begin) {  // a tile of padding
                        words.push_back(Span::kZero);
                    }
                    words.back() |= Span::kLast;
                }
            }
        }

        const RowSource source_;
        const int64_t tiles_, taps_;
        std::vector<Row> rows_;  // of the first image, and a last one that rows end in
        // of those of them that no other one before is as
        std::vector<uint32_t> starts_, runs_;  // by tile row and tap; of reads_, copies
        std::vector<uint32_t> reads_;          // source tile rows
        std::vector<uint32_t> picked_;         // of each of reads_ the pattern
        std::vector<Pattern> patterns_;
        OfChunks<Picks> picks_[2];
        std::vector<uint32_t> held_;  // times each is in the block; all 0
        std::vector<uint8_t> repeats_[2];
        std::map<uint32_t, Places> places_;
        OfChunks<Need> needs_;
        std::map<std::pair<uint32_t, uint32_t>, Touched> touched_;
        int64_t most_ = 0, periods_[2] = {1, 0};
        int64_t image_ = 0, moved_ = 0;  // tile rows of images, and their source's
        bool part_ = false;  // the last tile row, which rows end in, lies behind them
        uint64_t total_ = 0, summed_ = 0;
    };

}  // namespace nn::plan

// The rows a product's left operand is read from: output row i and tap t read row
// i * stride + t * dilation - padding of a storage, in each dimension, or zeros.
#pragma once

#include <algorithm>
#include <map>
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

        int64_t rows() const {
            int64_t n = 1;
            for (const RowAxis& axis : axes) {
                n *= axis.room;
            }
            return n;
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
                const int64_t line = i / inner.room, x = i - line * inner.room;
                const int64_t next = std::min(end, i + inner.room - x);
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

    // The table of copies of a source, and what its chunks take.
    class Copies {
    public:
        explicit Copies(const RowSource& source) :
            source_(source), tiles_((source.rows() + 31) / 32), taps_(source.taps()) {
            starts_.reserve(tiles_ * taps_ + 1);
            runs_.reserve(tiles_ * taps_);
            starts_.push_back(0);
            for (int64_t i = 0; i < tiles_; ++i) {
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
                            most_ = std::max(most_, row);
                        }
                    });
                    std::sort(reads_.begin() + first, reads_.end());
                    reads_.erase(
                        std::unique(reads_.begin() + first, reads_.end()), reads_.end()
                    );
                    starts_.push_back(reads_.size());
                    runs_.push_back(std::max(runs, 1u));
                    total_ += runs;
                }
            }
        }

        // The copies of a tile's side, on average.
        double runs() const {
            return double(total_) / double(tiles_ * taps_);
        }

        // Of chunks of `count` tile rows and `taps` taps: the most source tile rows and
        // table pages, and the rows the chunks of a block row read on average.
        struct Need {
            uint32_t rows, pages;
            double read;
        };

        Need need(uint32_t count, uint32_t taps) {
            const auto found = needs_.find({count, taps});
            if (found != needs_.end()) {
                return found->second;
            }
            Need need{1, 0, 0};
            const int64_t places = std::max<int64_t>(tiles_ - count, 0) + 1;
            std::vector<uint32_t> words(
                places
            );  // of the block row that begins at each
            std::vector<uint32_t> held(most_ + 1);
            uint64_t read = 0;
            for (int64_t first = 0; first < taps_; first += taps) {
                const int64_t end = std::min<int64_t>(first + taps, taps_);
                uint32_t rows = 0, runs = 0;
                std::fill(held.begin(), held.end(), 0);
                const auto count_in = [&](int64_t i, int by) {
                    for (int64_t t = first; t < end; ++t) {
                        const size_t at = i * taps_ + t;
                        runs += by * int(runs_[at]);
                        for (uint32_t r = starts_[at]; r < starts_[at + 1]; ++r) {
                            uint32_t& times = held[reads_[r]];
                            rows += by > 0 ? times == 0 : -(times == 1);
                            times += by;
                        }
                    }
                };
                for (int64_t i = 0; i < tiles_; ++i) {
                    count_in(i, 1);
                    if (i >= count) {
                        count_in(i - count, -1);
                    }
                    const int64_t place = i + 1 - count;
                    if (place >= 0 || i + 1 == tiles_) {
                        need.rows = std::max(need.rows, rows);
                        words[std::max<int64_t>(place, 0)] += 2 + rows + runs;
                        read += rows;
                    }
                }
            }
            const uint32_t most = *std::max_element(words.begin(), words.end());
            need.pages = (most * 4 + kTablePage - 1) / kTablePage;
            need.read = double(read) / places;
            return needs_[{count, taps}] = need;
        }

        // The words of `p`'s table: for each block row where each piece's part begins,
        // then the parts: a count of source tile rows, the rows and their places, the
        // tiles' runs.
        std::vector<uint32_t> table(const Product& p) const {
            if (most_ >> kRowBits) {
                throw std::invalid_argument(
                    "conv: x has over 2^21 tile rows of positions; convolve it in parts"
                );
            }
            const uint32_t bands = row_bands(p);
            const size_t each = size_t(p.table_pages) * kTablePage / 4;
            std::vector<uint32_t> words(bands * p.down * each);
            for (uint32_t b = 0; b < bands; ++b) {
                const Band rows = band(p.rows, bands, b);
                for (uint32_t d = 0; d < p.down; ++d) {
                    const Band block = (
                        ProductBlock::cut(rows, false, d * p.block_m, p.block_m)
                    );
                    uint32_t* const begin = &words[(b * p.down + d) * each];
                    uint32_t* end = begin + p.pieces;
                    const Band all{0, p.taps};
                    std::vector<uint32_t> held;  // rows in L1, in order
                    std::vector<bool> read;
                    for (uint32_t piece = 0; piece < p.pieces; ++piece) {
                        begin[piece] = end - begin;
                        const Band taps = ProductBlock::cut(
                            {0, p.taps}, false, piece * p.block_t, p.block_t
                        );
                        if (piece == 0 || !p.keeps_rows) {
                            held = sources(block, p.keeps_rows ? all : taps);
                            read.assign(held.size(), false);
                        }
                        end = fill(block, taps, held, read, end);
                    }
                }
            }
            return words;
        }

    private:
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
                const size_t at = i * taps_ + taps.first;
                rows.insert(
                    rows.end(),
                    reads_.begin() + starts_[at],
                    reads_.begin() + starts_[at + taps.count]
                );
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            return rows;
        }

        // One piece's part of the table, `held` the rows it finds in L1 and `read`
        // those that earlier pieces have read; returns its end.
        uint32_t* fill(
            const Band& block,
            const Band& taps,
            const std::vector<uint32_t>& held,
            std::vector<bool>& read,
            uint32_t* words
        ) const {
            const auto place = [&](uint32_t row) -> uint32_t {
                return std::lower_bound(held.begin(), held.end(), row) - held.begin();
            };
            uint32_t& count = *words++;
            count = 0;
            for (const uint32_t row : sources(block, taps)) {
                const uint32_t at = place(row);
                if (!read[at]) {
                    read[at] = true;
                    *words++ = row | at << kRowBits;
                    ++count;
                }
            }
            for (uint32_t i = block.first; i < block.first + block.count; ++i) {
                for (uint32_t t = taps.first; t < taps.first + taps.count; ++t) {
                    uint32_t* const begin = words;
                    each(i, t, [&](uint32_t to, int64_t from, uint32_t n) {
                        uint32_t word = to << 16 | (n - 1) << 21;
                        if (from < 0) {
                            word |= Span::kZero;
                        } else {
                            word |= place(from / 32) * 32 + from % 32;
                        }
                        *words++ = word;
                    });
                    if (words == begin) {  // a tile of padding
                        *words++ = Span::kZero;
                    }
                    words[-1] |= Span::kLast;
                }
            }
            return words;
        }

        const RowSource source_;
        const int64_t tiles_, taps_;
        std::vector<uint32_t> starts_, runs_;  // by tile row and tap; of reads_, copies
        std::vector<uint32_t> reads_;          // source tile rows
        std::map<std::pair<uint32_t, uint32_t>, Need> needs_;
        int64_t most_ = 0;
        uint64_t total_ = 0;
    };

}  // namespace nn::plan

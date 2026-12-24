// The rows a product's left operand is read from: output row i and tap t read row
// source(i, t) of a storage, or zeros. A matmul has one tap and source(i) = i; a
// convolution has i * stride + t * dilation - padding in each dimension.
#pragma once

#include <algorithm>
#include <map>
#include <vector>

#include "../contract/product.h"
#include "plan.hpp"

namespace nn::plan {

    // A dimension of the output's rows and of the taps: position i * stride + t *
    // dilation - before of the storage, `step` rows each, inside 0 .. extent - 1.
    struct Axis {
        int64_t size = 1;  // output rows; those from size to room - 1 are padding
        int64_t room = 1;
        int64_t taps = 1, stride = 1, dilation = 1, before = 0;
        int64_t extent = 1, step = 1;

        // Whether it takes every position in turn.
        bool plain() const {
            return taps == 1 && stride == 1 && before == 0 && size == extent;
        }
    };

    class Source {
    public:
        std::vector<Axis> axes;  // the outer first
        int64_t first = 0;       // the storage's row at position 0 of every axis

        int64_t rows() const {
            int64_t n = 1;
            for (const Axis& axis : axes) {
                n *= axis.room;
            }
            return n;
        }

        int64_t taps() const {
            int64_t n = 1;
            for (const Axis& axis : axes) {
                n *= axis.taps;
            }
            return n;
        }

        // Joins axes that together are one: the outer steps over the whole inner.
        void join() {
            std::vector<Axis> kept;
            for (const Axis& axis : axes) {
                if (axis.size == 1 && axis.room == 1 && axis.plain() && axes.size() > 1) {
                    continue;
                }
                if (!kept.empty()) {
                    Axis& outer = kept.back();
                    if (axis.plain() && axis.room == axis.size && outer.taps == 1 &&
                        outer.stride == 1 && outer.before == 0 &&
                        outer.step == axis.step * axis.extent) {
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
            const Axis& inner = axes.back();
            const int64_t inner_tap = tap % inner.taps, outer_tap = tap / inner.taps;
            int64_t to = -1, from = -1, n = 0;  // the run being joined
            const auto add = [&](int64_t at, int64_t row, int64_t count) {
                if (n != 0 && to + n == at &&
                    (row < 0 ? from < 0 : from >= 0 && from + n == row)) {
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
                    const Axis& axis = axes[d];
                    const int64_t place = outer % axis.room;
                    const int64_t at = place * axis.stride +
                        taps % axis.taps * axis.dilation - axis.before;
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
                        const int64_t high = std::clamp<int64_t>(
                            inner.extent - at, low, count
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
                            add(i - begin + j, valid ? row + place * inner.step : -1, 1);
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

    // The table of copies of a source, and what its blocks take.
    class Copies {
    public:
        explicit Copies(const Source& source) : source_(source), taps_(source.taps()) {
            const int64_t tiles = (source.rows() + 31) / 32;
            reads_.resize(tiles);
            words_.resize(tiles);
            for (int64_t i = 0; i < tiles; ++i) {
                for (int64_t t = 0; t < taps_; ++t) {
                    uint32_t runs = 0;
                    each(i, t, [&](uint32_t, int64_t from, uint32_t) {
                        ++runs;
                        if (from >= 0) {
                            reads_[i].push_back(from / 32);
                        }
                    }, [&](int64_t last) { reads_[i].push_back(last / 32); });
                    words_[i] += std::max(runs, 1u);
                    total_ += runs;
                }
                std::sort(reads_[i].begin(), reads_[i].end());
                reads_[i].erase(
                    std::unique(reads_[i].begin(), reads_[i].end()), reads_[i].end()
                );
            }
        }

        // The copies of a tile's side, on average.
        double runs() const {
            return double(total_) / (words_.size() * taps_);
        }

        // Any `count` tile rows in turn: the most source tile rows they read, and the
        // pages of their table.
        struct Need {
            uint32_t rows, pages;
        };

        Need need(uint32_t count) {
            const auto found = needs_.find(count);
            if (found != needs_.end()) {
                return found->second;
            }
            std::map<uint32_t, uint32_t> here;
            uint32_t rows = 0, words = 0, pages = 0;
            for (size_t i = 0; i < reads_.size(); ++i) {
                for (const uint32_t row : reads_[i]) {
                    ++here[row];
                }
                words += words_[i];
                if (i >= count) {
                    for (const uint32_t row : reads_[i - count]) {
                        const auto at = here.find(row);
                        if (--at->second == 0) {
                            here.erase(at);
                        }
                    }
                    words -= words_[i - count];
                }
                const uint32_t bytes = (1 + here.size() + words) * 4;
                rows = std::max<uint32_t>(rows, here.size());
                pages = std::max(pages, (bytes + kTablePage - 1) / kTablePage);
            }
            return needs_[count] = {rows, pages};
        }

        // The words of `p`'s table: for each block row of each band its source tile
        // rows, then its tiles' runs in the order they are made.
        std::vector<uint32_t> table(const Product& p) const {
            const uint32_t bands = p.cell_y / p.split_y, page = kTablePage / 4;
            std::vector<uint32_t> words(
                size_t(bands) * p.down * p.table_pages * page
            );
            for (uint32_t b = 0; b < bands; ++b) {
                const Band rows = band(p.rows, bands, b);
                for (uint32_t d = 0; d < p.down; ++d) {
                    const Band block = Block::cut(rows, false, d * p.block_m, p.block_m);
                    fill(p, block, &words[size_t(b * p.down + d) * p.table_pages * page]);
                }
            }
            return words;
        }

    private:
        // The runs of tile row i for tap t, each inside one face of the tile; `end`
        // also gets the last source row of each.
        template <typename Emit, typename End>
        void each(int64_t i, int64_t t, Emit emit, End end) const {
            source_.runs(i * 32, i * 32 + 32, t, [&](int64_t to, int64_t from, int64_t n) {
                while (n > 0) {
                    const int64_t part = std::min<int64_t>(n, 16 - to % 16);
                    emit(to, from, part);
                    if (from >= 0) {
                        end(from + part - 1);
                        from += part;
                    }
                    to += part;
                    n -= part;
                }
            });
        }

        void fill(const Product& p, const Band& block, uint32_t* words) const {
            std::vector<uint32_t> rows;
            for (uint32_t i = block.first; i < block.first + block.count; ++i) {
                rows.insert(rows.end(), reads_[i].begin(), reads_[i].end());
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            *words++ = rows.size();
            words = std::copy(rows.begin(), rows.end(), words);
            for (uint32_t first = 0; first < p.taps; first += p.block_t) {
                const uint32_t end = std::min<uint32_t>(first + p.block_t, p.taps);
                for (uint32_t i = block.first; i < block.first + block.count; ++i) {
                    for (uint32_t t = first; t < end; ++t) {
                        uint32_t* const begin = words;
                        each(i, t, [&](uint32_t to, int64_t from, uint32_t n) {
                            uint32_t word = to << 16 | (n - 1) << 21;
                            if (from < 0) {
                                word |= Span::kZero;
                            } else {
                                const auto at = std::lower_bound(
                                    rows.begin(), rows.end(), uint32_t(from / 32)
                                );
                                word |= (at - rows.begin()) * 32 + from % 32;
                            }
                            *words++ = word;
                        }, [](int64_t) {});
                        if (words == begin) {  // a tile of padding
                            *words++ = Span::kZero;
                        }
                        words[-1] |= Span::kLast;
                    }
                }
            }
        }

        const Source source_;
        const int64_t taps_;
        std::vector<std::vector<uint32_t>> reads_;  // by tile row: source tile rows
        std::vector<uint32_t> words_;
        std::map<uint32_t, Need> needs_;
        uint64_t total_ = 0;
    };

}  // namespace nn::plan

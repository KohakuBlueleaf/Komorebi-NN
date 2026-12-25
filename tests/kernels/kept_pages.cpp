// Two promises of a reduction's plan, looked at element by element over random sizes,
// layouts and broadcast inputs (test_kept_pages.py): the pages of an input that have
// one number hold the same elements, for the first one composed stands for all; and
// every core that shares a group has a page of it.
//     kept_pages CASES SEED
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>

#include "../../src/komorebi_nn/kernels/plan/reduce.hpp"

using namespace nn;
using namespace nn::plan;
using Sizes = std::vector<int64_t>;

namespace {

    constexpr int64_t kMostPages = 1000;  // looked at element by element

    struct Found {
        int looked = 0, wrong = 0;

        void add(
            const char* layout, const char* what, const Sizes& s, const Sizes& in
        ) {
            if (++wrong > 5) {
                return;
            }
            std::printf("%s: %s: sizes", layout, what);
            for (const int64_t n : s) {
                std::printf(" %ld", long(n));
            }
            std::printf(", input");
            for (const int64_t n : in) {
                std::printf(" %ld", long(n));
            }
            std::printf("\n");
        }
    };

    // The number of page `page` among the distinct ones, as map/read.hpp has it.
    uint32_t number_of(const Repeat& repeat, uint32_t page) {
        const uint32_t from = page * repeat.units, turn = from / repeat.turn;
        const uint32_t inside = from - turn * repeat.turn;
        const uint32_t place = (
            inside + repeat.units > repeat.turn ? repeat.period : inside % repeat.period
        );
        return turn * (repeat.period + repeat.wraps) + place;
    }

    // The source's element at each place of `place`'s pages, -1 where there is none.
    std::vector<int64_t> elements(
        const Sizes& sizes, const View& in, const View& place
    ) {
        std::vector<int64_t> found(pages_of(place.store) * kPageItems, -1);
        const Source pages(side_of(place.store));
        Sizes at(sizes.size(), 0);
        for (;;) {
            int64_t from = in.offset, to = place.offset;
            for (size_t i = 0; i < sizes.size(); ++i) {
                from += at[i] * in.strides[i];
                to += at[i] * place.strides[i];
            }
            const Spot spot = pages.spot(place_of(place.store, to));
            found[int64_t(spot.page) * kPageItems + spot.item] = from;
            size_t i = sizes.size();
            while (i > 0 && ++at[i - 1] == sizes[i - 1]) {
                at[--i] = 0;
            }
            if (i == 0) {
                return found;
            }
        }
    }

    // What is wrong with the pages kept of `in` for the pages of `place`; null:
    // nothing.
    const char* kept(
        const Sizes& sizes, const View& in, const View& place, Found& all
    ) {
        Move move;
        if (shape_move(sizes, in, place, {}, move) != Shape::direct) {
            return nullptr;
        }
        const int64_t pages = pages_of(place.store);
        const Repeat repeat = repeat_of(move, pages);
        if (repeat.turn == 0 || pages > kMostPages) {
            return nullptr;
        }
        ++all.looked;
        const std::vector<int64_t> has = elements(sizes, in, place);
        std::map<uint32_t, int64_t> first;
        for (int64_t page = 0; page < pages; ++page) {
            const auto [same, fresh] = first.emplace(number_of(repeat, page), page);
            for (uint32_t i = 0; i < kPageItems && !fresh; ++i) {
                const int64_t wants = has[page * kPageItems + i];
                const int64_t gets = has[same->second * kPageItems + i];
                if (wants >= 0 && wants != gets) {
                    return (
                        gets < 0
                            ? "a kept page used where it was not written"
                            : "a kept page used for one of other values"
                    );
                }
            }
        }
        return nullptr;
    }

    // The pages of the group that has the fewest.
    int64_t fewest(const Space& space) {
        int64_t least = space.pages;
        for (int64_t g = 0; g < space.groups && space.shape == kPeriod; ++g) {
            const int64_t begin = g * space.period.turn;
            const int64_t end = begin + space.period.turn;
            const int64_t last = (end - 1) / kPageItems;
            least = std::min(least, last + 1 - begin / int64_t(kPageItems));
        }
        return least;
    }

}  // namespace

int main(int count, char** words) {
    const int cases = count > 1 ? std::atoi(words[1]) : 20000;
    std::mt19937 random(count > 2 ? std::atoi(words[2]) : 1);
    const Sizes some{1, 2, 3, 7, 16, 31, 32, 33, 65, 77, 128, 300, 320, 2000, 6435};
    Found pages, shares;
    for (int n = 0; n < cases; ++n) {
        const size_t rank = 1 + random() % 4;
        Sizes sizes, given;
        int64_t elements = 1, held = 1;
        for (size_t i = 0; i < rank; ++i) {
            sizes.push_back(some[random() % some.size()]);
            given.push_back(random() % 2 ? 1 : sizes[i]);
            elements *= sizes[i];
            held *= given[i];
        }
        if (elements > 100000 || held == 1) {
            continue;
        }
        // the input lies in another order of its dims a third of the time
        std::vector<size_t> order(rank);
        for (size_t i = 0; i < rank; ++i) {
            order[i] = i;
        }
        if (random() % 3 == 0) {
            std::shuffle(order.begin(), order.end(), random);
        }
        Sizes lies(rank);
        for (size_t i = 0; i < rank; ++i) {
            lies[i] = given[order[i]];
        }
        const View stored = View::whole(Store{0, kFp32, random() % 2 == 0, lies});
        View in = stored;
        for (size_t i = 0; i < rank; ++i) {
            in.sizes[order[i]] = stored.sizes[i];
            in.strides[order[i]] = stored.strides[i];
        }
        const View wide = spread(in, sizes);
        const Axes axes(sizes, 1 + random() % ((1u << rank) - 1));
        const Space spaces[] = {
            as_lanes(axes),
            as_rows(axes),
            as_runs(axes),
            as_tiles(axes),
            as_period(axes)
        };
        const char* names[] = {"lanes", "rows", "runs", "tiles", "period"};
        for (size_t i = 0; i < 5; ++i) {
            if (
                spaces[i].groups == 0 || pages_from(wide, spaces[i].place, false) >= 0
            ) {
                continue;
            }
            if (const char* what = kept(sizes, wide, spaces[i].place, pages)) {
                pages.add(names[i], what, sizes, given);
            }
        }
        const View x = View::whole(Store{0, kFp32, random() % 2 == 0, sizes});
        const Space space = space_of(axes, {x, in, in, x}, 120, false);
        if (space.shares > 1) {
            ++shares.looked;
            if (space.shares > fewest(space)) {
                shares.add("shared", "a core without a page", sizes, given);
            }
        }
    }
    std::printf(
        "%d plans with kept pages, %d wrong; %d with shared groups, %d wrong\n",
        pages.looked,
        pages.wrong,
        shares.looked,
        shares.wrong
    );
    return pages.wrong + shares.wrong != 0;
}

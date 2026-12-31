// Where a view of a placed tensor lies, and the ways a call can be placed.
#pragma once

#include <optional>
#include <span>
#include <vector>

#include "bridge/tensor.hpp"

namespace knn {

    // Where the elements of an input are, with nothing moved between cards.
    struct Lies {
        Placement at;  // of a tensor of the view's shape
        std::vector<View>
            views;         // each card's part of it, over that card's part of base
        bool kept = true;  // false: only the whole base on a card has them all
    };

    Lies lies(const Input& in, int cards);

    // The views that read an input placed `same` as a tensor placed `at`.
    std::vector<View> parts_of(const View& view, Placement at, int cards);

    // A dim that is two of its base, `inner` elements of the second for each of the
    // first: where the base is split along the second, each card has a stretch of every
    // `inner`, and only a view with both dims lies split.
    struct Seam {
        int dim;
        int64_t inner;
    };

    // The dim of a view that lies() finds nowhere for this reason alone.
    std::optional<Seam> seam_of(const Input& in, int cards);
    // The view with both dims, a size of 1 as 1 and 1; and with one again, null where
    // its elements do not lie evenly along it.
    Dims unfolded(const Dims& shape, Seam seam);
    Input unfolded(const Input& in, Seam seam);
    std::optional<Input> folded(const Input& in, Seam seam);

    // One way to run a call: where it wants each input, where its result is, the part
    // of the work its busiest card does, and the bytes exchanged for the result; open:
    // together with those of other results, later.
    struct Way {
        std::vector<Placement> inputs;
        Placement out;
        double part = 1;
        double bytes = 0;
        bool open = false;
        double more = 0;  // seconds that this way takes beside its part of the work
    };

    // The common shape of two that broadcast; raises naming both when they do not.
    Dims broadcast(const Dims& a, const Dims& b);

    // `in` with leading dims of size 1 up to `rank`; expanded to `shape`.
    Input with_rank(const Input& in, int rank);
    Input expanded(const Input& in, const Dims& shape);

    // The view reads its whole base in order: as the base itself, or in another shape.
    bool is_whole(const Input& in);
    // The view reads its whole base with the dims in another order, some of them turned
    // round (steps below 0): which dim of the base each of its own is; else empty.
    std::optional<Dims> whole_axes(const Input& in);
    bool in_order(const View& view, const Dims& base);
    // The shape in which a result of `shape`, in `like`'s order, is stored to lie as
    // it: dims that are one dim of its base are one here too (pixels, heads and their
    // width).
    Dims stored_as(const Input& like, const Dims& shape);
    // Heads before tokens, where what has the sizes `other` holds a value for a part of
    // each line of `like` and that order reads it by whole tiles; else the plain order.
    Dims heads_first(const Input& like, const Dims& other);
    // Whether values that no operand gives a layout lie in rows: bytes of less than a
    // tile's rows, for a mask of keys is read so.
    bool read_by_row(DType dtype, const Dims& shape);
    // Whether the view's tiles are whole tiles of its storage in the view's own order:
    // a map's reader takes them as they lie (kernels/plan/map.hpp).
    bool whole_tiles(const Input& in);

    // The order a tensor's dims lie in memory, from the slowest: order[k] is a dim.
    // Dims of size 1 keep their place; an expanded or flipped view has the plain order.
    Dims order_of(const View& view);
    // The order a call over `shape` runs in and gives its result in: that of the first
    // input that is not broadcast and not row-major; row-major without one (null).
    const Input* leading(std::span<const Input> inputs, const Dims& shape);
    Dims common_order(std::span<const Input> inputs, const Dims& shape);
    // The order that the largest input lies in, where none is as large as the result.
    Dims largest_order(std::span<const Input> inputs, int rank);
    // Without one, the full input that a result lies as: the first in tiles, else the
    // first. Whole numbers always lie in rows: only a result of bytes follows them.
    const Input* laying(std::span<const Input> inputs, const Dims& shape, DType dtype);
    Dims plain_order(int rank);
    // Channels last: 0, 2, .., 1.
    Dims image_order(int rank);
    // A convolution's weight [O, C, ..] by its taps, as its gradient is made: 2, .., 0,
    // 1; and whether `in` is all of a tensor that lies so, in tiles.
    Dims taps_order(int rank);
    bool by_taps(const Input& in);
    // The weight of a convolution over patches by those, the matrix [O, .. C]: `t`, one
    // of such, seen as [O, C, ..]; and whether `in` is all of one, in tiles.
    Input of_patches(const Tensor& t, const Dims& shape);
    bool by_patches(const Input& in);
    Dims inverse(const Dims& order);

    // Whether a view [N, C, ..] of elements lies as an image, its channels last: dims
    // of size 1 lie anywhere, so what is made after it takes image_order, not order_of.
    bool channels_last(const View& view);
    // Channels last [N, .., C] as the matrix an image is stored as, a row a pixel; and
    // where a placement of the first splits it: by N or C, else nowhere.
    Dims pixel_rows(const Dims& shape);
    std::optional<Placement> pixel_rows(Placement at, int rank);
    // Whether an operand is an image stored so: a row of its base is a pixel. What a
    // call makes in its order is then stored as pixel_rows too.
    bool in_pixel_rows(const Input& in);
    // Whether what a map makes of `inputs` alone is an image to store so: one of them
    // has a value a channel for all pixels, as the gradient of a mean over them has,
    // and none is as large as the result, whose order that would be.
    bool over_pixels(std::span<const Input> inputs, const Dims& shape);
    // Whether whole matrices of its base in tiles are the images of a view [N, C, ..],
    // one after the other, a row a pixel: a normalisation over columns takes these.
    bool in_pixel_tiles(const Input& in);
    // Whether the rows of a view [.., W] are those of its base in tiles, one after the
    // other in some order of its dims: a normalisation over the last dim takes these.
    bool in_tile_rows(const Input& in);
    // How fresh_as() stores a result of `shape` that lies as `like`, over the cards.
    std::pair<Dims, Placement> stored_at(
        const Input& like, const Dims& shape, Placement at
    );
    // Whether a normalisation over the last dim, run at `at`, reads a view [.., S, H,
    // W] of heads side by side in longer lines where it lies, and its result lies so
    // too.
    bool heads_in_rows(const Input& in, Placement at, int cards);
    // Whether the cards take the two halves of a last dim of `width` together where a
    // map with inputs and outputs of `dtypes` turns them: whole tiles that one batch
    // holds.
    bool halves_together(std::span<const DType> dtypes, int64_t width);
    // Whether the rows that fill one tile of a view [.., L, C] come from so many tiles
    // of its base that a call reading them takes longer than a copy in order and it.
    bool rows_apart(const Input& in);
    // Whether each card's part of a view is whole tiles of its storage, as a product
    // reads a block float.
    bool in_whole_tiles(const Operand& in, int cards);
    // Whether a split along the rows leaves the tiles of a card's part emptier than the
    // whole tensor's (16 rows in a tile of 32).
    bool part_empty(const Dims& shape, Placement at, int cards);
    // The order of `rank` dims with `dim` before all others.
    Dims outermost(int dim, int rank);

    // What the dims order[0], order[1], .. are of these.
    Dims permuted(const Dims& d, const Dims& order);
    uint32_t permuted(uint32_t dims, const Dims& order);
    Placement permuted(Placement at, const Dims& order);
    Input permuted(const Input& in, const Dims& order);
    Operand permuted(const Operand& o, const Dims& order);
    // `t`, made in `order`, seen in the plain one.
    Input seen(const Tensor& t, const Dims& order);

    // Whether two views of one tensor may share an element; read the same ones in
    // order.
    bool overlap(const View& a, const View& b);
    bool same_places(const View& a, const View& b);

    // Rounds in which each element of a view's base is met once at most: `count` of
    // them, round k every count-th index of `dim` from k on. Of the first dim that may
    // meet an element again; the rest is asked of the rounds. count 1: the view has no
    // such dim.
    struct Rounds {
        int dim = 0;
        int64_t count = 1;
    };

    Rounds rounds_of(const View& view);
    // Every `step`-th index of `dim` from `first` on.
    View every(const View& view, int dim, int64_t first, int64_t step);

}  // namespace knn

// What a call becomes on the host: commands with their descriptors. Plain C++17, no
// torch and no Komorebi types; the queue sends what these functions return.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/nn_abi.h"

namespace nn::plan {

    // The classes' handlers.
    enum class Kernel : uint8_t {
        move_copy,
        move_blocks,
        map,
        reduce,
        contract_product,
        attention,
        normalize,
        scatter,
        attention_backward,
        sort,
        scan,
        nonzero,  // and nms, by the block
        pool,
        normalize_backward,
        normalize_groups,
        normalize_groups_backward,
        poison,  // CardDevice::poison alone
        scatter_images,
        softmax,
        softmax_backward,
        lookup,
        window,
        reduce_tiles,
        scan_tiles,
        topk_tiles,
        attention_long_backward,
        move_pages,   // the map's movers alone
        move_uneven,  // blocks, by tables
        recode,
        solve,
        sort_exchange,
        search
    };

    constexpr uint32_t kCoresAtMost = 256;  // of a card: a share is pages * a rank

    // On cores 0 .. cores - 1. `reads`, `writes`: bank addresses of storages. It runs
    // after the earlier commands that write one of them, or read one it writes.
    struct Command {
        Kernel kernel;
        uint32_t cores = 1;
        std::vector<uint32_t> reads, writes;
        std::vector<uint8_t> block;
        bool exclusive = false;  // its cores wait for one another: none other on them
        bool indexed = false;    // it can meet an index outside its dim and tells it
        // Bytes of a core's arena, whole 4096, of a kernel that lets the next command
        // begin beside it (map: of its batches alone); 0: it takes all.
        uint32_t room = 0;
        // The rectangle from core 0 on that holds its cores with a part, of a kernel
        // that goes by its command's place: the queue may move it. 0: it stays.
        uint8_t wide = 0, high = 0;
        // A kernel says so whose cores go by their rank in the command alone and write
        // to no other core: the queue may begin it at any core. Never where exclusive.
        bool anywhere = false;
        // Which of `reads` a mover reads before the rest of what this command waits for
        // is done (nn::wait_early). -1: none.
        int early = -1;
    };

    // A storage and how its shape's elements lie in it.
    struct Store {
        uint32_t address = 0;
        uint8_t type = kFp32;
        bool tiles = false;
        std::vector<int64_t> shape;

        int64_t count() const {
            int64_t n = 1;
            for (const int64_t size : shape) {
                n *= size;
            }
            return n;
        }

        int64_t width() const {
            return shape.empty() ? 1 : shape.back();
        }

        int64_t height() const {
            return shape.size() < 2 ? 1 : shape[shape.size() - 2];
        }
    };

    // A strided view of a storage, in elements of the storage's row-major order.
    struct View {
        Store store;
        std::vector<int64_t> sizes, strides;
        int64_t offset = 0;

        static View whole(const Store& store) {
            View view{store, store.shape, store.shape, 0};
            int64_t step = 1;
            for (size_t i = store.shape.size(); i-- > 0;) {
                view.strides[i] = step;
                step *= store.shape[i];
            }
            return view;
        }
    };

    // Whether the view goes over the whole of its storage in order, whatever its sizes.
    inline bool in_order(const View& view) {
        int64_t step = 1;
        for (size_t i = view.sizes.size(); i-- > 0;) {
            if (view.sizes[i] != 1 && view.strides[i] != step) {
                return false;
            }
            step *= view.sizes[i];
        }
        return view.offset == 0 && step == view.store.count();
    }

    // The first element of a view that is dense rows in order; -1: it is not.
    inline int64_t dense_from(const View& view) {
        int64_t step = 1;
        for (size_t i = view.sizes.size(); i-- > 0;) {
            if (view.sizes[i] != 1 && view.strides[i] != step) {
                return -1;
            }
            step *= view.sizes[i];
        }
        return view.store.tiles ? -1 : view.offset;
    }

    // Whether `view` is the whole of a storage in tiles, its matrices the view's.
    inline bool whole_tiles(const View& view) {
        const size_t rank = view.sizes.size();
        return (
            view.store.tiles && rank >= 2 && in_order(view) &&
            view.sizes[rank - 1] == view.store.width() &&
            view.sizes[rank - 2] == view.store.height()
        );
    }

    // The view with its last two dims exchanged.
    inline View across(View view) {
        const size_t rank = view.sizes.size();
        std::swap(view.sizes[rank - 1], view.sizes[rank - 2]);
        std::swap(view.strides[rank - 1], view.strides[rank - 2]);
        return view;
    }

    // A card. `scratch` gives a storage's bank address, for values between two commands
    // of a plan; the caller frees it after the last command that names it.
    struct Card {
        uint32_t cores, banks;
        std::function<uint32_t(int64_t pages, uint32_t page_bytes)> scratch;
        uint32_t columns = 0;          // cores of a grid row
        std::vector<uint32_t> panels;  // the first column of each multicast rectangle
        uint32_t arena = kArenaLeast;  // bytes of a core's L1 that a command lays out
        // Lets the user end a long plan, by what it throws; null: nobody asks.
        std::function<void()> asks{};

        // For the outer loops of planners: cheap enough for each turn of them.
        void look() const {
            if (asks) {
                asks();
            }
        }
    };

    inline uint32_t log2_floor(uint64_t value) {
        return 63 - __builtin_clzll(value | 1);
    }

    inline int64_t pages_of(const Store& store) {
        if (!store.tiles) {
            return (store.count() + kPageItems - 1) / kPageItems;
        }
        const int64_t plane = store.height() * store.width();
        const int64_t tiles = (store.height() + 31) / 32 * ((store.width() + 31) / 32);
        return plane == 0 ? 0 : store.count() / plane * tiles;
    }

    inline Side side_of(const Store& store) {
        Side side{};
        side.address = store.address;
        side.tiles = store.tiles;
        side.item = item_shift(store.type);
        side.line = kPageShift;
        side.width = store.width();
        side.height = store.height();
        side.wide = (store.width() + 31) / 32;
        side.matrix = side.wide * ((store.height() + 31) / 32);
        side.pages = pages_of(store);
        return side;
    }

    template <typename Descriptor>
    std::vector<uint8_t> bytes_of(const Descriptor& descriptor) {
        std::vector<uint8_t> bytes(sizeof(Descriptor));
        std::memcpy(bytes.data(), &descriptor, sizeof(Descriptor));
        return bytes;
    }

}  // namespace nn::plan

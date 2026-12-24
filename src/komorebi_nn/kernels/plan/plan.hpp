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
    enum class Kernel : uint8_t { move_copy, move_pages, contract_product };

    // On cores 0 .. cores - 1. `reads`, `writes`: bank addresses of storages. It runs
    // after the earlier commands that write one of them, or read one it writes.
    struct Command {
        Kernel kernel;
        uint32_t cores = 1;
        std::vector<uint32_t> reads, writes;
        std::vector<uint8_t> block;
        bool exclusive = false;  // its cores wait for one another: none other on them
        // Words to be at a bank address, in pages of table_page bytes, before it runs:
        // a table of the plan's, in its scratch.
        std::vector<uint32_t> table;
        uint32_t table_address = 0, table_page = 0;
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

    // What a call does with an operand: a move (concat, gather and write are moves), a
    // map's input or the output it writes in place, a reduction's input.
    enum class Use : uint8_t { move, map, map_output, reduce };

    // Whether the plan of such a call reads (or writes) the view as it lies. One it
    // does not take is made contiguous by a move first.
    inline bool takes(Use use, const View& view) {
        const View whole = View::whole(view.store);
        return (
            use == Use::move ||
            (
                view.sizes == whole.sizes && view.strides == whole.strides &&
                view.offset == 0
            )
        );
    }

    // A card. `scratch` gives a storage's bank address, for values between two commands
    // of a plan; the caller frees it after the last command that names it.
    struct Card {
        uint32_t cores, banks;
        std::function<uint32_t(int64_t pages, uint32_t page_bytes)> scratch;
        uint32_t columns = 0;          // cores of a grid row
        std::vector<uint32_t> panels;  // the first column of each multicast rectangle
        uint32_t arena = 0;            // bytes of the handlers' shared arena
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

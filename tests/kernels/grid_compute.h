// The compute CPUs' side of grid_metal.h: the matrix unit in floats, Dst's two halves,
// and the vector unit's work of an attention, in grid_vector.h.
#pragma once

#define UNPACK(x)
#define MATH(x)
#define PACK(x)
#if CPU == 0
#undef UNPACK
#define UNPACK(x) x
#elif CPU == 1
#undef MATH
#define MATH(x) x
#else
#undef PACK
#define PACK(x) x
#endif

#define MM_THROTTLE 0
#define TTI_SEMWAIT(...) void()
#define TTI_STALLWAIT(...) void()
#define TT_SETDMAREG(...) void()

enum class MathFidelity { LoFi, HiFi2, HiFi3, HiFi4 };
enum class SrcOrder { Reverse };
enum class SfpuType { unused, exponential };
enum class DstTileShape { Tile32x32 };
enum class UnpackDestination { SrcRegs };
constexpr uint32_t ADDR_MOD_7 = 7;

namespace p_stall {
    enum {
        STALL_SFPU,
        STALL_MATH,
        STALL_SYNC,
        MATH,
        WAIT_SFPU,
        STALL_ON_ZERO,
        STALL_PACK,
        PACK
    };
}

namespace mutex {
    enum { SFPU };
}

namespace semaphore {
    enum { MATH_PACK };

    constexpr uint32_t t6_sem(uint32_t x) {
        return x;
    }
}  // namespace semaphore

inline void t6_mutex_acquire(uint32_t) {
}

inline void t6_mutex_release(uint32_t) {
}

namespace ckernel {
    enum ThreadId { UnpackThreadId, MathThreadId, PackThreadId };

    struct addr_mod_t {
        struct Step {
            uint8_t incr;
        } srca, srcb, dest;

        void set(uint32_t) const {
        }
    };

    inline void tensix_sync() {
    }

    namespace math {
        template <DstTileShape, UnpackDestination>
        void set_dst_write_addr(uint32_t) {
        }
    }  // namespace math
}  // namespace ckernel

using namespace ckernel;

namespace sfpi {
    struct vFloat {};

    struct {
        vFloat place;

        vFloat& operator[](uint32_t) {
            return place;
        }
    } dst_reg;
}  // namespace sfpi

inline void cb_push_back(uint32_t buffer, uint32_t pages) {
    PACK((ring_push(buffer, pages)));
}

inline void cb_pop_front(uint32_t buffer, uint32_t pages) {
    UNPACK((ring_pop(buffer, pages)));
}

namespace km {
    class Compute {
    public:
        void hand(uint32_t to, uint32_t word) const {  // a mailbox holds four words
            auto& sent = mine->sent[CPU][to];
            wait_for(
                [&] {
                    return sent - mine->read[CPU][to] < 4;
                },
                "is not heard"
            );
            mine->mail[CPU][to][sent % 4] = word;
            sent++;
        }

        uint32_t handed(uint32_t from) const {
            auto& read = mine->read[from][CPU];
            wait_for(
                [&] {
                    return mine->sent[from][CPU] != read;
                },
                "waits for a word"
            );
            const uint32_t word = mine->mail[from][CPU][read % 4];
            read++;
            return word;
        }

        // As on a card, an item's pages must lie in one piece; a token is no item.
        template <bool item = true>
        bool wait_front(uint32_t buffer, uint32_t pages) const {
            if (CPU != 0) {
                return handed(0) != 0;
            }
            if (pages > interfaces[buffer].fifo_num_pages) {
                fail("waits for more tokens than the ring has pages");
            }
            if (item) {
                fits(interfaces[buffer].fifo_rd_ptr, buffer, pages);
            }
            wait_for(
                [&] {
                    return mine->received[buffer] - mine->acked[buffer] >= pages;
                },
                "waits for a token"
            );
            hand(1, 1);
            hand(2, 1);
            return true;
        }

        bool reserve_back(uint32_t buffer, uint32_t pages) const {
            if (CPU == 2) {
                fits(interfaces[buffer].fifo_wr_ptr, buffer, pages);
                wait_for(
                    [&] {
                        const uint32_t held = (
                            mine->received[buffer] - mine->acked[buffer]
                        );
                        return interfaces[buffer].fifo_num_pages - held >= pages;
                    },
                    "waits for room"
                );
            }
            return true;
        }

    private:
        static void fits(uint32_t at, uint32_t buffer, uint32_t pages) {
            if (at + pages * grid::kRingPage > interfaces[buffer].fifo_limit) {
                fail("asks for pages that do not lie in one piece");
            }
        }
    };
}  // namespace km

namespace grid {
    inline uint32_t item_of(uint32_t r, uint32_t c) {
        return (r & 16) << 5 | (c & 16) << 4 | (r & 15) << 4 | (c & 15);
    }

    inline uint32_t bytes_of(uint32_t buffer) {
        return buffer == kSums ? 4096 : 2048;
    }

    inline Tile load(uint32_t at, uint32_t buffer) {
        if (at < base || at + bytes_of(buffer) > base + kArena) {
            fail("reads a tile outside its memory");
        }
        Tile tile(1024);
        for (uint32_t i = 0; i < 1024; ++i) {
            const uint32_t item = item_of(i / 32, i % 32);
            const uint8_t* from = reinterpret_cast<const uint8_t*>(uintptr_t(at));
            uint32_t word = 0;
            if (buffer == kSums) {
                std::memcpy(&word, from + 4 * item, 4);
            } else {
                std::memcpy(reinterpret_cast<uint8_t*>(&word) + 2, from + 2 * item, 2);
            }
            tile[i] = std::bit_cast<float>(word);
        }
        return tile;
    }

    // What the units are set for.
    inline uint32_t source = kB16, packs = kA16;
    inline bool adds = false;
    inline bool turns = false;  // a copied tile
    inline uint32_t half = 0;   // of Dst, math's or pack's

    inline float (&dst())[4][1024] {
        return mine->dst[half % 2];
    }
}  // namespace grid

// Holds the core's lock until ready(), which the three CPUs' moves decide.
template <class Ready>
std::unique_lock<std::mutex> locked_when(Ready ready, const char* why) {
    std::unique_lock held(mine->lock);
    wait_still(
        ready,
        1,
        [&](uint32_t) {
            mine->moved.wait_for(held, std::chrono::microseconds(500));
        },
        why
    );
    return held;
}

// ---- sources: unpack to math ----

inline void put(grid::Unpacked what) {
    const auto held = locked_when(
        [] {
            return mine->sources.size() < 2;
        },
        "sends what math does not take"
    );
    mine->sources.push_back(std::move(what));
    mine->moved.notify_all();
}

inline grid::Unpacked got() {
    const auto held = locked_when(
        [] {
            return !mine->sources.empty();
        },
        "takes what unpack does not send"
    );
    grid::Unpacked what = std::move(mine->sources.front());
    mine->sources.pop_front();
    mine->moved.notify_all();
    return what;
}

template <SrcOrder>
void reconfig_data_format(uint32_t, uint32_t right) {
    grid::source = right;
}

inline void reconfig_data_format_srca(uint32_t old, uint32_t now) {
    if (grid::source != old) {
        fail("changes a format the unpacker does not have");
    }
    grid::source = now;
}

inline void reconfig_data_format_srca(uint32_t now) {
    grid::source = now;
}

namespace nn::matrix {  // attention/matrix.hpp

    inline void begin(uint32_t, uint32_t, bool, uint32_t, uint32_t, uint32_t) {
    }

    // Dst[to + i across + j] += tile a + i inner of `left`, i of `down`, times tile b +
    // j of `right`, turned or not.
    inline void product(
        uint32_t left,
        uint32_t right,
        uint32_t a,
        uint32_t b,
        uint32_t to,
        bool turned,
        uint32_t across,
        uint32_t down,
        uint32_t inner,
        uint32_t
    ) {
        if (grid::source != right) {
            fail("multiplies tiles of another format");
        }
        UNPACK(({
            grid::Unpacked what;
            for (uint32_t i = 0; i < down; ++i) {
                const uint32_t at = (
                    interfaces[left].fifo_rd_ptr + (a + i * inner) * 2048
                );
                what.a.push_back(grid::load(at, left));
            }
            for (uint32_t j = 0; j < across; ++j) {
                const uint32_t at = interfaces[right].fifo_rd_ptr + (b + j) * 2048;
                what.b.push_back(grid::load(at, right));
            }
            put(std::move(what));
        }));
        MATH(({
            const grid::Unpacked what = got();
            for (uint32_t t = 0; t < down * across; ++t) {
                const grid::Tile &x = what.a.at(t / across), &y = what.b.at(t % across);
                float* const sum = grid::dst()[to + t];
                for (uint32_t r = 0; r < 32; ++r) {
                    for (uint32_t k = 0; k < 32; ++k) {
                        for (uint32_t c = 0; c < 32; ++c) {
                            sum[r * 32 + c] += (
                                x[r * 32 + k] * (turned ? y[c * 32 + k] : y[k * 32 + c])
                            );
                        }
                    }
                }
            }
        }));
    }

}  // namespace nn::matrix

inline void copy_init(uint32_t, uint32_t turned = 0, uint32_t = 0) {
    grid::turns = turned != 0;
}

inline void copy_tile(uint32_t buffer, uint32_t i, uint32_t to) {
    if (CPU != 2 && grid::source != buffer) {
        fail("copies a tile of another format");
    }
    UNPACK(({
        const uint32_t at = interfaces[buffer].fifo_rd_ptr;
        put({{grid::load(at + i * grid::bytes_of(buffer), buffer)}, {}});
    }));
    MATH(({
        const grid::Unpacked what = got();
        for (uint32_t i = 0; i < 1024; ++i) {
            const uint32_t from = grid::turns ? i % 32 * 32 + i / 32 : i;
            grid::dst()[to][i] = what.a.at(0)[from];
        }
    }));
}

// ---- Dst's halves: math to pack ----

inline void tile_regs_acquire_math_clear() {
    MATH(({
        const auto held = locked_when(
            [] {
                return mine->full < 2;
            },
            "waits for a half of Dst"
        );
        std::memset(grid::dst(), 0, sizeof(grid::dst()));
    }));
}

// Dst keeps what it held two halves ago.
inline void tile_regs_acquire() {
    MATH(({
        const auto held = locked_when(
            [] {
                return mine->full < 2;
            },
            "waits for a half of Dst"
        );
    }));
}

inline void tile_regs_commit() {
    MATH(({
        std::lock_guard held(mine->lock);
        ++mine->full;
        ++grid::half;
        mine->moved.notify_all();
    }));
}

inline void tile_regs_wait() {
    PACK(({
        locked_when(
            [] {
                return mine->full != 0;
            },
            "waits for math's half of Dst"
        );
    }));
}

inline void tile_regs_release_math_clear() {
    PACK(({
        std::lock_guard held(mine->lock);
        --mine->full;
        ++grid::half;
        mine->moved.notify_all();
    }));
}

inline void tile_regs_release() {
    tile_regs_release_math_clear();
}

inline void pack_reconfig_data_format(uint32_t now) {
    grid::packs = now;
}

inline void pack_reconfig_data_format(uint32_t old, uint32_t now) {
    if (CPU == 2 && grid::packs != old) {
        fail("changes a format the packer does not have");
    }
    grid::packs = now;
}

inline void pack_reconfig_l1_acc(uint32_t adds) {
    grid::adds = adds != 0;
}

template <bool>
void pack_tile(uint32_t from, uint32_t buffer, uint32_t to) {
    PACK(({
        if (from > 3 || grid::packs != buffer) {
            fail("packs in another format than it is set for");
        }
        const uint32_t bytes = grid::bytes_of(buffer);
        const uint32_t at = interfaces[buffer].fifo_wr_ptr + to * bytes;
        if (at < base || at + bytes > base + grid::kArena) {
            fail("packs a tile outside its memory");
        }
        auto* const tile = reinterpret_cast<uint8_t*>(uintptr_t(at));
        for (uint32_t i = 0; i < 1024; ++i) {
            const uint32_t item = grid::item_of(i / 32, i % 32);
            float value = grid::dst()[from][i];
            if (buffer == grid::kSums) {
                if (grid::adds) {
                    float held;
                    std::memcpy(&held, tile + 4 * item, 4);
                    value += held;
                }
                std::memcpy(tile + 4 * item, &value, 4);
            } else {
                if (grid::adds) {
                    uint32_t held = 0;
                    std::memcpy(
                        reinterpret_cast<uint8_t*>(&held) + 2, tile + 2 * item, 2
                    );
                    value += std::bit_cast<float>(held);
                }
                const uint32_t bits = std::bit_cast<uint32_t>(value);
                const uint32_t odd = bits >> 16 & 1;
                const uint16_t near = (bits + 0x7FFF + odd) >> 16;  // to nearest even
                std::memcpy(tile + 2 * item, &near, 2);
            }
        }
    }));
}

template <SfpuType>
void _llk_math_eltwise_unary_sfpu_init_() {
}

inline void _llk_math_eltwise_sfpu_start_(uint32_t) {
}

inline void _llk_math_eltwise_sfpu_done_() {
}

// What only the product's code names.
inline void llk_unpack_AB_matmul_init(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {
}

inline void llk_unpack_AB_matmul_set_in1_column_stride(uint32_t, uint32_t) {
}

inline void llk_unpack_AB_matmul(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {
}

template <MathFidelity, int>
void llk_math_matmul_init(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
}

template <MathFidelity, int>
void llk_math_matmul(uint32_t, uint32_t, uint32_t) {
}

template <bool, bool = false>
void transpose_dest_init() {
}

template <bool, bool = false>
void transpose_dest(uint32_t tile) {
    MATH(({
        float* const x = grid::dst()[tile];
        for (uint32_t i = 0; i < 1024; ++i) {
            if (i / 32 < i % 32) {
                std::swap(x[i], x[i % 32 * 32 + i / 32]);
            }
        }
    }));
}

// What the gradients' code has beside: elements' products, and zeros in Dst by faces.
namespace p_zeroacc {
    enum { CLR_16 };
}

namespace p_setrwc {
    enum { CLR_NONE, SET_ABD_F };
}

constexpr uint32_t ADDR_MOD_1 = 1;
#define TTI_SETRWC(...) void()
#define TT_ZEROACC(mode, wide, high, step, face) zero_face(face)

inline void zero_face(uint32_t face) {
    for (uint32_t i = 0; i < 1024; ++i) {
        if ((i / 512 * 2 + i % 32 / 16) == face % 4) {
            grid::dst()[face / 4][i] = 0;
        }
    }
}

inline void mul_init(uint32_t, uint32_t, bool) {
}

inline void mul_tiles(uint32_t a, uint32_t b, uint32_t i, uint32_t j, uint32_t to) {
    UNPACK((put({
        {grid::load(interfaces[a].fifo_rd_ptr + i * 2048, a)},
        {grid::load(interfaces[b].fifo_rd_ptr + j * 2048, b)}
    })));
    MATH(({
        const grid::Unpacked what = got();
        for (uint32_t k = 0; k < 1024; ++k) {
            grid::dst()[to][k] = what.a.at(0)[k] * what.b.at(0)[k];
        }
    }));
}

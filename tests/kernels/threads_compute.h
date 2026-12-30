// The compute CPUs' part of threads_metal.h.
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

constexpr uint32_t cb_addr_shift = 0;
#define MM_THROTTLE 0
#define TTI_SEMWAIT(...)
#define TTI_STALLWAIT(...)
#define TT_SETDMAREG(...)

enum class MathFidelity { HiFi2, HiFi3, HiFi4 };
enum class SrcOrder { Reverse };
enum class SfpuType { unused };
enum class DstTileShape { Tile32x32 };
enum class UnpackDestination { SrcRegs };
constexpr uint32_t ADDR_MOD_7 = 7;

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
    PACK((pushes(buffer, pages)));
}

inline void cb_pop_front(uint32_t buffer, uint32_t pages) {
    UNPACK((pops(buffer, pages)));
}

namespace km {
    class Compute {
    public:
        void hand(uint32_t to, uint32_t word) const {  // a mailbox holds four words
            auto& sent = shared->sent[CPU][to];
            wait_for(
                [&] {
                    return sent - shared->read[CPU][to] < 4;
                },
                "is not heard"
            );
            shared->mail[CPU][to][sent % 4] = word;
            sent++;
        }

        uint32_t handed(uint32_t from) const {
            auto& read = shared->read[from][CPU];
            wait_for(
                [&] {
                    return shared->sent[from][CPU] != read;
                },
                "waits for a word"
            );
            const uint32_t word = shared->mail[from][CPU][read % 4];
            read++;  // its place is free only now
            return word;
        }

        // Unpack alone waits, and tells the others: as the real one.
        template <bool item = true>
        bool wait_front(uint32_t buffer, uint32_t pages) const {
            if (CPU != 0) {
                return handed(0) != 0;
            }
            if (item) {
                fits(interfaces[buffer].fifo_rd_ptr, buffer, pages);
            }
            wait_for(
                [&] {
                    return shared->pushed[buffer] - shared->popped[buffer] >= pages;
                },
                buffer == kWords
                    ? "waits for the source tiles"
                    : buffer == kReadyA
                        ? "waits for a chunk of a"
                        : buffer == kReadyB
                            ? "waits for a chunk of b"
                            : "waits"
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
                            shared->pushed[buffer] - shared->popped[buffer]
                        );
                        return held + pages <= kPages[buffer];
                    },
                    "waits for room"
                );
            }
            return true;
        }

    private:
        // An item's pages lie in one piece, or the CPU gives up; a token is no item.
        static void fits(uint32_t at, uint32_t buffer, uint32_t pages) {
            const uint32_t ring = l1_of(me) + kRings + buffer * 512;
            if (at + pages * 16 > ring + kPages[buffer] * 16) {
                fail("asks for pages that do not lie in one piece");
            }
        }
    };
}  // namespace km

inline thread_local uint32_t dst[4], adds;

// What the kernels note for a build that measures.
inline void event(const char* what, uint32_t number) {
    if (CPU == 0 && std::strcmp(what, "kStarts") == 0) {
        shared->starts.insert(
            shared->starts.end(), {number, uint32_t(shared->met[0].size())}
        );
    }
}

inline uint32_t bytes_of(uint32_t buffer) {
    return (
        buffer == kB4
            ? 576
            : buffer == kB8
                ? 1088
                : buffer == kA16 || buffer == kB16
                    ? 2048
                    : 4096
    );
}

inline uint32_t stamp_of(uint32_t buffer, uint32_t tile) {
    return word_at(interfaces[buffer].fifo_rd_ptr + tile * bytes_of(buffer));
}

// Of a tile of bfp4: of all of it.
inline uint32_t pattern_stamp(uint32_t address) {
    uint32_t stamp = 0;
    for (uint32_t at = 0; at < 576; at += 4) {
        stamp = mix(stamp, word_at(address + at));
    }
    return stamp;
}

inline void set(uint32_t wide, uint32_t high) {
    units = wide << 8 | high;
}

inline void product(uint32_t wide, uint32_t high) {
    if (units != (wide << 8 | high)) {
        fail("multiplies in a shape its unit is not set for");
    }
    does(shared->did[CPU], 1u << 16 | units);
}

inline void llk_unpack_AB_matmul_init(
    uint32_t, uint32_t, uint32_t, uint32_t wide, uint32_t high, uint32_t
) {
    set(wide, high);
}

inline void llk_unpack_AB_matmul_set_in1_column_stride(uint32_t, uint32_t) {
}

inline void llk_unpack_AB_matmul(
    uint32_t left,
    uint32_t right,
    uint32_t at_left,
    uint32_t at_right,
    uint32_t wide,
    uint32_t high,
    uint32_t
) {
    product(wide, high);
    if (left == kB4 && right == kA16) {  // it selects
        const uint32_t picks = pattern_stamp(interfaces[left].fifo_rd_ptr);
        for (uint32_t c = 0; c < wide; ++c) {
            dst[c] += mix(stamp_of(right, at_right + c), picks);
        }
        return;
    }
    const uint32_t a = stamp_of(left, at_left), b = stamp_of(right, at_right);
    does(shared->met[0], a);
    does(shared->met[1], b);
    for (uint32_t& tile : dst) {
        tile = mix(tile, mix(a, b));
    }
}

template <MathFidelity, int>
void llk_math_matmul_init(uint32_t, uint32_t, uint32_t, uint32_t wide, uint32_t high) {
    set(wide, high);
}

template <MathFidelity, int>
void llk_math_matmul(uint32_t, uint32_t wide, uint32_t high) {
    product(wide, high);
}

template <SrcOrder>
void reconfig_data_format(uint32_t, uint32_t) {
}

inline void reconfig_data_format_srca(uint32_t) {
}

inline void pack_reconfig_data_format(uint32_t) {
}

inline void pack_reconfig_l1_acc(uint32_t on) {
    adds = on;
}

inline void copy_init(uint32_t, uint32_t = 0, uint32_t = 0) {
}

inline void copy_tile(uint32_t buffer, uint32_t tile, uint32_t to) {
    if (CPU != 2) {
        does(shared->did[CPU], 2u << 16);
    }
    UNPACK((dst[to & 3] = stamp_of(buffer, tile)));
}

template <bool, bool = false>
void transpose_dest_init() {
}

template <bool, bool = false>
void transpose_dest(uint32_t) {
}

inline void tile_regs_acquire() {
    UNPACK((std::memset(dst, 0, sizeof dst)));
}

inline void tile_regs_commit() {
#if CPU == 1  // it computes what unpack brought, and pack waits for it
    does(shared->regs[1], 1);
    wait_for(
        [&] {
            return shared->filled != shared->computed;
        },
        "waits for unpack's tiles"
    );
    shared->computed++;
#elif CPU == 0
    wait_for(
        [&] {
            return shared->filled - shared->emptied < 16;
        },
        "waits for pack to empty Dst"
    );
    for (uint32_t i = 0; i < 4; ++i) {
        shared->dst[shared->filled % 16][i] = dst[i];
    }
    shared->filled++;
#endif
}

inline void tile_regs_wait() {
#if CPU == 2
    wait_for(
        [&] {
            return shared->computed != shared->emptied;
        },
        "waits for Dst"
    );
    for (uint32_t i = 0; i < 4; ++i) {
        dst[i] = shared->dst[shared->emptied % 16][i];
    }
    shared->emptied++;
#endif
}

inline void tile_regs_release() {
    PACK((does(shared->regs[2], 1)));
}

template <bool>
void pack_tile(uint32_t at, uint32_t buffer, uint32_t to) {
    if (at > 3) {
        fail("takes a tile that Dst does not hold");
    }
#if CPU == 2
    uint32_t& tile = word_at(interfaces[buffer].fifo_wr_ptr + to * bytes_of(buffer));
    tile = dst[at] + (adds ? tile : 0);
#endif
}

template <SfpuType>
void _llk_math_eltwise_unary_sfpu_init_() {
}

inline void _llk_math_eltwise_sfpu_start_(uint32_t) {
}

inline void _llk_math_eltwise_sfpu_done_() {
}

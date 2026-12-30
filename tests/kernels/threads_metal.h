// tt-metal's side of the product's compute code, for test_threads.py: each of the three
// CPUs is a library of its own, so its globals are its own, as on a core.
#pragma once

#include <stdint.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Shared {
    std::atomic<uint32_t> pushed[32], popped[32];
    std::atomic<uint32_t> mail[3][3][4], sent[3][3], read[3][3];
    // Chunk `n` of a (0) or b, and its part of the table, come.
    void (*arrives)(int, uint32_t);
    uint32_t chunk_parts[2], seed;
    std::vector<uint32_t> did[3];  // by CPU: the products and copies, in order
    std::vector<uint32_t> regs[3];
};

enum Buffer : uint32_t {
    kArena,
    kReadyA,
    kReadyB,
    kPacked,
    kSummed,
    kCame,
    kMade,
    kMadeA,
    kBias,
    kPlus,
    kA16,
    kA32,
    kB16,
    kB32,
    kB8,
    kB4,
    kSums
};

struct Interface {
    uint32_t fifo_rd_ptr, fifo_wr_ptr;
};

inline Shared* shared;
inline Interface interfaces[32];
inline uint32_t units = 0;  // what the units are set for: wide << 8 | high
inline uint32_t dice = 0;

// Now and then this CPU is late: a circle of waits shows in some orders only.
inline void dawdle() {
    dice = dice * 1664525 + 1013904223;
    if (dice >> 28 == 0) {
        usleep(dice >> 20 & 127);
    }
}

[[noreturn]] inline void fail(const char* why) {
    const char* names[] = {"unpack", "math", "pack"};
    std::printf("%s %s\n", names[CPU], why);
    std::fflush(stdout);
    _exit(1);
}

inline void does(std::vector<uint32_t>& list, uint32_t what) {
    if (list.size() > 4000000) {
        fail("does not end");
    }
    list.push_back(what);
}

template <class Ready>
void wait_for(Ready ready, const char* why) {
    dawdle();
    for (int i = 0; !ready(); ++i) {
        if (i > 600000) {
            fail(why);  // half a minute
        }
        usleep(i < 100 ? 0 : 50);
    }
}

#define tt_l1_ptr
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

inline Interface& get_local_cb_interface(uint32_t buffer) {
    return interfaces[buffer];
}

inline void invalidate_l1_cache() {
}

inline void cb_push_back(uint32_t buffer, uint32_t pages) {
    PACK((shared->pushed[buffer] += pages));
}

inline void cb_pop_front(uint32_t buffer, uint32_t pages) {
    UNPACK((shared->popped[buffer] += pages));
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
            if (buffer == kReadyA || buffer == kReadyB) {
                const uint32_t parts = shared->popped[buffer];
                const int of_b = buffer == kReadyB;
                usleep(200);  // the others, if they do not wait for it, are first
                shared->arrives(of_b, parts / shared->chunk_parts[of_b]);
            } else if (buffer == kPacked || buffer == kSummed) {
                wait_for(
                    [&] {
                        return shared->pushed[buffer] - shared->popped[buffer] >= pages;
                    },
                    "waits for pack"
                );
            }
            hand(1, 1);
            hand(2, 1);
            return true;
        }

        bool reserve_back(uint32_t, uint32_t) const {
            return true;
        }
    };
}  // namespace km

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
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t wide, uint32_t high, uint32_t
) {
    product(wide, high);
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

inline void pack_reconfig_l1_acc(uint32_t) {
}

inline void copy_init(uint32_t, uint32_t = 0, uint32_t = 0) {
}

inline void copy_tile(uint32_t, uint32_t, uint32_t) {
    if (CPU != 2) {
        does(shared->did[CPU], 2u << 16);
    }
}

template <bool, bool = false>
void transpose_dest_init() {
}

template <bool, bool = false>
void transpose_dest(uint32_t) {
}

inline void tile_regs_acquire() {
}

inline void tile_regs_wait() {
}

inline void tile_regs_commit() {
    MATH((does(shared->regs[1], 1)));
}

inline void tile_regs_release() {
    PACK((does(shared->regs[2], 1)));
}

template <bool>
void pack_tile(uint32_t at, uint32_t, uint32_t) {
    if (at > 3) {
        fail("takes a tile that Dst does not hold");
    }
}

template <SfpuType>
void _llk_math_eltwise_unary_sfpu_init_() {
}

inline void _llk_math_eltwise_sfpu_start_(uint32_t) {
}

inline void _llk_math_eltwise_sfpu_done_() {
}

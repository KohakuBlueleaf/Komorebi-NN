// Threefry-2x32 of 13 rounds in the vector unit: the numbers every random draw is made
// of. A pair of words for a counter of two words, both in registers 0 and 1.
#pragma once

#include <stdint.h>

#if defined(TRISC_MATH) || defined(TRISC_PACK)

#include "ckernel_ops.h"
#include "sfpi.h"

namespace nn {

    constexpr uint32_t kSame = sfpi::SFPIADD_MOD1_CC_NONE;  // lane flags stay

    // The third word of a key, of the other two.
    constexpr uint32_t third_key(uint32_t low, uint32_t high) {
        return 0x1BD11BDA ^ low ^ high;
    }

    // A round on registers 0 and 1: a += b, b = (b turned left) ^ a; 2 is overwritten.
    template <int kTurn>
    inline __attribute__((always_inline)) void mix() {
        TTI_SFPIADD(0, 1, 0, kSame);
        TTI_SFPSHFT(kTurn, 1, 2, 5);  // 2 = 1 << turn
        TTI_SFPSHFT((kTurn - 32) & 0xFFF, 1, 1, 5);
        TTI_SFPXOR(0, 2, 1, 0);
        TTI_SFPXOR(0, 0, 1, 0);
    }

    // The key's words after every fourth round, kStep / 4 of them.
    template <uint32_t kKey, int kStep>
    inline __attribute__((always_inline)) void add_key() {
        TTI_SFPIADD(0, kKey + kStep % 3, 0, kSame);
        TTI_SFPIADD(0, kKey + (kStep + 1) % 3, 1, kSame);
        TTI_SFPIADD(kStep, 1, 1, kSame | sfpi::SFPIADD_MOD1_ARG_IMM);
    }

    constexpr uint32_t kOddRounds = 20;  // instructions of odd_rounds()

    // The four rounds that come twice.
    inline __attribute__((always_inline)) void odd_rounds() {
        mix<13>();
        mix<15>();
        mix<26>();
        mix<6>();
    }

    // The rounds, the key's first words added to the counter's before; the key's three
    // are in the registers from kKey on. odd(): odd_rounds().
    template <uint32_t kKey, typename Odd>
    inline __attribute__((always_inline)) void rounds(Odd odd) {
        odd();
        add_key<kKey, 1>();
        mix<17>();
        mix<29>();
        mix<16>();
        mix<24>();
        add_key<kKey, 2>();
        odd();
        add_key<kKey, 3>();
        mix<17>();
    }

    template <uint32_t kKey>
    __attribute__((noinline)) void threefry() {
        rounds<kKey>([]() __attribute__((always_inline)) {
            odd_rounds();
        });
    }

    // The same without a call.
    template <uint32_t kKey>
    inline __attribute__((always_inline)) void threefry_inside() {
        rounds<kKey>([]() __attribute__((always_inline)) {
            odd_rounds();
        });
    }

    // Before a threefry(): the replay buffer's first slots take odd_rounds(), its first
    // instructions, for each threefry_replayed() after it.
    inline __attribute__((always_inline)) void record_rounds() {
        TTI_REPLAY(0, kOddRounds, 1, 1);
    }

    template <uint32_t kKey>
    inline __attribute__((always_inline)) void threefry_replayed() {
        rounds<kKey>([]() __attribute__((always_inline)) {
            TTI_REPLAY(0, kOddRounds, 0, 0);
        });
    }

}  // namespace nn

#endif

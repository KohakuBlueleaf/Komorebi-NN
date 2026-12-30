// What the two CPUs of watch.cpp share.
#pragma once

#include <stdint.h>

#include <atomic>

constexpr uint32_t kControl = 0x10000000;  // the core's control words
constexpr uint32_t kRegisters = 0xFFB12000, kNoted = 512;

struct Machine {
    struct {
        struct {
            uint32_t data[kNoted];
        } buffer[5];
    } noted;

    std::atomic<uint32_t> begun, done;  // commands: by math, and ended by mover B
    std::atomic<bool> ends;
    bool overlaps;  // mover B ends a command only once math is in the next
};

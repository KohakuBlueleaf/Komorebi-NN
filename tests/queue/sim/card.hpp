// A card off the card: what the queue's thread (queue.c, compiled as it is) runs on.
#pragma once

#include <cstdint>

struct SimCard {
    uint32_t card, cards, banks;
    uint8_t* dram[32];    // each card's memory, bank after bank
    uint64_t bank_bytes;  // of one bank
    uint8_t* channel;     // the host channel's region
    uint8_t* status;      // the status page
    uint8_t* records;     // its error records
    uint8_t* list;        // the thread's lines
    uint32_t most;        // commands in flight
    uint32_t first_call, first_line;
    uint32_t first_number;  // the dispatcher's of the last command before the queue's
    uint64_t seed;
    volatile uint32_t* stop;
    // The dispatcher ends at a late command that its cores do not leave, and says so
    // here; stuck: the next load of the device's own program is such a one.
    volatile uint32_t failed = 0, stuck = 0;
    uint32_t others = 0;  // commands the session gave beside the queue
    // Of CALL_TAKE: the operand read while commands before it ran, and of these the
    // ones where one of those was still to write it, which is an error.
    volatile uint32_t sooner = 0, unwritten = 0;
};

// Runs the thread until it returns: its result.
extern "C" uint32_t sim_card(SimCard* card);

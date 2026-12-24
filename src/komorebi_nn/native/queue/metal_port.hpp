// The queue's way to a Tenstorrent card: the thread's list through a window, the status
// page mapped for every card. tt-metal's types stay in metal_port.cpp.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "queue/queue.hpp"

namespace knn {

    // Where a loaded session put what the queue uses on one card.
    struct CardPlace {
        uint32_t bus = 0;            // its PCIe bus number
        uint32_t x = 0, y = 0;       // the X280 cluster of the thread
        uint64_t arguments = 0;      // the thread's argument block, in its local memory
        uint64_t list = 0;           // the list's address there
        uint8_t* channel = nullptr;  // the host channel's region, in this process
        uint64_t channel_bytes = 0;
        uint32_t first_core = 0, cores = 0;
        uint64_t arena = 0, arena_bytes = 0;
        uint32_t buffer = 0, chunk = 0;
    };

    // The words of the SERVE command (abi.h) that starts each card's thread.
    using Serve = std::array<uint32_t, 9>;

    struct CardsOpen {
        std::shared_ptr<Queue> queue;
        std::vector<Serve> serve;
    };

    // A queue over loaded cards, every thread to be started with its words before the
    // first call. in_flight: the commands a card runs at once.
    CardsOpen open_cards(
        const std::vector<CardPlace>& places,
        uint32_t banks,
        uint32_t in_flight,
        double limit
    );

    // One word written on a card: `word` at `address` of the tile (x, y).
    struct EndWrite {
        uint32_t x, y;
        uint64_t address;
        uint32_t word;
    };

    // What ends the link routers of the card on PCIe bus `bus`, a word for each, as
    // tt-metal's own close does; none on a card opened alone.
    std::vector<EndWrite> router_ends(uint32_t bus);

    // Whether every thread said it serves, within `seconds`.
    bool serving(const CardPlace& first, size_t cards, double seconds);

}  // namespace knn

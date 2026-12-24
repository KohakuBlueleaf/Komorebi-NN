// The queue over cards a loaded session describes in numbers (session.py).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "queue/queue.hpp"

namespace knn {

    // One card, by Place: the function and the window its lines are stored with, ...
    enum Place : uint32_t {
        kStore,
        kWindow,
        kFirstCore,
        kCores,
        kArena,
        kArenaBytes,
        kChannel,
        kChannelBytes,
        kBuffer,
        kChunk,
        kColumns,
        kPanels,
        kPlaces
    };

    // The status page is the first of the first card's channel, a card's error records
    // and its staging are at KNQ_RECORDS_AT and KNQ_STAGING_AT of its own.
    QueueSpec queue_spec(
        const std::vector<std::array<uint64_t, kPlaces>>& cards,
        uint32_t banks,
        double limit
    );

}  // namespace knn

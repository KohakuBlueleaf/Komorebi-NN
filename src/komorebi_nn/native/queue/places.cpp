#include "queue/places.hpp"

namespace knn {

    namespace {

        // A card's list behind the function the session's module gave.
        class WindowPort : public Port {
        public:
            WindowPort(KnqStore store, void* window) : store_(store), window_(window) {
            }

            void lines(uint32_t first, const uint32_t* words, uint32_t count) override {
                store_(window_, first, words, count);
            }

        private:
            KnqStore store_;
            void* window_;
        };

    }  // namespace

    QueueSpec queue_spec(
        const std::vector<std::array<uint64_t, kPlaces>>& cards,
        uint32_t banks,
        double limit
    ) {
        QueueSpec spec;
        spec.status = (
            reinterpret_cast<volatile uint8_t*>(cards.at(0)[kChannel]) + KNQ_CHANNEL_AT
        );
        spec.banks = banks;
        spec.limit = limit;
        for (const auto& at : cards) {
            CardSpec card;
            card.port = (
                std::make_unique<WindowPort>(
                    reinterpret_cast<KnqStore>(at[kStore]),
                    reinterpret_cast<void*>(at[kWindow])
                )
            );
            card.first_core = static_cast<uint32_t>(at[kFirstCore]);
            card.cores = static_cast<uint32_t>(at[kCores]);
            card.arena = at[kArena];
            card.arena_bytes = at[kArenaBytes];
            card.channel = reinterpret_cast<uint8_t*>(at[kChannel]);
            card.channel_bytes = at[kChannelBytes];
            card.records = KNQ_RECORDS_AT;
            card.staging = KNQ_STAGING_AT;
            card.buffer = static_cast<uint32_t>(at[kBuffer]);
            card.chunk = static_cast<uint32_t>(at[kChunk]);
            card.columns = static_cast<uint32_t>(at[kColumns]);
            card.core_arena = static_cast<uint32_t>(at[kCoreArena]);
            for (uint32_t x = 0; x < card.columns; ++x) {
                if (at[kPanels] >> x & 1) {
                    card.panels.push_back(x);
                }
            }
            spec.cards.push_back(std::move(card));
        }
        return spec;
    }

}  // namespace knn

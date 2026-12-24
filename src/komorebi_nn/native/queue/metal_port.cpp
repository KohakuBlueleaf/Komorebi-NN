#include "queue/metal_port.hpp"

#include <immintrin.h>

#include <chrono>
#include <cstring>
#include <llrt/tt_cluster.hpp>
#include <string>
#include <thread>
#include <umd/device/chip_helpers/sysmem_buffer.hpp>
#include <umd/device/cluster.hpp>
#include <umd/device/io_window/io_window.hpp>
#include <umd/device/tt_device/tt_device.hpp>
#include <umd/device/types/io_window_config.hpp>

#include "fabric/fabric_builder_context.hpp"
#include "fabric/fabric_context.hpp"
#include "impl/context/metal_context.hpp"
#include "tt-metalium/experimental/fabric/control_plane.hpp"

namespace knn {

    namespace {

        // of a channel: the status page (the first card's), the records, the staging
        constexpr uint64_t kRecords = KNQ_STATUS_BYTES;
        constexpr uint64_t kStaging = 64 << 10;
        static_assert(kRecords + KNQ_RECORDS_BYTES <= kStaging);

        auto& cluster() {
            return tt::tt_metal::MetalContext::instance().get_cluster();
        }

        // The runtime's number of the chip on PCIe bus `bus`.
        int chip_on(uint32_t bus) {
            for (const auto& [chip, device] : cluster().get_chips_with_mmio()) {
                if (static_cast<uint32_t>(cluster().get_bus_id(chip)) == bus) {
                    return static_cast<int>(chip);
                }
            }
            throw Error("no open card on PCIe bus " + std::to_string(bus));
        }

        // A card's list through a write-combined window.
        class MetalPort : public Port {
        public:
            MetalPort(
                const CardPlace& place, std::unique_ptr<tt::umd::SysmemBuffer> status
            ) :
                status_(std::move(status)) {
                auto* device = (
                    cluster().get_driver()->get_tt_device(chip_on(place.bus))
                );
                window_ = device->create_io_window(
                    tt::umd::TargetIoWindowConfig{
                        .core_start = {place.x, place.y},
                        .addr = place.list,
                        .noc = tt::umd::NocId::NOC0
                    },
                    tt::umd::HostIoWindowConfig{
                        .mapping = tt::umd::HostMemoryCaching::WC
                    },
                    tt::umd::IoOrdering::Strict
                );
                if (window_->get_size() < KNQ_LIST_BYTES) {
                    throw Error("the window onto a card's queue is too small");
                }
                const std::vector<uint32_t> none(KNQ_LIST_BYTES / 4, 0);
                window_->write_block(0, none.data(), KNQ_LIST_BYTES);
                _mm_sfence();
                std::vector<uint32_t> back(16);  // read back: it is all there
                window_->read_block(KNQ_LIST_BYTES - 64, back.data(), 64);
                if (back != std::vector<uint32_t>(16)) {
                    throw Error("a card's queue does not keep what is written to it");
                }
            }

            void lines(uint32_t first, const uint32_t* words, uint32_t count) override {
                for (uint32_t line = 0; line < count; ++line) {
                    window_->write_block(
                        (first + line) % KNQ_LINES * KNQ_LINE_BYTES,
                        words + 16 * line,
                        KNQ_LINE_BYTES
                    );
                }
                _mm_sfence();
            }

        private:
            std::shared_ptr<tt::umd::IoWindow> window_;
            std::unique_ptr<tt::umd::SysmemBuffer> status_;  // mapped while this lives
        };

    }  // namespace

    CardsOpen open_cards(
        const std::vector<CardPlace>& places,
        uint32_t banks,
        uint32_t in_flight,
        double limit
    ) {
        // The channel is the driver's memory, which outlives this process: a thread
        // whose host died never writes into memory that has become someone else's.
        uint8_t* status = places.at(0).channel;
        std::memset(status, 0, KNQ_STATUS_BYTES);
        QueueSpec spec;
        spec.status = status;
        spec.limit = limit;
        spec.banks = banks;
        CardsOpen made;
        for (size_t c = 0; c < places.size(); ++c) {
            const CardPlace& place = places[c];
            const int chip = chip_on(place.bus);
            std::memset(place.channel + kRecords, 0, KNQ_RECORDS_BYTES);
            // one page: a driver without an IOMMU maps few of them, one at a time
            auto mapped = (
                cluster().map_sysmem_buffer(chip, status, KNQ_STATUS_BYTES, true)
            );
            const auto address = mapped->get_noc_address();
            if (!address) {
                throw Error("the host's status page has no address on a card");
            }
            const uint64_t records = (
                cluster().get_pcie_base_addr_from_device(chip) + kRecords
            );
            const auto pcie = (
                cluster().get_soc_desc(chip).get_cores(
                    tt::CoreType::PCIE, tt::CoordSystem::TRANSLATED
                )
            );
            made.serve.push_back({
                static_cast<uint32_t>(place.list - place.arguments),
                static_cast<uint32_t>(*address),
                static_cast<uint32_t>(*address >> 32),
                static_cast<uint32_t>(pcie.front().x) |
                    static_cast<uint32_t>(pcie.front().y) << 16,
                static_cast<uint32_t>(c) | in_flight << 8,
                static_cast<uint32_t>(spec.first_call),
                spec.first_line,
                static_cast<uint32_t>(records),
                static_cast<uint32_t>(records >> 32),
            });
            CardSpec card;
            card.port = std::make_unique<MetalPort>(place, std::move(mapped));
            card.first_core = place.first_core;
            card.cores = place.cores;
            card.arena = place.arena;
            card.arena_bytes = place.arena_bytes;
            card.channel = place.channel;
            card.channel_bytes = place.channel_bytes;
            card.records = kRecords;
            card.staging = kStaging;
            card.buffer = place.buffer;
            card.chunk = place.chunk;
            spec.cards.push_back(std::move(card));
        }
        made.queue = std::make_shared<Queue>(std::move(spec));
        return made;
    }

    std::vector<EndWrite> router_ends(uint32_t bus) {
        auto& context = tt::tt_metal::MetalContext::instance();
        std::vector<EndWrite> ends;
        if (context.get_fabric_config() == tt::tt_fabric::FabricConfig::DISABLED) {
            return ends;
        }
        const int chip = chip_on(bus);
        const auto& control = context.get_control_plane();
        const auto
            [
                address, signal
            ] = (
                control.get_fabric_context()
                               .get_builder_context()
                .get_fabric_router_termination_address_and_signal()
            );
        const auto node = control.get_fabric_node_id_from_physical_chip_id(chip);
        for (const auto& [channel, _] : control.get_active_fabric_eth_channels(node)) {
            const auto logical = (
                cluster().get_soc_desc(chip).get_eth_core_for_channel(
                    channel, tt::CoordSystem::LOGICAL
                )
            );
            const auto core = cluster().get_virtual_coordinate_from_logical_coordinates(
                chip, {logical.x, logical.y}, tt::CoreType::ETH
            );
            ends.push_back({
                static_cast<uint32_t>(core.x),
                static_cast<uint32_t>(core.y),
                address,
                static_cast<uint32_t>(signal),
            });
        }
        return ends;
    }

    bool serving(const CardPlace& first, size_t cards, double seconds) {
        const auto until = (
            std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds)
        );
        for (size_t c = 0; c < cards; ++c) {
            const auto* state = (
                reinterpret_cast<const volatile uint32_t*>(
                    first.channel + KNQ_S_STATE(c)
                )
            );
            while (*state != KNQ_STATE_SERVING) {
                if (std::chrono::steady_clock::now() > until) {
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
        return true;
    }

}  // namespace knn

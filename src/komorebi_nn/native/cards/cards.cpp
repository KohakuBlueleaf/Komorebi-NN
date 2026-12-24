// komorebi_nn's module _cards: the few things the queue needs of tt-metal, apart from
// the rest, which is built without it. Addresses go through Python as numbers.
#include <immintrin.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <llrt/tt_cluster.hpp>
#include <stdexcept>
#include <string>
#include <umd/device/chip_helpers/sysmem_buffer.hpp>
#include <umd/device/cluster.hpp>
#include <umd/device/io_window/io_window.hpp>
#include <umd/device/tt_device/tt_device.hpp>
#include <umd/device/types/io_window_config.hpp>

#include "fabric/fabric_builder_context.hpp"
#include "fabric/fabric_context.hpp"
#include "impl/context/metal_context.hpp"
#include "queue/abi.h"
#include "tt_metal/fabric/experimental/x280/include/x280_hart_protocol.h"
#include "tt-metalium/experimental/fabric/control_plane.hpp"

namespace {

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
        throw std::runtime_error("no open card on PCIe bus " + std::to_string(bus));
    }

    // The queue's KnqStore (abi.h): lines into a card's list.
    void store(void* window, uint32_t first, const uint32_t* words, uint32_t count) {
        auto& to = *static_cast<tt::umd::IoWindow*>(window);
        for (uint32_t line = 0; line < count; ++line) {
            to.write_block(
                (first + line) % KNQ_LINES * KNQ_LINE_BYTES,
                words + 16 * line,
                KNQ_LINE_BYTES
            );
        }
        _mm_sfence();
    }

    // What a card's list needs for as long as it is written: a write-combined window
    // onto it, and the host's status page mapped for the card.
    class Lane {
    public:
        // The list at `list` of the tile (x, y), filled with nothing; `status` the
        // page.
        Lane(uint32_t bus, uint32_t x, uint32_t y, uint64_t list, uint64_t status) :
            chip_(chip_on(bus)) {
            auto* device = cluster().get_driver()->get_tt_device(chip_);
            window_ = device->create_io_window(
                tt::umd::TargetIoWindowConfig{
                    .core_start = {x, y}, .addr = list, .noc = tt::umd::NocId::NOC0
                },
                tt::umd::HostIoWindowConfig{.mapping = tt::umd::HostMemoryCaching::WC},
                tt::umd::IoOrdering::Strict
            );
            if (window_->get_size() < KNQ_LIST_BYTES) {
                throw std::runtime_error("the window onto a card's queue is too small");
            }
            const std::vector<uint32_t> none(KNQ_LIST_BYTES / 4, 0);
            window_->write_block(0, none.data(), KNQ_LIST_BYTES);
            _mm_sfence();
            std::vector<uint32_t> back(16);  // read back: it is all there
            window_->read_block(KNQ_LIST_BYTES - 64, back.data(), 64);
            if (back != std::vector<uint32_t>(16)) {
                throw std::runtime_error(
                    "a card's queue does not keep what is written"
                );
            }
            // one page: a driver without an IOMMU maps few of them, one at a time
            status_ = (
                cluster().map_sysmem_buffer(
                    chip_, reinterpret_cast<void*>(status), KNQ_STATUS_BYTES, true
                )
            );
            if (!status_->get_noc_address()) {
                throw std::runtime_error("the status page has no address on a card");
            }
        }

        std::pair<uint64_t, uint64_t> port() const {
            return {
                reinterpret_cast<uint64_t>(&store),
                reinterpret_cast<uint64_t>(window_.get())
            };
        }

        // (the status page's NoC address, the host channel's, the PCIe tile: abi.h)
        std::tuple<uint64_t, uint64_t, uint32_t> host() const {
            const auto tile = (
                cluster().get_soc_desc(chip_).get_cores(
                    tt::CoreType::PCIE, tt::CoordSystem::TRANSLATED
                )
            );
            return {
                *status_->get_noc_address(),
                cluster().get_pcie_base_addr_from_device(chip_),
                static_cast<uint32_t>(tile.front().x) |
                    static_cast<uint32_t>(tile.front().y) << 16
            };
        }

        void close() {
            window_.reset();
            status_.reset();
        }

    private:
        int chip_;
        std::shared_ptr<tt::umd::IoWindow> window_;
        std::unique_ptr<tt::umd::SysmemBuffer> status_;
    };

    // The words by which a program on an X280 is ended: addresses of core 0's records,
    // then values.
    std::map<std::string, uint64_t> hart_words() {
        const uint64_t control = X280_HART_CONTROL_ADDR(0);
        const uint64_t state = X280_HART_STATE_ADDR(0);
        return {
            {"RUN", control + X280_HART_CONTROL_RUN_VALUE_OFFSET},
            {"COMMAND", control + X280_HART_CONTROL_COMMAND_OFFSET},
            {"RAN", state + X280_HART_STATE_RUN_VALUE_OFFSET},
            {"PHASE", state + X280_HART_STATE_PHASE_OFFSET},
            {"STOP", X280_HART_COMMAND_STOP},
            {"RETURN_ACK", X280_HART_COMMAND_RETURN_ACK},
            {"RUNNING", X280_HART_PHASE_RUNNING_ACTIVE_FW},
            {"RETURNED", X280_HART_PHASE_RETURNED_TO_IDLE},
            {"IDLE", X280_HART_PHASE_IDLE}
        };
    }

    // What ends the link routers of the card on bus `bus`, as tt-metal's own close
    // does: (x, y, address, word) for each; none on a card opened alone.
    std::vector<std::tuple<uint32_t, uint32_t, uint64_t, uint32_t>> router_ends(
        uint32_t bus
    ) {
        auto& context = tt::tt_metal::MetalContext::instance();
        std::vector<std::tuple<uint32_t, uint32_t, uint64_t, uint32_t>> ends;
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
            ends.emplace_back(
                static_cast<uint32_t>(core.x),
                static_cast<uint32_t>(core.y),
                address,
                static_cast<uint32_t>(signal)
            );
        }
        return ends;
    }

}  // namespace

NB_MODULE(_cards, m) {
    namespace nb = nanobind;
    nb::class_<Lane>(m, "Lane")
        .def(nb::init<uint32_t, uint32_t, uint32_t, uint64_t, uint64_t>())
        .def("port", &Lane::port)
        .def("host", &Lane::host)
        .def("close", &Lane::close);
    m.def("router_ends", &router_ends);
    m.def("hart_words", &hart_words);
}

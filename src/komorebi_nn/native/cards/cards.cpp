// komorebi_nn's module _cards: the few things the queue needs of tt-metal, apart from
// the rest, which is built without it. Addresses go through Python as numbers.
#include <immintrin.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstring>
#include <llrt/tt_cluster.hpp>
#include <stdexcept>
#include <string>
#include <umd/device/chip_helpers/sysmem_buffer.hpp>
#include <umd/device/cluster.hpp>
#include <umd/device/io_window/io_window.hpp>
#include <umd/device/tt_device/tt_device.hpp>
#include <umd/device/types/io_window_config.hpp>

#include "impl/context/metal_context.hpp"
#include "queue/abi.h"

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
        // One call up to the list's end: each has the driver make a system call. In any
        // order, for every 16 bytes carry their line's number.
        while (count != 0) {
            const uint32_t place = first % KNQ_LINES;
            const uint32_t some = std::min(count, KNQ_LINES - place);
            to.write_block(place * KNQ_LINE_BYTES, words, some * KNQ_LINE_BYTES);
            first += some;
            words += 16 * some;
            count -= some;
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

}  // namespace

NB_MODULE(_cards, m) {
    namespace nb = nanobind;
    nb::class_<Lane>(m, "Lane")
        .def(nb::init<uint32_t, uint32_t, uint32_t, uint64_t, uint64_t>())
        .def("port", &Lane::port)
        .def("host", &Lane::host)
        .def("close", &Lane::close);
}

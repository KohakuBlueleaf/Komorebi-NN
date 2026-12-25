// SEND: this core's share of the pages of a tensor of this card into one of card a3:
// here by both movers, a batch at a time; there by the link cores, a put line a run.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "exchange.h"
#include "komorebi/device/tensors/km_ask.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    constexpr uint32_t kSendBatch = 32768;  // bytes read at once
    constexpr uint32_t kSendBatches = 2;    // in the arena

    // The command's list, when it is of `side`.
    template <typename Core>
    inline const Stretch* list_of(
        const Core& core, const km_command_t& command, uint32_t side
    ) {
        return (
            command.a9 == side
                ? reinterpret_cast<const Stretch*>(
                    reinterpret_cast<uint32_t>(core.block(command).words)
                )
                : nullptr
        );
    }

#if defined(COMPILE_FOR_BRISC)
    // The pages `mine` of a command whose a3 is another card.
    inline bool cross_pages(
        km::Reader& reader, const km_command_t& command, km::Partition mine
    ) {
        const uint32_t port = km::pages_port(reader);
        for (uint32_t done = 0; done < mine.len;) {
            const uint32_t at = mine.start + done;
            const PageAt from = place_of(command, nullptr, false, at, mine.len - done);
            const PageAt to = place_of(command, nullptr, true, at, from.count);
            if (!km::ask_line_at(
                reader,
                km::slot(command),
                command.sequence,
                km::ask_puts(km::kRoleReader),
                command.a3,
                to.address,
                command.a4,
                to.page,
                to.count,
                from.address,
                port,
                1,  // from interleaved DRAM, from this page on
                from.page
            )) {
                return false;
            }
            done += to.count;
        }
        return (
            km::ask_wait(
                reader, km::slot(command), command.sequence, port, mine.len, command.a3
            )
        );
    }

    __attribute__((noinline)) bool send_pages(
        km::Reader& reader,
        const km_command_t& command,
        uint32_t arena,
        uint32_t ready,
        uint32_t freed
    ) {
        const uint32_t rank = reader.me() - km::first(command);
        const km::Partition mine = km::partition(command.a1, rank, km::count(command));
        if (command.a3 != km::island()) {
            return cross_pages(reader, command, mine);
        }
        const uint32_t bytes = command.a4, most = kSendBatch / bytes;
        const Stretch* listed = list_of(reader, command, kListedHere);
        uint32_t batch = 0, word = 0;
        for (uint32_t done = 0; done < mine.len; done += most, ++batch) {
            const uint32_t pages = mine.len - done < most ? mine.len - done : most;
            if (batch >= kSendBatches && !take(reader, freed, word)) {
                return false;
            }
            const uint32_t to = arena + batch % kSendBatches * kSendBatch;
            for (uint32_t got = 0; got < pages;) {
                const PageAt run = (
                    place_of(
                        command, listed, false, mine.start + done + got, pages - got
                    )
                );
                if (!km::read_pages(
                    reader,
                    command,
                    km::SizedTensor(run.address, bytes),
                    run.page,
                    run.count,
                    to + got * bytes
                )) {
                    return false;
                }
                got += run.count;
            }
            noc_async_read_barrier();
            if (!give(reader, ready, to)) {
                return false;
            }
        }
        for (uint32_t i = 0; i < batch && i < kSendBatches; ++i) {
            if (!take(reader, freed, word)) {
                return false;
            }
        }
        return true;
    }
#else
    __attribute__((noinline)) bool store_pages(
        km::Writer& writer, const km_command_t& command, uint32_t ready, uint32_t freed
    ) {
        if (command.a3 != km::island()) {
            return true;
        }
        const uint32_t rank = writer.me() - km::first(command);
        const km::Partition mine = km::partition(command.a1, rank, km::count(command));
        const uint32_t bytes = command.a4, most = kSendBatch / bytes;
        const Stretch* listed = list_of(writer, command, kListedThere);
        for (uint32_t done = 0; done < mine.len; done += most) {
            const uint32_t pages = mine.len - done < most ? mine.len - done : most;
            uint32_t from = 0;
            if (!take(writer, ready, from)) {
                return false;
            }
            for (uint32_t put = 0; put < pages;) {
                const PageAt run = (
                    place_of(
                        command, listed, true, mine.start + done + put, pages - put
                    )
                );
                if (!km::write_pages(
                    writer,
                    command,
                    km::SizedTensor(run.address, bytes),
                    run.page,
                    run.count,
                    from + put * bytes
                )) {
                    return false;
                }
                put += run.count;
            }
            noc_async_writes_flushed();
            if (!give(writer, freed, 1)) {
                return false;
            }
        }
        return true;
    }
#endif

}  // namespace nn

#endif

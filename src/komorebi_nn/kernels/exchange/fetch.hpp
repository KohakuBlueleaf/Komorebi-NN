// FETCH: this core's share of the pages of a tensor on card a3 into this card's: mover
// A asks for them a batch at a time, mover B writes them.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"
#include "exchange.h"
#include "komorebi/device/tensors/km_ask.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    constexpr uint32_t kFetchBatch = 32768;  // bytes asked for at once
    constexpr uint32_t kFetchBatches = 2;    // in the arena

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
    __attribute__((noinline)) bool fetch_pages(
        km::Reader& reader,
        const km_command_t& command,
        uint32_t arena,
        uint32_t ready,
        uint32_t freed
    ) {
        const uint32_t rank = reader.me() - km::first(command);
        const km::Partition mine = km::partition(command.a1, rank, km::count(command));
        const uint32_t holder = command.a3, bytes = command.a4;
        const uint32_t most = kFetchBatch / bytes;
        const Stretch* listed = list_of(reader, command, kListedThere);
        uint32_t batch = 0, word = 0;
        for (uint32_t done = 0; done < mine.len; done += most, ++batch) {
            const uint32_t pages = mine.len - done < most ? mine.len - done : most;
            if (batch >= kFetchBatches && !take(reader, freed, word)) {
                return false;
            }
            const uint32_t to = arena + batch % kFetchBatches * kFetchBatch;
            for (uint32_t got = 0; got < pages;) {
                const PageAt run = (
                    place_of(
                        command, listed, true, mine.start + done + got, pages - got
                    )
                );
                const uint32_t at = to + got * bytes;
                const bool given = (
                    holder == km::island()
                        ? km::read_pages(
                            reader,
                            command,
                            km::SizedTensor(run.address, bytes),
                            run.page,
                            run.count,
                            at
                        )
                        : km::ask_pages(
                            reader,
                            command,
                            holder,
                            run.address,
                            bytes,
                            run.page,
                            run.count,
                            at
                        )
                );
                if (!given) {
                    return false;
                }
                got += run.count;
            }
            if (holder == km::island()) {
                noc_async_read_barrier();
            } else if (!km::ask_wait(
                reader,
                km::slot(command),
                command.sequence,
                km::pages_port(reader),
                pages,
                holder
            )) {
                return false;
            }
            if (!give(reader, ready, to)) {
                return false;
            }
        }
        for (uint32_t i = 0; i < batch && i < kFetchBatches; ++i) {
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
        const uint32_t rank = writer.me() - km::first(command);
        const km::Partition mine = km::partition(command.a1, rank, km::count(command));
        const uint32_t bytes = command.a4, most = kFetchBatch / bytes;
        const Stretch* listed = list_of(writer, command, kListedHere);
        for (uint32_t done = 0; done < mine.len; done += most) {
            const uint32_t pages = mine.len - done < most ? mine.len - done : most;
            uint32_t from = 0;
            if (!take(writer, ready, from)) {
                return false;
            }
            for (uint32_t put = 0; put < pages;) {
                const PageAt run = (
                    place_of(
                        command, listed, false, mine.start + done + put, pages - put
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

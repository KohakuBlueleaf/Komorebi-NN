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
        const km::SizedTensor here(command.a2, bytes);
        uint32_t batch = 0, word = 0;
        for (uint32_t done = 0; done < mine.len; done += most, ++batch) {
            const uint32_t pages = mine.len - done < most ? mine.len - done : most;
            if (batch >= kFetchBatches && !take(reader, freed, word)) {
                return false;
            }
            const uint32_t to = arena + batch % kFetchBatches * kFetchBatch;
            for (uint32_t got = 0; got < pages;) {
                const PageRun run(
                    mine.start + done + got,
                    pages - got,
                    command.a6,
                    command.a7,
                    command.a9
                );
                const uint32_t at = to + got * bytes;
                const bool given = (
                    holder == km::island()
                        ? km::read_pages(reader, command, here, run.page, run.count, at)
                        : km::ask_pages(
                            reader,
                            command,
                            holder,
                            command.a2,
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
        const km::SizedTensor out(command.a0, bytes);
        for (uint32_t done = 0; done < mine.len; done += most) {
            const uint32_t pages = mine.len - done < most ? mine.len - done : most;
            uint32_t from = 0;
            if (!take(writer, ready, from)) {
                return false;
            }
            for (uint32_t put = 0; put < pages;) {
                const PageRun run(
                    mine.start + done + put,
                    pages - put,
                    command.a5,
                    command.a7,
                    command.a8
                );
                if (!km::write_pages(
                    writer, command, out, run.page, run.count, from + put * bytes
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

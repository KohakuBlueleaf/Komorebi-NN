// FETCH: asks card a3 for this core's share of the pages, a batch at a time.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "exchange.h"
#include "komorebi/device/core/km_program.hpp"
#include "komorebi/device/tensors/km_ask.hpp"

void km_program(km::Reader& reader, const km_command_t& command) {
    const km::Partition mine = (
        km::partition(command.a1, reader.me() - km::first(command), km::count(command))
    );
    const uint32_t holder = command.a3, bytes = command.a4;
    const uint32_t most = EXCHANGE_BATCH / bytes;
    const km::SizedTensor here(command.a2, bytes);
    for (uint32_t done = 0; done < mine.len; done += most) {
        const uint32_t pages = mine.len - done < most ? mine.len - done : most;
        if (!reader.reserve(EXCHANGE_BUFFER, EXCHANGE_BATCH / EXCHANGE_SLOT)) {
            return;
        }
        const uint32_t to = get_write_ptr(EXCHANGE_BUFFER);
        for (uint32_t got = 0; got < pages;) {
            const exchange_run_t run = (
                exchange_run(
                    mine.start + done + got, pages - got, command.a6, command.a7, command.a9
                )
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
                return;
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
            return;
        }
        cb_push_back(EXCHANGE_BUFFER, EXCHANGE_BATCH / EXCHANGE_SLOT);
    }
}

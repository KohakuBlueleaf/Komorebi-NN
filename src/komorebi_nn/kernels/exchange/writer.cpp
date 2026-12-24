// FETCH: writes this core's share of the pages into this card's memory.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "exchange.h"
#include "komorebi/device/core/km_program.hpp"
#include "komorebi/device/tensors/km_ask.hpp"

bool km_program(km::Writer& writer, const km_command_t& command) {
    const km::Partition mine = (
        km::partition(command.a1, writer.me() - km::first(command), km::count(command))
    );
    const uint32_t bytes = command.a4;
    const uint32_t most = EXCHANGE_BATCH / bytes;
    const km::SizedTensor out(command.a0, bytes);
    for (uint32_t done = 0; done < mine.len; done += most) {
        const uint32_t pages = mine.len - done < most ? mine.len - done : most;
        if (!writer.wait_front(EXCHANGE_BUFFER, EXCHANGE_BATCH / EXCHANGE_SLOT)) {
            return false;
        }
        const uint32_t from = get_read_ptr(EXCHANGE_BUFFER);
        for (uint32_t put = 0; put < pages;) {
            const exchange_run_t run = (
                exchange_run(
                    mine.start + done + put, pages - put, command.a5, command.a7, command.a8
                )
            );
            if (!km::write_pages(
                writer, command, out, run.page, run.count, from + put * bytes
            )) {
                return false;
            }
            put += run.count;
        }
        noc_async_writes_flushed();
        cb_pop_front(EXCHANGE_BUFFER, EXCHANGE_BATCH / EXCHANGE_SLOT);
    }
    return true;
}

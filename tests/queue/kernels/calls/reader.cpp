// The test's calls: ADD reads this core's share of both inputs; HANG never returns.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "calls.h"
#include "komorebi/device/core/km_program.hpp"
#include "komorebi/device/tensors/km_ask.hpp"

void km_program(km::Reader& reader, const km_command_t& command) {
    const uint32_t handler = km::handler(command);
    if (handler == CALL_HANG) {
        if (command.a1 != 0) {
            for (volatile uint32_t turns = 0;; turns = turns + 1) {
                ;
            }
        }
        reader.reserve(CALL_A, 4);
        cb_push_back(CALL_A, 4);
        reader.reserve(CALL_A, 1);  // nobody takes them
        return;
    }
    if (handler == CALL_STAMP) {
        volatile tt_l1_ptr uint32_t* notes = km::l1(get_write_ptr(CALL_PATTERN));
        notes[2 + 2 * command.a0] = km::wall();
        if (command.a2 != 0) {
            notes[0] = my_x[0] | my_y[0] << 16;
            const km::SizedTensor out(command.a2, CALL_PAGE);
            if (!km::write_pages(
                reader, command, out, 0, 1, get_write_ptr(CALL_PATTERN)
            )) {
                return;
            }
            noc_async_write_barrier();
        }
        notes[3 + 2 * command.a0] = km::wall();
        return;
    }
    if (handler != CALL_ADD) {
        return;
    }
    const km::Partition mine = (
        km::partition(command.a1, reader.me() - km::first(command), km::count(command))
    );
    const km::SizedTensor a(command.a2, CALL_PAGE), b(command.a3, CALL_PAGE);
    for (uint32_t page = mine.start; page < mine.start + mine.len; page++) {
        if (
            !reader.reserve(CALL_A, 1) || !reader.reserve(CALL_B, 1) ||
            !km::read_pages(reader, command, a, page, 1, get_write_ptr(CALL_A)) ||
            !km::read_pages(reader, command, b, page, 1, get_write_ptr(CALL_B))
        ) {
            return;
        }
        noc_async_read_barrier();
        cb_push_back(CALL_A, 1);
        cb_push_back(CALL_B, 1);
    }
}

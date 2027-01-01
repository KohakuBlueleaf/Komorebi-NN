// The test's calls: ADD reads this core's share of both inputs, TAKE too, of b what
// has room before it waits for more than b's writers; HANG never returns.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "calls.h"
#include "komorebi/device/core/km_program.hpp"
#include "komorebi/device/tensors/km_ask.hpp"
// behind the runtime, which it takes as it is
#include "../../../../src/komorebi_nn/kernels/common/leave.hpp"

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
    if (handler == CALL_TAKE) {
        const km::Block block = reader.block(command);
        const km::Partition mine = (
            km::partition(
                block.words[1], reader.me() - km::first(command), km::count(command)
            )
        );
        const km::SizedTensor a(block.words[2], CALL_PAGE),
            b(block.words[3], CALL_PAGE);
        const auto reads = [&](const auto& from, uint32_t buffer, uint32_t page) {
            const bool fine = (
                reader.reserve(buffer, 1) &&
                km::read_pages(reader, command, from, page, 1, get_write_ptr(buffer))
            );
            noc_async_read_barrier();
            cb_push_back(buffer, 1);
            return fine;
        };
        const uint32_t end = mine.start + mine.len;
        const uint32_t sooner = mine.start + (mine.len < 4 ? mine.len : 4);
        // where all is left the look alone lets it read: a wrong yes is a wrong sum
        const bool left = nn::has_left(reader, command);
        if (!left && !nn::wait_early(reader, command)) {
            return;
        }
        for (uint32_t page = mine.start; page < sooner; page++) {
            if (!reads(b, CALL_B, page)) {
                return;
            }
        }
        if (!left && !nn::wait_before(reader, command)) {
            return;
        }
        for (uint32_t page = mine.start; page < end; page++) {
            if (
                !reads(a, CALL_A, page) ||
                (page + 4 < end && !reads(b, CALL_B, page + 4))
            ) {
                return;
            }
        }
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

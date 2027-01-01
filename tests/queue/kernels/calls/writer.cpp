// The test's calls: writes this core's share of the pages; FAIL reports its error.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "calls.h"
#include "komorebi/device/core/km_program.hpp"
#include "komorebi/device/tensors/km_ask.hpp"

bool km_program(km::Writer& writer, const km_command_t& command) {
    const uint32_t handler = km::handler(command);
    if (handler == CALL_FAIL) {
        writer.result(command.a1);
        return true;
    }
    if (handler == CALL_HANG || handler == CALL_STAMP) {
        return true;
    }
    const km::Partition mine = (
        km::partition(command.a1, writer.me() - km::first(command), km::count(command))
    );
    const bool takes = handler == CALL_TAKE;  // its reader has waited for both
    const uint32_t to = takes ? writer.block(command).words[0] : command.a0;
    const km::SizedTensor out(to, CALL_PAGE);
    if (handler == CALL_ADD || takes) {
        for (uint32_t page = mine.start; page < mine.start + mine.len; page++) {
            if (
                !writer.wait_front(CALL_OUT, 1) ||
                !km::write_pages(writer, command, out, page, 1, get_read_ptr(CALL_OUT))
            ) {
                return false;
            }
            noc_async_writes_flushed();
            cb_pop_front(CALL_OUT, 1);
        }
        return true;
    }
    uint32_t word = command.a2;
    if (handler == CALL_SUM) {
        const km::Block block = writer.block(command);
        word = 0;
        for (uint32_t at = 0; at < block.bytes / 4; at++) {
            word += block.words[at];
        }
    }
    if (mine.len == 0) {
        return true;
    }
    const uint32_t from = get_write_ptr(CALL_PATTERN);  // never pushed: plain L1
    volatile uint32_t* page_words = reinterpret_cast<volatile uint32_t*>(from);
    for (uint32_t at = 0; at < CALL_PAGE / 4; at++) {
        page_words[at] = word;
    }
    for (uint32_t page = mine.start; page < mine.start + mine.len; page++) {
        if (!km::write_pages(writer, command, out, page, 1, from)) {
            return false;
        }
    }
    noc_async_writes_flushed();
    return true;
}

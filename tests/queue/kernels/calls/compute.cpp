// The test's calls: ADD and TAKE add the pages of its two buffers in fp32.
#include <stdint.h>

#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "calls.h"
#include "komorebi/device/core/km_program.hpp"

void km_program(km::Compute& compute, const km_command_t& command) {
    if (km::handler(command) != CALL_ADD && km::handler(command) != CALL_TAKE) {
        return;
    }
    const km::Partition mine = (
        km::partition(command.a1, compute.me() - km::first(command), km::count(command))
    );
    for (uint32_t page = 0; page < mine.len; page++) {
        if (!compute.wait_front(CALL_A, 1) || !compute.wait_front(CALL_B, 1)) {
            return;
        }
        copy_init(CALL_A);
        tile_regs_acquire();
        copy_tile(CALL_A, 0, 0);
        copy_init(CALL_B);
        copy_tile(CALL_B, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        const bool room = compute.reserve_back(CALL_OUT, 1);
        if (room) {
            pack_tile(0, CALL_OUT);
            cb_push_back(CALL_OUT, 1);
        }
        tile_regs_release();
        cb_pop_front(CALL_A, 1);
        cb_pop_front(CALL_B, 1);
        if (!room) {
            return;
        }
    }
}

/* The queue's thread, timed: when each STAMP call (calls/calls.h) was submitted and its
 * event taken, and two readings of a core's clock, on the status page from TIMES_AT. */
#include <stdint.h>

#include "calls/calls.h"
#include "kmx.h"

static int timed_submit(const km_command_t* command, uint32_t* handle);
static int timed_poll(kmx_event* event);
#define kmx_submit timed_submit
#define kmx_poll timed_poll
#include "../../../src/komorebi_nn/native/queue/thread/queue.c"
#undef kmx_submit
#undef kmx_poll

#define CORE_CLOCK 0xFFB121F0u /* a core's cycle counter, its low word */

/* The STAMP in flight, one at a time, and its handle; card 0's alone are noted. In
 * .data: the image may not have a .bss. */
static uint32_t g_flying[2] __attribute__((section(".data"))) = {~0u, ~0u};

static volatile uint32_t* times_line(uint32_t index) {
    return (volatile uint32_t*)(g_queue.status + TIMES_AT + 16u * index);
}

/* {thread's time, the core's clock, how long the reading took, the X280's cycles}: the
 * quickest of 32, through the records' window, which is not used again. */
static void read_clock(uint32_t tile, uint32_t line) {
    volatile const uint32_t* clock = (
        (volatile const uint32_t*)host_window(RECORDS_WINDOW, tile, CORE_CLOCK, 0)
    );
    uint32_t best = 0xFFFFFFFFu;
    for (uint32_t turn = 0; clock != 0 && turn < 32u; turn++) {
        x280_fence_iorw();
        const uint32_t before = (uint32_t)kmx_time();
        const uint32_t cycles = *clock;
        uint64_t own;
        __asm__ volatile("rdcycle %0" : "=r"(own));
        x280_fence_iorw();
        const uint32_t after = (uint32_t)kmx_time();
        if (after - before < best) {
            best = after - before;
            times_line(line)[0] = before + best / 2u;
            times_line(line)[1] = cycles;
            times_line(line)[2] = best;
            times_line(line)[3] = (uint32_t)own;
        }
    }
}

static int timed_submit(const km_command_t* command, uint32_t* handle) {
    const uint32_t before = (uint32_t)kmx_time();
    const int status = kmx_submit(command, handle);
    const uint32_t after = (uint32_t)kmx_time();
    if (g_queue.card == 0u && kmx_handler(command) == CALL_STAMP && status == KMX_OK) {
        g_flying[0] = command->a0;
        g_flying[1] = *handle;
        times_line(command->a0)[0] = before;
        times_line(command->a0)[1] = after;
        if (command->a1 != 0u) {
            read_clock(command->a1, TIMES_MOST + command->a3);
        }
    }
    return status;
}

static int timed_poll(kmx_event* event) {
    const int status = kmx_poll(event);
    if (
        status == KMX_OK && event->kind == KM_EVENT_DONE && event->handle == g_flying[1]
    ) {
        times_line(g_flying[0])[2] = (uint32_t)kmx_time();
        times_line(g_flying[0])[3] = event->ticks;
    }
    return status;
}

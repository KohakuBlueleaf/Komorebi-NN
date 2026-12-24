/* The one program that reads other cards: its handler and buffer. Plain C. */
#pragma once

#include <stdint.h>

#define EXCHANGE_FETCH 1u /* whole pages of a tensor on card a3 into this card's */
/* a0 the bank address here, a1 the pages, a2 the bank address there, a4 the bytes of a
 * page, a5 and a6 the first page here and there */

/* The pages are runs of a7, a run here a8 pages after the one before, there a9 (one
 * run: a7 is a1). */

#define EXCHANGE_BUFFER 2     /* the reader's, straight to the writer */
#define EXCHANGE_SLOT 4096u   /* bytes of a page of it: the largest page of a tensor */
#define EXCHANGE_SLOTS 16u    /* two batches */
#define EXCHANGE_BATCH 32768u /* bytes asked for at once */

/* The place of page `at` of the command, and how many of the `most` from it on lie side
 * by side. */
typedef struct {
    uint32_t page, count;
} exchange_run_t;

static inline exchange_run_t exchange_run(
    uint32_t at, uint32_t most, uint32_t first, uint32_t run, uint32_t step
) {
    const uint32_t inside = at % run;
    exchange_run_t here = {first + at / run * step + inside, run - inside};
    if (here.count > most) {
        here.count = most;
    }
    return here;
}

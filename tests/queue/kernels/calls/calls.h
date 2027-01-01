/* The test's kernels: handlers and their words. Pages of 1024 fp32 or i32 elements,
 * shared by the cores of the group. Plain C. */
#pragma once

#define CALL_PAGE 4096u
#define CALL_FILL 1u /* a0 out, a1 pages, a2 the word of every element */
#define CALL_ADD 2u  /* a0 out, a1 pages, a2 and a3 the fp32 inputs */
#define CALL_FAIL 3u /* reports the error a1 */
#define CALL_HANG 4u /* never ends by itself; a1: 1 when it looks at nothing */
#define CALL_SUM 5u  /* a0 out: every element is the sum of the block's words */
/* a0 its number: the reader notes its core's clock at its first instruction and last */
#define CALL_STAMP 6u
/* a1 not 0: the thread (times.c) reads that tile's clock, as reading a3 */
/* a2 not 0: the reader writes {tile, its notes} to the page a2 */

/* On the simulated card alone: a0 out, a1 pages, all ones; reports the error 9 where a
 * command before it is still under way. */
#define CALL_ALONE 7u

/* out = a + b, the block {out, pages, a, b} (a1 pages too, for compute): b is the one
 * that it reads early (KNQ_A_EARLY), always chained. */
#define CALL_TAKE 8u

/* The program whose load takes the cores from all the others, on the simulated card. */
#define CALL_OWN 3u

#define TIMES_AT 1024u /* of the status page: 16 bytes a STAMP, then two readings */
#define TIMES_MOST 128u

#define CALL_A 0
#define CALL_B 1
#define CALL_PATTERN 3 /* the writer's own page */
#define CALL_OUT 16

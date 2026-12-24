/* The test's kernels: handlers and their words. Pages of 1024 fp32 or i32 elements,
 * shared by the cores of the group. Plain C. */
#pragma once

#define CALL_PAGE 4096u
#define CALL_FILL 1u /* a0 out, a1 pages, a2 the word of every element */
#define CALL_ADD 2u  /* a0 out, a1 pages, a2 and a3 the fp32 inputs */
#define CALL_FAIL 3u /* reports the error a1 */
#define CALL_HANG 4u /* never ends by itself; a1: 1 when it looks at nothing */
#define CALL_SUM 5u  /* a0 out: every element is the sum of the block's words */

#define CALL_A 0
#define CALL_B 1
#define CALL_PATTERN 3 /* the writer's own page */
#define CALL_OUT 16

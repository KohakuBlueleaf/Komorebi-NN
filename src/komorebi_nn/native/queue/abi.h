/* What the host and a card's queue thread share: the list in the X280's local memory,
 * the status block in host memory. Plain C, for both sides. */
#pragma once

#include <stdint.h>

/* Every call has one number, the same on every card, and one entry in every card's
 * list. Numbers and lines wrap at 2^32: only differences are compared. */
#define KNQ_CARDS 32u
#define KNQ_WINDOW 32u /* calls a card looks at together: n is taken after n - 32 */

/* The list, line n at place n % KNQ_LINES. A line has landed when its words 0, 4, 8 and
 * 12 all hold its number; the other 12 are its payload. */
#define KNQ_LINES 2048u /* a power of two; no more calls than this are open */
#define KNQ_LINE_BYTES 64u
/* An entry has a multiple of so many lines and begins at such a number: the driver
 * writes 256 bytes in one go, and what is left over in many. The END has one line. */
#define KNQ_ENTRY_LINES 4u
#define KNQ_LIST_BYTES (KNQ_LINES * KNQ_LINE_BYTES)
#define KNQ_PAYLOAD 12u
#define KNQ_WORD(p) ((p) + (p) / 3u + 1u) /* payload word p's place in its line */

/* Commands go to the cores in the order of their calls: an entry that waits holds up
 * those behind it, a chained one goes at once and its cores wait by themselves. */

/* An entry: one line or more. Payload words of the whole entry, in order. */
#define KNQ_E_KIND 0u   /* KNQ_* kind | KNQ_INDEXED | KNQ_TIMED | lines << 8 */
#define KNQ_E_NUMBER 1u /* the call's number */
/* bit k % 32 for each call k of the 31 before that this one waits for */
#define KNQ_E_AFTER 2u
/* bit c: it waits for those calls, and every call before them, on card c too */
#define KNQ_E_CARDS 3u
#define KNQ_E_HEADER 4u /* the command's hdr: handler | flags << 8 | program << 24 */
#define KNQ_E_GROUP 5u  /* its cores: first | count << 16 */
#define KNQ_E_BLOCK 6u  /* words of its block (0: none), after the arguments */
#define KNQ_E_ARGUMENTS 7u
#define KNQ_E_BODY 18u /* the block's first word: even, for the thread copies pairs */
/* of a chained command, its argument for that: bit d, the card's d-th command before
 * it, which every core must have left before this one reads or writes */
#define KNQ_A_BEFORE 5u
/* The same for one operand that it reads early (Command::early), those alone that this
 * one waits for; bit 0: it is said. A 0 says nothing: then KNQ_A_BEFORE holds. */
#define KNQ_A_EARLY 4u
/* Of a command that may stand anywhere on the grid (Command::wide): the first core of
 * its rectangle, column | row << 8. */
#define KNQ_A_PLACE 2u
#define KNQ_BLOCK_WORDS 256u /* the largest block */
/* A command whose cores wake one another in words of its own: which of so many such
 * words, and the command that had them before has been left by every core. */
#define KNQ_A_FLOW 6u
#define KNQ_FLOWS 8u

/* Kinds. */
/* this card has no part in the call: done here once what it waits for is */
#define KNQ_NOTHING 1u
#define KNQ_COMMAND 2u /* with KM_FLAG_RESULT its result is 0 or the kernel's error */
#define KNQ_END 3u     /* the thread returns once every call before it is done */
/* with KNQ_COMMAND: its cores wait for this card's commands, not the thread */
#define KNQ_CHAINED 0x20u
#define KNQ_INDEXED 0x40u /* with KNQ_COMMAND: it tells an index outside its dim */
#define KNQ_TIMED 0x80u   /* with KNQ_COMMAND: its times are told (KNQ_TIMES) */

/* A card's host channel: the session's own transfers have what is before this (a class
 * added to the live run is written through them), the queue what follows. */
#define KNQ_CHANNEL_AT 1048576u

/* The status page: 4 KiB at KNQ_CHANNEL_AT of the first card's channel, which every
 * card's thread maps. */
/* a 64-bit word: calls up to its low half are done, */
#define KNQ_S_DONE(c) (8u * (c))
/* and call k after that where bit k % 32 of its high half is set */
#define KNQ_S_STATE(c) (512u + 16u * (c)) /* KNQ_STATE_*, then a detail and a word */
#define KNQ_STATUS_BYTES 4096u

/* In a card's host channel: its error records, the calls' times behind them, and the
 * queue's staging to the end. */
#define KNQ_RECORDS_AT (KNQ_CHANNEL_AT + 4096u)
#define KNQ_STAGING_AT (KNQ_CHANNEL_AT + 131072u)

/* A card's error records: call n's is n, what | detail << 8, a word, one more. */
#define KNQ_RECORD(n) ((n) % KNQ_LINES * 16u)
#define KNQ_RECORDS_BYTES (KNQ_LINES * 16u)
#define KNQ_REFUSED 1u  /* the dispatcher refused the command: detail its reason */
#define KNQ_LATE 2u     /* not done by its deadline, given up: detail the event's */
#define KNQ_REPORTED 3u /* the kernel's own error: the word it reported */
#define KNQ_OUTSIDE 4u  /* an index outside its dim: the index, then the dim's size */

/* A timed call's, 0 before: when the thread took its entry, submitted it and had its
 * event, in ticks | 1, and n. They can come after the call is told done. */
#define KNQ_TIMES(n) (KNQ_RECORDS_BYTES + (n) % KNQ_LINES * 16u)
#define KNQ_TICKS_PER_SECOND 50000000u

/* States of a card's thread. */
#define KNQ_STATE_SERVING 1u
#define KNQ_STATE_ENDED 2u  /* after an END, or the run's stop */
#define KNQ_STATE_BROKEN 3u /* it cannot go on: detail KNQ_BROKEN_* */
/* a line or an entry that cannot be: the word its number */
#define KNQ_BROKEN_LIST 1u
#define KNQ_BROKEN_RING 2u  /* the command ring failed: the word its status */
#define KNQ_BROKEN_BLOCK 3u /* the blocks have no bank address: the word its status */
#define KNQ_BROKEN_EVENT 4u /* an event of no call in flight: the word its handle */
#define KNQ_BROKEN_ORDER 5u /* a command came between this queue's: the word a call */

#define KNQ_HANDLER_SERVE 1u /* starts a thread's list, with these arguments: */
/* a0 the list's offset from the thread's argument block
 * a1 a2 the status page's NoC address, a3 the PCIe tile (x | y << 16) */

/* a4 card | commands in flight << 8, a5 the first call's number, a6 the first line's
 * a7 a8 the error records' NoC address (inside 2 MiB), a9 the offset from the thread's
 * argument block of a word that is KNQ_GONE once the host's process is */
#define KNQ_GONE 0x454E4F47u  /* the thread then ends and writes no host memory */
#define KNQ_REGION_BLOCKS 0   /* the thread's region: KNQ_WINDOW blocks first */
#define KNQ_PLACE_BYTES 1088u /* a block's, copied by whole lines, in 64-byte steps */
/* Behind the blocks: the thread's own state and its stack. */
#define KNQ_OWN_AT (KNQ_WINDOW * KNQ_PLACE_BYTES)
#define KNQ_OWN_BYTES 16384u
#define KNQ_REGION_BYTES (KNQ_OWN_AT + KNQ_OWN_BYTES)
/* In the place of an indexed call's block, behind the largest: the size of the dim
 * (0: none was outside) and an index outside it, from any of its cores. */
#define KNQ_OUTSIDE_AT 1024u

/* How the host stores `count` lines of 16 words, the first number `first`: `window` is
 * whatever the function's maker gave with it. All are on their way when it returns. */
typedef void (*KnqStore)(
    void* window, uint32_t first, const uint32_t* words, uint32_t count
);

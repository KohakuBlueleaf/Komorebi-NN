/* The queue's thread on a card's X280: takes the entries of the list (abi.h), gives
 * each to the dispatcher in its turn, and tells the host what is done. */
#include <stdint.h>

#include "../abi.h"
#include "kmx.h"
#include "kmx_layout.h"
#include "noc.h"
#include "rt/x280_hw.h"
#include "x280_address_map.h"

#define STATUS_WINDOW 176u /* two 2 MiB windows kmx leaves free */
#define RECORDS_WINDOW 177u
#define FLIGHT 32u      /* the most commands in flight */
#define IDLE_LOOK 1024u /* idle passes between two looks for a stop */
#define LINE_TICKS (KMX_TICKS_PER_SECOND / 10u) /* an entry's later lines */

typedef struct {
    km_command_t command;
    uint32_t number;
    uint32_t nothing; /* no command: it is done once what it waits for is */
    uint32_t after;   /* the calls of this card it still waits for */
    uint32_t wanted;  /* the calls it waits for on `cards` */
    uint32_t cards;
    uint32_t chained;       /* its cores wait, not this thread */
    uint32_t turn;          /* which of this card's commands it is, from 1 */
    uint32_t indexed;       /* it can tell an index outside its dim */
    uint32_t timed;         /* its times are told */
    uint32_t came, started; /* a timed call's: when it was taken and submitted */
} entry_t;

/* It lies in the card's memory, where the core's cache holds it. The image's own data
 * and stack are in the X280's local memory: 17 ns for every load, not cached. */
typedef struct {
    volatile const uint64_t* list;
    uint8_t* blocks;           /* the region's; their bank address, and a block's bank */
    uint32_t blocks_at, blocks_bank;
    volatile uint8_t* status;  /* the status page, through its window */
    volatile uint8_t* records; /* this card's error records, through theirs */
    uint32_t card, most;       /* this card; commands in flight at most */
    uint32_t line;             /* the next line */
    uint32_t taken;            /* the last call taken */
    uint32_t done;             /* every call up to it is done */
    /* bit n % 32: call n is taken and not done; not started; done, after `done` */
    uint32_t open, waiting, finished;
    uint32_t across; /* of the waiting: no command here, but it waits for other cards */
    uint32_t running;   /* commands in flight */
    uint32_t given;     /* commands given to the dispatcher */
    uint32_t ahead;     /* its number of a command, less the command's turn; ~0: open */
    uint32_t published; /* the state of `done` and `finished` the host has */
    uint32_t ending;
    /* the first `running`: a command in flight, its handle and its call */
    uint32_t handle[FLIGHT], number[FLIGHT];
    entry_t entry[KNQ_WINDOW];
} queue_t;

#define STACK_AT ((sizeof(queue_t) + 63u) / 64u * 64u)
_Static_assert(STACK_AT + 8192u <= KNQ_OWN_BYTES, "room for a stack");

static inline uint32_t bit(uint32_t number) {
    return 1u << (number % KNQ_WINDOW);
}

/* The place of the lowest bit set in `bits` (not 0): the core has no instruction for
 * it. The product's high 5 bits differ for each of the 32 powers of two. */
static inline uint32_t lowest(uint32_t bits) {
    static const uint8_t place[32] = {0,  1,  28, 2,  29, 14, 24, 3,  30, 22, 20,
                                      15, 25, 17, 4,  8,  31, 27, 13, 23, 21, 19,
                                      16, 7,  26, 12, 18, 6,  11, 5,  10, 9};
    return place[(bits & (0u - bits)) * 0x077CB531u >> 27];
}

/* The state's words, after everything published before them. */
static void say(queue_t* queue, uint32_t state, uint32_t detail, uint32_t word) {
    volatile uint32_t* line = (
        (volatile uint32_t*)(queue->status + KNQ_S_STATE(queue->card))
    );
    line[1] = detail;
    line[2] = word;
    x280_fence_ow();
    line[0] = state;
    x280_fence_iorw();
}

static int broken(queue_t* queue, uint32_t detail, uint32_t word) {
    say(queue, KNQ_STATE_BROKEN, detail, word);
    return KMX_BAD;
}

static void publish(queue_t* queue) {
    *(volatile uint64_t*)(
        queue->status + KNQ_S_DONE(queue->card)
    ) = (queue->done | (uint64_t)queue->finished << 32);
    x280_fence_ow();
    queue->published = 1;
}

/* The error record of a call, read back: it is there before the call is done. */
static void record(
    queue_t* queue,
    uint32_t number,
    uint32_t what,
    uint32_t detail,
    uint32_t word,
    uint32_t more
) {
    volatile uint32_t* line = (volatile uint32_t*)(queue->records + KNQ_RECORD(number));
    line[1] = what | detail << 8;
    line[2] = word;
    line[0] = number;
    line[3] = more;
    x280_fence_iorw();
    (void)line[3];
    x280_fence_iorw();
}

/* The error of an indexed call that is done, if one of its cores told an index. */
static void look_outside(queue_t* queue, uint32_t number) {
    const uint32_t at = number % KNQ_WINDOW * KNQ_PLACE_BYTES + KNQ_OUTSIDE_AT;
    kmx_invalidate_at(KNQ_REGION_BLOCKS, at, 8u);
    const uint64_t told = *(volatile uint64_t*)(queue->blocks + at);
    if ((uint32_t)told != 0u) {
        record(queue, number, KNQ_OUTSIDE, 0u, (uint32_t)(told >> 32), (uint32_t)told);
    }
}

/* The times of a call that ends now: | 1, for the host knows a word by its not being 0.
 */
static void tell_times(queue_t* queue, const entry_t* entry) {
    volatile uint64_t* line = (
        (volatile uint64_t*)(queue->records + KNQ_TIMES(entry->number))
    );
    const uint32_t ended = (uint32_t)kmx_time();
    line[0] = (entry->came | 1u) | (uint64_t)(entry->started | 1u) << 32;
    line[1] = (ended | 1u) | (uint64_t)entry->number << 32;
}

/* A call is done: those that wait for it on this card stop waiting. */
static void finish(queue_t* queue, uint32_t number) {
    const uint32_t mine = bit(number);
    queue->open &= ~mine;
    queue->across &= ~mine;
    queue->finished |= mine;
    for (uint32_t left = queue->waiting; left != 0; left &= left - 1u) {
        queue->entry[lowest(left)].after &= ~mine;
    }
    while (queue->finished & bit(queue->done + 1u)) {
        queue->done++;
        queue->finished &= ~bit(queue->done);
    }
    queue->published = 0;
}

/* A line of the list as it is now: one load of 64 bytes, for each costs the same. */
static inline void load_line(volatile const uint64_t* line, uint64_t* to) {
#if defined(__riscv)
    __asm__ volatile(
        ".option push\n.option arch, +v\n"
        "vsetivli zero, 8, e64, m1, ta, ma\n"
        "vle64.v v0, (%0)\n"
        "vse64.v v0, (%1)\n"
        ".option pop\n"
        :
        : "r"(line), "r"(to)
        : "memory", "v0"
    );
#else
    for (uint32_t word = 0; word < 8u; word++) {
        to[word] = line[word];
    }
#endif
}

/* The payload of line `number` as pairs of words, if it has landed: 1, else 0. */
static int line_landed(const queue_t* queue, uint32_t number, uint64_t* pairs) {
    uint64_t loaded[KNQ_LINE_BYTES / 8u] __attribute__((aligned(64)));
    load_line(queue->list + (number % KNQ_LINES) * (KNQ_LINE_BYTES / 8u), loaded);
    const uint64_t* line = loaded;
    for (uint32_t half = 0; half < 2u; half++, line += 4, pairs += 3) {
        /* each 16 bytes: the number, then what came with it */
        const uint64_t first = line[0], second = line[1];
        const uint64_t third = line[2], fourth = line[3];
        if ((uint32_t)first != number || (uint32_t)third != number) {
            return 0;
        }
        pairs[0] = first >> 32 | second << 32;
        pairs[1] = second >> 32 | third >> 32 << 32;
        pairs[2] = fourth;
    }
    return 1;
}

/* The same for a later line of an entry whose first is there: it is on its way. */
static int line_follows(queue_t* queue, uint32_t number, uint64_t* pairs) {
    const uint64_t until = kmx_time() + LINE_TICKS;
    while (!line_landed(queue, number, pairs)) {
        x280_fence_ir();
        if (kmx_time() > until) {
            return broken(queue, KNQ_BROKEN_LIST, number);
        }
    }
    return KMX_OK;
}

/* Payload word `index` of a line's pairs. */
static inline uint32_t word_of(const uint64_t* pairs, uint32_t index) {
    return (uint32_t)(pairs[index / 2u] >> (index % 2u * 32u));
}

/* The entry's block, `count` words from the middle of its second line on, into this
 * call's place of the region and into the command. */
static int take_block(
    queue_t* queue, entry_t* entry, const uint64_t* second, uint32_t count
) {
    const uint32_t offset = (entry->number % KNQ_WINDOW) * KNQ_PLACE_BYTES;
    uint64_t* block = (uint64_t*)(queue->blocks + offset);
    uint32_t copied = KNQ_PAYLOAD - KNQ_E_BODY % KNQ_PAYLOAD;
    for (uint32_t pair = 0; pair < copied / 2u; pair++) {
        block[pair] = second[KNQ_E_BODY % KNQ_PAYLOAD / 2u + pair];
    }
    for (uint32_t line = queue->line + 2u; copied < count; line++) {
        if (line_follows(queue, line, block + copied / 2u) != KMX_OK) {
            return KMX_BAD;
        }
        copied += KNQ_PAYLOAD;
    }
    kmx_flush_at(KNQ_REGION_BLOCKS, offset, 4ull * count);
    if (entry->indexed) {
        block[KNQ_OUTSIDE_AT / 8u] = 0;
        kmx_flush_at(KNQ_REGION_BLOCKS, offset + KNQ_OUTSIDE_AT, 8u);
    }
    entry->command.a7 = queue->blocks_at + offset;
    entry->command.a8 = queue->blocks_bank | 4u * count;
#ifdef KM_FLAG_BLOCK /* a Komorebi that reads a block before the kernel asks for it */
    entry->command.hdr |= KM_FLAG_BLOCK << 8;
#endif
    return KMX_OK;
}

/* The command of an entry whose first line holds `first`. */
static int take_command(queue_t* queue, entry_t* entry, const uint64_t* first) {
    const uint32_t header = word_of(first, KNQ_E_HEADER);
    const uint32_t group = word_of(first, KNQ_E_GROUP);
    const uint32_t count = word_of(first, KNQ_E_BLOCK);
    kmx_command(
        &entry->command, header >> 24, header & 0xFFu, group & 0xFFFFu, group >> 16
    );
    entry->command.hdr |= header & 0xFF00u;
    uint64_t second[KNQ_PAYLOAD / 2u];
    if (line_follows(queue, queue->line + 1u, second) != KMX_OK) {
        return KMX_BAD;
    }
    uint32_t arguments[10];
    for (uint32_t index = 0; index < 10u; index++) {
        const uint32_t payload = KNQ_E_ARGUMENTS + index;
        arguments[index] = (
            word_of(payload < KNQ_PAYLOAD ? first : second, payload % KNQ_PAYLOAD)
        );
    }
    entry->command.a0 = arguments[0];
    entry->command.a1 = arguments[1];
    entry->command.a2 = arguments[2];
    entry->command.a3 = arguments[3];
    entry->command.a4 = arguments[4];
    entry->command.a5 = arguments[5];
    entry->command.a6 = arguments[6];
    entry->command.a7 = arguments[7];
    entry->command.a8 = arguments[8];
    entry->command.a9 = arguments[9];
    if (count == 0u) {
        return KMX_OK;
    }
    return (
        count <= KNQ_BLOCK_WORDS
            ? take_block(queue, entry, second, count)
            : broken(queue, KNQ_BROKEN_LIST, queue->line)
    );
}

/* Takes the next entry if it is there: KMX_OK, KMX_NONE, or KMX_BAD (broken). */
static int take(queue_t* queue) {
    uint64_t first[KNQ_PAYLOAD / 2u];
    if (!line_landed(queue, queue->line, first)) {
        return KMX_NONE;
    }
    const uint32_t kind = word_of(first, KNQ_E_KIND) & 0x1Fu;
    const uint32_t lines = word_of(first, KNQ_E_KIND) >> 8;
    const uint32_t number = word_of(first, KNQ_E_NUMBER);
    if (number != queue->taken + 1u || lines == 0u) {
        return broken(queue, KNQ_BROKEN_LIST, queue->line);
    }
    entry_t* entry = &queue->entry[number % KNQ_WINDOW];
    entry->number = number;
    entry->nothing = kind != KNQ_COMMAND;
    entry->chained = word_of(first, KNQ_E_KIND) & KNQ_CHAINED;
    entry->indexed = word_of(first, KNQ_E_KIND) & KNQ_INDEXED;
    entry->timed = word_of(first, KNQ_E_KIND) & KNQ_TIMED;
    if (entry->timed) {
        entry->came = (uint32_t)kmx_time();
    }
    if (kind == KNQ_COMMAND && take_command(queue, entry, first) != KMX_OK) {
        return KMX_BAD;
    }
    queue->taken = number;
    if (kind == KNQ_END) {
        queue->ending = 1u;
        finish(queue, number);
    } else {
        entry->wanted = word_of(first, KNQ_E_AFTER);
        entry->after = entry->wanted & queue->open;
        entry->cards = word_of(first, KNQ_E_CARDS) & ~(1u << queue->card);
        queue->open |= bit(number);
        queue->waiting |= bit(number);
        if (entry->nothing && (entry->cards || (entry->after & queue->across))) {
            queue->across |= bit(number);
        }
    }
    queue->line += lines;
    return KMX_OK;
}

/* Whether the calls `entry` waits for are done on every card of its mask. */
static int others_done(const queue_t* queue, entry_t* entry) {
    for (uint32_t left = entry->cards; left != 0; left &= left - 1u) {
        const uint32_t card = lowest(left);
        const uint64_t word = (
            *(volatile const uint64_t*)(queue->status + KNQ_S_DONE(card))
        );
        const uint32_t done = (uint32_t)word, finished = (uint32_t)(word >> 32);
        const int32_t open = (int32_t)(entry->number - 1u - done);
        if (open >= (int32_t)KNQ_WINDOW) {
            return 0;
        }
        uint32_t missing = 0;
        for (int32_t back = 1; back <= open; back++) {
            missing |= bit(entry->number - (uint32_t)back);
        }
        if (missing & entry->wanted & ~finished) {
            return 0;
        }
        entry->cards &= ~(1u << card);
    }
    return 1;
}

/* Gives the dispatcher what has its turn, in the calls' order: the cores take commands
 * in the order they were given, and count back from one to those before it. */
static int start(queue_t* queue) {
    const uint32_t last = queue->taken;
    for (uint32_t number = queue->done + 1u; number != last + 1u; number++) {
        /* one call less than the ring has places: where the numbers of the commands go
         * round one place is left out, and a command finds its own taken else */
        if (
            queue->waiting == 0u || queue->running >= queue->most ||
            number - queue->done >= KNQ_WINDOW
        ) {
            return KMX_OK;
        }
        entry_t* entry = &queue->entry[number % KNQ_WINDOW];
        if (!(queue->waiting & bit(number))) {
            continue;
        }
        /* a chained one's cores wait for this card's commands; no core can for another
         * card, nor for a call that waits for one and has no command here */
        const uint32_t held = entry->chained ? queue->across : ~0u;
        const int ready = (entry->after & held) == 0u && others_done(queue, entry);
        if (entry->nothing) { /* no core sees it: it holds up nothing */
            if (ready) {
                queue->waiting &= ~bit(number);
                finish(queue, number);
            }
            continue;
        }
        if (!ready) {
            return KMX_OK;
        }
        if (entry->timed) {
            entry->started = (uint32_t)kmx_time();
        }
        if (queue->running == 0u) { /* the session may have given commands since: all
                                     * before this one are done, however they count */
            queue->ahead = ~0u;
        }
        uint32_t handle = 0;
        const int status = kmx_submit(&entry->command, &handle);
        if (status == KMX_FULL) {
            return KMX_OK;
        }
        if (status != KMX_OK) {
            return broken(queue, KNQ_BROKEN_RING, (uint32_t)status);
        }
        queue->handle[queue->running] = handle;
        queue->number[queue->running] = number;
        queue->waiting &= ~bit(number);
        queue->running++;
        entry->turn = ++queue->given;
    }
    return KMX_OK;
}

/* Whether a command's number (its low bits, of the event) says that it is the `turn`-th
 * that this thread gave: so many are ahead of it as of every other. Where the count of
 * 32 bits goes round the dispatcher leaves 0 out, one more is ahead of those that
 * follow, and some of those before may end after them. */
static int in_turn(queue_t* queue, uint32_t number, uint32_t turn) {
    const uint32_t mask = KM_EVENT_SEQUENCE_MASK, ahead = (number - turn) & mask;
    if (
        queue->ahead == ~0u ||
        (number - 1u < FLIGHT && ahead == ((queue->ahead + 1u) & mask))
    ) {
        queue->ahead = ahead;
    }
    return (
        ahead == queue->ahead ||
        (number > mask - FLIGHT && ahead == ((queue->ahead - 1u) & mask))
    );
}

/* Takes one event if there is one: KMX_OK, KMX_NONE, or KMX_BAD (broken). */
static int event(queue_t* queue) {
    kmx_event got;
    const int status = kmx_poll(&got);
    if (status == KMX_NONE) {
        return KMX_NONE;
    }
    if (status != KMX_OK) {
        return broken(queue, KNQ_BROKEN_RING, (uint32_t)status);
    }
    if (got.kind == KMX_EVENT_WAKE) {
        return KMX_OK;
    }
    uint32_t place = 0;
    while (place < queue->running && queue->handle[place] != got.handle) {
        place++;
    }
    if (place == queue->running) {
        return broken(queue, KNQ_BROKEN_EVENT, got.handle);
    }
    const uint32_t number = queue->number[place];
    queue->running--;
    queue->handle[place] = queue->handle[queue->running];
    queue->number[place] = queue->number[queue->running];
    if (got.kind != KM_EVENT_REJECTED) {
        /* another's command between ours, or one of ours not taken: the distances that
         * the cores go by are wrong */
        const uint32_t turn = queue->entry[number % KNQ_WINDOW].turn;
        const uint32_t low = (
            (got.auxiliary >> KM_EVENT_SEQUENCE_SHIFT) & KM_EVENT_SEQUENCE_MASK
        );
        if (!in_turn(queue, low, turn)) {
            return broken(queue, KNQ_BROKEN_ORDER, number);
        }
    }
    const uint32_t flags = queue->entry[number % KNQ_WINDOW].command.hdr >> 8;
    if (got.kind == KM_EVENT_REJECTED) {
        record(queue, number, KNQ_REFUSED, got.auxiliary, got.ticks, 0u);
    } else if (got.kind != KM_EVENT_DONE) {
        record(queue, number, KNQ_LATE, got.auxiliary, got.ticks, 0u);
    } else if ((flags & KM_FLAG_RESULT) && got.ticks != 0u) {
        record(queue, number, KNQ_REPORTED, 0u, got.ticks, 0u);
    } else if (queue->entry[number % KNQ_WINDOW].indexed) {
        look_outside(queue, number);
    }
    if (queue->entry[number % KNQ_WINDOW].timed) {
        tell_times(queue, &queue->entry[number % KNQ_WINDOW]);
    }
    finish(queue, number);
    return KMX_OK;
}

/* Window `slot` onto host memory at a NoC address of PCIe tile `tile`; 0: refused. */
static volatile uint8_t* host_window(
    uint32_t slot, uint32_t tile, uint32_t low, uint32_t high
) {
    noc_tlb_2m_t programmed;
    volatile uint8_t* window = (
        (volatile uint8_t*)noc_configure_tlb_2m_checked(
            slot,
            tile & 0xFFFFu,
            tile >> 16,
            low | (uint64_t)high << 32,
            NOC_ORDER_POSTED,
            &programmed
        )
    );
    return window != 0 && noc_verify_tlb_2m(slot, &programmed) == 0 ? window : 0;
}

/* The list until its END, the run's stop, the end of the host's process, or what breaks
 * it. */
static uint64_t serve(queue_t* queue, const km_command_t* command) {
    queue->status = (host_window(STATUS_WINDOW, command->a3, command->a1, command->a2));
    queue->records = host_window(RECORDS_WINDOW, command->a3, command->a7, command->a8);
    if (queue->status == 0 || queue->records == 0) {
        return KNQ_STATE_BROKEN;
    }
    queue->list = ((volatile const uint64_t*)((uintptr_t)kmx_args_get() + command->a0));
    queue->card = command->a4 & 0xFFu;
    km_command_t block;
    const int status = kmx_block(&block, KNQ_REGION_BLOCKS, 0u, 4u);
    if (status != KMX_OK) {
        broken(queue, KNQ_BROKEN_BLOCK, (uint32_t)status);
        return KNQ_STATE_BROKEN;
    }
    queue->blocks_at = block.a7;
    queue->blocks_bank = block.a8 - 4u;
    queue->most = command->a4 >> 8;
    if (queue->most > FLIGHT) {
        queue->most = FLIGHT;
    }
    queue->line = command->a6;
    queue->taken = queue->done = command->a5 - 1u;
    queue->open = queue->waiting = queue->across = queue->finished = 0u;
    queue->running = queue->ending = queue->given = 0u;
    queue->ahead = ~0u;
    publish(queue);
    say(queue, KNQ_STATE_SERVING, 0u, 0u);
    const volatile uint32_t*
        gone = ((const volatile uint32_t*)((uintptr_t)kmx_args_get() + command->a9));
    uint32_t idle = 0;
    int going = KMX_OK;
    while (going != KMX_BAD && !(queue->ending && queue->done == queue->taken)) {
        x280_fence_ir();
        if (*gone == KNQ_GONE) { /* no word to the host, and no further command */
            *(volatile uint32_t*)(
                (uintptr_t)kmx_args_get() + KMX_LIM_STOP
            ) = (KMX_STOP_WORD);
            x280_fence_iorw();
            break;
        }
        int moved = event(queue);
        going = moved;
        if (moved == KMX_OK) { /* what waited for it, before the next entry's copy */
            going = start(queue);
        }
        if (
            going != KMX_BAD && !queue->ending &&
            queue->taken - queue->done < KNQ_WINDOW
        ) {
            going = take(queue);
            moved = going == KMX_OK ? KMX_OK : moved;
        }
        if (going != KMX_BAD) {
            going = start(queue);
        }
        if (!queue->published) {
            publish(queue);
        }
        if (moved == KMX_OK) {
            idle = 0;
        } else if (++idle % IDLE_LOOK == 0u) {
            kmx_progress(queue->done);
            if (kmx_stop_requested()) {
                break;
            }
        }
    }
    if (going != KMX_BAD && *gone != KNQ_GONE) {
        say(queue, KNQ_STATE_ENDED, 0u, queue->done);
    }
    x280_fence_iorw();
    noc_clear_tlb_2m(STATUS_WINDOW);
    noc_clear_tlb_2m(RECORDS_WINDOW);
    return going == KMX_BAD ? KNQ_STATE_BROKEN : KNQ_STATE_ENDED;
}

/* serve() with its stack below `top`. */
static uint64_t serve_on(queue_t* queue, const km_command_t* command, uint8_t* top) {
#if defined(__riscv)
    register uint64_t result __asm__("a0") = (uint64_t)(uintptr_t)queue;
    register const km_command_t* second __asm__("a1") = command;
    register uint64_t (*function)(queue_t*, const km_command_t*) __asm__("t0") = serve;
    __asm__ volatile(
        "mv s2, sp\nmv sp, %3\njalr t0\nmv sp, s2\n"
        : "+r"(result), "+r"(second), "+r"(function)
        : "r"(top)
        : "memory", "s2", "ra", "t1", "t2", "t3", "t4", "t5", "t6", "a2", "a3", "a4",
          "a5", "a6", "a7", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
          "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "ft8", "ft9", "ft10",
          "ft11"
    );
    return result;
#else
    (void)top;
    return serve(queue, command);
#endif
}

/* SERVE. No line of the thread's own memory stays in the cache: it would land in what
 * lies there later. */
uint32_t kmx_program(const km_command_t* command) {
    if (kmx_handler(command) != KNQ_HANDLER_SERVE) {
        return 0u;
    }
    uint64_t bytes = 0;
    uint8_t* region = (uint8_t*)kmx_region(KNQ_REGION_BLOCKS, &bytes);
    if (region == 0 || bytes < KNQ_REGION_BYTES) {
        return KNQ_STATE_BROKEN;
    }
    kmx_invalidate_at(KNQ_REGION_BLOCKS, KNQ_OWN_AT, KNQ_OWN_BYTES);
    uint8_t* own = region + KNQ_OWN_AT;
    for (uint32_t at = 0; at < sizeof(queue_t) / 8u; at++) {
        ((volatile uint64_t*)own)[at] = 0u;
    }
    queue_t* queue = (queue_t*)own;
    queue->blocks = region;
    const uint64_t state = serve_on(queue, command, own + KNQ_OWN_BYTES);
    kmx_flush_at(KNQ_REGION_BLOCKS, KNQ_OWN_AT, KNQ_OWN_BYTES);
    return (uint32_t)state;
}

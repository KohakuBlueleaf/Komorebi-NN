/* The queue's thread on a card's X280: takes the entries of the list (abi.h), starts
 * each once the calls it waits for are done, and tells the host what is done. */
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
#define LINE_TICKS (KMX_TICKS_PER_SECOND / 10u)   /* an entry's later lines */
#define BUSY_TICKS (KMX_TICKS_PER_SECOND / 1000u) /* a refused start is tried again */

typedef struct {
    km_command_t command;
    uint32_t number;
    uint32_t nothing; /* no command: it is done once what it waits for is */
    uint32_t after;   /* the calls of this card it still waits for */
    uint32_t wanted;  /* the calls it waits for on `cards` */
    uint32_t cards;
} entry_t;

typedef struct {
    volatile const uint64_t* list;
    volatile uint8_t* status;  /* the status page, through its window */
    volatile uint8_t* records; /* this card's error records, through theirs */
    uint32_t card, most;       /* this card; commands in flight at most */
    uint32_t line;             /* the next line */
    uint32_t taken;            /* the last call taken */
    uint32_t done;             /* every call up to it is done */
    /* bit n % 32: call n is taken and not done; not started; done, after `done` */
    uint32_t open, waiting, finished;
    uint32_t running;   /* commands in flight */
    uint32_t published; /* the state of `done` and `finished` the host has */
    uint32_t ending;
    uint64_t busy_until; /* no start before, after a refusal; 0: none */
    /* the first `running`: a command in flight, its handle and its call */
    uint32_t handle[FLIGHT], number[FLIGHT];
    entry_t entry[KNQ_WINDOW];
} queue_t;

static queue_t g_queue __attribute__((section(".data"))) = {.card = 1};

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
    queue_t* queue, uint32_t number, uint32_t what, uint32_t detail, uint32_t word
) {
    volatile uint32_t* line = (volatile uint32_t*)(queue->records + KNQ_RECORD(number));
    line[1] = what | detail << 8;
    line[2] = word;
    line[0] = number;
    line[3] = number;
    x280_fence_iorw();
    (void)line[3];
    x280_fence_iorw();
}

/* A call is done: those that wait for it on this card stop waiting. */
static void finish(queue_t* queue, uint32_t number) {
    const uint32_t mine = bit(number);
    queue->open &= ~mine;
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

/* Copies line `number` into `words` if it has landed: 1, else 0. */
static int line_landed(const queue_t* queue, uint32_t number, uint32_t* words) {
    volatile const uint64_t*
        line = (queue->list + (number % KNQ_LINES) * (KNQ_LINE_BYTES / 8u));
    if ((uint32_t)line[0] != number) {
        return 0;
    }
    for (uint32_t pair = 0; pair < KNQ_LINE_BYTES / 8u; pair++) {
        const uint64_t both = line[pair];
        words[2u * pair] = (uint32_t)both;
        words[2u * pair + 1u] = (uint32_t)(both >> 32);
    }
    return (
        words[0] == number && words[4] == number && words[8] == number &&
        words[12] == number
    );
}

/* The entry's block, `count` words after the first line's last payload word, into this
 * call's place of the region and into the command. */
static int take_block(
    queue_t* queue, entry_t* entry, const uint32_t* first, uint32_t count
) {
    const uint32_t offset = (entry->number % KNQ_WINDOW) * KNQ_BLOCK_WORDS * 4u;
    uint64_t bytes = 0;
    volatile uint32_t* block = (
        (volatile uint32_t*)((uint8_t*)kmx_region(KNQ_REGION_BLOCKS, &bytes) + offset)
    );
    uint32_t words[16];
    uint32_t payload = KNQ_E_BODY;
    for (uint32_t word = 0; word < 16u; word++) {
        words[word] = first[word];
    }
    uint32_t line = queue->line; /* the line in `words` */
    for (uint32_t word = 0; word < count; word++, payload++) {
        while (payload / KNQ_PAYLOAD != line - queue->line) {
            const uint64_t until = kmx_time() + LINE_TICKS;
            line++;
            while (!line_landed(queue, line, words)) {
                x280_fence_ir();
                if (kmx_time() > until) {
                    return broken(queue, KNQ_BROKEN_LIST, line);
                }
            }
        }
        block[word] = words[KNQ_WORD(payload % KNQ_PAYLOAD)];
    }
    kmx_flush_at(KNQ_REGION_BLOCKS, offset, 4ull * count);
    const int status = (
        kmx_block(&entry->command, KNQ_REGION_BLOCKS, offset, 4u * count)
    );
    return status == KMX_OK ? KMX_OK : broken(queue, KNQ_BROKEN_BLOCK, status);
}

/* The arguments of an entry whose first two lines are `words` and the next. */
static int take_command(queue_t* queue, entry_t* entry, const uint32_t* words) {
    const uint32_t header = words[KNQ_WORD(KNQ_E_HEADER)];
    const uint32_t group = words[KNQ_WORD(KNQ_E_GROUP)];
    const uint32_t count = words[KNQ_WORD(KNQ_E_BLOCK)];
    kmx_command(
        &entry->command, header >> 24, header & 0xFFu, group & 0xFFFFu, group >> 16
    );
    entry->command.hdr |= header & 0xFF00u;
    uint32_t second[16];
    const uint64_t until = kmx_time() + LINE_TICKS;
    while (!line_landed(queue, queue->line + 1u, second)) {
        x280_fence_ir();
        if (kmx_time() > until) {
            return broken(queue, KNQ_BROKEN_LIST, queue->line + 1u);
        }
    }
    uint32_t arguments[10];
    for (uint32_t index = 0; index < 10u; index++) {
        const uint32_t payload = KNQ_E_ARGUMENTS + index;
        arguments[index] = (
            (payload < KNQ_PAYLOAD ? words : second)[KNQ_WORD(payload % KNQ_PAYLOAD)]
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
            ? take_block(queue, entry, words, count)
            : broken(queue, KNQ_BROKEN_LIST, queue->line)
    );
}

/* Takes the next entry if it is there: KMX_OK, KMX_NONE, or KMX_BAD (broken). */
static int take(queue_t* queue) {
    uint32_t words[16];
    if (!line_landed(queue, queue->line, words)) {
        return KMX_NONE;
    }
    const uint32_t kind = words[KNQ_WORD(KNQ_E_KIND)] & 0xFFu;
    const uint32_t lines = words[KNQ_WORD(KNQ_E_KIND)] >> 8;
    const uint32_t number = words[KNQ_WORD(KNQ_E_NUMBER)];
    if (number != queue->taken + 1u || lines == 0u) {
        return broken(queue, KNQ_BROKEN_LIST, queue->line);
    }
    entry_t* entry = &queue->entry[number % KNQ_WINDOW];
    entry->number = number;
    entry->nothing = kind != KNQ_COMMAND;
    if (kind == KNQ_COMMAND && take_command(queue, entry, words) != KMX_OK) {
        return KMX_BAD;
    }
    queue->taken = number;
    if (kind == KNQ_END) {
        queue->ending = 1u;
        finish(queue, number);
    } else {
        entry->wanted = words[KNQ_WORD(KNQ_E_AFTER)];
        entry->after = entry->wanted & queue->open;
        entry->cards = words[KNQ_WORD(KNQ_E_CARDS)] & ~(1u << queue->card);
        queue->open |= bit(number);
        queue->waiting |= bit(number);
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

/* Starts what can start, the oldest first. KMX_BAD: broken. */
static int start(queue_t* queue) {
    if (queue->busy_until != 0u) {
        if (kmx_time() < queue->busy_until) {
            return KMX_OK;
        }
        queue->busy_until = 0u;
    }
    const uint32_t last = queue->taken;
    for (uint32_t number = queue->done + 1u; number != last + 1u; number++) {
        if (queue->waiting == 0u || queue->running >= queue->most) {
            return KMX_OK;
        }
        entry_t* entry = &queue->entry[number % KNQ_WINDOW];
        if (
            !(queue->waiting & bit(number)) || entry->after != 0u ||
            !others_done(queue, entry)
        ) {
            continue;
        }
        if (entry->nothing) {
            queue->waiting &= ~bit(number);
            finish(queue, number);
            continue;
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
    }
    return KMX_OK;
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
        queue->busy_until = 0u;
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
    if (got.kind == KM_EVENT_REJECTED && got.auxiliary == KMX_REJECT_BUSY) {
        queue->waiting |= bit(number);
        queue->busy_until = kmx_time() + BUSY_TICKS;
        return KMX_OK;
    }
    const uint32_t flags = queue->entry[number % KNQ_WINDOW].command.hdr >> 8;
    if (got.kind == KM_EVENT_REJECTED) {
        record(queue, number, KNQ_REFUSED, got.auxiliary, got.ticks);
    } else if (got.kind != KM_EVENT_DONE) {
        record(queue, number, KNQ_LATE, got.auxiliary, got.ticks);
    } else if ((flags & KM_FLAG_RESULT) && got.ticks != 0u) {
        record(queue, number, KNQ_REPORTED, 0u, got.ticks);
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

/* SERVE: the list until its END, the run's stop, or what breaks it. */
static uint32_t serve(const km_command_t* command) {
    queue_t* queue = &g_queue;
    queue->status = (host_window(STATUS_WINDOW, command->a3, command->a1, command->a2));
    queue->records = host_window(RECORDS_WINDOW, command->a3, command->a7, command->a8);
    if (queue->status == 0 || queue->records == 0) {
        return KNQ_STATE_BROKEN;
    }
    queue->list = ((volatile const uint64_t*)((uintptr_t)kmx_args_get() + command->a0));
    queue->card = command->a4 & 0xFFu;
    queue->most = command->a4 >> 8;
    if (queue->most > FLIGHT) {
        queue->most = FLIGHT;
    }
    queue->line = command->a6;
    queue->taken = queue->done = command->a5 - 1u;
    queue->open = queue->waiting = queue->finished = 0u;
    queue->running = queue->ending = 0u;
    queue->busy_until = 0u;
    publish(queue);
    say(queue, KNQ_STATE_SERVING, 0u, 0u);
    uint32_t idle = 0;
    int going = KMX_OK;
    while (going != KMX_BAD && !(queue->ending && queue->done == queue->taken)) {
        x280_fence_ir();
        int moved = event(queue);
        going = moved;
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
    if (going != KMX_BAD) {
        say(queue, KNQ_STATE_ENDED, 0u, queue->done);
    }
    x280_fence_iorw();
    noc_clear_tlb_2m(STATUS_WINDOW);
    noc_clear_tlb_2m(RECORDS_WINDOW);
    return going == KMX_BAD ? KNQ_STATE_BROKEN : KNQ_STATE_ENDED;
}

uint32_t kmx_program(const km_command_t* command) {
    return kmx_handler(command) == KNQ_HANDLER_SERVE ? serve(command) : 0u;
}

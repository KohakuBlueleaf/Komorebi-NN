/* The schedule of an attention: how many cores share a row's keys, how many hand a
 * head's keys round, how many states a core holds of a row. Worked out from the shapes
 * and from what a step, a join and the memory cost. Plain C: the queue's thread, the
 * cores and the host's checks use this one file. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t heads, rows, keys; /* tile rows of one head's queries and keys */
    uint32_t share;             /* heads of queries that a head of keys has */
    uint16_t lines;             /* of cores, each with a run of rows: */
    uint8_t across;             /* cores of a line, each with a part of the keys */
    uint8_t ring;               /* lines that hand one head's keys round, at most */
    uint8_t block_keys;         /* key tiles that a core takes at once, at most, */
    uint8_t block_rows;         /* and rows of a head */
    uint8_t states;             /* of a row on a core, worked in turn */
    uint8_t causal;             /* a row sees no key tile after its own */
} nn_flow;

/* What is dealt, and to how many cores. */
typedef struct {
    uint32_t heads, rows, keys, share;
    uint32_t head, value; /* tiles across: of q and k, of v */
    uint32_t block, held; /* key tiles and rows there is room for, twice */
    uint32_t causal, cores;
} nn_shapes;

/* ns, measured. A step takes up to NN_AT_ONCE key tiles of a row: */
#define NN_AT_ONCE 3u
#define NN_STEP_KEY 317u    /* the slowest unit's time for each of them, */
#define NN_STEP_STATE 280u  /* and for the state */
#define NN_STEP_WHOLE 2370u /* from its begin until its state can be used */
#define NN_HAND 300u        /* a state handed to another core */
#define NN_JOIN 320u        /* a tile of it added */
#define NN_DIVIDE 450u      /* a row divided and packed */

static inline uint32_t nn_up(uint32_t n, uint32_t by) {
    return (n + by - 1u) / by;
}

static inline uint32_t nn_least(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static inline uint32_t nn_most(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

/* The key tiles a row sees any of. */
static inline uint32_t nn_seen(const nn_flow* p, uint32_t row) {
    return p->causal && row < p->keys ? row + 1u : p->keys;
}

/* Pairs of a row and a key tile it sees, in a head's rows before `row`. */
static inline uint32_t nn_pairs_before(const nn_flow* p, uint32_t row) {
    if (!p->causal) {
        return row * p->keys;
    }
    const uint32_t rising = nn_least(row, p->keys);
    return rising * (rising + 1u) / 2u + (row - rising) * p->keys;
}

/* The first row of line `line`, counted through all heads: the lines have equal pairs,
 * but for a row. */
__attribute__((noinline, unused)) static uint32_t nn_first_row(
    const nn_flow* p, uint32_t line
) {
    const uint32_t each = nn_pairs_before(p, p->rows);
    /* heads * each * line / lines, in words of 32 bits: whole heads, then of one */
    const uint32_t lines = p->lines, all = p->heads * line;
    const uint32_t head = all / lines, rest = all - head * lines;
    const uint32_t left = each / lines * rest + each % lines * rest / lines;
    uint32_t low = 0, high = p->rows; /* the first with `left` pairs before it */
    while (low < high) {
        const uint32_t middle = (low + high) / 2u;
        if (nn_pairs_before(p, middle) < left) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return head * p->rows + low;
}

/* How often `keys` key tiles of a core go round a ring of `ring`, a block of each of
 * its cores at a time. */
static inline uint32_t nn_sweeps(const nn_flow* p, uint32_t keys, uint32_t ring) {
    return nn_up(keys, ring * p->block_keys);
}

/* ns for `tiles` bf16 tiles from memory to `readers` cores, both movers reading: 15
 * GB/s a core, and 340 + readers for all, as far as 460. */
static inline uint64_t nn_reading(uint64_t tiles, uint32_t readers) {
    const uint32_t rate = nn_least(nn_least(15u * readers, 340u + readers), 460u);
    return tiles * 2048u / rate;
}

/* ns of a core's work: `rows` rows with `blocks` blocks of `keys` key tiles, `states`
 * of a row in turn. A step whose row has none free waits for it. */
static inline uint64_t nn_work(
    uint32_t rows, uint32_t blocks, uint32_t keys, uint32_t states
) {
    const uint32_t steps = nn_up(keys, NN_AT_ONCE);
    const uint32_t unit = keys * NN_STEP_KEY + steps * NN_STEP_STATE; /* of a row */
    const uint32_t turn = nn_up(NN_STEP_WHOLE, rows * states) * steps;
    return (uint64_t)rows * blocks * nn_most(unit, turn);
}

/* The parts of a schedule's time, ns. */
typedef struct {
    uint64_t work, memory, join, divide;
} nn_times;

static inline uint64_t nn_sum(const nn_times* t) {
    return (t->work > t->memory ? t->work : t->memory) + t->join + t->divide;
}

static inline nn_times nn_time(const nn_shapes* s, const nn_flow* p) {
    const uint32_t all = s->heads * s->rows;
    const uint32_t part = nn_up(s->keys, p->across);
    const uint32_t on = nn_most(1u, p->lines / s->heads * s->share); /* a head's */
    const uint32_t ring = nn_least(nn_least(on, part), p->ring);
    const uint32_t copies = nn_up(on, ring);
    /* of a head of keys: read once by each of its rings, or by each line's head */
    const uint32_t reads = nn_most(s->heads / s->share * copies, p->lines / ring);
    uint32_t rows = nn_up(all, p->lines); /* of the fullest line */
    if (s->causal) { /* as many as have its pairs, all of whose keys are seen */
        const uint64_t pairs = (uint64_t)s->heads * nn_pairs_before(p, s->rows);
        rows = (uint32_t)(pairs / (s->keys * p->lines)) + 1u;
    }
    const uint32_t wide = s->value + 1u;
    nn_times t;
    const uint32_t blocks = ring * nn_sweeps(p, part, ring);
    t.work = nn_work(rows, blocks, nn_up(part, blocks), p->states);
    t.memory = (
        nn_reading(
            ((uint64_t)reads * s->keys + all) * (s->head + s->value), p->lines * p->across
        )
    );
    uint32_t rounds = 0;
    while ((1u << rounds) < p->across) {
        ++rounds;
    }
    /* a row passes through all rounds; many rows meet in them at different cores */
    const uint32_t joined = (
        p->across == 1u
            ? 0u
            : nn_most(rounds, nn_up(rows * (p->across - 1u), p->across))
    );
    t.join = (uint64_t)(joined + (p->states - 1u) * rows) * wide * NN_JOIN;
    t.join += rounds * NN_HAND;
    t.divide = (uint64_t)nn_up(rows, p->across) * NN_DIVIDE;
    return t;
}

/* The schedule that takes least by nn_time; of equal ones, that which reads least. */
static inline nn_flow nn_schedule(const nn_shapes* s) {
    nn_flow p, best;
    p.heads = s->heads;
    p.rows = s->rows;
    p.keys = s->keys;
    p.share = s->share;
    p.causal = (uint8_t)s->causal;
    p.block_keys = (uint8_t)s->block;
    p.block_rows = (uint8_t)s->held;
    best = p;
    uint64_t least = ~0ull, memory = ~0ull;
    const uint32_t all = s->heads * s->rows;
    const uint32_t most = nn_least(nn_least(s->keys, s->cores), 64u);
    for (uint32_t across = 1; across <= most; ++across) {
        if (across > 1u && nn_up(s->keys, across) == nn_up(s->keys, across - 1u)) {
            continue; /* the fullest core has no fewer keys */
        }
        p.across = (uint8_t)across;
        p.lines = (uint16_t)nn_least(s->cores / across, all);
        const uint32_t part = nn_up(s->keys, across);
        const uint32_t on = nn_most(1u, p.lines / s->heads * s->share);
        for (uint32_t ring = 1; ring <= nn_least(on, part); ++ring) {
            p.ring = (uint8_t)ring;
            const uint32_t steps = nn_up(part, NN_AT_ONCE);
            for (uint32_t states = 1; states <= nn_least(steps, 2u); ++states) {
                p.states = (uint8_t)states;
                const nn_times t = nn_time(s, &p);
                const uint64_t sum = nn_sum(&t);
                if (sum < least || (sum == least && t.memory < memory)) {
                    least = sum;
                    memory = t.memory;
                    best = p;
                }
            }
        }
    }
    return best;
}

#ifdef __cplusplus
}
#endif

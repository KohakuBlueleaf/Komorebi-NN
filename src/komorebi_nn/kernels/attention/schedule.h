/* The schedule of an attention: how many cores share a row's keys, how many hand a
 * head's keys round. Worked out from the shapes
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
    uint8_t causal;             /* a row sees no key tile after its own */
} nn_flow;

/* What is dealt, and to how many cores. */
typedef struct {
    uint32_t heads, rows, keys, share;
    uint32_t head, value; /* tiles across: of q and k, of v */
    uint32_t block, held; /* key tiles and rows of a run there may be, at most */
    uint32_t causal, cores;
} nn_shapes;

/* ns of a core's work, fitted to calls alone. A step takes up to NN_AT_ONCE key tiles
 * of a row: */
#define NN_AT_ONCE 3u
#define NN_STEP_STATE 273u  /* its state, */
#define NN_STEP_KEY 316u    /* and each key tile */
#define NN_STEP_WHOLE 2422u /* from its begin until its state can be used */
#define NN_ROW 28u          /* a row's values met in a block of keys */
#define NN_BLOCK 1867u      /* the last of them: nothing else is under way then */
/* From NN_SHORT_KEYS key tiles on, the scores are taken to be small (attend.hpp): */
#define NN_SHORT_KEYS 16u
#define NN_SHORT_STEP 254u  /* a step then has no state, */
#define NN_SHORT_BLOCK 136u /* but each block's keys are looked at first */
#define NN_RUN 624u         /* a run begun, the one before it left */
#define NN_HAND 181u        /* a state handed to another core */
#define NN_JOIN 1208u       /* a tile of it added, */
#define NN_SHORT_JOIN 540u  /* and where it has no v */
#define NN_DIVIDE 541u      /* a tile of results */
#define NN_CAUSAL_END 1300u /* the last key tile of a causal row */
#define NN_PASS 521u        /* a block of keys handed round a ring, */
#define NN_PASS_TILE 31u    /* and each of its tiles */
/* Bytes a ns between memory and a core, both its movers reading, and all cores, where
 * each adds one, at most. */
#define NN_CORE_READS 15u
#define NN_ALL_READ 374u
#define NN_MOST_READ 454u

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

/* What the rows of a head before `row` cost, in pairs: of causal ones each has its last
 * key tile, seen in part, and its results beside them. */
#define NN_CAUSAL_ROW 8u

static inline uint32_t nn_cost_before(const nn_flow* p, uint32_t row) {
    return nn_pairs_before(p, row) + (p->causal ? NN_CAUSAL_ROW * row : 0u);
}

/* The first row of line `line`, counted through all heads: the lines have equal costs,
 * but for a row. */
__attribute__((noinline, unused)) static uint32_t nn_first_row(
    const nn_flow* p, uint32_t line
) {
    const uint32_t each = nn_cost_before(p, p->rows);
    /* heads * each * line / lines, in words of 32 bits: whole heads, then of one */
    const uint32_t lines = p->lines, all = p->heads * line;
    const uint32_t head = all / lines, rest = all - head * lines;
    const uint32_t left = each / lines * rest + each % lines * rest / lines;
    if (!p->causal) {
        return head * p->rows + nn_up(left, p->keys);
    }
    uint32_t low = 0, high = p->rows; /* the first with `left` before it */
    while (low < high) {
        const uint32_t middle = (low + high) / 2u;
        if (nn_cost_before(p, middle) < left) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return head * p->rows + low;
}

typedef struct {
    uint32_t first, count;
} nn_band;

/* A core's part of a schedule: its line's rows, counted through all heads, its own part
 * of a head's keys, and the ring that the first of its rows' keys go round in. The
 * lines whose first rows meet the same keys follow one another, and rings are cut of
 * them. */
typedef struct {
    nn_band rows; /* none: it has no part */
    nn_band keys;
    uint16_t line, at;      /* of its line */
    uint16_t ring, place;   /* cores of the ring, this one's place in it */
    uint16_t before, after; /* the cores there; itself where it is alone */
} nn_seat;

/* It as it lies in the core's L1, one write long: there once `made` is not 0. */
typedef struct {
    nn_seat seat;
    uint32_t spare[8];
    uint32_t made;
} nn_line;

/* Where part `i` of `n` cut in `parts` begins, as `band` cuts. */
static inline uint32_t nn_part(uint32_t n, uint32_t parts, uint32_t i) {
    return n * i / parts;
}

__attribute__((noinline, unused)) static nn_seat nn_seat_of(
    const nn_flow* p, uint32_t core
) {
    nn_seat s = {{0, 0}, {0, 0}, 0, 0, 1, 0, (uint16_t)core, (uint16_t)core};
    if (core >= (uint32_t)p->lines * p->across) {
        return s;
    }
    const uint32_t line = core / p->across, at = core - line * p->across;
    const uint32_t end = nn_first_row(p, line + 1u);
    s.line = (uint16_t)line;
    s.at = (uint16_t)at;
    s.rows.first = nn_first_row(p, line);
    s.rows.count = end - s.rows.first;
    s.keys.first = nn_part(p->keys, p->across, at);
    s.keys.count = nn_part(p->keys, p->across, at + 1u) - s.keys.first;
    if (s.rows.count == 0u || p->ring == 1u) {
        return s;
    }
    /* the rows that meet the same keys as its first, and the lines that begin there */
    const uint32_t each = (uint32_t)p->share * p->rows;
    const uint32_t from = s.rows.first / each * each, to = from + each;
    uint32_t low = line, high = line + 1u;
    for (uint32_t row = s.rows.first; low != 0u; --low) {
        const uint32_t before = nn_first_row(p, low - 1u);
        if (before == row || before < from) {
            break;
        }
        row = before;
    }
    for (uint32_t row = end; high != p->lines && row < to; ++high) {
        const uint32_t next = nn_first_row(p, high + 1u);
        if (next == row) {
            break;
        }
        row = next;
    }
    const uint32_t lines = high - low;
    const uint32_t rings = nn_up(lines, nn_least(s.keys.count, p->ring));
    uint32_t i = 0;
    while (low + nn_part(lines, rings, i + 1u) <= line) {
        ++i;
    }
    const uint32_t first = low + nn_part(lines, rings, i);
    const uint32_t ring = low + nn_part(lines, rings, i + 1u) - first;
    /* mover B hands blocks on by NoC 1, which runs to lower cores: so does the ring */
    const uint32_t last = first + ring - 1u;
    s.ring = (uint16_t)ring;
    s.place = (uint16_t)(last - line);
    s.before = (uint16_t)((line == last ? first : line + 1u) * p->across + at);
    s.after = (uint16_t)((line == first ? last : line - 1u) * p->across + at);
    return s;
}

/* How often `keys` key tiles of a core go round a ring of `ring`, a block of each of
 * its cores at a time. */
static inline uint32_t nn_sweeps(const nn_flow* p, uint32_t keys, uint32_t ring) {
    return nn_up(keys, ring * p->block_keys);
}

/* ns for `tiles` bf16 tiles at `rate` bytes a ns. */
static inline uint64_t nn_moving(uint64_t tiles, uint32_t rate) {
    return tiles * 2048u / rate;
}

/* ns of a core's work: `rows` rows with `keys` key tiles in `blocks` blocks. Two
 * rows take turns, and a step waits for the state of its row's last. */
static inline uint32_t nn_work(
    uint32_t rows, uint32_t keys, uint32_t blocks, int is_short
) {
    const uint32_t steps = nn_up(nn_up(keys, blocks), NN_AT_ONCE); /* of a block */
    const uint32_t each = is_short ? NN_SHORT_STEP : NN_STEP_STATE;
    const uint32_t row = keys * NN_STEP_KEY + blocks * steps * each;
    const uint32_t turn = (
        is_short ? 0u : NN_STEP_WHOLE / nn_least(rows, 2u) * (steps - 1u) * blocks
    );
    return (
        rows * (nn_most(row, turn) + blocks * NN_ROW) +
        blocks * (NN_BLOCK + (is_short ? NN_SHORT_BLOCK : 0u))
    );
}

/* The most lines, up to `lines`, that end where heads end. */
static inline uint32_t nn_even_lines(uint32_t heads, uint32_t lines) {
    if (lines >= heads) {
        return lines - lines % heads;
    }
    while (heads % lines != 0u) {
        --lines;
    }
    return lines;
}

/* ns that a call takes alone, but for what all calls have. So does one that waits for
 * the command before it, as a model's do for their queries: its cores read at the same
 * time. */
static inline uint64_t nn_time(const nn_shapes* s, const nn_flow* p) {
    const uint32_t all = s->heads * s->rows, cores = p->lines * p->across;
    const uint32_t part = nn_up(s->keys, p->across);
    const int is_short = s->keys >= NN_SHORT_KEYS;
    const uint32_t on = nn_most(1u, p->lines / s->heads * s->share); /* a head's */
    const uint32_t copies = nn_up(on, nn_least(part, p->ring));
    const uint32_t ring = nn_up(on, copies);
    /* of a head of keys: read once by each of its rings, or by each line's head */
    const uint32_t reads = nn_most(s->heads / s->share * copies, p->lines / ring);
    uint32_t rows = nn_up(all, p->lines); /* of the fullest line */
    uint32_t whole = rows;                /* as many that see all keys of its core */
    if (s->causal) {
        /* the first line has the most rows, and they see the first of the keys */
        nn_flow core = *p;
        core.keys = (uint16_t)part;
        rows = nn_first_row(p, 1u);
        const uint32_t pairs = (
            rows / s->rows * nn_pairs_before(&core, s->rows) +
            nn_pairs_before(&core, rows % s->rows)
        );
        whole = nn_up(pairs, part);
    }
    const uint32_t blocks = ring * nn_sweeps(p, part, ring);
    /* where lines do not end with heads, the rows of one lie in two of them */
    const uint32_t crosses = rows > 1u && nn_even_lines(s->heads, p->lines) != p->lines;
    const uint32_t runs = nn_up(rows, nn_least(p->block_rows, s->rows)) + crosses;
    const uint32_t held = nn_up(rows, runs);
    uint32_t again = 1; /* a run after another of the same head reads its keys again */
    if (blocks != 1u) {
        again = nn_up(runs * s->rows, nn_most(rows, s->rows));
    }
    uint32_t rounds = 0;
    while ((1u << rounds) < p->across) {
        ++rounds;
    }
    /* a row passes through all rounds; many rows meet in them at different cores */
    const uint32_t joined = (
        p->across == 1u
            ? 0u
            : nn_most(rounds, nn_up(held * (p->across - 1u), p->across))
    );
    const uint32_t join = (
        joined * (s->value + 1u) * (is_short ? NN_SHORT_JOIN : NN_JOIN) +
        rounds * NN_HAND
    );
    const uint32_t divide = nn_up(held, p->across) * s->value * NN_DIVIDE;
    const uint32_t tiles = s->head + s->value;
    const uint32_t passed = ring == 1u ? 0u : blocks - blocks / ring;
    const uint32_t pass = NN_PASS + nn_up(part, blocks) * tiles * NN_PASS_TILE;
    const uint32_t work = (
        nn_work(nn_up(whole, runs), part, blocks, is_short) +
        (s->causal ? held * NN_CAUSAL_END : 0u)
    );
    const uint64_t works = (
        (uint64_t)runs * (NN_RUN + work + passed * pass + join + divide)
    );
    /* every core of a line reads its rows' queries */
    const uint64_t queries = (uint64_t)all * p->across * s->head;
    const uint64_t results = (uint64_t)all * s->value;
    const uint64_t keys = (uint64_t)reads * again * s->keys * tiles;
    const uint32_t most = nn_least(NN_ALL_READ + cores, NN_MOST_READ);
    const uint32_t read = nn_least(NN_CORE_READS * cores, most);
    const uint32_t written = nn_least(NN_CORE_READS * nn_least(cores, all), most);
    /* A run's queries and its first block of keys come before any work, its results
     * leave after it. Between them reading and work go on at once, but for the work on
     * the last block. */
    const uint64_t first = nn_moving(queries / runs, read);
    const uint64_t last = nn_moving(results / runs, written);
    /* Rows first meet a whole block; a core that reads all its blocks asks for two at
     * once, and the first is there when nearly both are. */
    const uint64_t reading = nn_moving(keys, read);
    const uint64_t begin = (
        reading * (ring == 1u ? nn_least(blocks, 2u) : ring) / (blocks * again)
    );
    const uint64_t memory = (
        reading - begin + (first + last) * (runs - 1u) + work / blocks + join + divide
    );
    /* A line's few rows of a second head meet all of its keys: half of that read is
     * under way beside no work. */
    const uint64_t second = (
        crosses ? nn_moving((uint64_t)cores * part * tiles, read) / (2u * ring) : 0u
    );
    return first + begin + (works > memory ? works : memory) + second + last;
}

/* Of all rings and blocks of rows for the lines of `p`: into `best` what takes less
 * than `least`. `part`: the key tiles of its fullest core. */
static inline void nn_deal_rows(
    const nn_shapes* s, nn_flow* p, uint32_t part, nn_flow* best, uint64_t* least
) {
    const uint32_t on = nn_most(1u, p->lines / s->heads * s->share);
    /* a causal line's rows differ in number: those of the first see few keys */
    const uint32_t rows = s->causal ? s->rows : nn_up(s->heads * s->rows, p->lines);
    const uint32_t fewest = nn_up(rows, nn_least(s->held, s->rows)); /* runs */
    for (uint32_t ring = 1; ring <= nn_least(on, part); ++ring) {
        p->ring = (uint8_t)ring;
        for (uint32_t n = fewest; n < fewest + 4u && n <= rows; ++n) {
            p->block_rows = (uint8_t)nn_up(rows, n);
            const uint64_t time = nn_time(s, p);
            if (time < *least) {
                *least = time;
                *best = *p;
            }
        }
    }
}

/* The schedule that takes least by nn_time. */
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
    uint64_t least = ~0ull;
    const uint32_t all = s->heads * s->rows;
    const uint32_t most = nn_least(nn_least(s->keys, s->cores), 64u);
    for (uint32_t across = 1; across <= most; ++across) {
        if (across > 1u && nn_up(s->keys, across) == nn_up(s->keys, across - 1u)) {
            continue; /* the fullest core has no fewer keys */
        }
        p.across = (uint8_t)across;
        const uint32_t part = nn_up(s->keys, across);
        const uint32_t most_lines = nn_least(s->cores / across, all);
        const uint32_t even = nn_even_lines(s->heads, most_lines);
        for (uint32_t lines = most_lines;; lines = even) {
            p.lines = (uint16_t)lines;
            nn_deal_rows(s, &p, part, &best, &least);
            if (lines == even) {
                break;
            }
        }
    }
    return best;
}

#ifdef __cplusplus
}
#endif

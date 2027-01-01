/* The schedule of an attention. A head's rows are cut in pieces, and the pieces of all
 * heads dealt in rounds, one each to the lines of cores; lines that have pieces of one
 * head in a round share its keys. Worked out from the shapes and from what a step, a
 * join and the memory cost. Plain C: the queue's thread, the cores and the host's
 * checks use this one file. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t heads, rows, keys; /* tile rows of one head's queries and keys */
    uint32_t share;             /* heads of queries that a head of keys has */
    uint32_t full;              /* heads cut in `pieces` pieces; those after them */
    uint16_t pieces, others;    /* in `others`, so that the last round is full too */
    uint16_t lines;             /* of cores, each with a piece a round: */
    uint8_t across;             /* cores of a line, each with a part of the keys */
    uint8_t chain;              /* lines that hand a head's keys on, at most */
    uint8_t block_keys;         /* key tiles that a core sums at once, at most, */
    uint8_t first_keys;         /* and those at the beginning of a piece, */
    uint8_t block_rows;         /* and rows of a piece */
    uint8_t causal;             /* a row sees no key tile after its own; */
    uint8_t pairs;              /* a line then runs two pieces, that see few and many */
    uint8_t one_reads; /* a chain's last line reads all its keys, not each some */
    uint8_t none[2];   /* 0: plans of one call are compared byte by byte */
} nn_flow;

/* Of a tree: 64 cores of a line at most. */
#define NN_MOST_ROUNDS 6u

/* What is dealt, and to how many cores. */
typedef struct {
    uint32_t heads, rows, keys, share;
    uint32_t head, value; /* tiles across: of q and k, of v */
    uint32_t block;       /* key tiles there may be at once, at most */
    uint32_t causal, cores;
    /* rows of a piece that fit a core, by the rounds of its line's trees; 0: none do */
    uint8_t held[NN_MOST_ROUNDS + 1];
} nn_shapes;

/* ns of a core's work, fitted to calls whose keys lay there; a block's and a run's as
 * marks of single calls show them. A step takes up to NN_AT_ONCE key tiles of a row: */
#define NN_AT_ONCE 3u
#define NN_STEP_STATE 1177u /* its state, */
#define NN_STEP_KEY 87u     /* each key tile */
#define NN_STEP_HEAD 50u    /* and each tile across of it */
#define NN_STEP_WHOLE 3930u /* from its begin until its state can be used */
#define NN_BLOCK 1800u      /* a block of keys, */
#define NN_BLOCK_STEP 600u  /* a step of it, whose values meet no other rows' steps */
#define NN_BLOCK_ROW 26u    /* a row's values met in it */
#define NN_BLOCK_SUM 31u    /* and each tile of the row's sums */
/* From NN_SHORT_KEYS key tiles on, the scores are taken to be small (attend.hpp): */
#define NN_SHORT_KEYS 16u
#define NN_SHORT_STEP 465u  /* a step then has no state */
#define NN_RUN 1400u        /* a piece begun, the one before it left */
#define NN_SHORT_RUN 1200u  /* and in the short form its queries' norms */
#define NN_HAND 132u        /* a state handed to another core */
#define NN_JOIN 1657u       /* a tile of it added, */
#define NN_SHORT_JOIN 798u  /* and where it has no v */
#define NN_DIVIDE 215u      /* a tile of results */
#define NN_CAUSAL_END 1197u /* the last key tile of a causal row */
#define NN_PASS 1245u       /* a step's keys handed to the next line, */
#define NN_PASS_TILE 39u    /* and each of their tiles */
/* From asking for keys till the first lands, and from a step that is there till the
 * first score: what a run waits whose keys nobody could ask for before. */
#define NN_BETWEEN 2600u
/* Thousandths of its work that a line loses where a round ends within a head: it then
 * hands keys on to other lines each round, and waits for what those wait for. Not where
 * a run has one block of keys: the next one's then come while this one is worked on. */
#define NN_MIXED 160u
#define NN_MIXED_CAUSAL 280u
/* % that reading takes longer where no line hands on: cores then read the same banks at
 * the same time. A chain of n lines has an nth of it. */
#define NN_CROWD 51u
/* Keys are handed on over one NoC, that runs one way round each row of the grid: to the
 * line before a core it is a step, to the one after it the whole round, whose links all
 * such passes of the row share. Bytes a ns of a link, and cores of a row: */
#define NN_RING 63u
#define NN_RING_CORES 12u
/* So where one line reads all keys it is the last. It then makes all norms of a chain
 * that hands them on, ns a step: */
#define NN_NORM 900u
/* and of the time that the memory needs for a block of all those readers a part is lost
 * to each block, for every core across a line, whose passes the reads meet: one in */
#define NN_MEETS 5u
/* Bytes a ns between memory and a core, both its movers reading, one that reads block
 * after block, and all cores, where each adds one, at most. */
#define NN_CORE_READS 15u
#define NN_ONE_READS 26u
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

/* The rounds of the trees of a line of `across` cores. */
static inline uint32_t nn_rounds(uint32_t across) {
    uint32_t rounds = 0;
    while ((1u << rounds) < across) {
        ++rounds;
    }
    return rounds;
}

/* The key tiles a row sees any of. */
static inline uint32_t nn_seen(const nn_flow* p, uint32_t row) {
    return p->causal && row < p->keys ? row + 1u : p->keys;
}

/* Where part `i` of `n` cut in `parts` begins, as `band` cuts. */
static inline uint32_t nn_part(uint32_t n, uint32_t parts, uint32_t i) {
    return n * i / parts;
}

/* What the lines are dealt of a head cut in `pieces`: its pieces, or with `pairs` its
 * first with its last and so on, which have equal work: a line runs one, then the
 * other. */
static inline uint32_t nn_units(const nn_flow* p, uint32_t pieces) {
    return p->pairs ? nn_up(pieces, 2u) : pieces;
}

typedef struct {
    uint32_t first, count;
} nn_band;

/* A run of a line: a piece of a head, and the lines [low, high), this one among them,
 * that hand on that head's keys. The rows of a causal piece lie further on the higher
 * the line, but in the first runs of pairs the lower: those see few keys, which go the
 * long way round (NN_RING). */
typedef struct {
    uint32_t head, first, count; /* rows of the head; count 0: a run without any */
    uint32_t low, high;
} nn_run;

/* Whether run `number` is the first of a pair. */
static inline int nn_falls(const nn_flow* p, uint32_t number) {
    return p->pairs && number % 2u == 0u;
}

/* Run `number` of a line; 0: it has no more. */
__attribute__((noinline, unused)) static int nn_run_of(
    const nn_flow* p, uint32_t line, uint32_t number, nn_run* run
) {
    const uint32_t round = p->pairs ? number / 2u : number;
    const uint32_t cut = p->full * nn_units(p, p->pieces);
    const uint32_t before = round * p->lines; /* units dealt in the rounds before */
    const int late = before + line >= cut;    /* one of the heads cut in `others` */
    const uint32_t from = late ? cut : 0u, pieces = late ? p->others : p->pieces;
    const uint32_t heads = late ? p->heads - p->full : p->full;
    const uint32_t each = nn_units(p, pieces) * p->share; /* of a head of keys */
    const uint32_t unit = before + line - from;
    if (unit * p->share >= heads * each) {
        return 0;
    }
    const uint32_t keys = unit / each, in = unit - keys * each;
    const uint32_t nth = in / p->share; /* the lines of a piece's heads in turn */
    run->head = (late ? p->full : 0u) + keys * p->share + (in - nth * p->share);
    const int second = p->pairs && number % 2u != 0u;
    const uint32_t first = p->pairs ? nn_units(p, pieces) - 1u - nth : nth;
    const uint32_t piece = second ? pieces - 1u - first : first;
    run->first = nn_part(p->rows, pieces, piece);
    run->count = nn_part(p->rows, pieces, piece + 1u) - run->first;
    if (second && piece == first) {
        run->count = 0; /* the head's middle piece was the run before */
    }
    /* the lines that have this head's units in the round, cut in equal chains */
    const uint32_t begin = from + keys * each, end = begin + each;
    const uint32_t low = begin > before ? begin - before : 0u;
    const uint32_t many = nn_least(end - before, p->lines) - low;
    const uint32_t chains = nn_up(many, p->chain);
    uint32_t i = 0;
    while (low + nn_part(many, chains, i + 1u) <= line) {
        ++i;
    }
    run->low = low + nn_part(many, chains, i);
    run->high = low + nn_part(many, chains, i + 1u);
    return 1;
}

/* The runs of a line, those without rows too; the first line has the most. */
static inline uint32_t nn_runs(const nn_flow* p, uint32_t line) {
    const uint32_t units = (
        p->full * nn_units(p, p->pieces) + (p->heads - p->full) * nn_units(p, p->others)
    );
    return nn_up(units - line, p->lines) * (p->pairs ? 2u : 1u);
}

/* A core's place in a schedule: its line, and its part of a head's keys. */
typedef struct {
    nn_band keys; /* none: it has no part */
    uint16_t line, at;
} nn_seat;

__attribute__((unused)) static nn_seat nn_seat_of(const nn_flow* p, uint32_t core) {
    nn_seat s = {{0, 0}, 0, 0};
    const uint32_t line = core / p->across, at = core - line * p->across;
    if (line < p->lines) {
        s.line = (uint16_t)line;
        s.at = (uint16_t)at;
        s.keys.first = nn_part(p->keys, p->across, at);
        s.keys.count = nn_part(p->keys, p->across, at + 1u) - s.keys.first;
    }
    return s;
}

/* Where block `at` of a core's keys begins, */
static inline uint32_t nn_block_from(const nn_flow* p, uint32_t at) {
    return at == 0u ? 0u : p->first_keys + (at - 1u) * p->block_keys;
}

/* and how many there are of `keys` key tiles. */
static inline uint32_t nn_blocks(const nn_flow* p, uint32_t keys) {
    const uint32_t first = nn_least(keys, p->first_keys);
    return keys == 0u ? 0u : 1u + nn_up(keys - first, p->block_keys);
}

/* ns for `tiles` bf16 tiles at `rate` bytes a ns. */
static inline uint64_t nn_moving(uint64_t tiles, uint32_t rate) {
    return tiles * 2048u / rate;
}

/* ns from a run's last keys to the next one's first. */
static inline uint32_t nn_run_begins(const nn_shapes* s) {
    return NN_RUN + (s->keys >= NN_SHORT_KEYS ? NN_SHORT_RUN : 0u);
}

/* ns of one block of `keys` key tiles that `rows` rows see. */
static inline uint32_t nn_block_time(const nn_shapes* s, uint32_t keys, uint32_t rows) {
    const uint32_t steps = nn_up(keys, NN_AT_ONCE);
    const uint32_t each = s->keys >= NN_SHORT_KEYS ? NN_SHORT_STEP : NN_STEP_STATE;
    const uint32_t row = keys * (NN_STEP_KEY + NN_STEP_HEAD * s->head) + steps * each;
    return (
        NN_BLOCK + steps * NN_BLOCK_STEP +
        rows * (row + NN_BLOCK_ROW + NN_BLOCK_SUM * (s->value + 1u))
    );
}

/* ns of the fullest core for a piece of `count` rows from `first` on: `part` key tiles
 * of each row, or as many of them as it sees. */
static inline uint32_t nn_piece_time(
    const nn_shapes* s, const nn_flow* p, uint32_t part, uint32_t first, uint32_t count
) {
    const int is_short = s->keys >= NN_SHORT_KEYS;
    const uint32_t key = NN_STEP_KEY + NN_STEP_HEAD * s->head;
    const uint32_t sums = NN_BLOCK_ROW + NN_BLOCK_SUM * (s->value + 1u);
    const uint32_t each = is_short ? NN_SHORT_STEP : NN_STEP_STATE;
    uint32_t time = 0, most = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t sees = nn_least(nn_seen(p, first + i), part);
        const uint32_t steps = nn_up(sees, NN_AT_ONCE);
        const uint32_t row = sees * key + steps * each;
        /* two rows take turns, and a step waits for the state of its row's last */
        const uint32_t turn = (
            is_short ? 0u : NN_STEP_WHOLE / nn_least(count, 2u) * (steps - 1u)
        );
        time += nn_most(row, turn) + nn_blocks(p, sees) * sums;
        time += p->causal ? NN_CAUSAL_END : 0u;
        most = nn_most(most, sees);
        if (!p->causal) { /* all rows are as this one */
            time *= count;
            break;
        }
    }
    const uint32_t rounds = nn_rounds(p->across);
    /* a row passes through all rounds; many rows meet in them at different cores */
    const uint32_t joined = (
        p->across == 1u
            ? 0u
            : nn_most(rounds, nn_up(count * (p->across - 1u), p->across))
    );
    return (
        nn_run_begins(s) + time + nn_blocks(p, most) * NN_BLOCK +
        nn_up(most, NN_AT_ONCE) * NN_BLOCK_STEP +
        joined * (s->value + 1u) * (is_short ? NN_SHORT_JOIN : NN_JOIN) +
        rounds * NN_HAND + nn_up(count, p->across) * s->value * NN_DIVIDE
    );
}

/* That of the unit with most to do of a head cut in `pieces`. */
static inline uint32_t nn_unit_time(
    const nn_shapes* s, const nn_flow* p, uint32_t part, uint32_t pieces
) {
    if (!p->pairs || pieces == 1u) { /* of a causal head the last */
        const uint32_t held = nn_up(s->rows, pieces);
        return nn_piece_time(s, p, part, p->causal ? s->rows - held : 0u, held);
    }
    uint32_t most = 0;
    for (uint32_t i = 0; i < pieces / 2u; ++i) {
        uint32_t time = 0;
        for (uint32_t second = 0; second < 2u; ++second) {
            const uint32_t piece = second ? pieces - 1u - i : i;
            const uint32_t first = nn_part(s->rows, pieces, piece);
            const uint32_t end = nn_part(s->rows, pieces, piece + 1u);
            time += nn_piece_time(s, p, part, first, end - first);
        }
        most = nn_most(most, time);
    }
    return most;
}

/* ns of work of the fullest line, whatever the chains, and of its last unit. */
typedef struct {
    uint64_t all;
    uint32_t last;
} nn_works;

static inline nn_works nn_works_of(const nn_shapes* s, const nn_flow* p) {
    const uint32_t part = nn_up(s->keys, p->across);
    const uint32_t cut = p->full * nn_units(p, p->pieces);
    const uint32_t left = (p->heads - p->full) * nn_units(p, p->others);
    const uint32_t rounds = nn_up(cut + left, p->lines), whole = cut / p->lines;
    const uint32_t first = nn_unit_time(s, p, part, p->pieces);
    const uint32_t last = left == 0u ? first : nn_unit_time(s, p, part, p->others);
    nn_works works = {(uint64_t)whole * first, last};
    if (rounds != whole) {
        const uint32_t mixed = cut != whole * p->lines ? first : last;
        works.all += nn_most(mixed, last) + (uint64_t)(rounds - whole - 1u) * last;
    }
    /* A line of several pieces does not get the largest each time, but where every
     * round begins with a head's first piece. */
    const uint32_t held = nn_up(s->rows, p->pieces);
    const uint32_t less = rounds * held - nn_up(rounds * s->rows, p->pieces);
    const int same = p->lines % (nn_units(p, p->pieces) * p->share) == 0u;
    if (!p->causal && left == 0u && held > 1u && less != 0u && !same) {
        works.all -= (
            (uint64_t)less * (first - nn_piece_time(s, p, part, 0u, held - 1u))
        );
    }
    return works;
}

/* Key tiles that a run waits for before it begins: a step's, or in the short form a
 * block's, whose norms are looked at. */
static inline uint32_t nn_begins(const nn_shapes* s, const nn_flow* p) {
    const uint32_t part = nn_up(s->keys, p->across);
    return nn_least(part, s->keys >= NN_SHORT_KEYS ? p->first_keys : NN_AT_ONCE);
}

/* ns for a step's keys to pass from one line to the next. */
static inline uint32_t nn_hop(const nn_shapes* s, const nn_flow* p) {
    const uint32_t part = nn_up(s->keys, p->across);
    const uint32_t tiles = nn_least(part, NN_AT_ONCE) * (s->head + s->value);
    return NN_PASS + tiles * NN_PASS_TILE;
}

/* ns that a run waits whose keys nobody could ask for before the one before had ended:
 * they are read, and pass over `hops` lines. */
static inline uint64_t nn_late(const nn_shapes* s, const nn_flow* p, uint32_t hops) {
    const uint32_t tiles = nn_begins(s, p) * (s->head + s->value);
    return NN_BETWEEN + nn_moving(tiles, NN_CORE_READS) + hops * nn_hop(s, p);
}

/* Whether a step's keys go along a chain with their norm: not of a causal head, whose
 * rows see different parts of a step, nor where a core has so few rows that the ones
 * beside would wait for it. */
static inline int nn_hands_norms(const nn_flow* p) {
    return (
        p->keys >= NN_SHORT_KEYS && !p->causal && p->chain > 1u && p->block_rows > 2u
    );
}

/* ns that the passes of a block of `tiles` tiles take on a link of a grid's row, each
 * core in a chain of `chain` lines. Half of them go the long way round where the lines
 * take turns to read, and all in a run that `falls`, whose lines see half a block on
 * the whole. Else a link has those of a line's cores. They take twice their bytes: all
 * begin at about the same time. */
static inline uint64_t nn_round(
    const nn_flow* p, uint32_t tiles, uint32_t chain, int falls
) {
    const uint32_t cores = nn_least((uint32_t)p->lines * p->across, NN_RING_CORES);
    const int far = falls || !(p->causal || p->one_reads);
    const uint32_t passes = far ? cores : 2u * p->across;
    return nn_moving((uint64_t)passes * tiles * (chain - 1u) / chain, NN_RING);
}

/* A line on its way through the blocks of its runs, ns. */
typedef struct {
    uint64_t asked, there, begun, ended; /* of the last block */
    uint64_t idle;                       /* it waited for keys, in all */
} nn_way;

/* Takes a line through a run of `rows` rows that sees `sees` key tiles. A block is
 * asked for once the one before is there and the one before that is done with. It is
 * read by one line of its `chain` a step, beside those of `chains` other chains, and
 * its steps go over `hops` lines, one behind the other: a far line is behind once, not
 * again with each block. Where the lines take turns to read, the next reader waits for
 * the block to pass, and half of the passes go the long way round. The short form then
 * needs all of the block, else a step. */
static inline void nn_go(
    const nn_shapes* s,
    const nn_flow* p,
    nn_way* way,
    uint32_t sees,
    uint32_t rows,
    uint32_t hops,
    uint32_t chain,
    uint32_t chains,
    uint32_t read,
    int falls
) {
    const uint32_t lines = p->causal || p->one_reads ? 1u : chain;
    const uint32_t tiles = s->head + s->value, blocks = nn_blocks(p, sees);
    const int is_short = s->keys >= NN_SHORT_KEYS;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint32_t from = nn_block_from(p, i);
        const uint32_t most = i == 0u ? p->first_keys : p->block_keys;
        const uint32_t keys = nn_least(sees - from, most);
        const uint32_t steps = nn_up(keys, NN_AT_ONCE);
        const uint32_t far = (i == 0u ? hops : p->one_reads ? 0u : nn_least(hops, 1u));
        const uint64_t one = (
            p->one_reads && i != 0u
                ? nn_moving(keys * tiles, NN_ONE_READS)
                : nn_moving(keys * tiles, NN_CORE_READS) / nn_least(steps, lines)
        );
        const uint64_t all = nn_moving((uint64_t)chains * keys * tiles, read);
        const uint64_t reads = nn_most(one, all);
        const uint64_t work = nn_block_time(s, keys, rows);
        const uint64_t ready = (
            way->ended + (i == 0u && way->ended ? nn_run_begins(s) : 0u)
        );
        const uint64_t before = way->ended;
        way->asked = way->there > way->begun ? way->there : way->begun;
        const uint64_t lands = (reads + (far ? (steps + far - 1u) * nn_hop(s, p) : 0u));
        const uint64_t round = nn_round(p, keys * tiles, chain, falls);
        const uint64_t met = (uint64_t)chains * p->across * keys * tiles;
        const uint64_t meets = (
            p->one_reads ? nn_moving(met, NN_ALL_READ) / NN_MEETS : 0u
        );
        way->there = way->asked + nn_most(lands, round);
        const uint64_t first = (
            is_short ? way->there : way->asked + reads + far * nn_hop(s, p)
        );
        way->begun = (ready > first ? ready : first) + meets;
        way->idle += way->begun - ready;
        way->ended = way->begun + work;
        if (i == 2u && blocks > 5u) { /* those between are as this one */
            const uint64_t each = way->ended - before, times = blocks - 4u;
            way->idle += times * (way->begun - ready);
            way->asked += times * each;
            way->there += times * each;
            way->begun += times * each;
            way->ended += times * each;
            i += times;
        }
    }
}

/* ns that a call takes, but for what all calls have. */
static inline uint64_t nn_time(
    const nn_shapes* s, const nn_flow* p, const nn_works* works
) {
    const uint32_t cores = p->lines * p->across, all = s->heads * s->rows;
    const uint32_t part = nn_up(s->keys, p->across);
    const uint32_t units = nn_units(p, p->pieces), rest = nn_units(p, p->others);
    const uint32_t cut = p->full * units, left = (p->heads - p->full) * rest;
    const uint32_t rounds = nn_up(cut + left, p->lines);
    /* the chains, each of which reads its head's keys: a head's units, and one more
     * where a round ends within a head */
    const uint32_t most_on = nn_least(units * s->share, p->lines);
    const uint32_t chain = nn_least(p->chain, most_on);
    uint32_t chains = p->full / s->share * nn_up(units * s->share, chain) + rounds - 1u;
    if (left != 0u) {
        const uint32_t some = nn_least(rest * s->share, p->lines);
        chains += (
            (p->heads - p->full) / s->share *
            nn_up(rest * s->share, nn_least(p->chain, some))
        );
    }
    chains = nn_least(chains, cut + left);
    const uint32_t tiles = s->head + s->value;
    /* Of a causal head's two runs one sees half of the keys at most; without pairs its
     * chains see less and less of them. */
    const uint32_t of_head = nn_up(units * s->share, chain);
    const uint64_t all_keys = (uint64_t)chains * s->keys * tiles;
    const uint64_t keys = (
        !p->causal || p->pieces == 1u
            ? all_keys
            : p->pairs
                ? all_keys * 3u / 2u
                : all_keys * (of_head + 1u) / (2u * of_head)
    );
    const uint32_t most = nn_least(NN_ALL_READ + cores, NN_MOST_READ);
    const uint32_t read = nn_least(NN_CORE_READS * cores, most);
    const uint32_t written = nn_least(NN_CORE_READS * nn_least(cores, all), most);
    const uint32_t runs = nn_runs(p, 0u);
    /* every core of a line reads its rows' queries */
    const uint64_t queries = nn_moving((uint64_t)all * p->across * s->head, read);
    const uint64_t results = nn_moving((uint64_t)all * s->value, written);
    /* The fullest line's way. A pair is two runs, and the line that has the keys of
     * the first last reads those of the second, for which the others then wait: the way
     * along the chain is in both. Of a causal head's pieces alone the fullest reads its
     * keys; else the lines take turns, and keys pass half a chain. Where one line reads
     * all, a far one is as far behind in all rounds. In the first round all chains read
     * at once, and with a reader each in all. */
    const uint32_t at_once = nn_up(p->lines, chain) *
        p->across; /* chains, by columns */
    const uint32_t key_read = (
        p->one_reads
            ? nn_least(
                NN_ONE_READS * at_once, nn_least(NN_ALL_READ + at_once, NN_MOST_READ)
            )
            : read
    );
    const uint32_t rows = nn_up(s->rows, p->pieces);
    const int all_way = p->pairs || p->one_reads;
    const uint32_t hops = all_way ? chain - 1u : p->causal ? 0u : chain / 2u;
    const int two = p->pairs && p->pieces > 1u;
    nn_way way = {0, 0, 0, 0, 0};
    uint64_t waits = 0, idle = 0;
    for (uint32_t i = 0; i < nn_least(rounds, 2u); ++i) {
        const uint32_t chains_now = i == 0u || p->one_reads ? at_once : 0u;
        if (two) {
            nn_go(
                s, p, &way, (part + 1u) / 2u, rows, hops, chain, chains_now, key_read, 1
            );
        }
        const uint32_t far = i != 0u && p->one_reads ? 0u : hops;
        nn_go(s, p, &way, part, rows, far, chain, two ? 0u : chains_now, key_read, 0);
        waits += (way.idle - idle) * (i == 0u ? 1u : rounds - 1u);
        idle = way.idle;
    }
    /* A causal chain ends with the line that reads or with the farthest, which waits
     * for all others and has least to do. */
    if (p->causal && !p->pairs) {
        const uint32_t pieces = p->pieces, far = pieces - nn_least(pieces, chain);
        const uint32_t from = nn_part(s->rows, pieces, far);
        const uint32_t to = nn_part(s->rows, pieces, far + 1u);
        const uint32_t most = nn_part(s->rows, pieces, pieces - 1u);
        const uint64_t ends = nn_piece_time(s, p, part, most, s->rows - most);
        const uint64_t late = (
            (chain - 1u) * nn_hop(s, p) + nn_piece_time(s, p, part, from, to - from)
        );
        waits += late > ends ? late - ends : 0u;
    }
    const uint32_t each = units * s->share;
    const int mixed = (
        chain > 1u && !p->one_reads && rounds > 1u && nn_blocks(p, part) > 1u &&
        (p->lines % each != 0u || (left != 0u && rest != units))
    );
    const uint32_t lost = p->causal ? NN_MIXED_CAUSAL : NN_MIXED;
    const uint64_t spread = (
        mixed ? works->all * lost * (rounds - 1u) / rounds / 1000u : 0u
    );
    /* Work goes on beside the reading of all else, but its last results. */
    const uint64_t first = queries / runs + waits;
    const uint64_t memory = (
        queries + nn_moving(keys, key_read) * (100u + NN_CROWD / chain) / 100u + results
    );
    const uint64_t norms = (
        p->one_reads && nn_hands_norms(p)
            ? (uint64_t)rounds * nn_up(part, NN_AT_ONCE) * NN_NORM
            : 0u
    );
    const uint64_t work = first + works->all + norms + spread + results / runs;
    return work > memory + works->last / 4u ? work : memory + works->last / 4u;
}

/* Of the lengths a chain may have the best for `p`: into `best` where that takes less
 * than `least`. */
static inline void nn_deal_chains(
    const nn_shapes* s, nn_flow* p, nn_flow* best, uint64_t* least
) {
    const uint32_t on = nn_least(nn_units(p, p->others) * s->share, p->lines);
    const nn_works works = nn_works_of(s, p);
    uint32_t last = 0;
    if (works.all >= *least) {
        return;
    }
    for (
        uint32_t chains = 1; last != 1u; chains = nn_least(on, chains * 5u / 4u + 1u)
    ) {
        const uint32_t chain = nn_up(on, chains);
        if (chain == last) {
            continue;
        }
        p->chain = (uint8_t)(last = chain);
        for (uint32_t one = 0; one <= (p->causal || chain == 1u ? 0u : 1u); ++one) {
            p->one_reads = (uint8_t)one;
            const uint64_t time = nn_time(s, p, &works);
            if (time < *least) {
                *least = time;
                *best = *p;
            }
        }
    }
}

/* Of the ways to fill the rounds with heads cut in `pieces`, for `most` lines. */
static inline void nn_deal_lines(
    const nn_shapes* s,
    nn_flow* p,
    uint32_t pieces,
    uint32_t most,
    nn_flow* best,
    uint64_t* least
) {
    const uint32_t units = nn_units(p, pieces), all = s->heads * units;
    const uint32_t lines = nn_least(most, all), rounds = nn_up(all, lines);
    p->pieces = p->others = (uint16_t)pieces;
    p->block_rows = (uint8_t)nn_up(s->rows, pieces);
    p->full = s->heads;
    p->lines = (uint16_t)nn_up(all, rounds); /* no more than the rounds need */
    nn_deal_chains(s, p, best, least);
    p->lines = (uint16_t)lines;
    if (p->lines != nn_up(all, rounds)) {
        nn_deal_chains(s, p, best, least);
    }
    /* the heads that do not fill a round cut finer, that they do */
    const uint32_t full = all / lines * lines / units / s->share * s->share;
    const uint32_t left = s->heads - full;
    if (left == 0u) {
        return;
    }
    uint32_t rest = nn_up(lines, left) * (p->pairs ? 2u : 1u);
    if (rest > s->rows) {
        rest = p->pairs && s->rows > 1u ? s->rows / 2u * 2u : s->rows;
    }
    if (rest > pieces) {
        p->full = full;
        p->others = (uint16_t)rest;
        nn_deal_chains(s, p, best, least);
    }
}

/* Of all pieces and lines, for `p`'s first block and with its pairs or without. */
static inline void nn_deal(
    const nn_shapes* s, nn_flow* p, nn_flow* best, uint64_t* least
) {
    const uint32_t most = nn_least(nn_least(s->keys, s->cores), 1u << NN_MOST_ROUNDS);
    const uint32_t by = p->pairs ? 2u : 1u;
    for (uint32_t across = 1; across <= most; ++across) {
        if (across > 1u && nn_up(s->keys, across) == nn_up(s->keys, across - 1u)) {
            continue; /* the fullest core has no fewer keys */
        }
        p->across = (uint8_t)across;
        const uint32_t lines = s->cores / across;
        uint32_t last = 0;
        const uint32_t fit = s->held[nn_rounds(across)];
        for (uint32_t held = nn_least(fit, s->rows); held > 0u; --held) {
            const uint32_t some = nn_up(s->rows, held);
            const uint32_t pieces = some == 1u ? 1u : nn_up(some, by) * by;
            if (pieces > s->rows || pieces == last) {
                continue; /* an odd head's rows one by one are no equal pairs */
            }
            last = pieces;
            nn_deal_lines(s, p, pieces, lines, best, least);
            /* as many more as its rounds have lines for */
            const uint32_t units = s->heads * nn_units(p, pieces);
            const uint32_t room = nn_up(units, lines) * lines / s->heads * by;
            const uint32_t more = nn_least(room, s->rows) / by * by;
            if (more > pieces && pieces > 1u) {
                nn_deal_lines(s, p, more, lines, best, least);
            }
        }
    }
}

/* The schedule that takes least by nn_time, and into `time` how long; ~0: none fits. */
static inline nn_flow nn_schedule(const nn_shapes* s, uint64_t* time) {
    nn_flow p, best;
    p.heads = s->heads;
    p.rows = s->rows;
    p.keys = s->keys;
    p.share = s->share;
    p.causal = (uint8_t)s->causal;
    p.pairs = p.one_reads = p.none[0] = p.none[1] = 0;
    p.block_keys = p.first_keys = (uint8_t)s->block;
    p.full = s->heads;
    p.pieces = p.others = p.block_rows = 1;
    p.lines = p.across = p.chain = 1;
    best = p;
    *time = ~0ull;
    /* All cores ask for a whole block at once, and the short form looks at all its keys
     * before it works on the first: a piece may begin with a step. */
    const int steps = s->block > NN_AT_ONCE;
    for (int step = 0; step <= steps; ++step) {
        p.first_keys = (uint8_t)(step ? NN_AT_ONCE : s->block);
        p.pairs = 0;
        nn_deal(s, &p, &best, time);
        /* A pair begins with a step: a large first block is waited for in both runs,
         * for nothing is left to do beside it, and no measured pair was better with
         * one. */
        if (s->causal && s->rows > 1u && step == steps) {
            p.pairs = 1;
            nn_deal(s, &p, &best, time);
        }
    }
    return best;
}

#ifdef __cplusplus
}
#endif

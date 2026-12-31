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
} nn_flow;

/* What is dealt, and to how many cores. */
typedef struct {
    uint32_t heads, rows, keys, share;
    uint32_t head, value; /* tiles across: of q and k, of v */
    uint32_t block, held; /* key tiles and rows of a piece there may be, at most */
    uint32_t causal, cores;
} nn_shapes;

/* ns of a core's work, fitted to calls whose keys lay there. A step takes up to
 * NN_AT_ONCE key tiles of a row: */
#define NN_AT_ONCE 3u
#define NN_STEP_STATE 1177u /* its state, */
#define NN_STEP_KEY 87u     /* each key tile */
#define NN_STEP_HEAD 74u    /* and each tile across of it */
#define NN_STEP_WHOLE 3930u /* from its begin until its state can be used */
#define NN_BLOCK 2692u      /* a block of keys, */
#define NN_BLOCK_ROW 26u    /* a row's values met in it */
#define NN_BLOCK_SUM 31u    /* and each tile of the row's sums */
/* From NN_SHORT_KEYS key tiles on, the scores are taken to be small (attend.hpp): */
#define NN_SHORT_KEYS 16u
#define NN_SHORT_STEP 465u  /* a step then has no state */
#define NN_RUN 80u          /* a piece begun, the one before it left */
#define NN_HAND 132u        /* a state handed to another core */
#define NN_JOIN 1657u       /* a tile of it added, */
#define NN_SHORT_JOIN 798u  /* and where it has no v */
#define NN_DIVIDE 215u      /* a tile of results */
#define NN_CAUSAL_END 1197u /* the last key tile of a causal row */
#define NN_PASS 1245u       /* a step's keys handed to the next line, */
#define NN_PASS_TILE 39u    /* and each of their tiles */
#define NN_NEXT 2278u       /* a further step that the short form waits for */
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
 * the line, but in the odd runs of pairs the lower. */
typedef struct {
    uint32_t head, first, count; /* rows of the head; count 0: a run without any */
    uint32_t low, high;
} nn_run;

/* Whether run `number` is the second of a pair. */
static inline int nn_falls(const nn_flow* p, uint32_t number) {
    return p->pairs && number % 2u != 0u;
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
    const int second = nn_falls(p, number);
    const uint32_t piece = second ? pieces - 1u - nth : nth;
    run->first = nn_part(p->rows, pieces, piece);
    run->count = nn_part(p->rows, pieces, piece + 1u) - run->first;
    if (second && piece == nth) {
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
    uint32_t rounds = 0;
    while ((1u << rounds) < p->across) {
        ++rounds;
    }
    /* a row passes through all rounds; many rows meet in them at different cores */
    const uint32_t joined = (
        p->across == 1u
            ? 0u
            : nn_most(rounds, nn_up(count * (p->across - 1u), p->across))
    );
    return (
        NN_RUN + time + nn_blocks(p, most) * NN_BLOCK +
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
    /* Before any work come a run's queries and the keys it begins with. */
    const uint32_t begins = nn_begins(s, p);
    const uint32_t steps = nn_up(begins, NN_AT_ONCE);
    const uint32_t at_once = nn_up(p->lines, chain); /* chains */
    const uint64_t begin = (
        nn_most(
            nn_moving((uint64_t)at_once * p->across * begins * tiles, read),
            nn_moving(begins * tiles, NN_CORE_READS) /
                (p->causal ? 1u : nn_least(steps, chain))
        )
    );
    /* They pass half a chain from the core that read them. Of a causal chain the line
     * with most work reads them, and it ends when that one does or the farthest, which
     * waits for all others and has least to do. */
    const uint64_t hop = nn_hop(s, p);
    uint64_t pass = p->pairs ? 0u : (uint64_t)(chain / 2u) * hop;
    if (p->causal && !p->pairs) {
        const uint32_t pieces = p->pieces, far = pieces - nn_least(pieces, chain);
        const uint32_t from = nn_part(s->rows, pieces, far);
        const uint32_t to = nn_part(s->rows, pieces, far + 1u);
        const uint32_t most = nn_part(s->rows, pieces, pieces - 1u);
        const uint64_t ends = nn_piece_time(s, p, part, most, s->rows - most);
        pass = (chain - 1u) * hop + nn_piece_time(s, p, part, from, to - from);
        pass = pass > ends ? pass - ends : 0u;
    }
    /* The second run of a pair sees keys that the first does not. They are asked for
     * once the first has ended, and pass from the line that reads them. */
    const uint64_t between = (
        p->pairs && nn_blocks(p, part) > 1u
            ? (uint64_t)rounds * nn_late(s, p, chain - 1u)
            : 0u
    );
    /* The short form waits for all steps of its first block, and soon for those of the
     * second; a causal chain's come from one line, faster than they are used. */
    const uint32_t second = (
        nn_least(part - nn_least(part, p->first_keys), p->block_keys)
    );
    const uint64_t next = (
        s->keys >= NN_SHORT_KEYS && !p->causal
            ? (uint64_t)(steps - 1u + second / NN_AT_ONCE) * NN_NEXT
            : 0u
    );
    const uint32_t each = units * s->share;
    const int mixed = (
        chain > 1u && rounds > 1u && nn_blocks(p, part) > 1u &&
        (p->lines % each != 0u || (left != 0u && rest != units))
    );
    const uint32_t lost = p->causal ? NN_MIXED_CAUSAL : NN_MIXED;
    const uint64_t spread = (
        mixed ? works->all * lost * (rounds - 1u) / rounds / 1000u : 0u
    );
    /* Work goes on beside the reading of all else, but its last results. */
    const uint64_t first = queries / runs + begin + pass + next;
    const uint64_t memory = (
        queries + nn_moving(keys, read) * (100u + NN_CROWD / chain) / 100u + results
    );
    const uint64_t work = first + works->all + between + spread + results / runs;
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
    for (uint32_t chains = 1; chains <= on; chains += nn_up(chains, 4u)) {
        const uint32_t chain = nn_up(on, chains);
        if (chain == last) {
            continue;
        }
        p->chain = (uint8_t)(last = chain);
        const uint64_t time = nn_time(s, p, &works);
        if (time < *least) {
            *least = time;
            *best = *p;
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
    const uint32_t most = nn_least(nn_least(s->keys, s->cores), 64u);
    const uint32_t by = p->pairs ? 2u : 1u;
    for (uint32_t across = 1; across <= most; ++across) {
        if (across > 1u && nn_up(s->keys, across) == nn_up(s->keys, across - 1u)) {
            continue; /* the fullest core has no fewer keys */
        }
        p->across = (uint8_t)across;
        const uint32_t lines = s->cores / across;
        uint32_t last = 0;
        for (uint32_t held = nn_least(s->held, s->rows); held > 0u; --held) {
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

/* The schedule that takes least by nn_time, and into `time` how long. */
static inline nn_flow nn_schedule(const nn_shapes* s, uint64_t* time) {
    nn_flow p, best;
    p.heads = s->heads;
    p.rows = s->rows;
    p.keys = s->keys;
    p.share = s->share;
    p.causal = (uint8_t)s->causal;
    p.pairs = 0;
    p.block_keys = p.first_keys = (uint8_t)s->block;
    p.full = s->heads;
    p.pieces = p.others = (uint16_t)nn_up(s->rows, nn_least(s->held, s->rows));
    p.block_rows = (uint8_t)nn_up(s->rows, p.pieces);
    p.lines = p.across = p.chain = 1;
    best = p;
    *time = ~0ull;
    /* The short form looks at all keys of a block before it works on the first: a piece
     * may begin with a step. */
    const int steps = s->keys >= NN_SHORT_KEYS && s->block > NN_AT_ONCE;
    for (int step = 0; step <= steps; ++step) {
        p.first_keys = (uint8_t)(step ? NN_AT_ONCE : s->block);
        p.pairs = 0;
        nn_deal(s, &p, &best, time);
        if (s->causal && s->rows > 1u) {
            p.pairs = 1;
            nn_deal(s, &p, &best, time);
        }
    }
    return best;
}

#ifdef __cplusplus
}
#endif

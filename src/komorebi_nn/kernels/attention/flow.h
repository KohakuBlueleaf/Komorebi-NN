// How an attention is dealt to its cores, and whom each of them wakes. A line of cores
// has a run of rows of queries, counted through all heads, and each core of it a part
// of their head's keys. The lines that begin on one head hand its keys round in rings;
// the cores of a line join their rows' states up trees, row i's ending at core i.
#pragma once

#include <stdint.h>

#include "../contract/product.h"

namespace nn {

    struct Flow {
        uint32_t heads, rows, keys;  // tile rows of one head's queries and keys
        uint16_t lines, across;      // cores: lines * across
        uint8_t ring;                // lines of a ring, at most
        uint8_t causal;              // a row sees no key tile after its own

        uint32_t seen(uint32_t row) const {
            return causal && row < keys ? row + 1 : keys;
        }

        // Pairs of a row and a key it sees, in a head's rows before `row`.
        uint32_t pairs_before(uint32_t row) const {
            if (!causal) {
                return row * keys;
            }
            const uint32_t rising = row < keys ? row : keys;
            return rising * (rising + 1) / 2 + (row - rising) * keys;
        }

        // The first row of line `line`: the lines have equal pairs, but for a row.
        uint32_t first_row(uint32_t line) const {
            const uint32_t head_pairs = pairs_before(rows);
            const uint64_t pairs = uint64_t(heads) * head_pairs * line / lines;
            const uint32_t head = pairs / head_pairs;
            const uint32_t left = pairs % head_pairs;
            uint32_t low = 0, high = rows;  // the first with `left` pairs before it
            while (low < high) {
                const uint32_t middle = (low + high) / 2;
                if (pairs_before(middle) < left) {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            return head * rows + low;
        }
    };

    // A core's rows of one head, and the ring its part of the head's keys goes round
    // in.
    struct FlowRun {
        uint32_t head, first, count;  // tile rows of the head
        uint32_t ring, place;         // cores of the ring, this one's place in it
        uint32_t before, after;       // the cores there; itself where it is alone
    };

    struct FlowSeat {
        bool in;
        uint32_t line, at;  // of its line
        Band rows;          // of all heads'
        Band keys;          // its part of a head's

        FlowSeat(const Flow& p, uint32_t core) :
            in(core < uint32_t(p.lines) * p.across),
            line(core / p.across),
            at(core % p.across),
            rows{0, 0},
            keys{0, 0} {
            if (in) {
                rows.first = p.first_row(line);
                rows.count = p.first_row(line + 1) - rows.first;
                in = rows.count != 0;
                keys = band(p.keys, p.across, at);
            }
        }
    };

    // The runs of a core, one after the other; all cores of its line have the same.
    class FlowRuns {
    public:
        FlowRun run{};

        FlowRuns(const Flow& p, const FlowSeat& here) :
            p_(p), here_(here), next_(here.rows.first) {
        }

        bool next() {
            const uint32_t end = here_.rows.first + here_.rows.count;
            if (next_ == end) {
                return false;
            }
            const uint32_t core = here_.line * p_.across + here_.at;
            const uint32_t head = next_ / p_.rows, row = next_ - head * p_.rows;
            const uint32_t left = p_.rows - row, mine = end - next_;
            run = {head, row, left < mine ? left : mine, 1, 0, core, core};
            // later runs read their keys themselves: no ring waits for a core that is
            // busy with another head
            if (next_ == here_.rows.first) {
                join_ring(head);
            }
            next_ += run.count;
            return true;
        }

    private:
        // The lines whose first row is of `head` follow one another.
        void join_ring(uint32_t head) {
            uint32_t low = here_.line, high = here_.line + 1;
            while (low != 0 && begins(low - 1, head)) {
                --low;
            }
            while (high != p_.lines && begins(high, head)) {
                ++high;
            }
            const uint32_t lines = high - low, keys = here_.keys.count;
            const uint32_t most = keys < p_.ring ? keys : p_.ring;
            const uint32_t rings = (lines + most - 1) / most;
            for (uint32_t i = 0; i < rings; ++i) {
                const Band some = band(lines, rings, i);
                const uint32_t first = low + some.first;
                if (here_.line - first < some.count) {
                    const uint32_t place = here_.line - first;
                    run.ring = some.count;
                    run.place = place;
                    run.before = (
                        (first + (place + some.count - 1) % some.count) * p_.across +
                        here_.at
                    );
                    run.after = (
                        (first + (place + 1) % some.count) * p_.across + here_.at
                    );
                }
            }
        }

        bool begins(uint32_t line, uint32_t head) const {
            const uint32_t first = p_.first_row(line);
            return first / p_.rows == head && first != p_.first_row(line + 1);
        }

        const Flow& p_;
        const FlowSeat& here_;
        uint32_t next_;
    };

    // The keys a core works at step `step` of a run: its own, then those handed on.
    inline Band flow_block(const FlowSeat& here, const FlowRun& run, uint32_t step) {
        const uint32_t from = (run.place + run.ring - step) % run.ring;
        const Band part = band(here.keys.count, run.ring, from);
        return {here.keys.first + part.first, part.count};
    }

    // The trees of a line's rows. In round t a core has one it hands states to, 2^t
    // before it, and one it takes them from, 2^t after it, whatever the row.
    struct FlowTree {
        uint32_t across, at;

        uint32_t rounds() const {
            uint32_t n = 0;
            while ((1u << n) < across) {
                ++n;
            }
            return n;
        }

        // This core's place in the tree of row `row` of a run.
        uint32_t place(uint32_t row) const {
            return (at + across - row % across) % across;
        }

        bool ends(uint32_t row) const {
            return place(row) == 0;
        }

        bool gives(uint32_t row, uint32_t round) const {
            return (place(row) & ((2u << round) - 1)) == 1u << round;
        }

        bool takes(uint32_t row, uint32_t round) const {
            const uint32_t mine = place(row);
            return (mine & ((2u << round) - 1)) == 0 && mine + (1u << round) < across;
        }

        uint32_t to(uint32_t round) const {
            return (at + across - (1u << round)) % across;
        }

        uint32_t from(uint32_t round) const {
            return (at + (1u << round)) % across;
        }
    };

}  // namespace nn

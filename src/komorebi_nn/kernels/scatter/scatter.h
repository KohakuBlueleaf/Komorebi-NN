// A scatter: each update goes to the core that owns its place in the target, is added
// there, and the target's page is written once. A sender makes blocks of the index into
// entries sorted by owner; an owner takes its part of every block in the blocks' order,
// so the updates of a place are applied in the order of the index.
#pragma once

#include <stdint.h>

#include "../common/nn_abi.h"

namespace nn {

    enum ScatterOp : uint8_t { kPut, kSum, kProduct, kLargest, kSmallest };

    // Where an update's elements lie in the target.
    enum ScatterPlace : uint8_t {
        kAtElement,  // one element of dense rows
        kAtColumn,   // one element in tiles, along the last dim
        kAtPlace,    // one element, along a dim with others after it (PlaceSteps)
        kAtRun,      // `run` elements side by side in dense rows
        kAtRow       // a row of a matrix in tiles
    };

    inline bool is_element(uint8_t place) {
        return place <= kAtPlace;
    }

    // kAtPlace: where an update lies among the target's elements as they are stored. A
    // line's updates come `after` by `after`, the elements behind the dim at one step.
    struct PlaceSteps {
        uint32_t after, across;  // across: the target's last size
        uint32_t line;           // elements from a line to the next,
        uint32_t step;  // from x to x + 1, or by_rows: from a tile row to the next
        uint8_t tiles, by_rows;
        uint8_t pad[2];

        // The place of entry i of line l where x is 0.
        uint32_t first(uint32_t l, uint32_t i, uint32_t wide, uint32_t height) const {
            const uint32_t n = i / after, q = i - n * after;
            if (tiles == 0) {
                return l * line + q;
            }
            const uint32_t rows = q / across, c = q - rows * across;
            const uint32_t matrix = rows / height, r = rows - matrix * height;
            const uint32_t page = (
                (matrix * ((height + 31) / 32) + (r >> 5)) * wide + (c >> 5)
            );
            return (
                l * line + page * kPageItems +
                ((r & 16) << 5 | (r & 15) << 4 | (c & 16) << 4 | (c & 15))
            );
        }

        // How far x is from 0.
        uint32_t along(uint32_t x) const {
            return (
                by_rows == 0
                    ? x * step
                    : (x >> 5) * step + ((x & 16) << 5 | (x & 15) << 4)
            );
        }

        // The updates from entry i on whose places follow one another.
        uint32_t run(uint32_t i) const {
            const uint32_t q = i % after;
            if (tiles == 0) {
                return after - q;
            }
            const uint32_t c = q % across, face = 16 - c % 16;
            return face < across - c ? face : across - c;
        }
    };

    // The block. Update u = l per + i of line l is at place x = index[u] (or [i]) of
    // the line's `size` places; its elements are the source's from u run on. It is cut
    // into `parts` units of at most 1024 elements (of a row of tiles: its sections, of
    // 32 tiles or fewer; a short run of dense rows is `run` units of one element).
    //
    // The target is cut into groups that are read and written together: a page, or for
    // kAtRow the tiles of a section. Group first_group + g belongs to owner g % owners,
    // where it is number g / owners.
    struct Scatter {
        uint32_t target, index, source;      // bank addresses
        uint32_t index_first, source_first;  // the first elements; both dense
        uint32_t lines, per, size, run;
        uint32_t wide;    // tiles of a tile row
        uint32_t height;  // rows of a matrix of tiles
        uint32_t units, parts;
        uint32_t piece;          // the elements of a unit of a row, but of the last
        uint32_t block, blocks;  // units of a block: block b is sender b % senders'
        uint32_t senders, owners;
        uint32_t first_group, groups;  // of this command
        uint32_t window;   // pages of the index, and of a source, a sender holds
        uint32_t at_read;  // the arena: a sender's pages, keys, values and notices,
        uint32_t at_outbox, outbox_bytes;      // its two blocks to be taken,
        uint32_t at_store, store;              // an owner's entries and their links,
        uint32_t at_buckets, buckets;          // its groups' chains,
        uint32_t at_partials, partials;        // sums that have come,
        uint32_t partial_bytes;                // each of so many bytes,
        uint32_t at_slots, slots, slot_bytes;  // groups of the target being changed,
        uint32_t acc_at;                       // of a slot of rows: their sums
        uint32_t at_rows, rows_bytes;          // and rows of the source
        uint32_t at_hot, sums_at;  // a sender's area to sum hot rows, and where in a
                                   // block's place their sums lie
        uint8_t type, op, place;
        uint8_t shared;    // one index for every line
        uint8_t constant;  // the source is one element
        uint8_t pieces;    // entries a unit becomes at most
        uint8_t hot;       // senders sum so many rows (sections of one), those that
                           // most of a block's units reach
        uint8_t resident;  // an owner's groups stay in its slots until the end
        PlaceSteps steps;
    };

    // An update, or the piece of one that lies in a group, or the sum of a sender's
    // updates of a row (`key` with kSummed: `word` is where the sum lies, in the
    // sender's place of the block, then in the owner's L1). `key` is the owner's group
    // << 10 | the place in it. `word`: an element's value in 32 bits, a run's first
    // element of the source. An owner rewrites a run's key as elements << 10 | place
    // and its word as the run's address in L1.
    struct Entry {
        uint32_t key;
        uint32_t word;
    };

    // What a sender writes to every owner when a block is sorted, and an owner to the
    // sender when it has taken its part: 16 bytes, one write.
    struct Notice {
        uint32_t sequence;  // the command's
        uint32_t block;     // its number + 1
        uint32_t start;     // the owner's first entry in the block, or the first group
        uint32_t count;     // entries | sums of rows among them << 20, or kSummed |
                            // groups
    };

    struct Bucket {
        uint16_t head, tail, count, pad;
    };

    // What pack is told to do: the entries of a group applied to its pages in a slot.
    struct ApplyJob {
        uint32_t slot, entry, count;
        uint32_t rows;   // the rows of a slot of tiles that have entries
        uint32_t flags;  // kJobFirst: the pages are as they were read; kJobLast:
                         // written next
        uint32_t cols;   // of a slot of tiles: the elements of a row
        uint32_t group, few;
        uint32_t lines[2];       // of a page read in lines: which
        uint32_t widen, narrow;  // the rows of tiles to widen first, to narrow after
    };

    // Pack sums a sender's block over `groups` pages from `first` on into `out`.
    struct CombineJob {
        uint32_t rows;  // 0
        uint32_t keys, values, count, first, groups, out;
        uint32_t pad;
    };

    // Pack adds rows into sums: of the source for a sender, the first `fresh` of the
    // sums begun; `wide`: of sums that have come, for an owner.
    constexpr uint32_t kRowsAtOnce = 32;

    struct RowSumJob {
        uint32_t rows;  // 1
        uint32_t count, fresh, sums, stride, wide;

        struct {
            uint32_t from, slot, length;
        } row[kRowsAtOnce];
    };

    constexpr uint32_t kJobFirst = 1, kJobLast = 2;
    constexpr uint32_t kSummed = 0x80000000u;  // an entry's key, a notice's count
    constexpr uint32_t kMostCores = 128;
    constexpr uint32_t kBlocksHeld = 2;    // of a sender
    constexpr uint32_t kMostBlock = 4096;  // units
    constexpr uint32_t kMostWindow = 5;    // pages
    constexpr uint32_t kMostJobs = 64;
    constexpr uint32_t kHotRows = 8;   // rows a block is summed into, and the most
    constexpr uint32_t kMostHot = 64;  // where sections of a row count as rows
    constexpr uint32_t kHotCount = 4;  // units of a row, to be worth summing
    constexpr uint32_t kHotTable = 256;
    constexpr uint32_t kShortRun = 8;            // a dense run goes element by element
    constexpr uint32_t kStageBytes = 16384;      // rows of the source a sender sums
    constexpr uint32_t kPieceBytes = 32768;      // rows of a group read at once
    constexpr uint32_t kRunsToBegin = 64;        // entries with which an owner whose
    constexpr uint32_t kElementsToBegin = 1024;  // groups stay begins to add
    constexpr uint32_t kBlocksAtOnce = 8;        // blocks an owner takes in at once
    constexpr uint32_t kMostSpan = 8;            // groups a block is summed over
    constexpr uint32_t kSumsAPage = 128;  // entries a group at least, to be summed
    constexpr uint32_t kPartials = 24;    // sums an owner holds, 32 at most
    constexpr uint32_t kNoEntry = 0xFFFFFFFFu;  // the key of one merged away
    constexpr uint32_t kFewLines = 8;           // entries a page read by its lines has
    constexpr uint32_t kFewRows = 2;          // rows a group of tiles read by lines has
    constexpr uint32_t kPartialBytes = 4096;  // 1024 sums of 32 bits

    // Words other cores write: the notices of each sender's two blocks, then the
    // owners' answers. A command's notices carry its sequence number.
    constexpr uint32_t kNoticeBytes = kMostCores * kBlocksHeld * sizeof(Notice);
    constexpr uint32_t kTakenAt = kNoticeBytes;
    constexpr uint32_t kMailBytes = 2 * kNoticeBytes;

    // The arena's fixed places.
    constexpr uint32_t kJobsAt = 512;
    constexpr uint32_t kCombineAt = kJobsAt + (kMostJobs + 2) * sizeof(ApplyJob);
    constexpr uint32_t kTakenWordsAt = kCombineAt + 64;  // kBlocksAtOnce of them
    constexpr uint32_t kMergeAt = kTakenWordsAt + kBlocksAtOnce * sizeof(Notice);
    constexpr uint32_t kSumsAt = kMergeAt + 448;  // an owner's sums: keys, places
    constexpr uint32_t kReadAt = 4608;
    // A token for pack: a job's address, with these.
    constexpr uint32_t kSumJob = 1, kForOwner = 2;

    static_assert(sizeof(Entry) == 8 && sizeof(Notice) == 16 && sizeof(Bucket) == 8);
    static_assert(sizeof(ApplyJob) == 48 && sizeof(CombineJob) == 32);
    static_assert(
        sizeof(RowSumJob) <= kSumsAt - kMergeAt && kSumsAt + kPartials * 8 <= kReadAt
    );
    static_assert(
        sizeof(Scatter) <= 256 &&
        kTakenWordsAt + kBlocksAtOnce * sizeof(Notice) <= kReadAt
    );

}  // namespace nn

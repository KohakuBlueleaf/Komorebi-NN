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
        kAtRun,      // `run` elements side by side in dense rows
        kAtRow       // a row of a matrix in tiles
    };

    // The block. Update u = l per + i of line l is at place x = index[u] (or [i]) of
    // the line's `size` places; its elements are the source's from u run on. It is cut
    // into `parts` units of at most 1024 elements (of a row of tiles: its sections).
    //
    // The target is cut into groups that are read and written together: a page, or for
    // kAtRow 32 tiles side by side. Group first_group + g belongs to owner g % owners,
    // where it is number g / owners.
    struct Scatter {
        uint32_t target, index, source;      // bank addresses
        uint32_t index_first, source_first;  // the first elements; both dense
        uint32_t lines, per, size, run;
        uint32_t wide;    // tiles of a tile row
        uint32_t height;  // rows of a matrix of tiles
        uint32_t units, parts;
        uint32_t block, blocks;  // units of a block: block b is sender b % senders'
        uint32_t senders, owners;
        uint32_t first_group, groups;  // of this command
        uint32_t window;   // pages of the index, and of a source, a sender holds
        uint32_t at_read;  // the arena: a sender's pages, keys, values and notices,
        uint32_t at_outbox, outbox_bytes;      // its two blocks to be taken,
        uint32_t at_store, store;              // an owner's entries and their links,
        uint32_t at_buckets, buckets;          // its groups' chains,
        uint32_t at_partials, partials;        // pages of sums that have come,
        uint32_t at_slots, slots, slot_bytes;  // groups of the target being changed,
        uint32_t acc_at;                       // of a slot of rows: their sums
        uint32_t at_rows, rows_bytes;          // and rows of the source
        uint8_t type, op, place;
        uint8_t shared;    // one index for every line
        uint8_t constant;  // the source is one element
        uint8_t pieces;    // entries a unit becomes at most
        uint8_t pad[2];
    };

    // An update, or the piece of one that lies in a group. `key` is the owner's group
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
        uint32_t count;     // entries, or kSummed | groups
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
        uint32_t lines[2];  // of a page read in lines: which
        uint32_t pad[2];
    };

    // Pack sums a sender's block over `groups` pages from `first` on into `out`.
    struct CombineJob {
        uint32_t keys, values, count, first, groups, out;
        uint32_t pad[2];
    };

    constexpr uint32_t kJobFirst = 1, kJobLast = 2;
    constexpr uint32_t kSummed = 0x80000000u;  // an entry's key, a notice's count
    constexpr uint32_t kMostCores = 128;
    constexpr uint32_t kBlocksHeld = 2;    // of a sender
    constexpr uint32_t kMostBlock = 4096;  // units
    constexpr uint32_t kMostWindow = 5;    // pages
    constexpr uint32_t kMostJobs = 32;
    constexpr uint32_t kBlocksAtOnce = 8;     // blocks an owner takes in at once
    constexpr uint32_t kMostSpan = 8;         // groups a block is summed over
    constexpr uint32_t kSumsAPage = 128;      // entries a group at least, to be summed
    constexpr uint32_t kPartials = 16;        // pages of sums an owner holds
    constexpr uint32_t kFewLines = 8;         // entries a page read by its lines has
    constexpr uint32_t kFewRows = 2;          // rows a group of tiles read by lines has
    constexpr uint32_t kPartialBytes = 4096;  // 1024 sums of 32 bits

    // Words other cores write: the notices of each sender's two blocks, then the
    // owners' answers. A command's notices carry its sequence number.
    constexpr uint32_t kNoticeBytes = kMostCores * kBlocksHeld * sizeof(Notice);
    constexpr uint32_t kTakenAt = kNoticeBytes;
    constexpr uint32_t kMailBytes = 2 * kNoticeBytes;

    // The arena's fixed places.
    constexpr uint32_t kJobsAt = 512;
    constexpr uint32_t kCombineAt = kJobsAt + kMostJobs * sizeof(ApplyJob);
    constexpr uint32_t kTakenWordsAt = kCombineAt + 64;  // kBlocksAtOnce of them
    constexpr uint32_t kReadAt = 4096;

    static_assert(sizeof(Entry) == 8 && sizeof(Notice) == 16 && sizeof(Bucket) == 8);
    static_assert(sizeof(ApplyJob) == 48 && sizeof(CombineJob) == 32);
    static_assert(
        sizeof(Scatter) <= 256 &&
        kTakenWordsAt + kBlocksAtOnce * sizeof(Notice) <= kReadAt
    );

}  // namespace nn

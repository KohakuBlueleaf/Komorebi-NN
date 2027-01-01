// How every command begins and ends. The runtime does not join a core's CPUs: one whose
// part returns begins the next, in the arena and the words this one may still use.
#pragma once

#include "ahead.h"
#include "tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Until every core has left the `back`-th command before this one, for each bit
    // `back` of `those`.
    template <typename Core>
    __attribute__((noinline)) bool wait_for(
        Core& core, const km_command_t& command, uint32_t those
    ) {
        for (uint32_t left = those; left != 0; left &= left - 1) {
            const uint32_t back = __builtin_ctz(left);
            NN_SPAN_OF(kBefore, km::sequence_before(command.sequence, back));
            if (!km::wait_left(core, command, back)) {
                return false;
            }
        }
        return true;
    }

    // Until every core has left the commands before this one that it needs
    // (KNQ_A_BEFORE): neither mover reads an operand, casts or writes earlier, nor looks
    // at a word that other cores write.
    // What needs none of them goes before it, for that wait hides it: mover A takes its
    // room (alone(), or a Way's claim()), and then the core's own room and tokens are
    // this command's: its block and tables, the addresses it will read, compute's
    // set-up. A word that others count up is cleared where the last count has come, at
    // the command's end: at its begin another core may have counted already.
    // tests/kernels/ahead.cpp has this order.
    template <typename Core>
    inline bool wait_before(Core& core, const km_command_t& command) {
        NN_SPAN_OF(kTaken, command.sequence);
        return wait_for(core, command, command.a5);
    }

    // Until what the operand that this command names (plan::Command::early) waits for
    // has been left: its last writer, mostly long ago. Then its pages may be asked for,
    // into room that is this command's, and nothing else of the above is done before
    // wait_before(). Mover A has that room from alone() or claim() on; mover B from its
    // first line, for it ends a command last of its core, and no other core writes to
    // one that has left a command. Where none is named it waits for all.
    template <typename Core>
    inline bool wait_early(Core& core, const km_command_t& command) {
        const bool named = (command.a4 & 1) != 0;
        const uint32_t those = named ? command.a4 & ~1u : command.a5;
        return wait_for(core, command, those);
    }

    // Whether all that wait_before() waits for has been left already, by one look: then
    // there is nothing to read early. A yes holds, and wait_before() finds it in this
    // core's own words; a no may be out of date. Before this command's first read, for
    // the look ends only when every read of its NoC has landed.
    template <typename Core>
    __attribute__((noinline)) bool has_left(Core& core, const km_command_t& command) {
        for (uint32_t those = command.a5; those != 0; those &= those - 1) {
            if (!km::has_left(core, command, __builtin_ctz(those))) {
                return false;
            }
        }
        return true;
    }

#if defined(COMPILE_FOR_BRISC)
    // A buffer that mover A drains, as Ahead asks for it.
    template <typename Core>
    class Told {
    public:
        Told(const Core& core, uint32_t buffer, bool by_pack) :
            live_(core.control(KM_CONTROL_LIVE)),
            control_(core.args().control),
            buffer_(buffer),
            role_(by_pack ? km::kRolePack : km::kRoleWriter),
            producer_(by_pack ? km::kProducerPack : km::kProducerWriter) {
        }

        uint32_t unread() const {
            return nn::unread(buffer_);
        }

        uint32_t pages() const {
            return get_local_cb_interface(buffer_).fifo_num_pages;
        }

        bool over() const {
            return ended(role_);
        }

        // Unpack ends a command when math and pack have left its body.
        bool out() const {
            return ended(km::kRoleUnpack);
        }

        uint32_t left() const {
            const uint32_t index = live_[km::kLvFinished + km::kRoleReader];
            return (
                static_cast<uint16_t>(
                    km::ends(control_, producer_, index)[buffer_] -
                    *get_cb_tiles_acked_ptr(buffer_)
                )
            );
        }

        void pop() const {
            cb_pop_front(buffer_, 1);
        }

    private:
        // Whether `role` has ended every command that this mover has.
        bool ended(uint32_t role) const {
            invalidate_l1_cache();
            return (
                static_cast<int32_t>(
                    live_[km::kLvFinished + role] -
                    live_[km::kLvFinished + km::kRoleReader]
                ) >= 0
            );
        }

        volatile tt_l1_ptr uint32_t* live_;
        uint32_t control_, buffer_, role_, producer_;
    };

    // Mover A's words from one command to the next: behind its token in `left_a`.
    inline volatile Behind& behind_of(uint32_t left_a) {
        return (
            *reinterpret_cast<volatile Behind*>(l1_words(get_write_ptr(left_a) + 32))
        );
    }

    template <typename Core>
    class Way : public WayOf<Core, Told<Core>> {
        using Base = WayOf<Core, Told<Core>>;

    public:
        Way(Core& core, uint32_t left_a) : Base(core, behind_of(left_a)) {
        }

        Way(Core& core, uint32_t left_a, uint32_t freed, uint32_t drained) :
            Base(core, behind_of(left_a), freed, drained) {
            core.consume(freed);
            core.consume(drained);
        }
    };

    // Mover A has the whole arena and every token buffer for itself: what a kernel
    // needs that does not go ahead.
    template <typename Core>
    __attribute__((noinline)) bool alone(Core& core, uint32_t left_a) {
        uint32_t at = 0;
        return Way<Core>(core, left_a).claim(kArenaLeast, kArenaLeast, at);
    }

    // After a load: nothing is owed.
    inline void begin_alone(uint32_t left_a) {
        volatile Behind& words = behind_of(left_a);
        words.at = words.bytes = words.freed = words.drained = 0;
    }
#endif

    // The first line of both movers' parts but for the read of the command's block,
    // which lies in words that this mover alone writes: wait_before().
    template <typename Core>
    inline bool enter(Core& core, const km_command_t& command) {
#if defined(COMPILE_FOR_BRISC)
        static_assert(
            sizeof(Core) == 0,
            "mover A enters with left_a, or by its Way: the command before may still "
            "have its pages in the arena"
        );
#endif
        return wait_before(core, command);
    }

#if defined(COMPILE_FOR_BRISC)
    // Mover A's, in a kernel that does not go ahead.
    template <typename Core>
    inline bool enter(Core& core, const km_command_t& command, uint32_t left_a) {
        return nn::alone(core, left_a) && wait_before(core, command);
    }
#endif

    // The last line of both movers' parts: what this one sent has landed, and neither
    // returns before the other is here. Mover B comes when compute has ended. Where
    // mover A goes ahead it says so to its Way, and mover B gives it one token more.
    template <typename Core>
    inline bool leave(Core& core, uint32_t left_a, uint32_t left_b) {
#if defined(COMPILE_FOR_BRISC)
        const uint32_t mine = left_a, other = left_b, word_of = km::kStReader;
#else
        const uint32_t mine = left_b, other = left_a, word_of = km::kStWriter;
#endif
        uint32_t word = 0;
        NN_SPAN(kLeaving);
        const bool met = (
            core.flushed(km::kFlushWrites, word_of) &&
            core.flushed(km::kFlushAtomics, word_of) && give(core, mine, 1) &&
            take(core, other, word)
        );
#if defined(COMPILE_FOR_BRISC)
        if (met) {
            behind_of(left_a).bytes = 0;  // the arena is free
        }
#endif
        return met;
    }

}  // namespace nn

#endif

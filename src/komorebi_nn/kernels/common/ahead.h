// What mover A knows when it begins a command while compute and mover B are still in
// the one before: where that one's pages lie in the arena, and how many of its tokens
// are still to come. No more than these two commands are ever open on a core: the
// runtime hands on the next when the others have taken the last. Plain C++:
// tests/kernels/ahead.cpp runs the same code off the card.
#pragma once

#include <stdint.h>

namespace nn {

    constexpr uint32_t kNoRoom = ~0u;

    // Mover A's words from one command to the next, in the core's own L1.
    struct Behind {
        uint32_t at, bytes;       // of the command before; 0 bytes: both movers left it
        uint32_t freed, drained;  // tokens still to come, of it and of any before it
        uint32_t freed_in, drained_in;  // their buffers; not set after a load
    };

    // Where `need` bytes in one piece lie beside the command before, in an arena of
    // `all`: behind it, else from the start on.
    inline uint32_t room_beside(const Behind& before, uint32_t need, uint32_t all) {
        const uint32_t end = before.at + before.bytes;
        if (before.bytes == 0) {
            return need <= all ? 0 : kNoRoom;
        }
        if (need <= all && end <= all - need) {
            return end;
        }
        return need <= before.at ? 0 : kNoRoom;
    }

    // A buffer of tokens that mover A drains. `Ring`, for one buffer:
    //   unread(): tokens that are there; pages(): those it holds;
    //   over(): whether its producer has ended the command before this one;
    //   left(): then, how many of the tokens there are from up to that command;
    //   pop(): takes one. One at a time: several may lie on both sides of the ring's
    //   end.
    template <typename Ring>
    class Owed {
    public:
        Owed(Ring ring, uint32_t behind) : ring_(ring), behind_(behind) {
        }

        // Takes what is there of the commands before. True: nothing more of them comes.
        bool settled() {
            if (behind_ == 0) {
                return true;
            }
            uint32_t there = ring_.unread();
            // Asked after the tokens were counted: until it is over they are its own.
            // One given up sends fewer than it owes.
            if (ring_.over()) {
                there = behind_ = ring_.left();
            }
            for (; there != 0 && behind_ != 0; --there, --behind_) {
                ring_.pop();
            }
            return behind_ == 0;
        }

        uint32_t behind() const {
            return behind_;
        }

        const Ring& ring() const {
            return ring_;
        }

    private:
        Ring ring_;
        uint32_t behind_;
    };

    // Mover A's way from one command into the next. `Core` waits; `words`: its Behind;
    // the drained tokens' ring also tells whether compute has left the command before:
    // out(). Unpack and math may still be in the block after pack's last token.
    template <typename Core, typename Ring>
    class Ahead {
    public:
        Ahead(Core& core, volatile Behind& words, Ring freed, Ring drained) :
            core_(core),
            words_(words),
            freed_(freed, words.freed),
            drained_(drained, words.drained) {
        }

        // A command's first step. `need` bytes of an arena of `all` in one piece, at
        // `at`; false: it begins at 0 and only once told(true). Takes the tokens that
        // are there: all of the commands before the last, so that never more than two
        // commands' lie in a buffer.
        bool room(uint32_t need, uint32_t all, uint32_t& at) {
            settled();
            const uint32_t found = (
                room_beside({words_.at, words_.bytes, 0, 0, 0, 0}, need, all)
            );
            // The movers met at the end of the one before, or a load: all is free, but
            // for unpack and math, which may still be in its block.
            const bool here = (
                words_.bytes == 0 ? drained_.ring().out()
                                  : found != kNoRoom && need != all
            );
            at = here ? found : 0;
            return here;
        }

        // room(), awaited; false: gave up.
        bool claim(uint32_t need, uint32_t all, uint32_t& at) {
            if (!room(need, all, at) && !told(true)) {
                return false;
            }
            keep(0, all, 0, 0);  // what holds if this command is given up
            return true;
        }

        // Whether nothing is to come any more of the commands before: a token that is
        // there now is this one's. Takes what there is of theirs.
        __attribute__((noinline)) bool settled() {
            return freed_.settled() & drained_.settled();
        }

        // Waits until it is so, and compute is out of the command before. One function:
        // each wait holds its give-up.
        __attribute__((noinline)) bool told(bool out) {
            return core_.wait([&] {
                return settled() && (!out || drained_.ring().out());
            });
        }

        // Whether the command may be left with so many of its own tokens to come: who
        // fills the buffers must find room for all of them without mover A.
        bool fits(uint32_t freed, uint32_t drained) {
            return (
                freed_.behind() + freed <= freed_.ring().pages() &&
                drained_.behind() + drained <= drained_.ring().pages()
            );
        }

        // Leaves the command so, with its pages at `at`.
        void leave(uint32_t at, uint32_t need, uint32_t freed, uint32_t drained) {
            keep(at, need, freed_.behind() + freed, drained_.behind() + drained);
        }

    private:
        void keep(uint32_t at, uint32_t bytes, uint32_t freed, uint32_t drained) {
            words_.at = at;
            words_.bytes = bytes;
            words_.freed = freed;
            words_.drained = drained;
        }

        Core& core_;
        volatile Behind& words_;
        Owed<Ring> freed_, drained_;
    };

    // Ahead with its rings' buffers. `Ring` is made of a Core, a buffer and whether
    // pack fills it, mover B else.
    template <typename Core, typename Ring>
    class WayOf : public Ahead<Core, Ring> {
        using Base = Ahead<Core, Ring>;

    public:
        // For a kernel that knows neither buffer: those the command before had.
        WayOf(Core& core, volatile Behind& words) :
            Base(
                core,
                words,
                Ring(core, words.freed_in, false),
                Ring(core, words.drained_in, true)
            ) {
        }

        // For one that goes ahead itself: its own, the same in all such kernels. Not
        // by way of the words: they hold none after a load, and a buffer that is not
        // this program's has any number of pages.
        WayOf(Core& core, volatile Behind& words, uint32_t freed, uint32_t drained) :
            Base(core, words, Ring(core, freed, false), Ring(core, drained, true)) {
            words.freed_in = freed;
            words.drained_in = drained;
        }
    };

}  // namespace nn

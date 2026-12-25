// A count the cores of a command share: each asks for the next number when it is free,
// so that none waits for another with more to do or further from the memory.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // Two words of the command's ring slot on its first core, zero between commands:
    // the count, and the cores that ask no more. A number can be lost: look_lost().
    template <typename Core>
    class Tickets {
    public:
        // words: 2 kSlots words, at the same place on every core. answer: a word of
        // this core's own.
        Tickets(
            Core& core, uint32_t words, uint32_t slot, uint32_t rank, uint32_t answer
        ) :
            core_(core),
            count_(words + 4 * slot),
            ended_(words + 4 * (kSlots + slot)),
            first_(core.args().me - rank),
            answer_(answer) {
        }

        // Asks for a number; one at a time.
        void ask() {
            asked_ = true;
            if (next_ == upto_) {
                send();
            }
        }

        bool asked() const {
            return asked_;
        }

        // Whether the number asked for is here.
        bool came(uint32_t& number) {
            if (next_ == upto_) {
                invalidate_l1_cache();
                const uint32_t got = *l1_words(answer_);
                if (got != kNone && got < upto_) {  // one that came late
                    *l1_words(answer_) = kNone;
                }
                if (got == kNone || got < upto_ || (lost_ && !landed_)) {
                    look_lost();
                    return false;
                }
                next_ = lost_ ? upto_ : got;  // upto_: past the last one that came
                upto_ = got + 1;
            }
            number = next_++;
            asked_ = false;
            return true;
        }

        // Every core's, when it asks no more; the first core's then waits for all
        // `size` of them and leaves the words zero.
        bool close(uint32_t rank, uint32_t size) {
            noc_semaphore_inc(core_.core_noc(first_, ended_), 1);
            if (rank != 0) {
                return true;
            }
            volatile tt_l1_ptr uint32_t* ended = l1_words(ended_);
            if (!core_.wait([&] {
                invalidate_l1_cache();
                return *ended == size;
            })) {
                return false;
            }
            *l1_words(count_) = 0;
            *ended = 0;
            return true;
        }

    private:
        static constexpr uint32_t kSlots = 32;  // KNQ_WINDOW, the depth of the load
        static constexpr uint32_t kNone = 0xFFFFFFFFu;
        static constexpr uint32_t kLate = 1024;  // cycles a value may come after the add

        void send() {
            *l1_words(answer_) = kNone;
            invalidate_l1_cache();  // the store lands before the answer can
            noc_fast_atomic_increment<noc_mode, true>(
                noc_index,
                write_at_cmd_buf,
                core_.core_noc(first_, count_),
                NOC_UNICAST_WRITE_VC,
                1,
                31,
                false,
                false,
                answer_
            );
            km::atomic_return_reset(noc_index, write_at_cmd_buf);
            landed_ = false;
        }

        // The add has landed and its number does not come (Komorebi's hazards.md). It may
        // yet, in a later one's place: from now on all since the last are taken.
        void look_lost() {
            if (!landed_) {
                landed_ = ncrisc_noc_nonposted_atomics_flushed(noc_index);
                since_ = km::wall();
            } else if (km::wall() - since_ > kLate) {
                // a block made twice is right: no source is written (Bridge::write, apart)
                lost_ = true;
                send();
            }
        }

        Core& core_;
        const uint32_t count_, ended_, first_, answer_;
        uint32_t next_ = 0, upto_ = 0;  // numbers of this core not yet handed out
        uint32_t since_ = 0;
        bool asked_ = false, landed_ = false, lost_ = false;
    };

}  // namespace nn

#endif

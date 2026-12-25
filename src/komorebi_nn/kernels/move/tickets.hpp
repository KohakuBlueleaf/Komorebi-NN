// A count the cores of a command share: each asks for the next number when it is free,
// so that none waits for another with more to do or further from the memory.
#pragma once

#include <stdint.h>

#include "../common/tokens.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

namespace nn {

    // The count, zero between commands, is the word of the command's ring slot on its
    // first core: no other command has that slot before every core has left this one.
    template <typename Core>
    class Tickets {
    public:
        // words: a word a slot, at the same place on every core. answer: a word of this
        // core's own.
        Tickets(
            Core& core, uint32_t words, uint32_t slot, uint32_t rank, uint32_t answer
        ) :
            core_(core),
            word_(words + 4 * slot),
            first_(core.args().me - rank),
            answer_(answer) {
        }

        // Asks for a number; one at a time.
        void ask() {
            *l1_words(answer_) = kNone;
            invalidate_l1_cache();  // the store lands before the answer can
            noc_fast_atomic_increment<noc_mode, true>(
                noc_index,
                write_at_cmd_buf,
                core_.core_noc(first_, word_),
                NOC_UNICAST_WRITE_VC,
                1,
                31,
                false,
                false,
                answer_
            );
            km::atomic_return_reset(noc_index, write_at_cmd_buf);
            asked_ = true;
        }

        bool asked() const {
            return asked_;
        }

        // Whether the number asked for is here.
        bool came(uint32_t& number) {
            invalidate_l1_cache();
            number = *l1_words(answer_);
            asked_ = number == kNone;
            return !asked_;
        }

        // The first core's: once `all` numbers were given the word is zero again.
        bool close(uint32_t all) {
            volatile tt_l1_ptr uint32_t* word = l1_words(word_);
            if (!core_.wait([&] {
                invalidate_l1_cache();
                return *word == all;
            })) {
                return false;
            }
            *word = 0;
            return true;
        }

    private:
        static constexpr uint32_t kNone = 0xFFFFFFFFu;
        Core& core_;
        const uint32_t word_, first_, answer_;
        bool asked_ = false;
    };

}  // namespace nn

#endif

// How many reads a mover may have under way of one transaction id.
#pragma once

#include <stdint.h>

namespace nn {

    // The hardware counts at most 255 reads under way of a transaction id: at 256 the
    // count is 0 again, and says that all have landed. One that asks for more under an
    // id than that takes them from here, and waits where there is no room. The count is
    // looked at once for many reads; an id's reads all come from one of these. A load can
    // pass the store that sent the last read, which is then not counted yet: one less is
    // given out. `noc_async_read_set_trid` waits for that store, so after it the count is
    // whole.
    class ReadRoom {
    public:
        explicit ReadRoom(uint32_t tag) : tag_(tag) {
        }

        // `n` reads, no more than kLook, may be asked for.
        void take(uint32_t n) {
            while (left_ < n) {
                const uint32_t room = noc_available_transactions(noc_index, tag_);
                left_ = room < kLook ? 0 : room - 1;
            }
            left_ -= n;
        }

    private:
        static constexpr uint32_t kLook = 128;

        const uint32_t tag_;
        uint32_t left_ = 0;
    };

}  // namespace nn

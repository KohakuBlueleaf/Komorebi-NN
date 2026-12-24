#include "queue/arena.hpp"

#include <iterator>

namespace knn {

    Arena::Arena(uint64_t base, uint64_t bytes) {
        insert(base, {bytes, {}});
    }

    void Arena::insert(uint64_t address, const Range& range) {
        ranges_.emplace(address, range);
        by_size_.emplace(range.bytes, range.uses.last, address);
        free_ += range.bytes;
    }

    void Arena::remove(Ranges::iterator at) {
        by_size_.erase({at->second.bytes, at->second.uses.last, at->first});
        free_ -= at->second.bytes;
        ranges_.erase(at);
    }

    std::optional<uint64_t> Arena::take(uint64_t bytes, Uses& uses) {
        bytes = rounded(bytes);
        const auto found = by_size_.lower_bound({bytes, 0, 0});
        if (found == by_size_.end()) {
            return std::nullopt;
        }
        const auto at = ranges_.find(std::get<2>(*found));
        const uint64_t address = at->first;
        const Range range = at->second;
        remove(at);
        uses.merge(range.uses);
        const uint64_t left = range.bytes - bytes;
        if (left == 0) {
            return address;
        }
        if (bytes >= kLarge) {
            insert(address, {left, range.uses});
            return address + left;
        }
        insert(address + bytes, {left, range.uses});
        return address;
    }

    void Arena::give(uint64_t address, uint64_t bytes, const Uses& uses) {
        Range range{rounded(bytes), uses};
        auto next = ranges_.lower_bound(address);
        if (next != ranges_.end() && next->first == address + range.bytes) {
            range.bytes += next->second.bytes;
            range.uses.merge(next->second.uses);
            const auto after = std::next(next);
            remove(next);
            next = after;
        }
        if (next != ranges_.begin()) {
            const auto before = std::prev(next);
            if (before->first + before->second.bytes == address) {
                address = before->first;
                range.bytes += before->second.bytes;
                range.uses.merge(before->second.uses);
                remove(before);
            }
        }
        insert(address, range);
    }

    uint64_t Arena::largest() const {
        return by_size_.empty() ? 0 : std::get<0>(*by_size_.rbegin());
    }

}  // namespace knn

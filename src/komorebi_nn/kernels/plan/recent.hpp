// What is kept of calls that come again: what is not asked for any more is dropped, and
// what is asked for stays.
#pragma once

#include <cstddef>
#include <functional>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nn::plan {

    // Of a number, or of the bytes of a list of them.
    struct RecentHash {
        template <class Key>
        size_t operator()(const Key& key) const {
            if constexpr (std::is_integral_v<Key>) {
                return std::hash<Key>{}(key);
            } else {
                const auto* const from = reinterpret_cast<const char*>(key.data());
                const size_t bytes = key.size() * sizeof(key[0]);
                return std::hash<std::string_view>{}({from, bytes});
            }
        }
    };

    // What an entry takes: bytes of the host's memory and of a card's, or a count.
    struct Weight {
        size_t host = 0, card = 0;
    };

    // Two generations. A new entry goes into the young one, and so does an old one that
    // is asked for; when the young one is full the old one is dropped and the young one
    // is the old. An entry stays where it lies in memory until it is dropped.
    template <class Key, class Value>
    class Recent {
    public:
        struct Held {
            Value value;
            Weight weight;
        };

        using Generation = std::unordered_map<Key, Held, RecentHash>;

        // each: what a generation weighs at most. Entries of that weight that are used
        // in turn all stay, and at most twice as much is held.
        explicit Recent(Weight each) : each_(each) {
        }

        // Null: it is not here.
        Value* find(const Key& key) {
            const auto at = young_.find(key);
            if (at != young_.end()) {
                return &at->second.value;
            }
            auto node = old_.extract(key);
            if (node.empty()) {
                return nullptr;
            }
            make_room(node.mapped().weight);
            return &young_.insert(std::move(node)).position->second.value;
        }

        // In the place of what the key had, if anything.
        Value& put(const Key& key, Value value, Weight weight) {
            for (Generation* const in : {&young_, &old_}) {
                auto node = in->extract(key);
                if (!node.empty()) {
                    if (in == &young_) {
                        weight_.host -= node.mapped().weight.host;
                        weight_.card -= node.mapped().weight.card;
                    }
                    dropped_.emplace_back().insert(std::move(node));
                }
            }
            make_room(weight);
            const auto made = young_.emplace(key, Held{std::move(value), weight});
            return made.first->second.value;
        }

        // Those dropped since it was asked last: for the caller to free once nothing
        // names them and no lock is held.
        std::vector<Generation> dropped() {
            return std::exchange(dropped_, {});
        }

        // Drops all; false: there was nothing.
        bool clear() {
            const bool any = !young_.empty() || !old_.empty();
            dropped_.push_back(std::exchange(young_, {}));
            dropped_.push_back(std::exchange(old_, {}));
            weight_ = {};
            return any;
        }

    private:
        // For one more in the young generation.
        void make_room(Weight weight) {
            const bool full = (
                weight_.host + weight.host > each_.host ||
                weight_.card + weight.card > each_.card
            );
            if (full && !young_.empty()) {
                if (!old_.empty()) {
                    dropped_.push_back(std::move(old_));
                }
                old_ = std::exchange(young_, {});
                weight_ = {};
            }
            weight_.host += weight.host;
            weight_.card += weight.card;
        }

        const Weight each_;
        Weight weight_;  // of the young one
        Generation young_, old_;
        std::vector<Generation> dropped_;
    };

}  // namespace nn::plan

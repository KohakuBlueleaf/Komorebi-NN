#include "queue/recording.hpp"

#include <algorithm>

#include "queue/arena.hpp"
#include "queue/uses.hpp"

namespace knn {

    namespace {

        struct Life {
            size_t first = SIZE_MAX, last = 0;  // steps
        };

        std::vector<Life> lives_of(const Recording& list) {
            std::vector<Life> lives(list.slots.size());
            for (size_t i = 0; i < list.steps.size(); ++i) {
                for (
                    const auto* named : {&list.steps[i].reads, &list.steps[i].writes}
                ) {
                    for (const Recording::Named& one : *named) {
                        Life& life = lives[one.slot];
                        life.first = std::min(life.first, i);
                        life.last = i;
                    }
                }
            }
            return lives;
        }

        // How far before `call` those of the 31 calls before it are.
        std::vector<uint8_t> backs(const Uses& uses, uint64_t call) {
            std::vector<uint8_t> found;
            for (uint32_t bits = uses.bits; bits != 0; bits &= bits - 1) {
                const uint64_t used = uses.last - __builtin_ctz(bits);
                if (used != 0 && call - used < KNQ_WINDOW) {
                    found.push_back(static_cast<uint8_t>(call - used));
                }
            }
            return found;
        }

        // The most bytes alive at one step on `card`.
        uint64_t least_room(
            const Recording& list, const std::vector<Life>& lives, size_t card
        ) {
            std::vector<int64_t> change(list.steps.size() + 1);
            for (size_t k = 0; k < lives.size(); ++k) {
                if (list.slots[k].inside() && lives[k].first != SIZE_MAX) {
                    const auto bytes = (
                        static_cast<int64_t>(Arena::rounded(list.slots[k].bytes[card]))
                    );
                    change[lives[k].first] += bytes;
                    change[lives[k].last + 1] -= bytes;
                }
            }
            int64_t now = 0, most = 0;
            for (const int64_t by : change) {
                now += by;
                most = std::max(most, now);
            }
            return static_cast<uint64_t>(most);
        }

    }  // namespace

    size_t Recording::bytes() const {
        size_t all = held_by(slots) + held_by(steps) + held_by(inside);
        for (const Slot& slot : slots) {
            all += held_by(slot.bytes) + held_by(slot.offset);
        }
        for (const Step& step : steps) {
            all += held_by(step.parts) + held_by(step.after);
            for (const auto& part : step.parts) {
                if (part) {
                    all += (
                        held_by(part->block) + held_by(part->places) +
                        held_by(part->given) + held_by(part->early)
                    );
                }
            }
            for (const auto* const named : {&step.reads, &step.writes}) {
                all += held_by(*named);
            }
        }
        return all;
    }

    void Recording::lay_out() {
        const std::vector<Life> lives = lives_of(*this);
        const size_t cards = slots.empty() ? 0 : slots[0].bytes.size();
        std::vector<std::vector<uint32_t>> begin(steps.size()), end(steps.size());
        for (uint32_t k = 0; k < slots.size(); ++k) {
            slots[k].offset.assign(cards, 0);
            if (lives[k].first != SIZE_MAX) {
                begin[lives[k].first].push_back(k);
                end[lives[k].last].push_back(k);
            }
        }
        // the calls are numbered from 1, as the queue does, and wait as there
        const auto fits = [&](double room) {
            std::vector<Arena> arenas;
            inside.assign(cards, 0);
            for (size_t c = 0; c < cards; ++c) {
                inside[c] = Arena::rounded(least_room(*this, lives, c) * room);
                arenas.emplace_back(0, inside[c]);
            }
            std::vector<Uses> reads(slots.size()), writes(slots.size());
            for (size_t i = 0; i < steps.size(); ++i) {
                for (const uint32_t k : begin[i]) {
                    for (size_t c = 0; c < cards && slots[k].inside(); ++c) {
                        if (slots[k].bytes[c] == 0) {
                            continue;
                        }
                        const auto at = arenas[c].take(slots[k].bytes[c], reads[k]);
                        if (!at) {
                            return false;
                        }
                        slots[k].offset[c] = *at;
                    }
                }
                Uses after;
                for (const Named& one : steps[i].reads) {
                    after.merge(writes[one.slot]);
                }
                for (const Named& one : steps[i].writes) {
                    after.merge(writes[one.slot]);
                    after.merge(reads[one.slot]);
                }
                steps[i].after = backs(after, i + 1);
                for (std::optional<Part>& part : steps[i].parts) {
                    if (part && part->command.early >= 0) {
                        const Named& one = steps[i].reads.at(part->command.early);
                        part->early = backs(writes[one.slot], i + 1);
                    }
                }
                for (const Named& one : steps[i].reads) {
                    reads[one.slot].add(i + 1, false);
                }
                for (const Named& one : steps[i].writes) {
                    reads[one.slot] = {};
                    writes[one.slot] = {};
                    writes[one.slot].add(i + 1, false);
                }
                for (const uint32_t k : end[i]) {
                    Uses uses = reads[k];
                    uses.merge(writes[k]);
                    for (size_t c = 0; c < cards && slots[k].inside(); ++c) {
                        if (slots[k].bytes[c] != 0) {
                            arenas[c].give(slots[k].offset[c], slots[k].bytes[c], uses);
                        }
                    }
                }
            }
            return true;
        };
        double room = 1;
        while (!fits(room)) {  // the free ranges were too short: a little more
            room += 0.0625;
        }
    }

}  // namespace knn

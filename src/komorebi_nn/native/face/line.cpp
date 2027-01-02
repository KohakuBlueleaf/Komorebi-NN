#include "face/line.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>

#include <c10/util/SmallVector.h>
#include <pybind11/pybind11.h>

#include "bridge/card/device.hpp"
#include "bridge/numerics.hpp"
#include "bridge/waiting.hpp"

namespace knn::face::line {

    namespace {

        using namespace std::string_literals;
        using Storages = Listed::Storages;

        constexpr size_t kMost = 8;         // calls held
        constexpr size_t kMostValues = 64;  // that they name
        // Calls open on the card for a line to begin, and for it to go on.
        std::atomic<size_t> g_begins{8}, g_goes_on{2};
        // A cut that no command spans in one of so many lines stays one.
        constexpr uint32_t kTries = 16;
        constexpr size_t kMostNodes = 1 << 14;
        constexpr size_t kFixed = SIZE_MAX;  // a place: the piece has the storage

        // The calls of a line as fewer commands.
        struct Joint {
            std::unique_ptr<const Recording> list;  // null: each by itself
            std::vector<uint8_t> values;            // of the line, those outside
            uint32_t spanned = 0;  // bit i: a command spans the cut before call i
        };

        // A line of calls and who reads whom: its last call behind another node's.
        struct Node {
            uint32_t before = 0;
            std::shared_ptr<const Single> call;
            c10::SmallVector<uint8_t, 8> reads;  // the value each storage is
            uint32_t tries = 0, gains = 0;
            // by the made values that somebody else reads, a bit a value
            std::vector<std::pair<uint64_t, std::shared_ptr<const Joint>>> joints;
        };

        struct Item {
            std::shared_ptr<const Single> call;
            Storages outside;
            uint32_t node = 0;
        };

        struct Value {
            const Storage* storage = nullptr;
            long held = 0;  // references of the line's own
            bool made = false, rounded = false;
            uint32_t until = 0;  // the last call held while somebody else read it
        };

        class Line {
        public:
            std::optional<Listed::Tensors> hold(
                const std::shared_ptr<const Single>& call,
                Listed::Held given,
                Listed::Given into
            );
            void give(bool records);
            void end();
            bool forget();

            std::atomic<int64_t> held{0}, joined{0}, lists{0};

        private:
            using Lock = std::unique_lock<std::mutex>;

            bool is_giver() const {
                return giver_.load() == std::this_thread::get_id();
            }

            // The line's lock. Who has it may wait for the cards, and need there
            // Python's, which this thread may hold.
            Lock locked();
            void clear();
            void drop_lists();
            uint32_t next(
                uint32_t from,
                const std::shared_ptr<const Single>& call,
                const Storages& outside
            );
            bool is_dead(uint32_t node) const;
            // Whether it reads what the line makes, or of that what a cast rounds.
            bool reads_made(
                const Single& call, const Storages& outside, bool rounded = false
            ) const;
            // Notes which results somebody else reads at this call.
            void look();
            // The cuts that a joint list needs: those its commands span, and after them
            // those before which a result that it leaves out was still read.
            uint32_t needed(const Joint& joint, uint64_t wanted) const;
            void resolve(bool records);
            bool give_joint(const Joint& joint);
            std::shared_ptr<const Joint> record(uint64_t wanted);
            void give_each();
            [[noreturn]] void drop(const std::string& why);
            // The storage of each value.
            Storages storages() const;

            std::mutex lock_;
            std::atomic<std::thread::id> giver_{};  // gives what is held
            // That of the calls. Nothing here asks for the open one: who closes it has
            // its lock while the line is given.
            std::shared_ptr<Bridge> bridge_;
            std::vector<Item> items_;
            std::vector<Value> values_;
            std::thread::id owner_;
            Numerics numerics_;
            bool reads_ = false;   // a map reads what the line makes
            bool broken_ = false;  // given in part: again, each by itself
            bool stale_ = false;   // the lists are to be dropped
            std::vector<Node> nodes_{1};
            std::unordered_multimap<uint64_t, uint32_t> children_;
        };

        Line*& place_of_line() {
            static Line* made = new Line;  // not ended before the last call
            return made;
        }

        Line& line() {
            return *place_of_line();
        }

        std::atomic<bool> g_on{[] {
            const char* const asked = std::getenv("KOMOREBI_NN_HOLD");
            waiting::giver = [](bool records) {
                line().give(records);
            };
            waiting::ender = [] {
                line().end();
            };
            const std::string_view how = asked != nullptr ? asked : "";
            if (how == "always") {  // for the tests: whatever the cards have to do
                g_begins = g_goes_on = 0;
            }
            return how != "0";
        }()};

        Queue& queue_of(Bridge& bridge) {
            return static_cast<CardMemory&>(bridge.device()).queue();
        }

        Line::Lock Line::locked() {
            Lock lock(lock_, std::try_to_lock);
            if (!lock) {
                std::optional<pybind11::gil_scoped_release> release;
                if (PyGILState_Check()) {
                    release.emplace();
                }
                lock.lock();
            }
            return lock;
        }

        void Line::clear() {
            items_.clear();
            values_.clear();
            bridge_.reset();
            reads_ = broken_ = false;
            waiting::any.store(false, std::memory_order_release);
        }

        void Line::drop_lists() {
            nodes_.clear();
            nodes_.resize(1);
            children_.clear();
            stale_ = false;
        }

        // ---- which line it is ----

        uint32_t Line::next(
            uint32_t from,
            const std::shared_ptr<const Single>& call,
            const Storages& outside
        ) {
            c10::SmallVector<uint8_t, 8> reads;
            size_t fresh = values_.size();
            for (size_t k = 0; k < outside.size(); ++k) {
                size_t at = 0;
                while (
                    at < values_.size() &&
                    (call->is_result(k) || values_[at].storage != outside[k].get())
                ) {
                    ++at;
                }
                // two places of one call are two storages (Listed's ids)
                reads.push_back(
                    static_cast<uint8_t>(at == values_.size() ? fresh++ : at)
                );
            }
            uint64_t hash = from + 1;
            const auto mix = [&](uint64_t word) {
                hash = (std::rotl(hash, 23) ^ word) * 0x9E3779B97F4A7C15u;
            };
            mix(reinterpret_cast<uintptr_t>(call.get()));
            for (const uint8_t one : reads) {
                mix(one);
            }
            const auto [begin, end] = children_.equal_range(hash);
            for (auto at = begin; at != end; ++at) {
                const Node& node = nodes_[at->second];
                if (node.before == from && node.call == call && node.reads == reads) {
                    return at->second;
                }
            }
            const auto made = static_cast<uint32_t>(nodes_.size());
            Node& node = nodes_.emplace_back();
            node.before = from;
            node.call = call;
            node.reads = std::move(reads);
            children_.emplace(hash, made);
            return made;
        }

        bool Line::is_dead(uint32_t node) const {
            const Node& at = nodes_[node];
            return at.tries >= kTries && at.gains < at.tries / kTries;
        }

        bool Line::reads_made(
            const Single& call, const Storages& outside, bool rounded
        ) const {
            for (size_t k = 0; k < outside.size(); ++k) {
                for (const Value& value : values_) {
                    if (
                        !call.is_result(k) && (rounded ? value.rounded : value.made) &&
                        value.storage == outside[k].get()
                    ) {
                        return true;
                    }
                }
            }
            return false;
        }

        std::optional<Listed::Tensors> Line::hold(
            const std::shared_ptr<const Single>& call,
            Listed::Held given,
            Listed::Given into
        ) {
            if (is_giver()) {
                return std::nullopt;
            }
            auto open = bridge_if_open();
            if (!open) {
                return std::nullopt;
            }
            Queue& queue = queue_of(*open);
            if (!waiting::any && (call->alone || !queue.is_behind(g_begins))) {
                return std::nullopt;
            }
            auto outside = call->list->outside_of(given);
            if (!outside) {
                return std::nullopt;
            }
            const Numerics now = numerics::current();
            const Lock lock = locked();
            const bool goes_on = (
                !broken_ && bridge_ == open && owner_ == std::this_thread::get_id() &&
                items_.size() < kMost &&
                values_.size() + outside->size() <= kMostValues &&
                now.fidelity == numerics_.fidelity && now.approx == numerics_.approx &&
                now.strict == numerics_.strict
            );
            if (!items_.empty() && !goes_on) {
                resolve(true);
            }
            bool reads = reads_made(*call, *outside);
            // a map joined to a cast would not see its rounding
            if (reads && call->maps && reads_made(*call, *outside, true)) {
                resolve(true);
            }
            uint32_t node = 0;
            if (!items_.empty()) {
                node = next(items_.back().node, call, *outside);
                if (is_dead(node)) {
                    resolve(true);
                }
            }
            if (!items_.empty()) {
                look();
            }
            if (items_.empty()) {
                if (stale_ || nodes_.size() > kMostNodes) {
                    drop_lists();
                }
                reads = false;
                node = next(0, call, *outside);
                if (is_dead(node)) {
                    call->alone = true;
                    return std::nullopt;
                }
            }
            const std::span<const Note> notes = call->list->results();
            const size_t behind = items_.empty() ? g_begins : g_goes_on;
            for (size_t k = 0; k < notes.size(); ++k) {
                auto made = queue.promise(notes[k].bytes, behind);
                if (made == nullptr) {  // the cards wait for it, or have little room
                    outside->clear();  // what was promised before it
                    resolve(true);
                    return std::nullopt;
                }
                (*outside)[call->results[k]] = std::move(made);
            }
            Listed::Tensors results;
            for (size_t k = 0; k < notes.size(); ++k) {
                const auto& made = (*outside)[call->results[k]];
                if (into.empty()) {
                    results.push_back(notes[k].over(made));
                } else {
                    notes[k].lay(*into[k], made);
                    results.push_back(*into[k]);
                }
            }
            const Node& at = nodes_[node];
            for (size_t k = 0; k < outside->size(); ++k) {
                if (at.reads[k] >= values_.size()) {
                    values_.resize(at.reads[k] + 1);
                }
                Value& value = values_[at.reads[k]];
                value.storage = (*outside)[k].get();
                const bool made = call->is_result(k);
                value.made = value.made || made;
                value.rounded = value.rounded || (made && call->rounds);
                ++value.held;
            }
            reads_ = reads_ || reads;
            owner_ = std::this_thread::get_id();
            numerics_ = now;
            bridge_ = std::move(open);
            items_.push_back({call, std::move(*outside), node});
            waiting::any.store(true, std::memory_order_release);
            ++held;
            return results;
        }

        // ---- giving it ----

        void Line::give(bool records) {
            if (is_giver()) {
                return;
            }
            const Lock lock = locked();
            resolve(records);
        }

        Storages Line::storages() const {
            Storages all(values_.size());
            for (const Item& item : items_) {
                const Node& node = nodes_[item.node];
                for (size_t k = 0; k < item.outside.size(); ++k) {
                    all[node.reads[k]] = item.outside[k];
                }
            }
            return all;
        }

        void Line::look() {
            for (const Item& item : items_) {
                for (const size_t place : item.call->results) {
                    Value& value = values_[nodes_[item.node].reads[place]];
                    if (item.outside[place].use_count() > value.held) {
                        value.until = static_cast<uint32_t>(items_.size());
                    }
                }
            }
        }

        uint32_t Line::needed(const Joint& joint, uint64_t wanted) const {
            uint32_t cuts = joint.spanned;
            for (size_t i = 0; i < items_.size(); ++i) {
                if ((joint.spanned >> (i + 1) & 1) == 0) {
                    continue;
                }
                for (const size_t place : items_[i].call->results) {
                    const size_t k = nodes_[items_[i].node].reads[place];
                    for (
                        size_t cut = i + 1;
                        (wanted >> k & 1) == 0 && cut <= values_[k].until;
                        ++cut
                    ) {
                        cuts |= 1u << cut;
                    }
                }
            }
            return cuts;
        }

        void Line::resolve(bool records) {
            if (items_.empty()) {
                return;
            }

            struct Giving {
                explicit Giving(std::atomic<std::thread::id>& at) : giver(at) {
                    giver = std::this_thread::get_id();
                }

                ~Giving() {
                    giver = std::thread::id();
                }

                std::atomic<std::thread::id>& giver;
            };

            const Giving giving(giver_);
            uint64_t wanted = 0;
            for (const Item& item : items_) {
                if (broken_) {  // some are given and gone
                    break;
                }
                for (const size_t place : item.call->results) {
                    const size_t k = nodes_[item.node].reads[place];
                    const auto& storage = item.outside[place];
                    wanted |= uint64_t{storage.use_count() > values_[k].held} << k;
                }
            }
            std::shared_ptr<const Joint> joint;
            bool given = false;
            if (reads_ && !broken_) {
                auto& joints = nodes_[items_.back().node].joints;
                const auto at = std::ranges::find_if(joints, [&](const auto& one) {
                    return one.first == wanted;
                });
                if (at != joints.end()) {
                    joint = at->second;
                    given = joint->list != nullptr && give_joint(*joint);
                } else if (records) {
                    try {
                        joint = record(wanted);
                        given = true;
                    } catch (const Error&) {  // each by itself, now and later
                        joint = std::make_shared<Joint>();
                    } catch (...) {
                        broken_ = true;
                        throw;
                    }
                    joints.emplace_back(wanted, joint);
                }
            }
            if (!given) {
                give_each();
            }
            if (records) {
                const uint32_t cuts = joint != nullptr ? needed(*joint, wanted) : 0;
                for (size_t i = 0; i < items_.size(); ++i) {
                    Node& node = nodes_[items_[i].node];
                    ++node.tries;
                    node.gains += cuts >> i & 1;
                }
            }
            clear();
        }

        // Its memory; what an earlier try has given stays.
        void place(Bridge& bridge, const std::shared_ptr<Storage>& storage) {
            auto& held = static_cast<CardStorage&>(*storage);
            if (held.promised) {
                bridge.with_room_for([&] {
                    queue_of(bridge).place(held);
                });
            }
        }

        bool Line::give_joint(const Joint& joint) {
            const Storages all = storages();
            Storages outside;
            for (const uint8_t value : joint.values) {
                outside.push_back(all[value]);
            }
            try {
                for (const auto& storage : outside) {
                    place(*bridge_, storage);
                }
                queue_of(*bridge_).replay(*joint.list, outside);
            } catch (const OutOfMemory&) {
                return false;
            } catch (...) {
                broken_ = true;
                throw;
            }
            ++joined;
            return true;
        }

        void Line::give_each() {
            broken_ = true;  // until all are
            for (Item& item : items_) {
                if (item.outside.empty()) {  // given before an interrupt
                    continue;
                }
                try {
                    for (const size_t made : item.call->results) {
                        place(*bridge_, item.outside[made]);
                    }
                } catch (const OutOfMemory& error) {
                    drop(item.call->list->list().steps[0].op + (": "s + error.what()));
                }
                queue_of(*bridge_).replay(item.call->list->list(), item.outside);
                item.outside.clear();  // its memory goes back before the next takes its
            }
        }

        // No memory for a result: who reads one that is not given is told so.
        void Line::drop(const std::string& why) {
            for (const Item& item : items_) {
                for (const size_t place : item.call->results) {
                    if (item.outside.empty()) {
                        break;
                    }
                    const auto& made = item.outside[place];
                    if (static_cast<CardStorage&>(*made).promised) {
                        made->fail(why);
                    }
                }
            }
            clear();
            throw OutOfMemory(why);
        }

        std::shared_ptr<const Joint> Line::record(uint64_t wanted) {
            auto& device = dynamic_cast<CardDevice&>(bridge_->device());
            const Recorder::Pause pause;
            Recorder recorder;
            auto joint = std::make_shared<Joint>();
            Storages all = storages();
            std::vector<uint64_t> ids;
            for (size_t k = 0; k < all.size(); ++k) {
                const bool made = values_[k].made, kept = wanted >> k & 1;
                auto& held = static_cast<CardStorage&>(*all[k]);
                if (made && !kept) {  // another, which nobody but the maps refers to
                    std::vector<uint64_t> bytes;
                    for (const CardStorage::Part& part : held.parts) {
                        bytes.push_back(part.bytes);
                    }
                    bridge_->with_room_for([&] {
                        all[k] = queue_of(*bridge_).allocate(bytes);
                    });
                    continue;
                }
                if (made) {
                    place(*bridge_, all[k]);
                } else {
                    recorder.know(held);
                }
                ids.push_back(held.id);
                joint->values.push_back(static_cast<uint8_t>(k));
            }
            std::vector<Piece> pieces;
            for (size_t i = 0; i < items_.size(); ++i) {
                const Item& item = items_[i];
                const Node& node = nodes_[item.node];
                size_t next = 0;
                for (Piece piece : item.call->pieces) {
                    each_tensor(piece, [&](Tensor& tensor) {
                        const size_t place = item.call->places[next++];
                        if (place == kFixed) {
                            recorder.constant(tensor);
                        } else {
                            tensor.storage = all[node.reads[place]];
                        }
                    });
                    std::visit(
                        [&](auto& one) {
                            one.node = static_cast<int>(i);
                        },
                        piece
                    );
                    pieces.push_back(std::move(piece));
                }
            }
            const size_t alone = pieces.size();  // the commands without a joint list
            std::vector<const Storage*> read;
            for (size_t k = 0; k < all.size(); ++k) {
                if (wanted >> k & 1) {
                    read.push_back(all[k].get());
                } else if (values_[k].made) {
                    all[k].reset();
                }
            }

            struct Scope {
                explicit Scope(const Numerics& now) {
                    numerics::push(now);
                }

                ~Scope() {
                    numerics::pop();
                    Recorder::current() = nullptr;
                }
            };

            const Scope scope(numerics_);
            Recorder::current() = &recorder;
            device.join(std::move(pieces), [&](const Tensor& out) {
                return std::ranges::count(read, out.storage.get()) != 0;
            });
            for (const Recorder::Together& one : recorder.together) {
                const auto [first, last] = std::ranges::minmax(one.nodes);
                if (first == last) {
                    continue;
                }
                for (int i = first == 0 ? 0 : first + 1; i <= last; ++i) {
                    joint->spanned |= 1u << i;
                }
            }
            if (
                joint->spanned != 0 && recorder.broken().empty() &&
                recorder.steps() < alone
            ) {
                joint->list = std::make_unique<const Recording>(recorder.list(ids));
                ++lists;
            } else {
                joint->spanned = 0;
            }
            return joint;
        }

        void Line::end() {
            if (is_giver()) {
                return;
            }
            const Lock lock = locked();
            try {
                resolve(false);
            } catch (...) {  // the cards are lost, or a signal's: as what is not done
            }
            clear();
            drop_lists();
        }

        bool Line::forget() {
            if (is_giver()) {  // it gives by one of them
                const bool any = !stale_ && nodes_.size() > 1;
                stale_ = true;
                return any;
            }
            const Lock lock = locked();
            resolve(false);
            const bool any = nodes_.size() > 1;
            drop_lists();
            return any;
        }

    }  // namespace

    std::shared_ptr<const Single> single_of(
        std::shared_ptr<const Listed> list, const Recorder& from
    ) {
        // a command that is not told would be left out
        if (!list->is_plain() || from.pieces.size() != list->steps()) {
            return nullptr;
        }
        auto made = std::make_shared<Single>();
        made->pieces = from.pieces;
        for (const Note& note : list->results()) {
            made->results.push_back(list->place_of(note.id));
        }
        static const auto nobody = std::make_shared<Storage>();
        bool whole = true;
        size_t writes = 0;
        const auto read = [&](Tensor& tensor) {
            const uint64_t id = static_cast<const CardStorage&>(*tensor.storage).id;
            const size_t at = list->place_of(id);
            if (at != list->outside()) {
                whole = whole && !made->is_result(at);  // nor does one read another's
                made->places.push_back(at);
                tensor.storage = nobody;  // there is one: each_tensor() asks
                return;
            }
            made->places.push_back(kFixed);
            whole = whole && from.is_constant(tensor);
        };
        const auto write = [&](Tensor& tensor) {
            const uint64_t id = static_cast<const CardStorage&>(*tensor.storage).id;
            made->places.push_back(list->place_of(id));
            whole = whole && made->is_result(made->places.back());
            tensor.storage = nobody;
            ++writes;
        };
        for (Piece& piece : made->pieces) {
            each_tensor(piece, read, write);
            const auto* const map = std::get_if<HeldMap>(&piece);
            made->maps = made->maps || map != nullptr;
            whole = whole && (map == nullptr || map->outputs.size() == 1);
            made->rounds = made->rounds || (
                map != nullptr && map->program.steps.size() == 1 &&
                map->inputs.size() == 1 && map->inputs[0].dtype() == DType::fp32 &&
                map->outputs[0].dtype() == DType::bf16
            );
        }
        // each result is made once
        std::vector<size_t> once = made->results;
        std::ranges::sort(once);
        whole = whole && writes == once.size() && std::ranges::all_of(
            once, [&](size_t place) {
                return std::ranges::count(made->places, place) == 1;
            }
        );
        made->list = std::move(list);
        return whole ? made : nullptr;
    }

    std::optional<Listed::Tensors> hold(
        const std::shared_ptr<const Single>& call,
        Listed::Held given,
        Listed::Given into
    ) {
        return g_on ? line().hold(call, given, into) : std::nullopt;
    }

    bool set_on(bool on) {
        waiting::give();
        return g_on.exchange(on);
    }

    std::pair<size_t, size_t> set_behind(size_t begins, size_t goes_on) {
        return {g_begins.exchange(begins), g_goes_on.exchange(goes_on)};
    }

    void leave() {
        waiting::any = false;
        place_of_line() = new Line;  // what the parent holds is the parent's
    }

    bool forget() {
        return line().forget();
    }

    std::vector<std::pair<std::string, int64_t>> counts() {
        const Line& of = line();
        return {{"held", of.held}, {"joined", of.joined}, {"joint lists", of.lists},
                {"asked late", waiting::late}};
    }

}  // namespace knn::face::line

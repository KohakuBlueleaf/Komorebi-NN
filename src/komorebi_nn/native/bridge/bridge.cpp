#include "bridge/bridge.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string_view>

#include "bridge/card/pages.hpp"
#include "bridge/crossings.hpp"
#include "bridge/hints.hpp"
#include "bridge/numerics.hpp"
#include "bridge/placing.hpp"
#include "bridge/recorder.hpp"
#include "kernels/common/groups.h"

namespace knn {
    namespace {

        // The shape whose elements a draw numbers (Draw): the last dim's size rounded
        // up.
        Dims numbered(Dims shape, bool shares) {
            const int64_t by = shares ? 32 : 2;
            if (!shape.empty()) {
                int64_t& last = shape[shape.size() - 1];
                last = (last + by - 1) / by * by;
            }
            return shape;
        }

        constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
        const Placement kSame = Placement::same();
        // Open terms take at most so much of a card before they are summed.
        constexpr int64_t kMostOpen = int64_t(256) << 20;

        [[noreturn]] void refuse(const std::string& why) {
            throw Error(why);
        }

        void require(bool ok, const char* why) {
            if (!ok) {
                refuse(why);
            }
        }

        // Where an input that broadcasts to a tensor placed `at` goes: whole on every
        // card when it has size 1 along the split dim.
        Placement beside(const Dims& shape, Placement at) {
            return at.kind == Placement::kSplit && shape[at.at] == 1 ? kSame : at;
        }

        // What a term is held in until the cards' terms are combined.
        DType term_type(DType t) {
            return is_float(t) ? DType::fp32 : DType::i32;
        }

        // `shape` without the dims of `dims`, or with them of size 1.
        Dims reduced(const Dims& shape, uint32_t dims, bool keep) {
            Dims out;
            for (int i = 0; i < shape.size(); ++i) {
                if (!(dims >> i & 1)) {
                    out.push_back(shape[i]);
                } else if (keep) {
                    out.push_back(1);
                }
            }
            return out;
        }

        // The count of the dims from `from` on.
        int64_t count_from(const Dims& shape, int from) {
            int64_t n = 1;
            for (int i = from; i < shape.size(); ++i) {
                n *= shape[i];
            }
            return n;
        }

        bool same_tensor(const Tensor& a, const Tensor& b) {
            return (
                a.storage == b.storage && a.offset == b.offset && a.shape == b.shape &&
                a.dtype == b.dtype
            );
        }

    }  // namespace

    const char* name(DType t) {
        constexpr const char* names[] = {"bf16", "fp32", "i32", "u8", "bfp8", "bfp4"};
        return names[static_cast<int>(t)];
    }

    int64_t bytes_of(DType t, int64_t count) {
        switch (t) {
            case DType::bf16:
                return 2 * count;
            case DType::u8:
                return count;
            case DType::bfp8:
                return (count + 15) / 16 * 17;
            case DType::bfp4:
                return (count + 15) / 16 * 9;
            default:
                return 4 * count;
        }
    }

    std::string Placement::str() const {
        switch (kind) {
            case kSame:
                return "same";
            case kOne:
                return "one(" + std::to_string(at) + ")";
            case kSplit:
                return "split(" + std::to_string(at) + ")";
            default:
                return "partial";
        }
    }

    const char*& current_op() {
        thread_local const char* op = nullptr;
        return op;
    }

    // Each copy with the tensor of the storage it is of.
    struct Storage::Copies {
        struct Copy {
            int64_t offset;
            Dims shape, order;  // empty: the copy's dims are in the tensor's order
            int bits;           // its numbers are rounded to, or 0
            Phases by;
            Tensor copy;
            uint64_t used;
        };

        std::vector<Copy> list;
        // Lookups of a weight since the last write, and how many come before a copy
        // in rows; of any other tensor what they have paid of one.
        int lookups = 0, wait = 1;
        float paid = 0;
    };

    // The Bridge's own storage: no device sees it.
    struct Bridge::Terms : Storage {
        Tensor terms;  // null once summed
        Tensor sum;    // null until then
        DType dtype;   // of the sum
        crossings::Maker maker;

        Terms() {
            ++opens_;
        }

        ~Terms() override {
            opens_.fetch_sub(1, std::memory_order_release);
        }
    };

    std::unique_lock<std::mutex> Bridge::with_terms() {
        std::unique_lock<std::mutex> lock(terms_lock_, std::try_to_lock);
        if (!lock) {
            device_->aside([&] {
                lock.lock();
            });
        }
        return lock;
    }

    Bridge::Bridge(std::unique_ptr<Device> device, int64_t split_from) :
        device_(std::move(device)),
        cards_(device_->cards()),
        split_from_(split_from),
        rates_(device_->rates()),
        looks_in_rows_([] {
            const char* asked = std::getenv("KOMOREBI_NN_LOOKUP_COPIES");
            return asked == nullptr || std::string_view(asked) != "0";
        }()) {
    }

    // ---- placement ----

    Placement Bridge::placement_for(DType dtype, const Dims& shape) const {
        if (cards_ > 1 && bytes_of(dtype, shape.count()) >= split_from_) {
            for (int i = 0; i < shape.size(); ++i) {
                if (shape[i] >= cards_) {
                    return Placement::split(i);
                }
            }
        }
        return kSame;
    }

    bool Bridge::stays_whole(const Input& in, double made) const {
        if (in.base.storage->role != Storage::Role::data) {
            return false;
        }
        const int64_t count = std::min(in.shape().count(), in.base.count());
        const auto from = static_cast<double>(split_from_);
        const auto bytes = static_cast<double>(bytes_of(in.dtype(), count));
        return (
            bytes_of(DType::fp32, count) >= split_from_ / 4 &&
            made <= std::max(4 * from, 1.5 * bytes)  // the same with its padding
        );
    }

    Placement Bridge::normal(Placement p) const {
        return cards_ == 1 && p.kind != Placement::kPartial ? kSame : p;
    }

    double Bridge::share(int64_t n) const {
        return n ? static_cast<double>((n + cards_ - 1) / cards_) / n : 1;
    }

    const Input& Bridge::usable(const Input& in) const {
        require(!in || !is_open(in), "a call was given a tensor with open terms");
        if (in && in.base.storage->failure()) {
            throw Error(*in.base.storage->failure());
        }
        return in;
    }

    double Bridge::seconds(double bytes, double multiplies) const {
        return std::max(bytes / rates_.memory, multiplies / rates_.multiplies);
    }

    double Bridge::crossing(double bytes) const {
        return rates_.start + bytes / rates_.link;
    }

    // The rules, in their order (docs/internals/bridge.md, "Where a tensor lies"): what
    // the user placed is not moved while another way is left; a call follows the split
    // its operands have, and a way that leaves it pays for the way back; of operands
    // that every card has whole, a large result is split and a small one is not, but
    // for work that pays for bringing it back; weights, and what is made of them alone,
    // are no such operands.
    Way Bridge::choose(
        const std::vector<Way>& ways, Inputs inputs, double seconds, double made
    ) {
        for (const Input& in : inputs) {
            usable(in);
        }
        ++counters_.calls;
        if (cards_ == 1) {
            return ways.back();
        }
        std::vector<Lies> now;
        bool split = false, data = false, stays = false;
        for (const Input& in : inputs) {
            now.push_back(in ? lies(in, cards_) : Lies{});
            // one that was gathered before is whole as well
            const bool whole = now.back().kept && now.back().at == kSame;
            split = split || (in && !whole && !copy_of(in.base, kSame));
            data = data || (in && in.base.storage->role == Storage::Role::data);
            stays = stays || (in && stays_whole(in, made));
        }
        const bool splits = !split && data && made >= split_from_ && !stays;

        struct Price {
            bool follows = false;  // reads what is split where it is, and stays there
            int leaves = 0;        // operands the user placed that it moves
            double time = 0;
        };

        // measured: what a second card's commands and the waits between them cost a
        // step for each call that leaves data every card has whole
        constexpr double kLeaves = 5e-5;
        std::vector<Price> prices;
        bool any = false;
        for (const Way& way : ways) {
            Price price;
            double moves = 0;
            bool reads = false;
            for (size_t k = 0; k < inputs.size(); ++k) {
                if (!inputs[k]) {
                    continue;
                }
                const double take = moving(inputs[k], now[k], way.inputs[k]);
                const auto role = inputs[k].base.storage->role.load();
                price.leaves += take > 0 && role == Storage::Role::placed;
                moves += take;
                reads = reads || (now[k].at == way.inputs[k] && !(now[k].at == kSame));
            }
            price.follows = (moves == 0 && reads && way.out.kind == Placement::kSplit);
            price.time = way.part * seconds + way.more + moves;
            if (way.bytes && !(way.open && reads)) {
                price.time += crossing(way.bytes);
            }
            any = any || price.follows;
            prices.push_back(price);
        }
        size_t best = ways.size();
        for (size_t k = 0; k < ways.size(); ++k) {
            Price& price = prices[k];
            const bool parts = ways[k].out.kind == Placement::kSplit;
            if (parts && ways[k].part >= 1) {
                continue;  // a dim of 1: all of it on one card
            }
            if (parts && !price.follows && (any || !(split || splits))) {
                price.time += crossing(made / 4);  // back to where the others are
            }
            if (splits && !parts) {
                price.time += 1e9;  // only where nothing can be split
            }
            if (stays && !split && parts) {
                price.time += kLeaves;
            }
            if (best == ways.size()) {
                best = k;
                continue;
            }
            const Price& least = prices[best];
            const double less = least.time - price.time, same = 1e-9 * least.time;
            const bool outer = (
                parts && ways[best].out.kind == Placement::kSplit &&
                ways[k].out.at < ways[best].out.at
            );
            if (
                price.leaves != least.leaves
                    ? price.leaves < least.leaves
                    : less > same || (less >= -same && outer)
            ) {
                best = k;
            }
        }
        return ways[best];
    }

    double Bridge::moving(const Input& in, const Lies& now, Placement at) {
        if (now.kept && (now.at == at || now.at == kSame)) {
            return 0;
        }
        if (copy_of(in.base, kSame) || (is_whole(in) && copy_of(in.base, at))) {
            return 0;
        }
        const int64_t count = (
            now.kept ? std::min(in.shape().count(), in.base.count()) : in.base.count()
        );
        // of two cards each sends its half, or what the other needs of it
        const double sent = now.kept && !(at == kSame) ? 1.0 / cards_ : 1;
        return crossing(sent * bytes_of(in.dtype(), count) / cards_);
    }

    // ---- copies ----

    Tensor Bridge::copy_of(
        const Tensor& base, Placement at, const Dims& order, int bits, const Phases& by
    ) {
        std::lock_guard<std::mutex> hold(copies_lock_);
        if (base.storage->copies) {
            for (auto& c : base.storage->copies->list) {
                if (
                    c.copy.placement == at && c.offset == base.offset &&
                    c.shape == base.shape && c.order == order && c.bits == bits &&
                    c.by == by && c.copy.dtype == base.dtype
                ) {
                    c.used = ++clock_;
                    return c.copy;
                }
            }
        }
        return {};
    }

    namespace {

        // The dims of a weight [O, I, ..], its taps first.
        Dims in_taps(int rank) {
            Dims order;
            for (int d = 2; d < rank; ++d) {
                order.push_back(d);
            }
            order.push_back(0);
            order.push_back(1);
            return order;
        }

    }  // namespace

    Tensor Bridge::kept(
        const Tensor& base, Placement at, const Dims& order, int bits, const Phases& by
    ) {
        if (order.empty() && base.placement == at && bits >= 0) {
            return base;
        }
        Recorder* const recorder = Recorder::current();
        // of what a graph is given: looked up again at each run, not made by its list
        const bool given = recorder != nullptr && recorder->is_given(base);
        const bool constant = recorder != nullptr && recorder->is_constant(base);
        if (given && recorder->has_written(base)) {  // a list has its copies first
            Recorder::breaks("a copy of what the calls have written");
        }
        Tensor copy = copy_of(base, permuted(at, order), order, bits, by);
        if (copy) {
            ++counters_.copies_used;
        } else {
            const Recorder::Pause pause(given || constant);
            if (by.groups) {
                if (order.size() > 1 && by.joined == 1) {
                    // the weight as a convolution takes it, there after a forward
                    const Dims taps = permuted(order, in_taps(order.size()));
                    const Tensor tiles = kept(base, at, taps, bits);
                    copy = phased(tiles, permuted(base.shape, order), by, bits);
                } else {
                    copy = phased(permuted(located(Input(base), at), order), by, bits);
                }
            } else if (bits == kLookedUp) {
                copy = rows_of(kept(base, at));
            } else if (bits == kInRows) {
                copy = in_line(Input(base), base.placement, Call::write, 0).base;
            } else if (order.empty()) {
                copy = exchanged(base, at, base.dtype);
            } else {
                Dims across = order;
                const int last = across.size() - 1;
                std::swap(across[last - 1], across[last]);
                const bool one = Joined::in(bits).count == 1;
                const Tensor other =

                    one ? copy_of(base, permuted(at, across), across, bits) : Tensor{};
                // a weight is laid anew after each step of its optimizer
                std::vector<uint64_t> key{other ? 1u : 0u, uint32_t(bits)};
                key.insert(key.end(), {uint32_t(at.kind), uint32_t(at.at)});
                key.insert(key.end(), order.begin(), order.end());
                key.insert(key.end(), base.shape.begin(), base.shape.end());
                copy = device_->made_of(other ? other : base, key, [&] {
                    return (
                        other
                            ? turned(
                                other, base.shape[static_cast<int>(across[last])], bits
                            )
                            : laid(permuted(located(Input(base), at), order), bits)
                    );
                });
            }
            // A weight is split because there is no room for it whole: what is gathered of
            // it goes after the call. Kept, it would be gone by the next step all the
            // same, and leave the free memory in pieces.
            const bool spread = base.storage->role == Storage::Role::spread;
            if (!spread || at == base.placement) {
                keep(base, copy, order, bits, by);
            }
        }
        if (given) {
            recorder->copied(base, at, order, bits, by, copy);
        } else if (constant) {
            recorder->constant(copy);
        }
        return copy;
    }

    void Bridge::keep(
        const Tensor& base,
        const Tensor& copy,
        const Dims& order,
        int bits,
        const Phases& by
    ) {
        std::lock_guard<std::mutex> hold(copies_lock_);
        auto& copies = base.storage->copies;
        if (!copies) {
            copies = std::make_shared<Storage::Copies>();
        }
        if (copies->list.empty()) {
            std::erase_if(with_copies_, [](const auto& s) {
                return s.expired();
            });
            with_copies_.push_back(base.storage);
        }
        copies->list.push_back({
            base.offset,
            base.shape,
            order,
            bits,
            by,
            copy,
            ++clock_
        });
    }

    Tensor Bridge::rows_of(const Tensor& base) {
        const Tensor out = device_->empty(base.dtype, base.shape, base.placement, true);
        device_->move(Operand(base, cards_), out);
        return out;
    }

    void Bridge::looked_up(const std::shared_ptr<Storage>& storage, float share) {
        std::lock_guard<std::mutex> hold(copies_lock_);
        auto& copies = storage->copies;
        if (!copies) {
            copies = std::make_shared<Storage::Copies>();
        }
        if (storage->by_rows) {
            return;
        }
        ++copies->lookups;
        copies->paid += share;
        storage->by_rows = (
            storage->role == Storage::Role::data ? copies->paid >= 1
                                                 : copies->lookups >= copies->wait
        );
    }

    void Bridge::hold_back(Storage& storage) {
        storage.copies->lookups = 0;
        storage.copies->paid = 0;
        storage.copies->wait = kLookupsAfter;
        storage.by_rows = false;
    }

    Operand Bridge::table(const Input& in, const Operand& from, int64_t rows_read) {
        const auto& storage = in.base.storage;
        Recorder* const recorder = Recorder::current();
        const bool given = recorder != nullptr && recorder->is_given(in.base);
        // Of a copy's cost: a row out of tiles takes about four times what laying one in
        // rows does, and the copy's command as long as so many tiles' rows.
        constexpr int64_t kCommand = 16384;
        const int64_t tiles = (in.base.shape[1] + 31) / 32;
        const float share = (
            4.0f * rows_read * tiles / (in.base.shape[0] * tiles + kCommand)
        );
        // a list's lookups are all as its first: it is given again where that holds
        const bool rows = (
            given ? recorder->looks_up(in.base, storage->by_rows, share)
                  : +storage->by_rows
        );
        looked_up(storage, share);
        if (!rows) {
            return from;
        }
        try {
            Operand out = from;
            out.base = kept(in.base, from.base.placement, {}, kLookedUp);
            return out;
        } catch (const OutOfMemory&) {
            Recorder::breaks("a lookup without room for its copy in rows");
            std::lock_guard<std::mutex> hold(copies_lock_);
            hold_back(*storage);
            return from;
        }
    }

    void Bridge::written(const Tensor& t) {
        std::vector<Storage::Copies::Copy> dropped;  // freed after the lock
        std::lock_guard<std::mutex> hold(copies_lock_);
        if (t.storage->copies) {
            dropped.swap(t.storage->copies->list);
            if (t.storage->copies->lookups) {
                hold_back(*t.storage);
            }
        }
    }

    bool Bridge::drop_a_copy() {
        Tensor dropped;
        std::vector<std::shared_ptr<Storage>> held;
        std::lock_guard<std::mutex> hold(copies_lock_);
        Storage* from = nullptr;
        size_t oldest = 0;
        const auto before = [](const auto& a, const auto& b) {
            const bool first = a.bits == kLookedUp, second = b.bits == kLookedUp;
            return first != second ? first : a.used < b.used;
        };
        for (const auto& weak : with_copies_) {
            const auto storage = weak.lock();
            if (!storage || !storage->copies) {
                continue;
            }
            held.push_back(storage);
            auto& list = storage->copies->list;
            for (size_t k = 0; k < list.size(); ++k) {
                if (!from || before(list[k], from->copies->list[oldest])) {
                    from = storage.get();
                    oldest = k;
                }
            }
        }
        if (!from) {
            return false;
        }
        auto& list = from->copies->list;
        if (list[oldest].bits == kLookedUp) {
            hold_back(*from);
        }
        dropped = std::move(list[oldest].copy);
        list.erase(list.begin() + static_cast<std::ptrdiff_t>(oldest));
        return true;
    }

    bool Bridge::drop_plans() {
        const bool lists = forget_calls && forget_calls();
        return device_->forget_plans() || lists;
    }

    template <class Fn>
    auto Bridge::with_room(Fn&& call) {
        bool planned_anew = false;  // the call itself keeps a plan: dropped once
        for (;;) {
            try {
                return call();
            } catch (const OutOfMemory&) {
                if (
                    !drop_a_copy() &&
                    (std::exchange(planned_anew, true) || !drop_plans())
                ) {
                    throw;
                }
            }
        }
    }

    void Bridge::with_room_for(const std::function<void()>& call) {
        with_room(call);
    }

    Tensor Bridge::fresh(
        DType dtype, const Dims& shape, Placement placement, bool rows
    ) {
        const Placement at = normal(placement);
        // rows have no empty places
        const bool lines = rows || (cards_ > 1 && part_empty(shape, at, cards_));
        return with_room([&] {
            return device_->empty(dtype, shape, at, lines);
        });
    }

    Tensor Bridge::fresh_sum(const Tensor& terms, DType dtype) {
        return with_room([&] {
            return device_->empty_sum(terms, dtype);
        });
    }

    Input Bridge::fresh_as(
        const Input& like, DType dtype, const Dims& shape, Placement at
    ) {
        // whole numbers always lie in rows: that says something of bytes alone
        const bool rows = (
            like.base.layout == Layout::row &&
            (is_float(like.dtype()) || dtype == DType::u8)
        );
        const auto [stored, there] = stored_at(like, shape, normal(at));
        return {fresh(dtype, stored, there, rows), View::whole(shape)};
    }

    std::vector<Tensor> Bridge::exchanged(
        std::span<const Tensor> in, Placement at, DType dtype
    ) {
        const crossings::Exchange exchange;
        std::vector<Tensor> from, to, out;
        for (const Tensor& each : in) {
            exchange.add(each, at, cards_);
            out.push_back(fresh(dtype, each.shape, at, each.layout == Layout::row));
            if (each.count()) {
                from.push_back(each);
                to.push_back(out.back());
                counters_.exchanged_bytes += bytes_of(each.dtype, each.count());
            }
        }
        if (!from.empty()) {
            ++counters_.exchanges;
            with_room([&] {
                device_->exchange(from, to);
            });
        }
        return out;
    }

    Tensor Bridge::exchanged(const Tensor& in, Placement at, DType dtype) {
        if (is_block_float(in.dtype)) {  // a cut may go through its tiles
            const bool stays = is_block_float(dtype);
            const Tensor whole = recoded(in, DType::bf16);
            const Tensor there = exchanged(whole, at, stays ? DType::bf16 : dtype);
            return stays ? recoded(there, dtype) : there;
        }
        return exchanged({&in, 1}, at, dtype)[0];
    }

    Tensor Bridge::combined(const Tensor& partial, DType dtype, bool open) {
        if (open && partial.placement.combine == Placement::kSum && is_float(dtype)) {
            const auto hold = with_terms();
            return opened(partial, dtype);
        }
        return exchanged(partial, placement_for(dtype, partial.shape), dtype);
    }

    // ---- open terms ----

    Tensor Bridge::opened(const Tensor& partial, DType dtype) {
        const auto held = std::make_shared<Terms>();
        held->terms = partial;
        held->dtype = dtype;
        held->maker = crossings::Maker::here();
        open_.push_back(held);
        open_bytes_ += bytes_of(partial.dtype, partial.count());
        if (open_bytes_ > kMostOpen) {
            close_terms();
        }
        return {dtype, partial.layout, partial.placement, partial.shape, held};
    }

    void Bridge::close_terms() {
        std::vector<std::shared_ptr<Terms>> left;  // but those nobody holds any more
        for (const auto& weak : open_) {
            if (auto one = weak.lock(); one && one->terms) {
                left.push_back(std::move(one));
            }
        }
        for (const DType dtype : {DType::fp32, DType::bf16}) {
            const crossings::Exchange exchange;
            std::vector<Tensor> terms, sums;
            for (const auto& one : left) {
                if (one->dtype == dtype) {
                    exchange.add(one->terms, kSame, cards_, one->maker);
                    terms.push_back(one->terms);
                    sums.push_back(fresh_sum(one->terms, dtype));
                    counters_.exchanged_bytes += (
                        bytes_of(one->terms.dtype, one->terms.count())
                    );
                }
            }
            if (terms.empty()) {
                continue;
            }
            ++counters_.exchanges;
            with_room([&] {
                device_->combine(terms, sums);
            });
            size_t k = 0;
            for (const auto& one : left) {
                if (one->dtype == dtype) {
                    one->sum = sums[k++];
                    one->terms = {};
                }
            }
        }
        open_.clear();
        open_bytes_ = 0;
    }

    bool Bridge::has_terms(const Input& in) {
        const auto hold = with_terms();
        return is_open(in) && static_cast<Terms&>(*in.base.storage).terms;
    }

    Input Bridge::closed(const Input& in) {
        if (!is_open(in)) {
            return in;
        }
        const auto hold = with_terms();
        const auto& held = static_cast<const Terms&>(*in.base.storage);
        if (held.terms) {
            close_terms();
        }
        return {held.sum, in.view};
    }

    Tensor Bridge::on_terms(const Expr& expr, Inputs inputs) {
        const auto hold = with_terms();
        std::vector<Operand> from;
        for (const Input& in : inputs) {
            Tensor terms = static_cast<const Terms&>(*in.base.storage).terms;
            if (!terms) {
                return {};
            }
            terms.placement = kSame;  // each card works on its own
            from.emplace_back(terms, cards_);
        }
        const Tensor& like = from[0].base;
        const Tensor out = fresh(like.dtype, like.shape, kSame);
        const Operand to(out, cards_);
        ++counters_.calls;
        with_room([&] {
            device_->map(expr.lower(), from, {&to, 1});
        });
        Tensor partial = out;
        partial.placement = Placement::partial();
        return opened(partial, inputs[0].dtype());
    }

    Tensor Bridge::widened(const Input& in) {
        const auto hold = with_terms();
        const Tensor terms = static_cast<const Terms&>(*in.base.storage).terms;
        if (!terms || terms.dtype != DType::fp32) {
            return {};
        }
        open_bytes_ -= bytes_of(terms.dtype, terms.count());  // opened() counts them
        return opened(terms, DType::fp32);
    }

    // ---- operands ----

    Tensor Bridge::contiguous(const Operand& in) {
        require(
            !is_block_float(in.dtype()), "a block float's elements are moved in full"
        );
        const Tensor out = fresh(in.dtype(), in.shape, in.placement);
        if (out.count()) {
            with_room([&] {
                device_->move(in, out);
            });
        }
        return out;
    }

    Operand Bridge::located(const Input& in, Placement at) {
        usable(in);
        at = normal(at);
        const Dims& shape = in.shape();
        if (shape.count() == 0) {
            return {fresh(in.dtype(), shape, at), cards_};
        }
        Operand out;
        out.base = in.base;
        out.shape = shape;
        out.placement = at;
        const Lies now = lies(in, cards_);
        if (now.kept && now.at == at) {
            out.views = now.views;
        } else if (now.kept && now.at == kSame) {
            out.views = parts_of(in.view, at, cards_);
        } else if (is_whole(in) && (at == kSame || !copy_of(in.base, kSame))) {
            out = Operand(kept(in.base, at), cards_);
        } else if (
            now.kept && shape.count() < in.base.count() && !copy_of(in.base, kSame)
        ) {
            Operand here = out;
            here.placement = now.at;
            here.views = now.views;
            out = Operand(exchanged(contiguous(here), at, in.dtype()), cards_);
        } else {
            out.base = kept(in.base, kSame);
            out.views = parts_of(in.view, at, cards_);
        }
        return out;
    }

    Operand Bridge::relabeled(const Operand& in) {
        for (int c = 0; c < cards_; ++c) {
            const Dims part = in.base.local(cards_, c);
            const bool plain = (
                in.views[c].sizes.count() == 0
                    ? part.count() == 0
                    : in_order(in.views[c], part)
            );
            if (!plain) {
                return in;
            }
        }
        const Tensor t = device_->relabel(in.base, in.shape, in.placement);
        return t ? Operand(t, cards_) : in;
    }

    Operand Bridge::operand(
        const Input& in, Placement at, Call call, int position, bool apart
    ) {
        if (!in) {
            return {};
        }
        const bool block = is_block_float(in.dtype());
        if (block) {  // read where it lies, or joined whole; else a copy in full
            const Lies now = lies(in, cards_);
            const bool there = now.kept && (now.at == normal(at) || now.at == kSame);
            // 16 neighbours of a row share an exponent: rows are not cut anew
            const bool cuts = (
                is_whole(in) && at == Placement::split(in.shape().size() - 1)
            );
            const bool all = in.shape().count() == in.base.count();
            if (!there && (cuts || !all)) {
                return operand(cast(in, DType::bf16), at, call, position);
            }
        }
        Operand out = located(in, at);
        if (apart && out.base.storage == in.base.storage) {
            return {contiguous(out), cards_};
        }
        out = out.whole() ? out : relabeled(out);
        if (block && !in_whole_tiles(out, cards_)) {
            return operand(cast(in, DType::bf16), at, call, position);
        }
        return (
            out.whole() || device_->takes(call, position, out)
                ? out
                : Operand(contiguous(out), cards_)
        );
    }

    Operand Bridge::in_line(const Input& in, Placement at, Call call, int position) {
        const Operand here = operand(in, at, call, position);
        if (!in || here.base.layout != Layout::tile || !here.shape.count()) {
            return here;
        }
        const Tensor out = fresh(in.dtype(), here.shape, here.placement, true);
        with_room([&] {
            device_->move(here, out);
        });
        return {out, cards_};
    }

    Operand Bridge::image(const Input& in, Placement at, Call call, int position) {
        const Operand here = located(in, at);
        const Dims last = image_order(here.shape.size()), back = inverse(last);
        const Operand turned = relabeled(permuted(here, last));
        if (turned.whole()) {
            return permuted(turned, back);
        }
        return (
            device_->takes(call, position, here)
                ? here
                : permuted(Operand(contiguous(turned), cards_), back)
        );
    }

    Bridge::Joined Bridge::Joined::of(int64_t groups, int64_t inputs, int64_t outputs) {
        const int64_t count = nn::groups_as_one(groups, inputs, outputs);
        return count == 1 || outputs >= 1 << 16 ? Joined{} : Joined{count, outputs};
    }

    Dims Bridge::Joined::sizes(Dims weight) const {
        if (count > 1) {
            const int64_t groups = weight[0] / outputs;
            weight[0] = (groups + count - 1) / count * count * outputs;
            weight[1] *= count;
        }
        return weight;
    }

    namespace {

        // Columns of a kept weight. Cores that read one channel of different outputs at
        // a time would all read one bank where a line is as many tiles as there are
        // banks, or a part of them: lines of an odd number of tiles go over all.
        int64_t odd_tiles(int64_t columns) {
            return ((columns + 31) / 32 | 1) * 32;
        }

    }  // namespace

    Tensor Bridge::turned(const Tensor& across, int64_t rows, int bits) {
        const int last = across.shape.size() - 1;
        View given{across.shape, across.shape.strides(), 0};
        given.sizes[last] = rows;  // without what its lines are wider
        Dims swap = plain_order(last + 1);
        std::swap(swap[last - 1], swap[last]);
        const Operand from = (
            permuted(located(Input(across, given), across.placement), swap)
        );
        Dims shape = from.shape;
        shape[last] = bits ? odd_tiles(shape[last]) : shape[last];
        const Tensor out = fresh(across.dtype, shape, from.placement);
        const Input onto(out, View{from.shape, shape.strides(), 0});
        with_room([&] {
            device_->write(WriteOp::put, located(onto, from.placement), from);
        });
        return out;
    }

    void Bridge::put(
        Tensor& out, const View& to, const Tensor& from, const View& at, int bits
    ) {
        Expr e;
        const Value v = e.input(from.dtype);
        if (bits) {
            // fp32 holds 24 bits: v (2^k + 1) keeps the first 24 - k of v's
            const Value far = v * (std::ldexp(1.0, 24 - bits) + 1);
            e.output(where(abs(v) < 1e30, far - (far - v), v));
        } else {
            e.output(v);
        }
        const Input onto(out, to), of(from, at);
        out = map(e, {&of, 1}, {&from.dtype, 1}, nullptr, {&onto, 1})[0].base;
    }

    namespace {

        // The loops of one write: their sizes and steps, those of size 1 left out.
        struct Loops {
            View to, from;

            void add(int64_t size, int64_t step, int64_t source) {
                if (size != 1) {
                    to.sizes.push_back(size);
                    to.strides.push_back(step);
                    from.sizes.push_back(size);
                    from.strides.push_back(source);
                }
            }
        };

    }  // namespace

    Tensor Bridge::phased(const Operand& in, const Phases& by, int bits) {
        const Dims& given = in.shape;
        if (given.size() > 1 && by.joined == 1) {
            return (
                phased(laid(permuted(in, in_taps(given.size())), bits), given, by, bits)
            );
        }
        const Tensor whole = contiguous(in);
        if (given.size() > 1) {
            return phased(whole, given, by, bits);
        }
        const int64_t each = given[0] / by.groups, all = by.all();
        Tensor out = fresh(whole.dtype, {given[0] * all}, in.placement);
        Loops loops;
        loops.add(by.groups, all * each, each);
        loops.add(all, each, 0);
        loops.add(each, 1, 1);
        put(out, loops.to, whole, loops.from, 0);
        return out;
    }

    Tensor Bridge::phased(
        const Tensor& tiles, const Dims& given, const Phases& by, int bits
    ) {
        const int spatial = given.size() - 2;
        const int64_t all = by.all();
        const bool whole = by.joined == 1;  // tiles as they are, turned or not
        Dims from = tiles.shape.strides();
        if (whole) {
            from = permuted(from, inverse(in_taps(given.size())));
        }
        bits &= 0xFF;
        const int outputs = bits ? spatial : spatial + 1;
        const int inputs = 2 * spatial + 1 - outputs;
        const Dims sizes = by.sizes(given);
        Dims shape(sizes.begin() + 2, sizes.end());
        shape.push_back(sizes[bits ? 0 : 1]);
        shape.push_back(odd_tiles(sizes[bits ? 1 : 0]));
        const Dims steps = shape.strides();
        bool gaps = by.joined > 1;
        for (int d = 0; d < spatial; ++d) {
            gaps = gaps || given[d + 2] % by.stride[d] != 0;
        }
        Tensor out = (
            gaps
                ? filled(tiles.dtype, shape, 0, tiles.placement)
                : fresh(tiles.dtype, shape, tiles.placement)
        );
        const int64_t each = by.joined * given[1];  // channels of a phase and a group
        const int64_t some = sizes[1] / by.joined;  // inputs of one of the weight's
        // Of a dim's taps those that fill whole steps, and the last ones.
        for (int part = 0; part < 1 << spatial; ++part) {
            Loops loops;
            bool none = false;
            loops.add(by.groups, all * each * steps[outputs], sizes[1] * from[0]);
            int64_t phase = all * each;
            for (int d = 0; d < spatial; ++d) {
                const int64_t s = by.stride[d], taps = given[d + 2], full = taps / s;
                const bool rest = part >> d & 1;
                const int64_t many = rest ? 1 : full, wide = rest ? taps % s : s;
                none = none || many == 0 || wide == 0;
                phase /= by.count[d];
                // the taps are turned round: the step of tap s m + p is the last less m
                const int64_t first = rest ? full : full - 1;
                loops.to.offset += (sizes[d + 2] - 1 - first) * steps[d];
                loops.from.offset += first * s * from[d + 2];
                loops.add(many, steps[d], -s * from[d + 2]);
                loops.add(wide, phase * steps[outputs], from[d + 2]);
            }
            if (none) {
                continue;
            }
            loops.add(
                by.joined,
                given[1] * steps[outputs] + some * steps[inputs],
                some * from[0]
            );
            loops.add(given[1], steps[outputs], from[1]);
            loops.add(some, steps[inputs], from[0]);
            if (whole) {
                const Input onto(out, loops.to), of(tiles, loops.from);
                with_room([&] {
                    device_->write(
                        WriteOp::put,
                        located(onto, out.placement),
                        located(of, out.placement)
                    );
                });
            } else {
                put(out, loops.to, tiles, loops.from, bits);
            }
        }
        return out;
    }

    Operand Bridge::phases(const Input& in, const Phases& by, int bits) {
        usable(in);
        const std::optional<Dims> axes = whole_axes(in);
        const auto& steps = in.view.strides;
        const bool turned = std::any_of(steps.begin(), steps.end(), [](int64_t step) {
            return step < 0;
        });
        const Tensor copy = (
            axes && !turned
                ? kept(in.base, kSame, *axes, bits, by)
                : phased(located(in, kSame), by, bits)
        );
        if (in.shape().size() == 1) {
            return located(Input(copy), kSame);
        }
        Dims order;
        for (int d = 2; d < in.shape().size(); ++d) {
            order.push_back(d);
        }
        order.push_back(bits & 0xFF ? 0 : 1);
        order.push_back(bits & 0xFF ? 1 : 0);
        const Dims sizes = by.sizes(in.shape());
        const View view{permuted(sizes, order), copy.shape.strides(), 0};
        return permuted(located(Input(copy, view), kSame), inverse(order));
    }

    Tensor Bridge::laid(const Operand& in, int bits) {
        const Tensor whole = contiguous(in);
        if (bits == 0) {
            return whole;
        }
        const Joined joined = Joined::in(bits);
        bits &= 0xFF;
        const DType dtype = whole.dtype;
        const int columns = in.shape.size() - 1, rows = columns - 1;
        const int outputs = bits ? rows : columns, inputs = bits ? columns : rows;
        Dims shape = in.shape;
        if (joined.count > 1) {
            const Dims sizes = joined.sizes({shape[outputs], shape[inputs]});
            shape[outputs] = sizes[0];
            shape[inputs] = sizes[1];
        }
        shape[columns] = odd_tiles(shape[columns]);
        Tensor out = (
            joined.count > 1
                ? filled(dtype, shape, 0, in.placement)
                : fresh(dtype, shape, in.placement)
        );
        const auto write = [&](const View& to, const View& from) {
            put(out, to, whole, from, bits);
        };
        const Dims steps = shape.strides(), given = in.shape.strides();
        if (joined.count == 1) {
            write({in.shape, steps, 0}, View::whole(in.shape));
            return out;
        }
        // Group u of joined group q: outputs and inputs both u groups on.
        const int64_t wide = joined.outputs, each = in.shape[inputs];
        const int64_t groups = in.shape[outputs] / wide;
        const auto some = [&](int64_t first, int64_t many, int64_t count) {
            Dims sizes, to, from;
            const auto add = [&](int64_t size, int64_t step, int64_t source) {
                sizes.push_back(size);
                to.push_back(step);
                from.push_back(source);
            };
            const int64_t o = steps[outputs], i = steps[inputs];
            const int64_t line = given[outputs];
            const int64_t next = joined.count * wide;
            add(many, next * o, next * line);
            for (int d = 0; d < rows; ++d) {
                add(in.shape[d], steps[d], given[d]);
            }
            add(count, wide * o + each * i, wide * line);
            add(wide, o, line);
            add(each, i, given[inputs]);
            write({sizes, to, first * next * o}, {sizes, from, first * next * line});
        };
        const int64_t many = groups / joined.count, rest = groups % joined.count;
        if (many) {
            some(0, many, joined.count);
        }
        if (rest) {
            some(many, 1, rest);
        }
        // written elsewhere where no card holds a part of the groups for itself
        return (
            out.placement == in.placement ? out : exchanged(out, in.placement, dtype)
        );
    }

    Operand Bridge::weight(const Input& in, Placement at, int bits) {
        usable(in);
        at = normal(at);
        Dims order;
        for (int d = 2; d < in.shape().size(); ++d) {
            order.push_back(d);
        }
        const bool rounded = bits & 0xFF;  // for a flipped product, nn::Product
        order.push_back(!rounded);
        order.push_back(rounded);
        const Placement there = permuted(at, order);
        // Whatever the width of its lines; `round`: where the weight's taps are.
        const auto seen = [&](const Tensor& copy, bool round) {
            const Dims sizes = Joined::in(bits).sizes(in.shape());
            View view{permuted(sizes, order), copy.shape.strides(), 0};
            for (int k = 0; k < order.size(); ++k) {
                if (round && in.view.strides[static_cast<int>(order[k])] < 0) {
                    view.offset += (view.sizes[k] - 1) * view.strides[k];
                    view.strides[k] *= -1;
                }
            }
            return permuted(located(Input(copy, view), there), inverse(order));
        };
        const std::optional<Dims> axes = whole_axes(in);
        if (!axes) {  // for this call alone
            return seen(laid(permuted(located(in, at), order), bits), false);
        }
        const Placement whole = permuted(at, inverse(*axes));
        return seen(kept(in.base, whole, permuted(*axes, order), bits), true);
    }

    Input Bridge::fresh_image(DType dtype, const Dims& shape, Placement at) {
        at = normal(at);
        const auto there = pixel_rows(at, shape.size());
        if (shape.size() < 4 || !there) {
            return fresh(dtype, shape, at);
        }
        return {fresh(dtype, pixel_rows(shape), *there), View::whole(shape)};
    }

    Operand Bridge::new_image(DType dtype, const Dims& shape, Placement at) {
        const Dims last = image_order(shape.size()), back = inverse(last);
        const Placement there = permuted(at, last);
        const Input made = fresh_image(dtype, permuted(shape, last), there);
        return permuted(located(made, there), back);
    }

    namespace {

        // What new_image() made, as the caller gets it.
        Input image_of(const Operand& made) {
            const Dims last = image_order(made.shape.size());
            const View whole = View::whole(permuted(made.shape, last));
            return permuted(Input(made.base, whole), inverse(last));
        }

    }  // namespace

    Operand Bridge::new_like(
        const Input& like, const Dims& shape, Placement at, Call call, int position
    ) {
        const Dims order = order_of(like.view);
        const Tensor t = (
            fresh(like.dtype(), permuted(shape, order), permuted(at, order))
        );
        const Operand out = permuted(Operand(t, cards_), inverse(order));
        return (
            out.whole() || device_->takes(call, position, out)
                ? out
                : Operand(fresh(like.dtype(), shape, at), cards_)
        );
    }

    namespace {

        // A new operand as the caller gets it.
        Input result(const Operand& o, const Input& like) {
            return (
                o.shape == o.base.shape && o.whole()
                    ? Input(o.base)
                    : seen(o.base, order_of(like.view))
            );
        }

    }  // namespace

    Input Bridge::joined_heads(const Input& q, const Dims& shape, Placement at) {
        // Heads that lie joined are read as heads where one's width is whole tiles, so
        // those of such a q are joined too: the reshape that follows moves nothing.
        const bool joined = order_of(q.view) == Dims{0, 2, 1, 3};
        const bool tiles = shape.size() == 4 && shape[3] % 32 == 0;
        if (!(joined || tiles) || at == Placement::split(1)) {
            return {};
        }
        const int64_t wide = shape[1] * shape[3];
        const Tensor t = fresh(q.dtype(), {shape[0], shape[2], wide}, at);
        return {t, View{shape, {shape[2] * wide, shape[3], wide, 1}}};
    }

    Operand Bridge::target(const Input& into) {
        usable(into);
        const Lies now = lies(into, cards_);
        Operand out;
        out.shape = into.shape();
        if (now.kept) {
            out.base = into.base;
            out.placement = now.at;
            out.views = now.views;
        } else {
            out.base = copy_of(into.base, kSame);
            if (!out.base) {
                out.base = exchanged(into.base, kSame, into.dtype());
            }
            out.views.assign(cards_, into.view);
        }
        written(into.base);
        return out;
    }

    // ---- tensors ----

    Tensor Bridge::empty(DType dtype, const Dims& shape, Placement placement) {
        placement = normal(placement);
        require(
            placement.kind != Placement::kSplit || placement.at < shape.size(),
            "a tensor is split along a dim it does not have"
        );
        require(
            placement.kind != Placement::kOne || placement.at < cards_,
            "a tensor is placed on a card that is not open"
        );
        return fresh(dtype, shape, placement, read_by_row(dtype, shape));
    }

    Tensor Bridge::upload(
        const void* data, DType dtype, const Dims& shape, Placement placement
    ) {
        const Tensor out = empty(dtype, shape, placement);
        if (out.count()) {
            ++counters_.uploads;
            device_->upload(data, out);
        }
        return out;
    }

    void Bridge::download(const Input& in, void* data) {
        usable(in);
        if (in.shape().count()) {
            ++counters_.downloads;
            const Tensor t = dense(in);
            device_->download(t, data);
            usable(t);
        }
    }

    Tensor Bridge::place(const Input& in, Placement at, Storage::Role role) {
        if (is_block_float(in.dtype())) {
            const Tensor there = place(cast(in, DType::bf16), at, role);
            return recoded(there, in.dtype());
        }
        at = normal(at);
        const Lies now = lies(usable(in), cards_);
        const bool crosses = now.kept && !(now.at == at) && !(now.at == kSame);
        const Tensor out = (
            crosses
                ? exchanged(dense(in), at, in.dtype())
                : contiguous(operand(in, at, Call::write, 1))
        );
        out.storage->role = role;
        return out;
    }

    Tensor Bridge::dense(const Input& in) {
        const Operand o = operand(in, lies(usable(in), cards_).at, Call::write, 1);
        return o.whole() ? o.base : contiguous(o);
    }

    Tensor Bridge::move(const Input& in) {
        ++counters_.calls;
        const Operand o = operand(in, lies(usable(in), cards_).at, Call::write, 1);
        return contiguous(o);
    }

    // ---- map ----

    std::vector<Input> Bridge::map(
        const Expr& expr,
        Inputs inputs,
        std::span<const DType> dtypes,
        const Dims* shape,
        Inputs into_asked
    ) {
        Dims out_shape = shape ? *shape : Dims{};
        for (const Input& in : inputs) {
            out_shape = broadcast(out_shape, in.shape());
        }
        require(
            !shape || out_shape == *shape, "map: an input is larger than the output"
        );
        require(
            expr.inputs() == static_cast<int>(inputs.size()), "map: wrong input count"
        );
        Program program = expr.lower();
        std::vector<Input> into(into_asked.begin(), into_asked.end());
        const size_t results = dtypes.size();
        require(program.outputs.size() == results, "map: wrong output count");
        auto given = [&](size_t k) {
            return k < into.size() && into[k];
        };
        for (size_t k = 0; k < results; ++k) {
            require(
                is_float(dtypes[k]) == (program.output_kinds[k] == Kind::f),
                "map: an output's dtype is not of its value's kind"
            );
            require(
                !given(k) ||
                    (into[k].shape() == out_shape && into[k].dtype() == dtypes[k]),
                "map: what an output is written through has another shape or dtype"
            );
        }
        if (out_shape.count() == 0) {
            std::vector<Input> none;
            for (size_t k = 0; k < results; ++k) {
                none.push_back(
                    given(k) ? into[k] : Input(fresh(dtypes[k], out_shape, kSame))
                );
            }
            return none;
        }

        const bool halves = program.halves();
        const int last = out_shape.size() - 1;
        if (halves) {
            require(
                last >= 0 && out_shape[last] % 2 == 0,
                "map: turn_halves takes an even last dim"
            );
            std::vector<DType> all(dtypes.begin(), dtypes.end());
            for (const Input& in : inputs) {
                all.push_back(in.dtype());
            }
            bool apart = !halves_together(all, out_shape[last]);
            for (size_t k = 0; k < results; ++k) {
                apart = apart || given(k);
            }
            if (apart) {
                return map_halves_apart(program, inputs, dtypes, out_shape, into);
            }
        }

        // Weights by patches, and numbers: the matrices that they lie in, tile by tile.
        const auto patches_all = [&](const Input& in) {
            return in.shape() == out_shape && by_patches(in);
        };
        const bool matrices = program.draws.empty() && !halves &&
            std::any_of(inputs.begin(), inputs.end(), patches_all) &&
            std::all_of(inputs.begin(),
                        inputs.end(),
                        [&](const Input& in) {
                            return in.shape().count() == 1 || patches_all(in);
                        }) &&
            std::all_of(into.begin(),
                        into.end(),
                        [&](const Input& to) {
                            return !to || patches_all(to);
                        }) &&
            std::none_of(program.steps.begin(), program.steps.end(), [](const Step& s) {
                return s.op == Op::index || s.op == Op::turn_pairs;
            });
        if (matrices) {
            const auto matrix = [&](const Input& in) {
                return !in ? in
                    : in.shape().count() == 1
                    ? Input(in.base, View{{1, 1}, {0, 0}, in.view.offset})
                    : Input(in.base);
            };
            std::vector<Input> from, to;
            std::transform(
                inputs.begin(), inputs.end(), std::back_inserter(from), matrix
            );
            std::transform(into.begin(), into.end(), std::back_inserter(to), matrix);
            const Dims lies{out_shape[0], count_from(out_shape, 1)};
            std::vector<Input> made = map(expr, from, dtypes, &lies, to);
            for (Input& in : made) {
                in = of_patches(in.base, out_shape);
            }
            return made;
        }

        std::vector<Input> aligned;
        for (const Input& in : inputs) {
            aligned.push_back(with_rank(usable(in), out_shape.size()));
        }

        std::optional<Seam> seam;
        for (size_t n = 0; n < aligned.size() && cards_ > 1 && !seam; ++n) {
            seam = seam_of(aligned[n], cards_);
        }
        for (const Step& s : program.steps) {
            if (s.op == Op::index && s.a == (seam ? seam->dim : -1)) {
                seam.reset();
            }
        }
        if (halves && seam && seam->dim == last) {
            seam.reset();
        }
        for (Draw& draw : program.draws) {
            const uint64_t drawn = random_count(out_shape, draw.shares);
            if (drawn > uint64_t{1} << 33) {
                throw Error(
                    std::to_string(drawn) +
                    " random numbers: a call draws at most 2^33. Split the tensor"
                );
            }
            require(
                draw.offset % 2 == 0 &&
                    (draw.offset >> 1 & 0xFFFFFFFF) + drawn / 2 <= uint64_t{1} << 32,
                "map: a draw's offset is odd, or its counter's low word wraps"
            );
            draw.steps = numbered(out_shape, draw.shares).strides();
        }
        if (seam) {
            for (Draw& draw : program.draws) {
                const View view{out_shape, draw.steps, 0};
                draw.steps = unfolded(Input(aligned[0].base, view), *seam).view.strides;
            }
            out_shape = unfolded(out_shape, *seam);
            for (Input& in : aligned) {
                in = unfolded(in, *seam);
            }
            for (Input& to : into) {
                to = to ? unfolded(to, *seam) : to;
            }
            for (Step& s : program.steps) {
                s.a += s.op == Op::index && s.a > seam->dim;
            }
        }

        // Everything below is in the order the result lies in.
        const bool placed = given(0);
        const Input* lead = leading(placed ? into : aligned, out_shape);
        // the result is not turned after whole tiles: they are read in any order
        if (lead && !placed && whole_tiles(*lead)) {
            lead = nullptr;
        }
        // Pairs are turned along the storage's columns: it lies as the values do.
        const bool pairs = std::any_of(
            program.steps.begin(), program.steps.end(), [](const Step& s) {
                return s.op == Op::turn_pairs;
            }
        );
        if (pairs) {
            require(
                !out_shape.empty() && out_shape.back() % 2 == 0,
                "map: turn_pairs takes an even last dim"
            );
            lead = nullptr;
        }
        // What is turned along a row lies as the values do, heads side by side too:
        // what is equal over the heads is then made once for many of them.
        const bool turns = pairs || halves;
        if (turns && !placed) {
            const auto plain = plain_order(out_shape.size());
            const auto found = std::ranges::find_if(aligned, [&](const Input& in) {
                return in.shape() == out_shape && in.base.layout == Layout::tile;
            });
            lead = found == aligned.end() ? nullptr : &*found;
            const Dims own = lead ? order_of(lead->view) : plain;
            lead = own == plain || own.back() != plain.back() ? nullptr : lead;
            lead = lead && hints().heads_first && whole_tiles(*lead) ? nullptr : lead;
        }
        const bool image = (
            !turns &&
            (lead ? in_pixel_rows(*lead) : !placed && over_pixels(aligned, out_shape))
        );
        Dims order = (
            image
                ? image_order(out_shape.size())
                : lead
                    ? order_of(lead->view)
                    : plain_order(out_shape.size())
        );
        if (!lead && !image && !turns && !placed) {  // a value a head: heads first
            const Input* like = laying(aligned, out_shape, dtypes[0]);
            order = like ? order : largest_order(aligned, order.size());
            for (
                size_t n = 0;
                like && n < aligned.size() && order == plain_order(order.size());
                ++n
            ) {
                order = heads_first(*like, aligned[n].shape());
            }
        }
        bool turned = false;
        if (cards_ > 1 && !image && !placed && out_shape.size() > 2) {
            // A split that would leave a card's tiles part empty goes outermost, unless
            // all lies in rows, and so will the result.
            const int rank = out_shape.size();
            const Dims shape = permuted(out_shape, order);
            bool tiles = false;
            for (const Input& in : aligned) {
                const Input seen = permuted(in, order);
                if (seen.shape() == shape) {
                    tiles = tiles || in.base.layout != Layout::row;
                    turned = turned || part_empty(shape, lies(seen, cards_).at, cards_);
                }
            }
            turned = turned && tiles;
            order = turned ? permuted(order, outermost(rank - 2, rank)) : order;
        }
        const Dims back = inverse(order);
        out_shape = permuted(out_shape, order);
        for (Input& in : aligned) {
            in = permuted(in, order);
            if (!image && in.shape() == out_shape) {
                const bool lines = turned && in.base.layout == Layout::row;
                in = lines ? Input(move(in)) : ordered(in);
            }
        }
        for (Input& to : into) {
            to = permuted(to, order);
        }
        for (Draw& draw : program.draws) {
            draw.steps = permuted(draw.steps, order);
        }
        for (Step& s : program.steps) {
            if (s.op == Op::index) {
                s.a = static_cast<uint8_t>(back[s.a]);
            }
        }

        // Where it runs: where a weight is that it writes in place, or what the user
        // placed; else where the first tensor is that it writes in place; else as
        // choose() says.
        const auto stays = [&](size_t k) {
            return given(k) && into[k].base.storage->role != Storage::Role::data;
        };
        size_t leads = 0;
        for (size_t k = results; k-- > 0;) {
            leads = stays(k) ? k : leads;
        }
        const auto wide_as = [&](const Input& in) {
            return in.shape().count() == out_shape.count();
        };
        // One that every card has whole goes where the others are: its part is there.
        const bool joins = cards_ > 1 && given(0) && !stays(leads) &&
            is_whole(into[0]) && into[0].base.placement == kSame &&
            std::any_of(aligned.begin(), aligned.end(), [&](const Input& in) {
                return wide_as(in) && lies(in, cards_).at.kind == Placement::kSplit;
            });
        std::vector<Operand> outputs(results);
        std::vector<Input> made(results);
        Placement at = inputs.empty() ? placement_for(dtypes[0], out_shape) : kSame;
        // Outputs written through views of one tensor stay together when it moves.
        const auto moved = [&](size_t k, const Tensor& to) {
            const Tensor from = into[k].base;
            for (Input& other : into) {
                if (other && same_tensor(other.base, from)) {
                    other.base = to;
                }
            }
        };
        if (given(leads) && !joins) {
            outputs[leads] = target(into[leads]);
            moved(leads, outputs[leads].base);
            at = outputs[leads].placement;
            ++counters_.calls;
        } else if (!inputs.empty()) {
            std::vector<Way> ways;
            const int in_row = out_shape.size() - 1;
            auto way = [&](Placement p) {
                Way w{{}, p};
                for (const Input& in : aligned) {
                    w.inputs.push_back(beside(in.shape(), p));
                }
                w.part = p.kind == Placement::kSplit ? share(out_shape[p.at]) : 1;
                ways.push_back(std::move(w));
            };
            if (cards_ > 1) {
                for (const Input& in : aligned) {
                    const Lies now = lies(in, cards_);
                    const bool row = turns && now.at == Placement::split(in_row);
                    if (now.kept && !(now.at == kSame) && !row) {
                        way(now.at);
                    }
                }
                for (int i = 0; i < out_shape.size(); ++i) {
                    const bool pixels = image && i > 0 && i + 1 < out_shape.size();
                    const bool row = turns && i == in_row;
                    if (out_shape[i] >= cards_ && !pixels && !row) {
                        way(Placement::split(i));
                        break;
                    }
                }
            }
            way(kSame);
            double all = 0, made = 0;
            for (const Input& in : aligned) {
                all += static_cast<double>(bytes_of(in.dtype(), in.shape().count()));
            }
            for (const DType dtype : dtypes) {
                made += static_cast<double>(bytes_of(dtype, out_shape.count()));
            }
            at = choose(ways, aligned, seconds(all + made), made).out;
        }
        // Outputs elsewhere are made new: a whole one replaces its tensor, a view is
        // written after.
        std::vector<bool> after(results, false);
        const auto role = made_of(aligned);
        for (size_t k = 0; k < results; ++k) {
            if (!outputs[k] && given(k) && lies(into[k], cards_).at == at) {
                outputs[k] = target(into[k]);
                moved(k, outputs[k].base);
            }
            const bool direct = (
                outputs[k] && outputs[k].placement == at &&
                (
                    outputs[k].whole() ||
                    (!pairs && device_->takes(Call::map_output, k, outputs[k]))
                )
            );
            if (direct) {
                made[k] = outputs[k].base;
            } else {
                after[k] = given(k) && (!is_whole(into[k]) || stays(k));
                const DType dtype = dtypes[k];
                const Input* like = lead ? lead : laying(aligned, out_shape, dtype);
                const bool lines = aligned.empty() && read_by_row(dtype, out_shape);
                made[k] = (
                    like
                        ? fresh_as(*like, dtype, out_shape, at)
                        : image
                            ? fresh_image(dtype, out_shape, at)
                            : Input(fresh(dtype, out_shape, at, lines))
                );
                outputs[k] = located(made[k], at);
                made[k].base.storage->role = role;
            }
        }
        std::vector<Operand> operands;
        for (size_t n = 0; n < aligned.size(); ++n) {
            const Input& in = aligned[n];
            bool apart = false;
            for (size_t k = 0; k < results; ++k) {
                if (given(k) && outputs[k].base.storage == in.base.storage) {
                    apart = (
                        apart ||
                        !(
                            same_tensor(in.base, into[k].base)
                                ? in.view == into[k].view ||
                                    !overlap(in.view, into[k].view)
                                : false
                        )
                    );
                }
            }
            operands.push_back(operand(
                in, beside(in.shape(), at), Call::map, static_cast<int>(n), apart
            ));
        }
        with_room([&] {
            device_->map(program, operands, outputs);
        });
        for (size_t k = 0; k < results; ++k) {
            if (after[k]) {
                moved(k, write(WriteOp::put, into[k].base, into[k].view, made[k]));
            } else if (given(k) && is_whole(into[k])) {
                into[k].base = made[k].base;
            }
        }
        std::vector<Input> out;
        for (size_t k = 0; k < results; ++k) {
            out.push_back(permuted(given(k) ? into[k] : made[k], back));
            if (seam) {
                out[k] = joined(out[k], *seam);
            }
        }
        return out;
    }

    std::vector<Input> Bridge::map_halves_apart(
        const Program& program,
        Inputs inputs,
        std::span<const DType> dtypes,
        const Dims& shape,
        Inputs into
    ) {
        const int last = shape.size() - 1;
        const int64_t half = shape[last] / 2;
        Expr e;
        std::vector<Input> from;
        std::vector<Value> own(inputs.size()), others(inputs.size());
        const auto input = [&](const Input& in) {
            from.push_back(in);
            return e.input(in.dtype());
        };
        for (const Step& s : program.steps) {
            if (s.op != Op::input || (s.b == 0 ? own : others)[s.a].expr) {
                continue;
            }
            const Input& in = inputs[s.a];
            const int dim = in.shape().size() - 1;
            if (s.b == 0 || dim < 0 || in.shape()[dim] == 1) {
                Value& one = own[s.a];
                one = one.expr ? one : input(in);
                (s.b == 0 ? own : others)[s.a] = one;
                continue;
            }
            Input parts[] = {in, in};
            for (Input& part : parts) {
                part.view.sizes[dim] = half;
            }
            parts[0].view.offset += half * in.view.strides[dim];
            others[s.a] = input(concat(parts, dim));
        }
        for (const Value& v : e.continued(program, own, others, half, last)) {
            e.output(v);
        }
        return map(e, from, dtypes, &shape, into);
    }

    Storage::Role Bridge::made_of(Inputs inputs) {
        auto role = Storage::Role::weight;
        for (const Input& in : inputs) {
            const auto its = in.base.storage->role.load();
            if (its == Storage::Role::data) {
                return its;
            }
            if (role != Storage::Role::placed && its != Storage::Role::weight) {
                role = its;
            }
        }
        return inputs.empty() ? Storage::Role::data : role;
    }

    Input Bridge::joined(const Input& in, Seam seam) {
        if (const auto out = folded(in, seam)) {
            return *out;
        }
        return *folded(Input(move(closed(in))), seam);  // one that is open is summed first
    }

    Input Bridge::pixels(const Input& in) {
        if (in_pixel_tiles(in)) {
            return in;
        }
        const Lies now = lies(usable(in), cards_);
        const bool pixels = now.at.kind == Placement::kSplit && now.at.at > 1;
        const Placement at = now.kept && !pixels ? now.at : kSame;
        const Operand out = new_image(in.dtype(), in.shape(), at);
        if (out.base.layout != Layout::tile) {
            return in;
        }
        ++counters_.calls;
        const Operand from = located(in, at);
        with_room([&] {
            device_->write(WriteOp::put, out, from);
        });
        out.base.storage->role = in.base.storage->role.load();  // placed: it stays so
        return image_of(out);
    }

    bool Bridge::takes_heads(const Input& in) const {
        const Input lie = permuted(in, order_of(in.view));
        const Placement at = lies(lie, cards_).at;
        const bool whole = at == kSame;
        const bool split = at.kind == Placement::kSplit && lie.shape()[at.at] >= cards_;
        return (whole || split) && heads_in_rows(lie, at, cards_);
    }

    Input Bridge::rows(const Input& in) {
        const Dims& shape = in.shape();
        const int64_t wide = shape.back(), rows = shape.count() / wide;
        const Lies now = lies(usable(in), cards_);
        const Placement first = Placement::split(0);
        const bool halves = now.kept && now.at == first && shape[0] % cards_ == 0;
        if (!halves && !(now.kept && now.at == kSame)) {
            return {};  // its rows are not a card's stretch of them all
        }
        const Placement at = halves ? first : kSame;
        const Tensor made = fresh(in.dtype(), {rows, wide}, at);
        if (made.layout != Layout::tile) {
            return {};
        }
        made.storage->role = in.base.storage->role.load();
        ++counters_.calls;
        const Operand from = located(in, at);
        with_room([&] {
            device_->write(
                WriteOp::put, located(Input(made, View::whole(shape)), at), from
            );
        });
        return made;
    }

    Input Bridge::cast(const Input& in, DType dtype) {
        if (in.dtype() == dtype) {
            return in;
        }
        if (is_block_float(in.dtype())) {
            const DType whole = dtype == DType::fp32 ? dtype : DType::bf16;
            return cast(Input(recoded(in.base, whole), in.view), dtype);
        }
        if (is_block_float(dtype)) {
            const DType whole = in.dtype() == DType::bf16 ? DType::bf16 : DType::fp32;
            return recoded(dense(cast(in, whole)), dtype);
        }
        Expr e;
        Value v = e.input(in.dtype());
        e.output(is_float(dtype) ? to_f(v) : to_i(v));
        return map(e, {&in, 1}, {&dtype, 1})[0];
    }

    Tensor Bridge::recoded(const Tensor& in, DType dtype) {
        // rows are cut between tiles alone, their elements share exponents
        const int last = in.shape.size() - 1;
        const bool tiles = extent(in.shape[last], cards_, 0).size % 32 == 0;
        const bool cut = in.placement == Placement::split(last) && !tiles;
        const bool lines = cards_ > 1 && part_empty(in.shape, in.placement, cards_);
        const Tensor from = cut || lines ? exchanged(in, kSame, in.dtype) : in;
        const Tensor out = fresh(dtype, from.shape, from.placement);
        out.storage->role = in.storage->role.load();
        if (out.count()) {
            ++counters_.calls;
            with_room([&] {
                device_->recode(from, out);
            });
        }
        return out;
    }

    Tensor Bridge::filled(DType dtype, const Dims& shape, double value) {
        return filled(dtype, shape, value, placement_for(dtype, shape));
    }

    Tensor Bridge::filled(
        DType dtype, const Dims& shape, double value, Placement placement
    ) {
        const Input out(empty(dtype, shape, placement));
        Expr e;
        e.output(e.scalar(value, is_float(dtype) ? Kind::f : Kind::i));
        return map(e, {}, {&dtype, 1}, &shape, {&out, 1})[0].base;
    }

    bool Bridge::parts(const Input& in) const {
        return cards_ > 1 && !(in.base.placement == kSame);
    }

    Placement Bridge::place_beside(
        const Dims& shape, DType dtype, const View& view, const Input& value
    ) const {
        const Lies there = lies(value, cards_);
        if (there.kept && there.at == kSame) {
            const auto made = static_cast<double>(bytes_of(dtype, shape.count()));
            return stays_whole(value, made) ? kSame : placement_for(dtype, shape);
        }
        for (int d = 0; there.kept && d < shape.size(); ++d) {
            Tensor split;
            split.shape = shape;
            split.placement = Placement::split(d);
            const Lies now = lies({split, view}, cards_);
            if (now.kept && now.at == there.at) {
                return split.placement;
            }
        }
        return kSame;
    }

    // ---- reduce ----

    Input Bridge::reduce(
        ReduceOp op,
        const Input& in,
        uint32_t dims,
        bool keep,
        DType dtype,
        double correction,
        bool open
    ) {
        usable(in);
        if (
            const auto seam = cards_ > 1 && !keep ? seam_of(in, cards_) : std::nullopt
        ) {
            if (
                dims >> seam->dim & 1 && op != ReduceOp::argmax &&
                op != ReduceOp::argmin
            ) {
                const uint32_t below = (1u << seam->dim) - 1;
                const uint32_t apart = (
                    (dims & below) | (3u << seam->dim) | (dims & ~(below * 2 + 1)) << 1
                );
                return (
                    reduce(
                        op, unfolded(in, *seam), apart, keep, dtype, correction, open
                    )
                );
            }
        }
        const Dims& shape = in.shape();
        const Dims out_shape = reduced(shape, dims, keep);
        const Dims plain = plain_order(shape.size()), own = order_of(in.view);
        // The result lies in the order that the input does, where its dims have
        // another.
        const auto dims_left = [&](const Dims& order) {
            Dims left;
            for (const int64_t d : order) {
                const uint32_t before = keep ? 0 : dims & ((1u << d) - 1);
                if (keep || !(dims >> d & 1)) {
                    left.push_back(d - std::popcount(before));
                }
            }
            return left;
        };
        Dims stay;
        for (const int64_t d : own) {
            if (!(dims >> d & 1)) {
                stay.push_back(d);
            }
        }
        const bool turned = !std::is_sorted(stay.begin(), stay.end());
        const Dims order = (
            own == plain
                ? heads_first(in, reduced(shape, dims, true))
                : turned && !whole_tiles(in)
                    ? own
                    : plain
        );
        if (!(order == plain)) {
            const Input made = (
                reduce(
                    op,
                    permuted(in, order),
                    permuted(dims, order),
                    keep,
                    dtype,
                    correction,
                    open
                )
            );
            return permuted(made, inverse(dims_left(order)));
        }
        if (op == ReduceOp::argmax || op == ReduceOp::argmin) {
            dtype = DType::i32;
        }
        if (out_shape.count() == 0) {
            return fresh(dtype, out_shape, kSame);
        }
        if (shape.count() == 0) {
            require(
                op == ReduceOp::sum || op == ReduceOp::prod || op == ReduceOp::mean ||
                    op == ReduceOp::var,
                "the largest or smallest of no elements"
            );
            const double none = (
                op == ReduceOp::sum        ? 0 : op == ReduceOp::prod ? 1 : kNaN
            );
            return filled(dtype, out_shape, none);
        }
        const bool terms = (
            op == ReduceOp::sum || op == ReduceOp::mean || op == ReduceOp::max ||
            op == ReduceOp::min
        );
        // A card counts fewer than 2^31 elements to a result: of more the innermost
        // dim goes first.
        if (
            shape.count() / out_shape.count() > INT32_MAX &&
            (terms || op == ReduceOp::prod)
        ) {
            int inner = shape.size() - 1;
            while (!(dims >> inner & 1) || shape[inner] == 1) {
                --inner;
            }
            const uint32_t rest = dims & ~(1u << inner);
            if (reduced(shape, rest, true).count() < shape.count()) {
                const DType wide = is_float(dtype) ? DType::fp32 : dtype;
                const Input part = (
                    reduce(op, in, 1u << inner, true, wide, correction, false)
                );
                return reduce(op, part, dims, keep, dtype, correction, open);
            }
        }
        const auto combine = (
            op == ReduceOp::max
                ? Placement::kMax
                : op == ReduceOp::min
                    ? Placement::kMin
                    : Placement::kSum
        );
        std::vector<Way> ways;
        int kept_at = 0;
        for (int i = 0; i < shape.size(); ++i) {
            const Placement at = Placement::split(i);
            const bool gone = dims >> i & 1;
            if (shape[i] >= cards_ && !gone) {
                ways.push_back({{at}, Placement::split(kept_at), share(shape[i])});
            } else if (shape[i] >= cards_ && terms) {
                const double bytes = bytes_of(DType::fp32, out_shape.count());
                ways.push_back({
                    {at},
                    Placement::partial(combine),
                    share(shape[i]),
                    bytes,
                    open && combine == Placement::kSum && is_float(dtype)
                });
            }
            kept_at += keep || !gone;
        }
        const Lies now = lies(in, cards_);
        if (now.kept && now.at.kind == Placement::kOne) {
            ways.push_back({{now.at}, now.at});
        }
        ways.push_back({{kSame}, kSame});
        const Way way = choose(
            ways,
            {&in, 1},
            seconds(bytes_of(in.dtype(), shape.count())),
            bytes_of(dtype, out_shape.count())
        );
        const Operand from = operand(in, way.inputs[0], Call::reduce, 0);
        const bool partial = way.out.kind == Placement::kPartial;
        const Tensor out = (
            fresh(partial ? term_type(dtype) : dtype, out_shape, way.out)
        );
        with_room([&] {
            device_->reduce(op, from, dims, correction, out);
        });
        return partial ? combined(out, dtype, open) : out;
    }

    std::vector<Tensor> Bridge::own(
        std::span<const OwnCall> each,
        Inputs inputs,
        DType dtype,
        std::span<const Dims> shapes
    ) {
        ++counters_.calls;
        if (static_cast<int>(each.size()) != cards_) {
            throw Error("a class of your own is made for every card");
        }
        // in tiles, also where a new tensor of the shape would lie in rows
        const auto tiles = [&](DType type, const Dims& of) {
            return fresh_sum({type, Layout::tile, kSame, of, nullptr}, type);
        };
        std::vector<Tensor> from, outs;  // whole on every card
        for (const Input& in : inputs) {
            const Operand at = operand(in, kSame, Call::reduce, 0);
            if (at.whole() && at.base.layout == Layout::tile) {
                from.push_back(at.base);
                continue;
            }
            from.push_back(tiles(in.dtype(), in.shape()));
            with_room([&] {
                device_->move(at, from.back());
            });
        }
        for (const Dims& shape : shapes) {
            outs.push_back(tiles(dtype, shape));
        }
        device_->own(each, from, outs);
        return outs;
    }

    Tensor Bridge::norms(NormTerm term, std::span<const Input> inputs) {
        // a card's own part of each where all are split so that every card has one
        bool split = true;
        for (const Input& in : inputs) {
            const Lies now = lies(usable(in), cards_);
            split &= (
                now.at.kind == Placement::kSplit && in.shape()[now.at.at] >= cards_
            );
        }
        std::vector<Operand> from;
        for (const Input& in : inputs) {
            const Placement at = split ? lies(in, cards_).at : kSame;
            from.push_back(operand(in, at, Call::reduce, 0));
        }
        const auto combine = (
            term == NormTerm::largest ? Placement::kMax : Placement::kSum
        );
        const Dims shape{static_cast<int64_t>(inputs.size())};
        const Tensor out = (
            fresh(DType::fp32, shape, split ? Placement::partial(combine) : kSame)
        );
        with_room([&] {
            device_->norms(term, from, out);
        });
        return split ? combined(out, DType::fp32) : out;
    }

    Placement Bridge::along(const Input& in, int dim, double passes) {
        std::vector<Way> ways;
        for (int i = 0; i < in.shape().size(); ++i) {
            if (i != dim && in.shape()[i] >= cards_) {
                const Placement at = Placement::split(i);
                ways.push_back({{at}, at, share(in.shape()[i])});
            }
        }
        const Lies now = lies(usable(in), cards_);
        if (now.kept && now.at.kind == Placement::kOne) {
            ways.push_back({{now.at}, now.at});
        }
        ways.push_back({{kSame}, kSame});
        const auto bytes = (
            static_cast<double>(bytes_of(in.dtype(), in.shape().count()))
        );
        return choose(ways, {&in, 1}, seconds(passes * bytes), bytes).out;
    }

    Input Bridge::softmax(const Input& in, int dim, bool log, DType dtype) {
        if (const auto seam = cards_ > 1 ? seam_of(in, cards_) : std::nullopt) {
            if (seam->dim != dim) {
                const int at = dim + (dim > seam->dim);
                return joined(softmax(unfolded(in, *seam), at, log, dtype), *seam);
            }
        }
        const Placement at = along(in, dim, 3);
        const Tensor out = fresh(dtype, in.shape(), at);
        if (out.count()) {
            with_room([&] {
                device_->softmax(operand(in, at, Call::softmax, 0), dim, log, out);
            });
        }
        return out;
    }

    Input Bridge::softmax_backward(
        const Input& g, const Input& y, int dim, bool log, DType dtype
    ) {
        if (const auto seam = cards_ > 1 ? seam_of(y, cards_) : std::nullopt) {
            if (seam->dim != dim) {
                const int at = dim + (dim > seam->dim);
                const Input a = unfolded(g, *seam), b = unfolded(y, *seam);
                return joined(softmax_backward(a, b, at, log, dtype), *seam);
            }
        }
        const Placement at = along(y, dim, 4);
        const Tensor dx = fresh(dtype, y.shape(), at);
        if (dx.count()) {
            const Call call = Call::softmax_backward;
            with_room([&] {
                device_->softmax_backward(
                    operand(g, at, call, 0), operand(y, at, call, 1), dim, log, dx
                );
            });
        }
        return dx;
    }

    namespace {

        // Whether a normalisation may be one over the rows and groups of columns of
        // images.
        bool grouped(const Dims& shape, uint32_t dims) {
            return (
                shape.size() == 4 &&
                (dims == 0b1010 || dims == 0b0110 || dims == 0b1100)
            );
        }

        // The ways of a normalisation over `dims`: split along another dim; or, where x
        // is split along one of them already, in steps with the statistics combined.
        std::vector<Way> normalize_ways(
            const Dims& shape,
            uint32_t dims,
            const Lies& now,
            int cards,
            int64_t stats,
            double work
        ) {
            // measured: from the statistics to the pass that uses them, each a call
            // that waits for the one before
            constexpr double kSteps = 1e-4;
            std::vector<Way> ways;
            for (int i = 0; i < shape.size(); ++i) {
                const Placement at = Placement::split(i);
                const double part = (
                    static_cast<double>(extent(shape[i], cards, 0).size) / shape[i]
                );
                if (!(dims >> i & 1) && shape[i] >= cards) {
                    ways.push_back({{at}, at, part});
                } else if (now.kept && now.at == at) {
                    // two passes for one, and its statistics cross between them: only
                    // x staying where it is makes it the quicker one
                    const double more = (1 - part) * work + kSteps;
                    ways.push_back({{at}, at, part, 8.0 * stats, false, more});
                }
            }
            ways.push_back({{kSame}, kSame});
            return ways;
        }

    }  // namespace

    Bridge::Normalized Bridge::normalize(
        const Input& x,
        uint32_t dims,
        const Input& weight,
        const Input& bias,
        double eps,
        bool center,
        nn::Tail tail,
        std::optional<DType> to,
        bool ones,
        bool keep
    ) {
        const Dims order = common_order({&x, 1}, x.shape()), back = inverse(order);
        Normalized out = (
            normalize_in_order(
                permuted(x, order),
                permuted(dims, order),
                permuted(weight, order),
                permuted(bias, order),
                eps,
                center,
                tail,
                to.value_or(x.dtype()),
                ones,
                keep
            )
        );
        return {
            permuted(out.y, back), permuted(out.mean, back), permuted(out.rstd, back)
        };
    }

    std::pair<Input, Input> Bridge::statistics(const Input& x, uint32_t dims) {
        const Dims order = common_order({&x, 1}, x.shape()), back = inverse(order);
        const Input in = permuted(usable(x), order);
        const uint32_t over = permuted(dims, order);
        const Lies now = lies(in, cards_);
        const bool parts = now.at.kind == Placement::kSplit && (over >> now.at.at & 1);
        const Placement at = now.kept && !parts ? now.at : kSame;
        const Dims stats = reduced(in.shape(), over, true);
        const Tensor mean = fresh(DType::fp32, stats, at);
        const Tensor var = fresh(DType::fp32, stats, at);
        ++counters_.calls;
        with_room([&] {
            device_->statistics(
                operand(in, at, Call::normalize, 0),
                over,
                Operand(mean, cards_),
                Operand(var, cards_)
            );
        });
        return {permuted(Input(mean), back), permuted(Input(var), back)};
    }

    Bridge::NormalizeGrads Bridge::normalize_backward(
        const Input& grad,
        const Input& x,
        const Input& mean,
        const Input& rstd,
        uint32_t dims,
        const Input& weight,
        const Dims& affine,
        DType sums,
        std::array<bool, 3> wanted,
        bool open
    ) {
        const Dims order = common_order({&x, 1}, x.shape()), back = inverse(order);
        Dims of = affine;
        while (of.size() < order.size()) {
            of.insert(0, 1);
        }
        NormalizeGrads out = (
            normalize_backward_in_order(
                permuted(grad, order),
                permuted(x, order),
                permuted(mean, order),
                permuted(rstd, order),
                permuted(dims, order),
                permuted(weight, order),
                permuted(of, order),
                sums,
                wanted,
                open
            )
        );
        return {
            permuted(out.x, back), permuted(out.weight, back), permuted(out.bias, back)
        };
    }

    namespace {

        // Whether a tail that writes `to` is the short one.
        bool short_tail(DType to) {
            return to == DType::bf16 && numerics::shortens();
        }

        // The tail of a normalisation as steps, as its activation alone has them.
        Value tail_of(Value y, nn::Tail tail, bool half) {
            switch (tail) {
                case nn::Tail::Silu:
                    return half ? silu_short(y) : y / (exp(-y) + 1.0);
                case nn::Tail::Gelu:
                    return (
                        half ? gelu_short(y) : y * erfc(y * -0.70710678118654752) * 0.5
                    );
                case nn::Tail::Relu:
                    return max(y, 0);
                default:
                    return y;
            }
        }

    }  // namespace

    Bridge::Normalized Bridge::normalize_in_order(
        const Input& x,
        uint32_t dims,
        const Input& weight,
        const Input& bias,
        double eps,
        bool center,
        nn::Tail tail,
        DType to,
        bool ones,
        bool keep
    ) {
        usable(x);
        const bool curved = tail == nn::Tail::Silu || tail == nn::Tail::Gelu;
        if (curved && to == DType::bf16 && !short_tail(to)) {
            // the kernels end a bf16 with the short ones alone
            Normalized out = normalize_in_order(
                x, dims, weight, bias, eps, center, nn::Tail::None, to, ones, keep
            );
            Expr e;
            e.output(tail_of(e.input(to), tail, false));
            out.y = map(e, {&out.y, 1}, {&to, 1})[0];
            return out;
        }
        const Dims& shape = x.shape();
        const Dims stats = reduced(shape, dims, true);
        const DType f = DType::fp32, like = x.dtype();
        if (shape.count() == 0) {
            const Tensor none = filled(f, stats, kNaN);
            return {fresh(to, shape, kSame), center ? Input(none) : Input{}, none};
        }
        const auto bytes = static_cast<double>(bytes_of(like, shape.count()));
        const double work = seconds(2 * bytes);
        const Lies now = lies(x, cards_);
        auto ways = normalize_ways(shape, dims, now, cards_, stats.count(), work);
        const int rank = shape.size(), rows = rank - 2;
        const bool heads = (
            dims == 1u << (rank - 1) && !in_tile_rows(x) &&
            heads_in_rows(x, now.at, cards_)
        );
        if (heads) {  // read where they lie, so only where each card's are whole tiles
            std::erase_if(ways, [&](const Way& way) {
                return !heads_in_rows(x, way.out, cards_);
            });
        }
        const Placement at = choose(ways, {&x, 1}, work, bytes).out;
        Normalized out;
        if (at.kind == Placement::kSplit && (dims >> at.at & 1)) {
            std::tie(out.mean, out.rstd) = pooled(x, at, dims, eps, center);
            // y = x (r w) + (bias - mean r w): a value a channel each, made first
            std::vector<Input> read{out.rstd};
            Expr constants;
            Value by = constants.input(DType::fp32);
            const auto with = [&](const Input& in) {
                read.push_back(in);
                return constants.input(in.dtype());
            };
            if (weight) {
                const Value given = with(weight);
                by = by * (ones ? given + 1.0 : given);
            }
            constants.output(by);
            if (center || bias) {
                Value more = center ? -(with(out.mean) * by) : with(bias);
                more = center && bias ? more + with(bias) : more;
                constants.output(more);
            }
            const std::vector<Input> made = whole(constants, read);
            std::vector<Input> given{x, made[0]};
            Expr scale;
            const Value vx = scale.input(like);
            Value v = vx * scale.input(DType::fp32);
            if (made.size() > 1) {
                given.push_back(made[1]);
                v = v + scale.input(DType::fp32);
            }
            scale.output(tail_of(v, tail, short_tail(to)));
            out.y = map(scale, given, {&to, 1})[0];
            return out;
        }
        const Call call = Call::normalize;
        const Operand from = operand(x, at, call, 0);
        const auto affine = [&](const Input& in, int position) {
            if (!in) {
                return Operand{};
            }
            const Placement there = beside(in.shape(), at);
            if (
                in.base.layout == Layout::tile &&
                in.base.count() <= 16 * in.shape().count() && !grouped(shape, dims)
            ) {  // a slice, too, of what one product made for many norms
                return operand(
                    Input(kept(in.base, in.base.placement, {}, kInRows), in.view),
                    there,
                    call,
                    position
                );
            }
            return (
                grouped(shape, dims)
                    ? in_line(in, there, call, position)
                    : operand(in, there, call, position)
            );
        };
        const Operand by = affine(weight, 1), plus = affine(bias, 2);
        const Input y = fresh_as(x, to, shape, at);
        // over the last dim the rows' statistics are kept 32 rows to a line, those of a
        // matrix from a line's beginning, as a tile row's are made
        Dims lines = stats;
        if (
            rank > 1 && dims == 1u << (rank - 1) && !heads &&
            !(at.kind == Placement::kSplit && at.at == rows)
        ) {
            lines[rows] = (stats[rows] + 31) / 32 * 32;
        }
        // an image's, of groups of columns, begin at every fourth: DRAM takes 16 bytes
        if (grouped(shape, dims)) {
            const int groups = dims == 0b1010 ? 2 : dims == 0b0110 ? 3 : 1;
            if (at.kind != Placement::kSplit || at.at != groups) {
                lines[groups] = (stats[groups] + 3) / 4 * 4;
            }  // else a card would have other groups' than of x
        }
        const auto statistic = [&] {
            if (!heads) {
                return Input(
                    fresh(f, lines, at, true), View{stats, lines.strides(), 0}
                );
            }
            // a head's rows side by side, 32 of them as the kernel makes them
            int down = rows;
            while (shape[down] == 1 || x.view.strides[down] != x.base.shape.back()) {
                --down;
            }
            Dims order = plain_order(rank);
            order.erase(down);
            order.insert(rows, down);
            const Tensor made = (
                fresh(f, permuted(stats, order), permuted(at, order), true)
            );
            return seen(made, order);
        };
        const Input mean = center && keep ? statistic() : Input{};
        const Input rstd = keep ? statistic() : Input{};
        with_room([&] {
            device_->normalize(
                from,
                by,
                plus,
                dims,
                center,
                eps,
                located(y, at),
                mean ? operand(mean, at, call, 4) : Operand{},
                rstd ? operand(rstd, at, call, 5) : Operand{},
                tail,
                ones
            );
        });
        return {y, mean, rstd};
    }

    std::vector<Input> Bridge::whole(const Expr& expr, Inputs inputs) {
        Dims shape;
        std::vector<Input> from;
        for (const Input& in : inputs) {
            shape = broadcast(shape, in.shape());
            const Operand here = located(in, kSame);  // the result goes where these are
            from.emplace_back(here.base, here.views[0]);
        }
        const std::vector<DType> kinds(expr.lower().outputs.size(), DType::fp32);
        std::vector<Input> into;
        for (size_t k = 0; k < kinds.size(); ++k) {
            into.emplace_back(fresh(DType::fp32, shape, kSame));
        }
        return map(expr, from, kinds, nullptr, into);
    }

    std::pair<Tensor, Tensor> Bridge::pooled(
        const Input& x, Placement at, uint32_t dims, double eps, bool center
    ) {
        const DType f = DType::fp32;
        const Dims stats = reduced(x.shape(), dims, true);
        // [cards, mean and var, numbers], a card its own, each from a page's beginning:
        // the pages cross as they lie, once a layer
        const int64_t pages = (stats.count() + kPageElements - 1) / kPageElements;
        const int64_t wide = pages * kPageElements;
        const Tensor own = fresh(f, {cards_, 2, wide}, Placement::split(0), true);
        std::vector<Operand> lines;
        for (int k = 0; k < 2; ++k) {
            Operand to(own, cards_);
            for (View& view : to.views) {
                view = {stats, stats.strides(), k * wide};
            }
            to.shape = stats;
            to.placement = kSame;
            lines.push_back(std::move(to));
        }
        const Operand from = operand(x, at, Call::normalize, 0);
        with_room([&] {
            device_->statistics(from, dims, lines[0], lines[1]);
        });
        const Tensor all = exchanged(own, kSame, f);
        std::vector<Input> read;
        Expr e;
        std::vector<Value> means, vars;
        Value mean = e.scalar(0, Kind::f), var = mean;
        for (int c = 0; c < cards_; ++c) {
            for (int k = 0; k < 2; ++k) {
                read.emplace_back(
                    all, View{stats, stats.strides(), (2 * c + k) * wide}
                );
            }
            means.push_back(e.input(f));
            vars.push_back(e.input(f));
        }
        // the cards that hold a part, and how much of x theirs is
        std::vector<std::pair<int, double>> parts;
        for (int c = 0; c < cards_; ++c) {
            const Range range = extent(x.shape()[at.at], cards_, c);
            if (range.size != 0) {
                const double all = static_cast<double>(x.shape()[at.at]);
                parts.push_back({c, static_cast<double>(range.size) / all});
            }
        }
        for (const auto& [c, part] : parts) {
            mean = center ? mean + means[c] * part : mean;
        }
        for (const auto& [c, part] : parts) {
            const Value off = center ? means[c] - mean : means[c];
            var = var + (vars[c] + off * off) * part;
        }
        e.output(rsqrt(var + eps));
        if (center) {
            e.output(mean);
        }
        const std::vector<Input> made = whole(e, read);
        return {center ? made[1].base : Tensor{}, made[0].base};
    }

    // With n = (x - mean) rstd over N elements, and weight one number for them all: the
    // sums of grad and of grad n, which are the gradients of bias and weight, cross
    // together, and dx follows from them.
    Bridge::NormalizeGrads Bridge::gradients_in_steps(
        const Input& grad,
        const Input& x,
        const Input& mean,
        const Input& rstd,
        uint32_t dims,
        const Input& weight,
        Placement at,
        std::array<bool, 3> wanted
    ) {
        const DType f = DType::fp32, like = x.dtype();
        const Dims stats = reduced(x.shape(), dims, true);
        const bool level = mean || wanted[2];  // whether the sum of grad is asked for
        const auto read = [&](const Input& in, int position) {
            const Placement there = in ? beside(in.shape(), at) : kSame;
            return operand(in, there, Call::normalize_backward, position);
        };
        std::vector<Tensor> terms, sums;
        for (int k = 0; k < 1 + level; ++k) {
            terms.push_back(fresh(f, stats, Placement::partial()));
            sums.push_back(fresh_sum(terms.back(), f));
        }
        with_room([&] {
            device_->normalize_backward(
                read(grad, 0),
                read(x, 1),
                read(mean, 2),
                read(rstd, 3),
                Operand{},
                dims,
                Operand{},
                terms[0],
                level ? terms[1] : Tensor{}
            );
        });
        ++counters_.exchanges;
        {
            const crossings::Exchange exchange;
            for (const Tensor& term : terms) {
                exchange.add(term, kSame, cards_);
            }
            with_room([&] {
                device_->combine(terms, sums);
            });
        }
        NormalizeGrads out;
        out.weight = wanted[1] ? Input(sums[0]) : Input{};
        out.bias = wanted[2] ? Input(sums[1]) : Input{};
        if (wanted[0]) {
            const double over = static_cast<double>(stats.count()) / x.shape().count();
            // with r = rstd, w = weight: dx = g (r w) - x (r r w sum(g n) / N)
            //     + r w (mean r sum(g n) - sum(g)) / N
            Expr constants;
            std::vector<Input> read;
            const auto with = [&](const Input& in) {
                read.push_back(in);
                return constants.input(in.dtype());
            };
            const Value r = with(rstd), s = with(sums[0]) * over;
            const Value by = weight ? r * with(weight) : r;
            constants.output(by);
            constants.output(by * r * s);
            if (mean) {
                constants.output(by * (with(mean) * r * s - with(sums[1]) * over));
            }
            std::vector<Input> given = whole(constants, read);
            given.insert(given.begin(), {grad, x});
            Expr e;
            const Value g = e.input(grad.dtype()), vx = e.input(like);
            const Value of_g = e.input(f), of_x = e.input(f);
            const Value left = g * of_g - vx * of_x;
            e.output(mean ? left + e.input(f) : left);
            out.x = map(e, given, {&like, 1})[0];
        }
        return out;
    }

    Bridge::NormalizeGrads Bridge::normalize_backward_in_order(
        const Input& grad,
        const Input& x,
        const Input& mean,
        const Input& rstd,
        uint32_t dims,
        const Input& weight,
        const Dims& affine,
        DType sums,
        std::array<bool, 3> wanted,
        bool open
    ) {
        usable(x);
        const Dims& shape = x.shape();
        const DType f = DType::fp32, like = x.dtype();
        NormalizeGrads out;
        if (shape.count() == 0) {
            out.x = wanted[0] ? fresh(like, shape, kSame) : Tensor{};
            out.weight = wanted[1] ? filled(sums, affine, 0) : Tensor{};
            out.bias = wanted[2] ? filled(sums, affine, 0) : Tensor{};
            return out;
        }
        uint32_t summed = 0;  // the dims dweight and dbias sum over
        for (int i = 0; i < shape.size() && i < affine.size(); ++i) {
            summed |= (affine[i] == 1 && shape[i] != 1) ? 1u << i : 0;
        }
        const auto bytes = static_cast<double>(bytes_of(like, shape.count()));
        const double work = seconds(3 * bytes);
        Lies now = lies(x, cards_);
        now = now.kept && now.at == kSame ? lies(grad, cards_) : now;
        auto ways = (
            normalize_ways(shape, dims, now, cards_, rstd.shape().count(), work)
        );
        for (Way& way : ways) {
            way.inputs.push_back(way.inputs[0]);
        }
        const Input both[] = {x, grad};
        const Placement at = choose(ways, both, work, bytes).out;
        const bool split = at.kind == Placement::kSplit;
        const Dims stats = reduced(shape, dims, true);
        if (split && (dims >> at.at & 1) && affine == stats) {
            return gradients_in_steps(grad, x, mean, rstd, dims, weight, at, wanted);
        }
        if (split && (dims >> at.at & 1)) {
            // xn = (x - mean) r, g = grad weight, r = rstd:
            // dx = r (g - mean(g) - xn mean(g xn)), the means over all cards.
            Expr products;
            Value vx = products.input(like);
            const Value vg = products.input(grad.dtype()), r = products.input(f);
            std::vector<Input> read{x, grad, rstd};
            if (mean) {
                vx = vx - products.input(f);
                read.push_back(mean);
            }
            const Value xn = vx * r;
            Value g = vg;
            if (weight) {
                g = vg * products.input(weight.dtype());
                read.push_back(weight);
            }
            products.output(xn);
            products.output(g);
            products.output(g * xn);
            products.output(vg * xn);
            const DType types[] = {f, f, f, f};
            const auto p = map(products, read, types);
            if (wanted[1]) {
                out.weight = reduce(ReduceOp::sum, p[3], summed, true, sums, 1, open);
            }
            if (wanted[2]) {
                out.bias = reduce(ReduceOp::sum, grad, summed, true, sums, 1, open);
            }
            if (wanted[0]) {
                Expr e;
                const Value n = e.input(f);
                const Value gg = e.input(f);
                const Value r2 = e.input(f);
                const Value mgx = e.input(f);
                std::vector<Input> in{
                    p[0], p[1], rstd, reduce(ReduceOp::mean, p[2], dims, true, f)
                };
                Value left = gg;
                if (mean) {
                    left = left - e.input(f);
                    in.push_back(reduce(ReduceOp::mean, p[1], dims, true, f));
                }
                e.output(r2 * (left - n * mgx));
                out.x = map(e, in, {&like, 1})[0];
            }
            return out;
        }
        const Call call = Call::normalize_backward;
        const bool terms = split && (summed >> at.at & 1);
        // of groups of columns they are a line to the caller, a value a channel; one
        // row is what the kernels make side by side
        const bool line = (
            (grouped(shape, dims) && (summed & dims) != 0) ||
            affine.count() == affine.back()
        );
        auto grad_out = [&](bool asked) {
            return !asked ? Tensor{}
                : terms   ? fresh(f, affine, Placement::partial(), line)
                          : fresh(sums, affine, beside(affine, at), line);
        };
        auto read = [&](const Input& in, int position) {
            return in ? operand(in, beside(in.shape(), at), call, position) : Operand{};
        };
        const Operand from[] = {
            read(grad, 0),
            read(x, 1),
            read(mean, 2),
            read(rstd, 3),
            weight && grouped(shape, dims)
                ? in_line(weight, beside(weight.shape(), at), call, 4)
                : read(weight, 4)
        };
        const Input dx = wanted[0] ? fresh_as(x, x.dtype(), shape, at) : Input{};
        Tensor dw = grad_out(wanted[1]), db = grad_out(wanted[2]);
        with_room([&] {
            device_->normalize_backward(
                from[0],
                from[1],
                from[2],
                from[3],
                from[4],
                dims,
                dx ? located(dx, at) : Operand{},
                dw,
                db
            );
        });
        if (terms) {
            dw = dw ? combined(dw, sums, open) : Tensor{};
            db = db ? combined(db, sums, open) : Tensor{};
        }
        return {dx, dw, db};
    }

    // ---- contract ----

    Operand Bridge::folded_inner(const Input& in, Seam seam, int position) {
        const Placement at = Placement::split(seam.dim + 1);
        Operand out = operand(unfolded(in, seam), at, Call::matmul, position);
        const auto even = [&](const View& v) {
            return (
                v.strides[seam.dim] == v.sizes[seam.dim + 1] * v.strides[seam.dim + 1]
            );
        };
        if (!std::all_of(out.views.begin(), out.views.end(), even)) {
            out = Operand(contiguous(out), cards_);
        }
        for (View& view : out.views) {  // on its card the dim is one again
            view.sizes[seam.dim] *= view.sizes[seam.dim + 1];
            view.strides[seam.dim] = view.strides[seam.dim + 1];
            view.sizes.erase(seam.dim + 1);
            view.strides.erase(seam.dim + 1);
        }
        out.shape = in.shape();
        out.placement = Placement::split(seam.dim);
        return (
            out.whole() || device_->takes(Call::matmul, position, out)
                ? out
                : Operand(contiguous(out), cards_)
        );
    }

    Input Bridge::ordered(const Input& in) {
        if (!rows_apart(usable(in))) {
            return in;
        }
        const Dims &shape = in.base.shape, all = shape.strides();
        const int rank = in.shape().size();
        Dims order;
        uint32_t left = (1u << shape.size()) - 1;
        for (int i = 0; i < rank && rank == shape.size() && in.view.offset == 0; ++i) {
            for (int d = 0; d < rank; ++d) {
                const bool same = shape[d] == in.shape()[i];
                const bool step = shape[d] == 1 || all[d] == in.view.strides[i];
                if (left >> d & 1 && same && step) {
                    left &= ~(1u << d);
                    order.push_back(d);
                    break;
                }
            }
        }
        const bool dims = rank == shape.size() && order.size() == rank;
        return dims ? kept(in.base, in.base.placement, order) : move(in);
    }

    // What a product adds is of the result's shape, in numbers it adds in fp32.
    static void addable(const Input& plus, const Dims& shape) {
        require(
            !plus ||
                (
                    plus.shape() == shape &&
                    (plus.dtype() == DType::bf16 || plus.dtype() == DType::fp32)
                ),
            "a product adds bf16 or fp32 numbers of its result's shape"
        );
    }

    bool Bridge::folds(const Input& a, int64_t n, DType dtype) const {
        Dims shape = a.shape();
        const int rank = shape.size();
        if (rank < 3 || shape.count() == 0 || n == 0) {
            return false;
        }
        shape[rank - 1] = n;
        return (
            lies(a, cards_).at == kSame && layout_on_cards(dtype, shape) == Layout::row
        );
    }

    Input Bridge::rows_of(const Input& in) {
        const Dims &sizes = in.shape(), &steps = in.view.strides;
        const int last = sizes.size() - 1;
        const int64_t n = sizes[last];
        int64_t rows = 1, each = n;
        bool even = true;
        for (int i = last; i-- > 0;) {
            if (sizes[i] != 1) {
                each = rows == 1 ? steps[i] : each;
                even = even && steps[i] == each * rows;
                rows *= sizes[i];
            }
        }
        if (even) {
            return {in.base, {{rows, n}, {each, steps[last]}, in.view.offset}};
        }
        const Tensor made = fresh(in.dtype(), {rows, n}, kSame);
        return write(WriteOp::put, made, {sizes, sizes.strides(), 0}, in);
    }

    Input Bridge::matmul(
        const Input& a_in,
        const Input& b_in,
        const Input& bias,
        DType dtype,
        bool open,
        const Input& plus,
        Tensor* totals,
        const Input& scale_in
    ) {
        require(
            a_in.shape().size() >= 2 && b_in.shape().size() >= 2,
            "matmul: an operand has less than 2 dims"
        );
        const int rank = std::max(a_in.shape().size(), b_in.shape().size());
        const bool alike = !plus || plus.shape().size() == rank;
        const auto torn = [&](const Input& in) {  // the parts' tiles are part empty
            return cards_ > 1 && part_empty(in.shape(), lies(in, cards_).at, cards_);
        };
        const auto gated_by_map = [&] {
            const Input made = matmul(a_in, b_in, bias, dtype);
            Expr e;
            const Value y = e.input(dtype), by = e.input(scale_in.dtype());
            e.output(y * by + e.input(plus.dtype()));
            const Input terms[] = {made, with_rank(scale_in, rank), plus};
            return map(e, terms, {&dtype, 1})[0];
        };
        const bool once = (  // one row for all matrices
            scale_in && scale_in.shape().count() == scale_in.shape().back()
        );
        if (scale_in) {  // a row for each matrix: of the matrices as they are
            require(
                plus && plus.shape().size() == rank && !totals,
                "a product's row of factors stands before a sum of the result's rank, "
                "and nothing else ends it"
            );
            const Dims lead(plus.shape().begin(), plus.shape().end() - 2);
            const Input row = with_rank(scale_in, rank);
            const Dims rows(row.shape().begin(), row.shape().end() - 2);
            const bool half = (
                dtype == DType::bf16 && scale_in.dtype() == DType::bf16 &&
                a_in.dtype() == DType::bf16 && b_in.dtype() != DType::fp32
            );
            const bool row_each = (
                row.shape()[rank - 2] == 1 &&
                row.shape().back() == b_in.shape().back() &&
                (once || (rows == lead && cards_ == 1))
            );
            const bool empty = a_in.shape().back() == 0 || plus.shape().count() == 0;
            if (!half || !row_each || empty) {
                return gated_by_map();
            }
        }
        if (
            b_in.shape().size() == 2 && alike && (!scale_in || once) &&
            a_in.shape().back() == b_in.shape()[0] &&
            folds(a_in, b_in.shape()[1], dtype)
        ) {
            // Short matrices by one b are one of all their rows: the planner is given
            // that, and the result is made so and seen as it was asked for.
            Dims shape = a_in.shape();
            shape[rank - 1] = b_in.shape()[1];
            addable(plus, shape);
            Input row = scale_in;
            if (scale_in) {
                const View& all = scale_in.view;
                row.view = {{all.sizes.back()}, {all.strides.back()}, all.offset};
                row = with_rank(row, 2);
            }
            const Input made = matmul(
                rows_of(a_in),
                b_in,
                bias,
                dtype,
                open,
                plus ? rows_of(plus) : plus,
                nullptr,
                row
            );
            return {
                made.view == View::whole(made.base.shape) ? made.base : move(made),
                {shape, shape.strides(), 0}
            };
        }
        if (b_in.shape().size() == 2 && alike && rows_apart(a_in)) {
            // One matrix for all rows: taken as they lie, and the result lies so too.
            const Dims order = order_of(a_in.view);
            const Input rows = permuted(a_in, order);
            const bool whole = !scale_in || once;
            if (order.back() == rank - 1 && !rows_apart(rows) && !torn(rows) && whole) {
                const Input more = plus ? permuted(plus, order) : plus;
                return (
                    permuted(
                        matmul(
                            rows,
                            b_in,
                            bias,
                            dtype,
                            open,
                            more,
                            nullptr,
                            scale_in
                        ),
                        inverse(order)
                    )
                );
            }
        }
        const Input a = with_rank(ordered(a_in), rank);
        const Input b = b_in.shape().size() == 2 ? b_in : with_rank(b_in, rank);
        const Dims &as = a.shape(), &bs = b.shape();
        const int row = rank - 2, col = rank - 1, br = bs.size() - 2, bc = br + 1;
        if (as[col] != bs[br]) {
            refuse(
                "matmul of " + a_in.shape().str() + " and " + b_in.shape().str() +
                ": the inner sizes differ (" + std::to_string(as[col]) + " and " +
                std::to_string(bs[br]) + ")"
            );
        }
        Dims shape = (
            broadcast(
                Dims(as.begin(), as.begin() + row), Dims(bs.begin(), bs.begin() + br)
            )
        );
        shape.push_back(as[row]);
        shape.push_back(bs[bc]);
        addable(plus, shape);
        if (shape.count() == 0) {
            return fresh(dtype, shape, kSame);
        }
        // A sum of what is there of a product, bias and plus, by a map.
        const auto sum = [&](const Input& product) {
            Expr e;
            Value v{};
            std::vector<Input> terms;
            for (const Input& in : {product, bias, plus}) {
                if (in) {
                    const Value next = e.input(in.dtype());
                    v = terms.empty() ? next : v + next;
                    terms.push_back(in);
                }
            }
            e.output(v);
            return map(e, terms, {&dtype, 1})[0].base;
        };
        if (as[col] == 0) {
            return plus ? sum(Input{})
                : bias ? move(cast(expanded(bias, shape), dtype))
                       : filled(dtype, shape, 0);
        }

        const auto term = static_cast<double>(bytes_of(DType::fp32, shape.count()));
        const auto seam = cards_ > 1 ? seam_of(a, cards_) : std::nullopt;
        if (seam && seam->dim < col) {  // more rows, or more matrices
            const Input more = unfolded(a, *seam);
            Input by = b;
            if (b.shape().size() == rank && seam->dim < row) {
                by = unfolded(b, *seam);
            } else if (b.shape().size() == rank && rank > 2) {
                by.view.sizes.insert(row, 1);
                by.view.strides.insert(row, 0);
            }
            const Input add = plus ? unfolded(plus, *seam) : plus;
            return (
                joined(
                    matmul(
                        more,
                        by,
                        bias,
                        dtype,
                        open,
                        add,
                        nullptr,
                        scale_in
                    ),
                    *seam
                )
            );
        }
        if (b.shape().size() == 2 && alike && torn(a)) {
            // One matrix for all rows: with the split dim outermost a card's part of
            // the result is of whole tiles, and so is all that is made of it.
            const Dims order = outermost(row, rank);
            const Input more = plus ? permuted(plus, order) : plus;
            return (
                permuted(
                    matmul(
                        permuted(a, order),
                        b,
                        bias,
                        dtype,
                        open,
                        more,
                        nullptr,
                        scale_in
                    ),
                    inverse(order)
                )
            );
        }
        // Of a sum over places the order is nothing: each card takes those it has.
        const bool sums = totals != nullptr && rank == 2 && !bias && !plus;
        const auto inner = seam || cards_ == 1 ? seam : seam_of(b, cards_);
        const bool block = is_block_float(b.dtype());
        const bool joins = inner && (seam || inner->dim == br) && !block;
        if (joins && !bias && !plus) {
            const auto there = [&](const Input& in, int dim) {
                const Lies now = lies(unfolded(in, {dim, inner->inner}), cards_);
                const bool parts = (
                    now.at == kSame || now.at == Placement::split(dim + 1)
                );
                return now.kept && parts;
            };
            const auto bytes = (
                static_cast<double>(
                    bytes_of(a.dtype(), as.count()) + bytes_of(b.dtype(), bs.count())
                )
            );
            if (there(a, col) && there(b, br) && (open || term < bytes)) {
                usable(a);
                usable(b);
                ++counters_.calls;
                const Tensor part = fresh(DType::fp32, shape, Placement::partial());
                const Operand from_a = folded_inner(a, {col, inner->inner}, 0);
                const Operand from_b = folded_inner(b, {br, inner->inner}, 1);
                const Ending end = summing(from_a, from_b, part, sums);
                with_room([&] {
                    device_->matmul(from_a, from_b, {}, {}, end, part);
                });
                if (end.totals) {
                    *totals = combined(end.totals, dtype, open);
                }
                return combined(part, dtype, open);
            }
        }
        std::vector<Way> ways;
        for (int i = 0; i < row; ++i) {
            if (shape[i] > 1) {
                const Placement at = Placement::split(i);
                ways.push_back(
                    {{beside(as, at),
                      br == row ? beside(bs, at) : kSame,
                      kSame,
                      at},
                     at,
                     share(shape[i])}
                );
            }
        }
        const Placement on_row = Placement::split(row), on_col = Placement::split(col);
        ways.push_back({
            {on_row, kSame, kSame, on_row},
            on_row,
            share(shape[row])
        });
        ways.push_back(
            {{kSame,
              Placement::split(bc),
              Placement::split(0),
              on_col},
             on_col,
             share(shape[col])}
        );
        ways.push_back({
            {on_col, Placement::split(br), kSame, kSame},
            Placement::partial(),
            share(as[col]),
            term,
            open && !bias && !plus
        });
        ways.push_back({{kSame, kSame, kSame, kSame}, kSame});
        const Input inputs[] = {a, b, bias, plus};
        const auto made = static_cast<double>(bytes_of(dtype, shape.count()));
        const double all = (
            made + bytes_of(a.dtype(), as.count()) + bytes_of(b.dtype(), bs.count())
        );
        const Way way = (
            choose(
                ways,
                inputs,
                seconds(all, static_cast<double>(shape.count()) * as[col]),
                made
            )
        );
        const Operand from_a = operand(a, way.inputs[0], Call::matmul, 0);
        if (scale_in && bs.size() == 2) {
            // A copy in rows of what a graph is given serves all its runs.
            Recorder* const recorder = Recorder::current();
            const Tensor& row = scale_in.base;
            const bool stays = (
                recorder && (recorder->is_given(row) || recorder->is_constant(row))
            );
            const bool copied = row.layout == Layout::tile && !stays;
            const int64_t n = way.out == on_col ? share(shape[col]) : shape[col];
            const bool biased = static_cast<bool>(bias);
            if (!device_->scales_sooner(from_a, b.dtype(), n, dtype, biased, copied)) {
                return gated_by_map();
            }
        }
        const Operand from_b = operand(b, way.inputs[1], Call::matmul, 1);
        if (way.out.kind == Placement::kPartial) {
            const Tensor part = fresh(DType::fp32, shape, way.out);
            const Ending end = summing(from_a, from_b, part, sums);
            with_room([&] {
                device_->matmul(from_a, from_b, {}, {}, end, part);
            });
            if (end.totals) {
                *totals = combined(end.totals, dtype, open);
            }
            return (
                bias || plus
                    ? sum(combined(part, DType::fp32))
                    : combined(part, dtype, open)
            );
        }
        const Operand row_of = operand(bias, way.inputs[2], Call::matmul, 2);
        const Operand more = operand(plus, way.inputs[3], Call::matmul, 3);
        const Tensor out = fresh(dtype, shape, way.out);
        Ending end = summing(from_a, from_b, out, sums && way.inputs[0] == kSame);
        if (scale_in) {
            Input row = with_rank(scale_in, rank);
            if (
                row.base.layout == Layout::tile &&
                row.base.count() <= 16 * row.shape().count()
            ) {  // read as a line
                row = Input(kept(row.base, row.base.placement, {}, kInRows), row.view);
            }
            const Placement at = beside(row.shape(), way.out);
            end.scale = operand(row, at, Call::matmul, 6);
        }
        with_room([&] {
            device_->matmul(from_a, from_b, row_of, more, end, out);
        });
        if (end.totals) {
            *totals = end.totals;
        }
        return out;
    }

    Ending Bridge::summing(
        const Operand& a, const Operand& b, const Tensor& out, bool asked
    ) {
        Ending end;
        if (asked && device_->totals_sooner(a, b, out.dtype)) {
            const bool partial = out.placement.kind == Placement::kPartial;
            end.totals = fresh(
                out.dtype, {out.shape[0]}, partial ? out.placement : kSame
            );
        }
        return end;
    }

    // A product takes the bits of an integer for a number's.
    static void only_floats(const Input& x, const Input& w) {
        if (!is_float(x.dtype()) || !is_float(w.dtype())) {
            throw Unsupported(
                "a convolution or average pooling of integers does not run on tt: give "
                "it x.float(), whole up to 2^24"
            );
        }
    }

    Tensor Bridge::summed_matmul(
        const Input& a, const Input& b, DType dtype, bool open, Tensor* totals
    ) {
        const Dims &as = a.shape(), &bs = b.shape();
        if (as.size() != 3 || bs.size() != 3 || as[0] != bs[0] || as[2] != bs[1]) {
            refuse(
                "summed_matmul: a is [t, m, k] and b [t, k, n], not " + as.str() +
                " and " + bs.str()
            );
        }
        const Dims shape{as[1], bs[2]};
        if (shape.count() == 0 || as[0] == 0 || as[2] == 0) {
            return filled(dtype, shape, 0);
        }
        const Placement s0 = Placement::split(0), s1 = Placement::split(1);
        const Placement s2 = Placement::split(2);
        const auto sum = static_cast<double>(bytes_of(DType::fp32, shape.count()));
        const std::vector<Way> ways{
            {{s0, s0}, Placement::partial(), share(as[0]), sum, open},
            {{s1, kSame}, s0, share(as[1])},
            {{kSame, s2}, s1, share(bs[2])},
            {{kSame, kSame}, kSame}
        };
        const Input inputs[] = {a, b};
        const Way way = (
            choose(
                ways,
                inputs,
                seconds(0, static_cast<double>(shape.count()) * as[0] * as[2]),
                bytes_of(dtype, shape.count())
            )
        );
        const Operand from_a = operand(a, way.inputs[0], Call::matmul, 0);
        const Operand from_b = operand(b, way.inputs[1], Call::matmul, 1);
        const bool partial = way.out.kind == Placement::kPartial;
        const Tensor out = fresh(partial ? DType::fp32 : dtype, shape, way.out);
        const bool sums = totals != nullptr && (partial || way.inputs[0] == kSame);
        const Ending end = summing(from_a, from_b, out, sums);
        with_room([&] {
            device_->matmul(from_a, from_b, {}, {}, end, out);
        });
        if (end.totals) {
            *totals = partial ? combined(end.totals, dtype, open) : end.totals;
        }
        return partial ? combined(out, dtype, open) : out;
    }

    Input Bridge::conv(
        const Input& x,
        const Input& w,
        const Input& bias,
        const Window& window,
        int64_t groups,
        DType dtype,
        const Input& plus
    ) {
        return conv(x, w, bias, window, groups, dtype, plus, {});
    }

    Input Bridge::conv(
        const Input& x,
        const Input& w,
        const Input& bias,
        const Window& window,
        const Phases& by,
        DType dtype
    ) {
        return conv(x, w, bias, window, by.groups, dtype, {}, by);
    }

    Input Bridge::conv(
        const Input& x,
        const Input& w,
        const Input& bias,
        const Window& window,
        int64_t groups,
        DType dtype,
        const Input& plus,
        const Phases& by
    ) {
        const bool phased = by.groups != 0;
        const Dims xs = x.shape(), ws = phased ? by.sizes(w.shape()) : w.shape();
        only_floats(x, w);
        require(
            xs.size() == ws.size() && xs.size() >= 3 && xs.size() <= 5,
            "conv: the input and the weight are [N, C, ..] with 1 to 3 spatial dims"
        );
        if (groups < 1 || xs[1] != ws[1] * groups || ws[0] % groups != 0) {
            refuse(
                "conv: an input " + xs.str() + " does not fit a weight " + ws.str() +
                " with groups=" + std::to_string(groups)
            );
        }
        Dims shape{xs[0], ws[0]};
        for (int i = 2; i < xs.size(); ++i) {
            const int64_t span = window.dilation[i - 2] * (ws[i] - 1) + 1;
            const int64_t room = xs[i] + window.pad_low[i - 2] + window.pad_high[i - 2];
            if (room < span) {
                refuse(
                    "conv: the kernel " + ws.str() +
                    " is larger than the padded input " + xs.str()
                );
            }
            shape.push_back((room - span) / window.stride[i - 2] + 1);
        }
        addable(plus, shape);
        if (shape.count() == 0) {
            return fresh(dtype, shape, kSame);
        }
        const Placement s0 = Placement::split(0), s1 = Placement::split(1);
        const bool halves = (
            x.dtype() == DType::bf16 && w.dtype() == DType::bf16 &&
            (!bias || bias.dtype() == DType::bf16)
        );
        const Joined joined = device_->joins_groups() && !phased
            ? Joined::of(groups, ws[1], ws[0] / groups)
            : Joined{};
        std::vector<Way> ways{{{s0, kSame, kSame, s0}, s0, share(xs[0])}};
        if (phased) {  // the shuffle after it needs all phases on a card
        } else if (groups == 1) {
            ways.push_back({{kSame, s0, s0, s1}, s1, share(ws[0])});
        } else if (groups % (cards_ * joined.count) == 0) {
            ways.push_back({{s1, s0, s0, s1}, s1, share(groups)});
        }
        ways.push_back({{kSame, kSame, kSame, kSame}, kSame});
        const Input inputs[] = {x, w, bias, plus};
        const double work = static_cast<double>(shape.count()) * count_from(ws, 1);
        const Way way = (
            choose(ways, inputs, seconds(0, work), bytes_of(dtype, shape.count()))
        );
        const Operand from = image(x, way.inputs[0], Call::conv, 0);
        // else the planner's copy has every group's outputs in columns of their own
        const bool columns = (
            groups == 1 || joined.count > 1 || ws[0] / groups % 32 == 0
        );
        const int bits = halves ? device_->weight_bits() : 0;
        const Operand taps = (
            phased
                ? phases(w, by, bits)
                : columns
                    ? weight(w, way.inputs[1], joined.with(bits))
                    : operand(w, way.inputs[1], Call::conv, 1)
        );
        const Operand line = (
            phased && bias
                ? phases(bias, by, 0)
                : operand(bias, way.inputs[2], Call::conv, 2)
        );
        const Operand more = plus ? image(plus, way.inputs[3], Call::conv, 3)
                                  : Operand{};
        const Operand out = new_image(dtype, shape, way.out);
        Window how = window;
        how.adjoint = phased;
        with_room([&] {
            device_->conv(from, taps, line, more, how, out);
        });
        return image_of(out);
    }

    Input Bridge::dealt(const Input& x, int64_t planes, bool back) {
        const int64_t channels = x.shape()[1], wide = 32 * planes;
        Dims taps{channels, wide};
        Window window;
        for (int d = 2; d < x.shape().size(); ++d) {
            taps.push_back(1);
            window.stride.push_back(1);
            window.dilation.push_back(1);
            window.pad_low.push_back(0);
            window.pad_high.push_back(0);
        }
        Tensor weight;
        {
            const std::lock_guard<std::mutex> hold(dealing_lock_);
            Tensor& one = dealing_[{taps.size(), channels, planes, back}];
            if (!one) {
                const Recorder::Pause pause;
                std::vector<uint16_t> w(channels * wide, 0);
                for (int64_t to = 0; to < channels; ++to) {
                    const int64_t k = to % wide;
                    const int64_t from = (
                        back ? k % planes * 32 + k / planes : k % 32 * planes + k / 32
                    );
                    w[to * wide + from] = 0x3F80;  // 1
                }
                one = upload(w.data(), DType::bf16, taps, kSame);
            }
            weight = one;
        }
        if (Recorder* const recorder = Recorder::current()) {
            recorder->constant(weight);
        }
        return conv(x, weight, {}, window, channels / wide, DType::bf16);
    }

    Input Bridge::conv_input_grad(
        const Input& grad,
        const Input& w,
        const Dims& x_shape,
        const Window& window,
        int64_t groups,
        DType dtype
    ) {
        only_floats(grad, w);
        if (x_shape.count() == 0 || grad.shape().count() == 0) {
            return filled(dtype, x_shape, 0);
        }
        const Placement s0 = Placement::split(0), s1 = Placement::split(1);
        std::vector<Way> ways{{{s0, kSame}, s0, share(x_shape[0])}};
        if (groups == 1) {
            ways.push_back({{kSame, s1}, s1, share(x_shape[1])});
        } else if (groups % cards_ == 0) {
            ways.push_back({{s1, s0}, s1, share(groups)});
        }
        ways.push_back({{kSame, kSame}, kSame});
        const Input inputs[] = {grad, w};
        const double work = (
            static_cast<double>(grad.shape().count()) * count_from(w.shape(), 1)
        );
        const Way way = (
            choose(ways, inputs, seconds(0, work), bytes_of(dtype, x_shape.count()))
        );
        const Operand from = image(grad, way.inputs[0], Call::conv_input_grad, 0);
        const Operand by = operand(w, way.inputs[1], Call::conv_input_grad, 1);
        const Operand out = new_image(dtype, x_shape, way.out);
        with_room([&] {
            device_->conv_input_grad(from, by, window, out);
        });
        return image_of(out);
    }

    Input Bridge::conv_weight_grad(
        const Input& grad,
        const Input& x,
        const Dims& w_shape,
        const Window& window,
        int64_t groups,
        DType dtype,
        bool open
    ) {
        only_floats(grad, x);
        if (x.shape().count() == 0 || grad.shape().count() == 0) {
            return filled(dtype, w_shape, 0);
        }
        const Placement s0 = Placement::split(0), s1 = Placement::split(1);
        const double sum = bytes_of(DType::fp32, w_shape.count());
        std::vector<Way> ways{
            {{s0, s0}, Placement::partial(), share(x.shape()[0]), sum, open}
        };
        if (groups == 1) {
            ways.push_back({{s1, kSame}, s0, share(w_shape[0])});
            ways.push_back({{kSame, s1}, s1, share(w_shape[1])});
        } else if (groups % cards_ == 0) {
            ways.push_back({{s1, s1}, s0, share(groups)});
        }
        ways.push_back({{kSame, kSame}, kSame});
        const Input inputs[] = {grad, x};
        const double work = (
            static_cast<double>(grad.shape().count()) * count_from(w_shape, 1)
        );
        const Way way = (
            choose(ways, inputs, seconds(0, work), bytes_of(dtype, w_shape.count()))
        );
        const Operand from = image(grad, way.inputs[0], Call::conv_weight_grad, 0);
        const Operand by = image(x, way.inputs[1], Call::conv_weight_grad, 1);
        // made as [.., O, C], a matrix for each of the kernel's taps
        const Dims last = taps_order(w_shape.size());
        const Dims back = inverse(last), shape = permuted(w_shape, last);
        const bool partial = way.out.kind == Placement::kPartial;
        const Tensor out = (
            fresh(partial ? DType::fp32 : dtype, shape, permuted(way.out, last))
        );
        const Operand taps = permuted(Operand(out, cards_), back);
        with_room([&] {
            device_->conv_weight_grad(from, by, window, taps);
        });
        const Tensor whole = partial ? combined(out, dtype, open) : out;
        return permuted(Input(whole, View::whole(shape)), back);
    }

    namespace {

        // The ways of an attention: by batch, or by heads where k has as many as q.
        std::vector<Way> attention_ways(
            const Input& q,
            const Input& k,
            const AttentionCall& how,
            size_t tensors,
            int cards
        ) {
            std::vector<Way> ways;
            for (int i = 0; i < 2; ++i) {
                const int64_t n = q.shape()[i];
                if (n > 1 && k.shape()[i] == n) {
                    const Placement at = Placement::split(i);
                    Way w{std::vector<Placement>(tensors, at), at};
                    w.inputs.push_back(how.mask ? beside(how.mask.shape(), at) : kSame);
                    w.part = static_cast<double>(extent(n, cards, 0).size) / n;
                    ways.push_back(std::move(w));
                }
            }
            ways.push_back({std::vector<Placement>(tensors + 1, kSame), kSame});
            return ways;
        }

        void check_attention(const Input& q, const Input& k, const Input& v) {
            const Dims &qs = q.shape(), &ks = k.shape(), &vs = v.shape();
            if (
                qs.size() != 4 || ks.size() != 4 || vs.size() != 4 || qs[0] != ks[0] ||
                ks[0] != vs[0] || ks[1] != vs[1] || ks[2] != vs[2] || qs[3] != ks[3] ||
                ks[1] == 0 || qs[1] % ks[1] != 0
            ) {
                refuse(
                    "attention: q " + qs.str() + ", k " + ks.str() + ", v " + vs.str() +
                    " are not [B, H, Sq, D], [B, Hk, Sk, D], [B, Hk, Sk, Dv] with Hk "
                    "dividing H"
                );
            }
        }

        // A call's how for the device, its draw's steps those of [B, H, Sq, Sk].
        Attention as_asked(
            const AttentionCall& how, const Operand& mask, const Dims& q, int64_t keys
        ) {
            Draw draw = how.draw;
            const int64_t head = (keys + 1) / 2 * 2, batch = q[1] * head;
            draw.steps = {batch, head, q[0] * batch, 1};
            return {
                mask,
                how.causal,
                how.scale,
                how.offsets_q,
                how.offsets_k,
                how.dropout,
                draw
            };
        }

        double attention_work(const Input& q, const Input& k, const Input& v) {
            return (
                static_cast<double>(q.shape().count()) * k.shape()[2] *
                (
                    1 +
                    static_cast<double>(v.shape()[3]) /
                        std::max<int64_t>(1, q.shape()[3])
                )
            );
        }

    }  // namespace

    Bridge::Attended Bridge::attention(
        const Input& q,
        const Input& k,
        const Input& v,
        const AttentionCall& how_in,
        bool with_lse
    ) {
        check_attention(q, k, v);
        const Dims& qs = q.shape();
        AttentionCall how = how_in;
        if (how.mask) {
            const Dims scores{qs[0], qs[1], qs[2], k.shape()[2]};
            how.mask = with_rank(how.mask, 4);
            require(
                broadcast(how.mask.shape(), scores) == scores,
                "attention: the mask does not broadcast to [B, H, Sq, Sk]"
            );
        }
        const Dims shape{qs[0], qs[1], qs[2], v.shape()[3]};
        const Dims rows{qs[0], qs[1], qs[2], 1};
        const DType f = DType::fp32;
        if (shape.count() == 0 || k.shape()[2] == 0) {
            return {
                filled(q.dtype(), shape, 0),
                with_lse ? filled(f, rows, -std::numeric_limits<double>::infinity())
                         : Tensor{}
            };
        }
        const Input inputs[] = {q, k, v, how.mask};
        const Way way = (
            choose(
                attention_ways(q, k, how, 3, cards_),
                inputs,
                seconds(0, attention_work(q, k, v)),
                bytes_of(q.dtype(), shape.count())
            )
        );
        Operand from[4];
        for (int n = 0; n < 4; ++n) {
            from[n] = operand(inputs[n], way.inputs[n], Call::attention, n);
        }
        const Attention a = as_asked(how, from[3], qs, k.shape()[2]);
        const Tensor lse = with_lse ? fresh(f, rows, way.out) : Tensor{};
        if (Input heads = joined_heads(q, shape, way.out)) {
            const Operand out = located(heads, way.out);
            if (device_->takes(Call::attention, 4, out)) {
                with_room([&] {
                    device_->attention(from[0], from[1], from[2], a, out, lse);
                });
                return {heads, lse};
            }
        }
        const Operand out = new_like(q, shape, way.out, Call::attention, 4);
        with_room([&] {
            device_->attention(from[0], from[1], from[2], a, out, lse);
        });
        return {result(out, q), lse};
    }

    std::array<Input, 4> Bridge::attention_backward(
        const Input& grad,
        const Input& q,
        const Input& k,
        const Input& v,
        const Input& out,
        const Input& lse,
        const AttentionCall& how_in,
        bool learns
    ) {
        check_attention(q, k, v);
        AttentionCall how = how_in;
        if (how.mask) {
            how.mask = with_rank(how.mask, 4);
        }
        const Dims scores{q.shape()[0], q.shape()[1], q.shape()[2], k.shape()[2]};
        if (out.shape().count() == 0 || k.shape()[2] == 0) {
            return {
                filled(q.dtype(), q.shape(), 0),
                filled(k.dtype(), k.shape(), 0),
                filled(v.dtype(), v.shape(), 0),
                learns ? Input(filled(q.dtype(), scores, 0)) : Input{}
            };
        }
        const Input inputs[] = {grad, q, k, v, out, lse, how.mask};
        const Way way = (
            choose(
                attention_ways(q, k, how, 6, cards_),
                inputs,
                seconds(0, 2 * attention_work(q, k, v)),
                bytes_of(q.dtype(), q.shape().count())
            )
        );
        Operand from[7];
        for (int n = 0; n < 7; ++n) {
            from[n] = operand(inputs[n], way.inputs[n], Call::attention_backward, n);
        }
        const Attention a = as_asked(how, from[6], q.shape(), k.shape()[2]);
        const Call call = Call::attention_backward;
        Operand grads[3];
        Input made[3];
        for (int n = 0; n < 3; ++n) {
            const Input& of = inputs[1 + n];
            Input heads = joined_heads(of, of.shape(), way.out);
            const Operand joined = heads ? located(heads, way.out) : Operand{};
            if (heads && device_->takes(call, 7 + n, joined)) {
                grads[n] = joined;
                made[n] = heads;
            } else {
                grads[n] = new_like(of, of.shape(), way.out, call, 7 + n);
                made[n] = result(grads[n], of);
            }
        }
        const Tensor dscores = learns ? fresh(q.dtype(), scores, way.out) : Tensor{};
        with_room([&] {
            device_->attention_backward(
                from[0],
                from[1],
                from[2],
                from[3],
                from[4],
                from[5],
                a,
                grads[0],
                grads[1],
                grads[2],
                dscores ? Operand(dscores, cards_) : Operand{}
            );
        });
        return {made[0], made[1], made[2], dscores ? Input(dscores) : Input{}};
    }

    std::pair<Input, Input> Bridge::max_pool(
        const Input& x, const Dims& kernel, const Window& window, const Dims& spatial
    ) {
        const Dims all = x.shape(), in(all.begin() + 2, all.end());
        if (!device_->pools(x.dtype(), in, kernel, window, spatial)) {
            return {};
        }
        Dims shape{x.shape()[0], x.shape()[1]};
        for (int64_t n : spatial) {
            shape.push_back(n);
        }
        if (shape.count() == 0) {
            return {fresh(x.dtype(), shape, kSame), fresh(DType::i32, shape, kSame)};
        }
        const Placement n = Placement::split(0), c = Placement::split(1);
        const double steps = static_cast<double>(shape.count()) * kernel.count();
        const Placement at = choose(
            {
                {{n}, n, share(shape[0])},
                {{c}, c, share(shape[1])},
                {{kSame}, kSame}
            },
            {&x, 1},
            seconds(steps * bytes_of(x.dtype(), 1)),
            bytes_of(x.dtype(), shape.count())
        ).out;
        const Operand from = image(x, at, Call::max_pool, 0);
        const Operand out = new_image(x.dtype(), shape, at);
        const Operand indices = new_image(DType::i32, shape, at);
        with_room([&] {
            device_->max_pool(from, kernel, window, out, indices);
        });
        return {image_of(out), image_of(indices)};
    }

    Input Bridge::weigh(const Input& x, const Weighing& how, Input* places) {
        if (!device_->weighs(x.dtype(), how)) {
            return {};
        }
        const int64_t given = how.planes(false), made = how.planes(true);
        const int64_t channels = x.shape()[1] / given;
        const bool planes = given * made > 1;
        require(
            !planes || (channels * given == x.shape()[1] && channels % 32 == 0),
            "weigh: planes of channels are whole tiles"
        );
        Dims shape{x.shape()[0], channels * made};
        double taps = 1;
        for (const Weighing::Axis& axis : how.axes) {
            shape.push_back(axis.out / axis.out_planes);
            taps *= axis.taps;
        }
        require(how.located() == (places != nullptr), "weigh: places go with how");
        if (shape.count() == 0) {
            if (places != nullptr) {
                *places = fresh(DType::i32, shape, kSame);
            }
            return fresh(x.dtype(), shape, kSame);
        }
        const Placement n = Placement::split(0), c = Placement::split(1);
        std::vector<Way> ways{{{n}, n, share(shape[0])}};
        if (!planes) {
            ways.push_back({{c}, c, share(shape[1])});
        }
        ways.push_back({{kSame}, kSame});
        const Placement at = choose(
            ways,
            {&x, 1},
            seconds(
                bytes_of(x.dtype(), x.shape().count() + shape.count()), taps
            ),
            bytes_of(x.dtype(), shape.count())
        ).out;
        const Operand from = image(x, at, Call::weigh, 0);
        const Operand out = new_image(x.dtype(), shape, at);
        const Operand at_places = places != nullptr ? new_image(DType::i32, shape, at)
                                                    : Operand{};
        with_room([&] {
            device_->weigh(from, how, out, at_places);
        });
        if (places != nullptr) {
            *places = image_of(at_places);
        }
        return image_of(out);
    }

    // ---- move ----

    Tensor Bridge::write(
        WriteOp op, const Tensor& onto, const View& view, const Input& value
    ) {
        usable(onto);
        require(value.dtype() == onto.dtype, "write: the dtypes differ");
        Input from = expanded(value, view.sizes);
        if (view.sizes.count() == 0) {
            ++counters_.calls;
            return onto;
        }
        const Rounds rounds = op == WriteOp::add ? rounds_of(view) : Rounds{};
        if (rounds.count > 1) {
            if (from.base.storage == onto.storage) {
                from = move(from);
            }
            Tensor sums = onto;
            for (int64_t k = 0; k < rounds.count; ++k) {
                Input part = from;
                part.view = every(from.view, rounds.dim, k, rounds.count);
                sums = write(op, sums, every(view, rounds.dim, k, rounds.count), part);
            }
            return sums;
        }
        ++counters_.calls;
        const Operand to = target({onto, view});
        const bool apart = (
            value.base.storage == to.base.storage &&
            !(same_tensor(value.base, onto) && !overlap(from.view, view))
        );
        const Operand by = operand(from, to.placement, Call::write, 1, apart);
        with_room([&] {
            device_->write(op, to, by);
        });
        return to.base;
    }

    namespace {

        // Adds `next` to `part` where it goes on in the same storage along `dim`, as
        // the pieces of a chunk or an unbind do: both are then one view.
        bool goes_on(Input& part, const Input& next, int dim) {
            View whole = part.view;
            const Dims &sizes = next.view.sizes, &steps = next.view.strides;
            const int64_t own = whole.sizes[dim], more = sizes[dim];
            const int64_t apart = next.view.offset - whole.offset, step = apart / own;
            if (
                !same_tensor(part.base, next.base) || step <= 0 || apart % own != 0 ||
                (own != 1 && whole.strides[dim] != step) ||
                (more != 1 && steps[dim] != step)
            ) {
                return false;
            }
            whole.sizes[dim] = own + more;
            whole.strides[dim] = step;
            for (int d = 0; d < sizes.size(); ++d) {
                const bool nested = (
                    whole.strides[d] >= step * (own + more) ||
                    step >= whole.strides[d] * sizes[d]
                );
                if (
                    d != dim && sizes[d] != 1 &&
                    (whole.strides[d] != steps[d] || steps[d] <= 0 || !nested)
                ) {
                    return false;
                }
            }
            part.view = whole;
            return true;
        }

    }  // namespace

    Input Bridge::concat(Inputs inputs, int dim) {
        require(!inputs.empty(), "concat of no tensors");
        Dims shape = inputs[0].shape();
        shape[dim] = 0;
        std::vector<Input> parts;
        for (const Input& in : inputs) {
            bool fits = (
                in.shape().size() == shape.size() && in.dtype() == inputs[0].dtype()
            );
            for (int i = 0; fits && i < shape.size(); ++i) {
                fits = i == dim || in.shape()[i] == shape[i];
            }
            if (!fits) {
                refuse(
                    "concat along dim " + std::to_string(dim) + ": " +
                    inputs[0].shape().str() + " and " + in.shape().str()
                );
            }
            shape[dim] += in.shape()[dim];
            const bool some = in.shape()[dim] != 0;
            if (some && (parts.empty() || !goes_on(parts.back(), in, dim))) {
                parts.push_back(in);
            }
        }
        const DType dtype = inputs[0].dtype();
        if (shape.count() == 0) {
            return fresh(dtype, shape, kSame);
        }
        const Input& most = *std::max_element(
            parts.begin(), parts.end(), [](const Input& a, const Input& b) {
                return a.shape().count() < b.shape().count();
            }
        );
        const bool image = in_pixel_rows(most);
        const Dims order = image ? image_order(shape.size())
                                 : common_order({&most, 1}, most.shape());
        for (Input& in : parts) {
            in = permuted(in, order);
        }
        shape = permuted(shape, order);
        dim = static_cast<int>(inverse(order)[dim]);
        if (parts.size() == 1) {
            const Input& all = parts[0];
            const bool whole = in_order(all.view, all.base.shape);
            return whole ? permuted(all, inverse(order)) : seen(move(all), order);
        }
        std::vector<Way> ways;
        for (int i = 0; i < shape.size(); ++i) {
            const bool pixels = image && i > 0 && i + 1 < shape.size();
            if (i != dim && shape[i] >= cards_ && !pixels) {
                const Placement at = Placement::split(i);
                ways.push_back({
                    std::vector<Placement>(parts.size(), at),
                    at,
                    share(shape[i])
                });
            }
        }
        ways.push_back({std::vector<Placement>(parts.size(), kSame), kSame});
        const auto bytes = static_cast<double>(bytes_of(dtype, shape.count()));
        const Placement at = choose(ways, parts, seconds(2 * bytes), bytes).out;
        std::vector<Operand> from;
        for (const Input& in : parts) {
            from.push_back(
                operand(in, at, Call::concat, static_cast<int>(from.size()))
            );
        }
        const Input made = fresh_as(most, dtype, shape, at);
        const Operand out = located(made, at);
        with_room([&] {
            device_->concat(from, dim, out);
        });
        return permuted(made, inverse(order));
    }

    Tensor Bridge::pad(
        const Input& in, const Dims& before, const Dims& shape, double value
    ) {
        const Dims& own = in.shape();
        const int n = shape.size();
        bool tiles = n >= 2 && own.count() != 0 && !read_by_row(in.dtype(), shape);
        for (int d = n - 2; tiles && d < n; ++d) {
            tiles = own[d] % 32 == 0 && before[d] % 32 == 0;
        }
        if (!tiles) {
            return {};
        }
        View inner = View::whole(shape);
        inner.sizes = own;
        for (int d = 0; d < n; ++d) {
            inner.offset += before[d] * inner.strides[d];
        }
        const Placement at = place_beside(shape, in.dtype(), inner, in);
        if (
            at.kind == Placement::kSplit
                ? shape[at.at] != own[at.at]
                : at == kSame && parts(in)
        ) {
            return {};
        }
        const Operand from = operand(in, at, Call::write, 1);
        const Tensor out = fresh(in.dtype(), shape, at);
        ++counters_.calls;
        with_room([&] {
            device_->pad(from, before, value, out);
        });
        return out;
    }

    Input Bridge::gather(const Input& in, int dim, const Input& index) {
        const auto seam = cards_ > 1 ? seam_of(in, cards_) : std::nullopt;
        if (seam && seam->dim != dim && index.shape().size() == in.shape().size()) {
            const Input from = unfolded(in, *seam), by = unfolded(index, *seam);
            return joined(gather(from, dim + (dim > seam->dim), by), *seam);
        }
        const Dims &is = in.shape(), &xs = index.shape();
        require(index.dtype() == DType::i32, "gather: the index is not i32");
        bool fits = is.size() == xs.size();
        for (int i = 0; fits && i < is.size(); ++i) {
            fits = i == dim || xs[i] == 1 || xs[i] == is[i];
        }
        if (!fits) {
            refuse("gather: an index " + xs.str() + " into " + is.str());
        }
        Dims shape = is;
        shape[dim] = xs[dim];
        if (shape.count() == 0) {
            return fresh(in.dtype(), shape, kSame);
        }
        if (is[dim] == 0) {
            refuse("gather: an index into a dim of size 0");
        }
        std::vector<Way> ways;
        for (int i = 0; i < is.size(); ++i) {
            if (i != dim && is[i] >= cards_) {
                const Placement at = Placement::split(i);
                ways.push_back({{at, beside(xs, at)}, at, share(is[i])});
            }
        }
        const Placement on_dim = Placement::split(dim);
        ways.push_back({{kSame, on_dim}, on_dim, share(xs[dim])});
        ways.push_back({{kSame, kSame}, kSame});
        const Input inputs[] = {in, index};
        const auto made = static_cast<double>(bytes_of(in.dtype(), shape.count()));
        const Way way = choose(ways, inputs, seconds(2 * made), made);
        Operand from = operand(in, way.inputs[0], Call::gather, 0);
        const Operand by = operand(index, way.inputs[1], Call::gather, 1);
        // before the copy: it takes what room is left, and one held here is not freed
        const Tensor out = fresh(in.dtype(), shape, way.out);
        if (
            looks_in_rows_ && from.base.shape == in.base.shape && device_->gains_in_rows(from, by, dim)
        ) {
            from = table(in, from, shape[dim]);
        }
        with_room([&] {
            device_->gather(from, by, dim, out);
        });
        // What is read of a table that is split for want of room lies as if that were
        // whole: else all that follows would be split along its features.
        const bool spread = in.base.storage->role == Storage::Role::spread;
        if (spread && way.out.kind == Placement::kSplit && way.out.at != dim) {
            return exchanged(out, placement_for(out.dtype, shape), out.dtype);
        }
        return out;
    }

    // ---- scatter, scan, order ----

    Tensor Bridge::scatter(
        ScatterOp op,
        const Tensor& target,
        int dim,
        const Input& index,
        const Input& source
    ) {
        usable(target);
        usable(index);
        usable(source);
        require(index.dtype() == DType::i32, "scatter: the index is not i32");
        require(source.dtype() == target.dtype, "scatter: the dtypes differ");
        const Dims &ts = target.shape, &xs = index.shape();
        bool fits = ts.size() == xs.size();
        for (int i = 0; fits && i < ts.size(); ++i) {
            fits = i == dim || xs[i] == 1 || xs[i] == ts[i];
        }
        if (!fits) {
            refuse("scatter: an index " + xs.str() + " into " + ts.str());
        }
        ++counters_.calls;
        Dims shape = ts;
        shape[dim] = xs[dim];
        const Input from = expanded(source, shape);
        if (shape.count() == 0) {
            return target;
        }
        if (ts[dim] == 0) {
            refuse("scatter: an index into a dim of size 0");
        }
        const Tensor onto = (
            target.placement == Placement::split(dim)
                ? exchanged(target, kSame, target.dtype)
                : target
        );
        const Placement at = onto.placement;
        const Operand by = (
            operand(
                index, beside(xs, at), Call::scatter, 1, index.base.storage == onto.storage
            )
        );
        const Operand values = (
            operand(from, at, Call::scatter, 2, source.base.storage == onto.storage)
        );
        written(target);
        device_->scatter(op, onto, by, values, dim);
        return onto;
    }

    Tensor Bridge::added_rows(
        const Input& index, const Input& source, int64_t rows, DType dtype, bool open
    ) {
        const Dims shape{rows, source.shape()[1]};
        const Placement s0 = Placement::split(0), s1 = Placement::split(1);
        const DType f = DType::fp32;
        const auto sum = static_cast<double>(bytes_of(f, shape.count()));
        const auto made = static_cast<double>(bytes_of(dtype, shape.count()));
        const std::vector<Way> ways{
            {{s0, s0}, Placement::partial(), share(source.shape()[0]), sum, open},
            {{kSame, s1}, s1, share(shape[1])},
            {{kSame, kSame}, kSame}
        };
        const Input inputs[] = {index, source};
        const double bytes = bytes_of(source.dtype(), source.shape().count()) + made;
        const Way way = choose(ways, inputs, seconds(bytes), made);
        const bool partial = way.out.kind == Placement::kPartial;
        const DType held = partial ? f : dtype;
        const Input from = cast(source, held);
        Tensor out = filled(held, shape, 0, partial ? kSame : way.out);
        device_->scatter(
            ScatterOp::add,
            out,
            operand(index, way.inputs[0], Call::scatter, 1),
            operand(from, way.inputs[1], Call::scatter, 2),
            0
        );
        if (!partial) {
            return out;
        }
        out.placement = way.out;  // each card has added its own
        return combined(out, dtype, open);
    }

    std::pair<Tensor, Tensor> Bridge::scan(
        ScanOp op, const Input& in, int dim, DType dtype
    ) {
        const Placement at = along(in, dim, 2);
        const bool places = op == ScanOp::max || op == ScanOp::min;
        const Tensor out = fresh(dtype, in.shape(), at);
        const Tensor indices = places ? fresh(DType::i32, in.shape(), at) : Tensor{};
        if (out.count()) {
            device_->scan(op, operand(in, at, Call::scan, 0), dim, out, indices);
        }
        return {out, indices};
    }

    std::pair<Tensor, Tensor> Bridge::sort(
        const Input& in, int dim, bool descending, int64_t count
    ) {
        if (count < 0 || count > in.shape()[dim]) {
            refuse(
                std::to_string(count) + " elements asked of the " +
                std::to_string(in.shape()[dim]) + " along dim " + std::to_string(dim)
            );
        }
        const Placement at = along(in, dim, 16);
        Dims shape = in.shape();
        shape[dim] = count;
        const Tensor out = fresh(in.dtype(), shape, at);
        const Tensor indices = fresh(DType::i32, shape, at);
        if (out.count()) {
            device_->sort(
                operand(in, at, Call::sort, 0), dim, descending, out, indices
            );
        }
        return {out, indices};
    }

    Tensor Bridge::search(
        const Input& sorted, const Input& in, bool right, bool hits
    ) {
        ++counters_.calls;
        usable(sorted);
        usable(in);
        const Dims &shape = in.shape(), &lines = sorted.shape();
        const bool shared = lines.size() == 1;
        require(
            sorted.dtype() == in.dtype() && lines.count() != 0 &&
                (shared || lines.size() == shape.size()),
            "search: operands that it does not take"
        );
        std::vector<Way> ways;  // every element is independent
        for (int i = 0; i < shape.size(); ++i) {
            if (shape[i] >= cards_) {
                const Placement at = Placement::split(i);
                const bool whole = shared || i + 1 == shape.size();
                ways.push_back({{whole ? kSame : at, at}, at, share(shape[i])});
            }
        }
        ways.push_back({{kSame, kSame}, kSame});
        const DType type = hits ? DType::u8 : DType::i32;
        const auto made = static_cast<double>(bytes_of(type, shape.count()));
        const double bytes = made + bytes_of(in.dtype(), shape.count());
        constexpr double kAnElement = 64;  // of the vector unit's work
        const Input inputs[] = {sorted, in};
        const Way way = (
            choose(ways, inputs, seconds(bytes, kAnElement * shape.count()), made)
        );
        const Tensor out = fresh(type, shape, way.out);
        if (out.count()) {
            device_->search(
                operand(sorted, way.inputs[0], Call::search, 0),
                operand(in, way.inputs[1], Call::search, 1),
                right,
                hits,
                out
            );
        }
        return out;
    }

    Tensor Bridge::nonzero(const Input& in) {
        ++counters_.calls;
        usable(in);
        if (in.shape().count() == 0) {
            return fresh(DType::i32, {0, in.shape().size()}, kSame);
        }
        return device_->nonzero(operand(in, kSame, Call::nonzero, 0));
    }

    Tensor Bridge::nms(const Input& boxes, double threshold) {
        ++counters_.calls;
        usable(boxes);
        const Tensor flags = fresh(DType::i32, {boxes.shape()[1]}, kSame);
        if (flags.count() != 0) {
            device_->nms(operand(boxes, kSame, Call::nms, 0), threshold, flags);
        }
        return flags;
    }

    Tensor Bridge::solve(const Input& a, const Input& b, bool upper, bool unit) {
        const Dims &shape = b.shape(), &factors = a.shape();
        const int row = shape.size() - 2;
        require(
            factors.size() == shape.size() && shape[row] <= kSolveRows,
            "solve: shapes that it does not take"
        );
        std::vector<Way> ways;
        for (int i = 0; i < shape.size(); ++i) {  // all but the rows are independent
            if (i != row && shape[i] >= cards_) {
                const Placement at = Placement::split(i);
                ways.push_back(
                    {{i < row ? beside(factors, at) : kSame, at}, at, share(shape[i])}
                );
            }
        }
        ways.push_back({{kSame, kSame}, kSame});
        const auto made = static_cast<double>(bytes_of(DType::fp32, shape.count()));
        // a product of half of a with b, as the vector unit does it
        constexpr double kTimesSlower = 10;
        const double work = kTimesSlower * shape.count() * shape[row] / 2;
        const double bytes = 2 * made + bytes_of(a.dtype(), factors.count());
        const Input inputs[] = {a, b};
        const Way way = choose(ways, inputs, seconds(bytes, work), made);
        const Tensor out = fresh(DType::fp32, shape, way.out);
        if (out.count()) {
            device_->solve(
                operand(a, way.inputs[0], Call::solve, 0),
                operand(b, way.inputs[1], Call::solve, 1),
                upper,
                unit,
                out
            );
        }
        return out;
    }

    // ---- random ----

    uint64_t Bridge::random_count(const Dims& shape, bool shares) {
        const Dims all = numbered(shape.empty() ? Dims{1} : shape, shares);
        return static_cast<uint64_t>(all.count()) / (shares ? 2 : 1);
    }

    Tensor Bridge::random(
        RandomKind kind,
        DType dtype,
        const Dims& shape,
        uint64_t seed,
        uint64_t offset,
        Placement placement
    ) {
        require(
            (kind == RandomKind::bits) == (dtype == DType::i32),
            "random: bits are i32, uniform and normal floats"
        );
        const Tensor out = empty(dtype, shape, placement);
        Expr e;
        e.output(e.draw(kind, {seed, offset, dtype == DType::bf16}));
        const Input into(out);
        map(e, {}, {&dtype, 1}, &shape, {&into, 1});
        return out;
    }

}  // namespace knn

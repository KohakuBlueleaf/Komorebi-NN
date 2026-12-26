#include "bridge/bridge.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bridge/placing.hpp"
#include "bridge/recorder.hpp"

namespace knn {
    namespace {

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
            Tensor copy;
            uint64_t used;
        };

        std::vector<Copy> list;
    };

    // The Bridge's own storage: no device sees it.
    struct Bridge::Terms : Storage {
        Tensor terms;  // null once summed
        Tensor sum;    // null until then
        DType dtype;   // of the sum
    };

    Bridge::Bridge(std::unique_ptr<Device> device, int64_t split_from) :
        device_(std::move(device)),
        cards_(device_->cards()),
        split_from_(split_from),
        rates_(device_->rates()) {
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

    Way Bridge::choose(const std::vector<Way>& ways, Inputs inputs, double seconds) {
        for (const Input& in : inputs) {
            usable(in);
        }
        ++counters_.calls;
        if (cards_ == 1) {
            return ways.back();
        }
        const Way* best = nullptr;
        double least = 0;
        for (const Way& way : ways) {
            double time = way.part * seconds;
            time += way.bytes / rates_.link;
            time += way.bytes && !way.open ? rates_.start : 0;
            time += way.out == kSame ? 0 : rates_.start;
            for (size_t k = 0; k < inputs.size(); ++k) {
                time += inputs[k] ? moving(inputs[k], way.inputs[k]) : 0;
            }
            if (!best || time < least) {
                best = &way;
                least = time;
            }
        }
        return *best;
    }

    double Bridge::moving(const Input& in, Placement at) {
        const Lies now = lies(in, cards_);
        if (now.kept && (now.at == at || now.at == kSame)) {
            return 0;
        }
        if (copy_of(in.base, kSame) || (is_whole(in) && copy_of(in.base, at))) {
            return 0;
        }
        const int64_t count = (
            now.kept ? std::min(in.shape().count(), in.base.count()) : in.base.count()
        );
        return rates_.start + bytes_of(in.dtype(), count) / rates_.link;
    }

    // ---- copies ----

    Tensor Bridge::copy_of(
        const Tensor& base, Placement at, const Dims& order, int bits
    ) {
        std::lock_guard<std::mutex> hold(copies_lock_);
        if (base.storage->copies) {
            for (auto& c : base.storage->copies->list) {
                if (
                    c.copy.placement == at && c.offset == base.offset &&
                    c.shape == base.shape && c.order == order && c.bits == bits &&
                    c.copy.dtype == base.dtype
                ) {
                    c.used = ++clock_;
                    return c.copy;
                }
            }
        }
        return {};
    }

    Tensor Bridge::kept(const Tensor& base, Placement at, const Dims& order, int bits) {
        if (order.empty() && base.placement == at && bits != kInRows) {
            return base;
        }
        Recorder* const recorder = Recorder::current();
        // of what a graph is given: looked up again at each run, not made by its list
        const bool given = recorder != nullptr && recorder->is_given(base);
        Tensor copy = copy_of(base, permuted(at, order), order, bits);
        if (copy) {
            ++counters_.copies_used;
        } else {
            const Recorder::Pause pause(given);
            copy = (
                bits == kInRows
                    ? in_line(Input(base), base.placement, Call::write, 0).base
                    : order.empty()
                        ? exchanged(base, at, base.dtype)
                        : laid(permuted(located(Input(base), at), order), bits)
            );
            keep(base, copy, order, bits);
        }
        if (given) {
            recorder->copied(base, at, order, bits, copy);
        }
        return copy;
    }

    void Bridge::keep(
        const Tensor& base, const Tensor& copy, const Dims& order, int bits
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
        copies->list.push_back({base.offset, base.shape, order, bits, copy, ++clock_});
    }

    void Bridge::written(const Tensor& t) {
        std::vector<Storage::Copies::Copy> dropped;  // freed after the lock
        std::lock_guard<std::mutex> hold(copies_lock_);
        if (t.storage->copies) {
            dropped.swap(t.storage->copies->list);
        }
    }

    bool Bridge::drop_a_copy() {
        Tensor dropped;
        std::vector<std::shared_ptr<Storage>> held;
        std::lock_guard<std::mutex> hold(copies_lock_);
        std::vector<Storage::Copies::Copy>* from = nullptr;
        size_t oldest = 0;
        for (const auto& weak : with_copies_) {
            const auto storage = weak.lock();
            if (!storage || !storage->copies) {
                continue;
            }
            held.push_back(storage);
            auto& list = storage->copies->list;
            for (size_t k = 0; k < list.size(); ++k) {
                if (!from || list[k].used < (*from)[oldest].used) {
                    from = &list;
                    oldest = k;
                }
            }
        }
        if (!from) {
            return false;
        }
        dropped = std::move((*from)[oldest].copy);
        from->erase(from->begin() + static_cast<std::ptrdiff_t>(oldest));
        return true;
    }

    template <class Fn>
    auto Bridge::with_room(Fn&& call) {
        for (;;) {
            try {
                return call();
            } catch (const OutOfMemory&) {
                if (!drop_a_copy()) {
                    throw;
                }
            }
        }
    }

    Tensor Bridge::fresh(
        DType dtype, const Dims& shape, Placement placement, bool rows
    ) {
        return with_room([&] {
            return device_->empty(dtype, shape, normal(placement), rows);
        });
    }

    Operand Bridge::fresh_as(
        const Input& like,
        Placement at,
        Call call,
        int position,
        std::optional<DType> to
    ) {
        const DType dtype = to.value_or(like.dtype());
        const Dims& base = like.base.shape;
        Placement there = at;
        bool same = in_order(like.view, base);
        if (same && at.kind == Placement::kSplit) {  // the base's dim that `at` splits
            same = false;
            const Dims steps = base.strides();
            for (int i = 0; i < base.size() && !same; ++i) {
                same = (
                    base[i] == like.shape()[at.at] &&
                    steps[i] == like.view.strides[at.at]
                );
                there = Placement::split(i);
            }
        }
        if (!same) {
            return {fresh(dtype, like.shape(), at, in_rows(like)), cards_};
        }
        const bool rows = like.base.layout == Layout::row;
        Input made{fresh(dtype, base, there, rows)};
        made.view = like.view;
        return operand(made, at, call, position);
    }

    namespace {

        // What fresh_as() made of `like`, as the caller gets it.
        Input as_seen(const Operand& made, const Input& like) {
            const bool same = (
                made.base.shape == like.base.shape &&
                in_order(like.view, like.base.shape)
            );
            return same ? Input(made.base, like.view) : Input(made.base);
        }

    }  // namespace

    Tensor Bridge::exchanged(const Tensor& in, Placement at, DType dtype) {
        const Tensor out = fresh(dtype, in.shape, at);
        if (out.count()) {
            ++counters_.exchanges;
            counters_.exchanged_bytes += bytes_of(in.dtype, in.count());
            with_room([&] {
                device_->exchange(in, out);
            });
        }
        return out;
    }

    Tensor Bridge::combined(const Tensor& partial, DType dtype, bool open) {
        if (open && partial.placement.combine == Placement::kSum && is_float(dtype)) {
            std::lock_guard<std::mutex> hold(terms_lock_);
            return opened(partial, dtype);
        }
        return exchanged(partial, placement_for(dtype, partial.shape), dtype);
    }

    // ---- open terms ----

    Tensor Bridge::opened(const Tensor& partial, DType dtype) {
        const auto held = std::make_shared<Terms>();
        held->terms = partial;
        held->dtype = dtype;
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
            std::vector<Tensor> terms, sums;
            for (const auto& one : left) {
                if (one->dtype == dtype) {
                    terms.push_back(one->terms);
                    sums.push_back(fresh(dtype, one->terms.shape, kSame));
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
        std::lock_guard<std::mutex> hold(terms_lock_);
        return is_open(in) && static_cast<Terms&>(*in.base.storage).terms;
    }

    Input Bridge::closed(const Input& in) {
        if (!is_open(in)) {
            return in;
        }
        std::lock_guard<std::mutex> hold(terms_lock_);
        const auto& held = static_cast<const Terms&>(*in.base.storage);
        if (held.terms) {
            close_terms();
        }
        return {held.sum, in.view};
    }

    Tensor Bridge::on_terms(const Expr& expr, Inputs inputs) {
        std::lock_guard<std::mutex> hold(terms_lock_);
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
        std::lock_guard<std::mutex> hold(terms_lock_);
        const Tensor terms = static_cast<const Terms&>(*in.base.storage).terms;
        if (!terms || terms.dtype != DType::fp32) {
            return {};
        }
        open_bytes_ -= bytes_of(terms.dtype, terms.count());  // opened() counts them
        return opened(terms, DType::fp32);
    }

    // ---- operands ----

    Tensor Bridge::contiguous(const Operand& in) {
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
        Operand out = located(in, at);
        if (apart && out.base.storage == in.base.storage) {
            return {contiguous(out), cards_};
        }
        out = out.whole() ? out : relabeled(out);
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

    Tensor Bridge::laid(const Operand& in, int bits) {
        const Tensor whole = contiguous(in);
        if (bits == 0) {
            return whole;
        }
        // Cores that read one channel of different outputs at a time would all read one
        // bank where a line is as many tiles as there are banks, or a part of them:
        // lines of an odd number of tiles go over all.
        const DType dtype = whole.dtype;
        Dims shape = in.shape;
        const int columns = shape.size() - 1;
        shape[columns] = ((shape[columns] + 31) / 32 | 1) * 32;
        const Tensor out = fresh(dtype, shape, in.placement);
        const Input to(out, {in.shape, shape.strides(), 0}), from(whole);
        Expr e;
        const Value v = e.input(dtype);
        // fp32 holds 24 bits: v (2^k + 1) keeps the first 24 - k of v's
        const Value far = v * (std::ldexp(1.0, 24 - bits) + 1);
        e.output(where(abs(v) < 1e30, far - (far - v), v));
        return map(e, {&from, 1}, {&dtype, 1}, nullptr, {&to, 1})[0].base;
    }

    Operand Bridge::weight(const Input& in, Placement at, int bits) {
        usable(in);
        at = normal(at);
        Dims order;
        for (int d = 2; d < in.shape().size(); ++d) {
            order.push_back(d);
        }
        order.push_back(bits == 0);  // rounded: for a flipped product, nn::Product
        order.push_back(bits != 0);
        const Placement there = permuted(at, order);
        const auto seen = [&](const Tensor& copy) {  // whatever the width of its lines
            const View view{permuted(in.shape(), order), copy.shape.strides(), 0};
            return permuted(located(Input(copy, view), there), inverse(order));
        };
        if (!is_whole(in)) {  // for this call alone
            return seen(laid(permuted(located(in, at), order), bits));
        }
        return seen(kept(in.base, at, order, bits));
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
        return fresh(dtype, shape, placement);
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

    Tensor Bridge::place(const Input& in, Placement at) {
        at = normal(at);
        const Lies now = lies(usable(in), cards_);
        if (now.kept && !(now.at == at) && !(now.at == kSame)) {
            return exchanged(dense(in), at, in.dtype());
        }
        return contiguous(operand(in, at, Call::write, 1));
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

        std::vector<Input> aligned;
        for (const Input& in : inputs) {
            aligned.push_back(with_rank(usable(in), out_shape.size()));
        }

        const uint64_t drawn = random_count(out_shape);
        for (const Draw& draw : program.draws) {
            require(
                draw.offset % 2 == 0 &&
                    (draw.offset >> 1 & 0xFFFFFFFF) + drawn / 2 <= uint64_t{1} << 32,
                "map: a draw's offset is odd, or its counter's low word wraps"
            );
        }
        Dims even = out_shape;
        if (!even.empty()) {
            even[even.size() - 1] = (even.back() + 1) / 2 * 2;
        }
        const Dims steps = even.strides();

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
        const bool image = lead && in_pixel_rows(*lead);
        const Dims order = (
            image
                ? image_order(out_shape.size())
                : lead
                    ? order_of(lead->view)
                    : plain_order(out_shape.size())
        );
        const Dims back = inverse(order);
        out_shape = permuted(out_shape, order);
        for (Input& in : aligned) {
            in = permuted(in, order);
            in = !image && in.shape() == out_shape ? ordered(in) : in;
        }
        for (Input& to : into) {
            to = permuted(to, order);
        }
        for (Draw& draw : program.draws) {
            draw.steps = permuted(steps, order);
        }
        for (Step& s : program.steps) {
            if (s.op == Op::index) {
                s.a = static_cast<uint8_t>(back[s.a]);
            }
        }

        // Where it runs: where the first tensor it writes in place is, else the way of
        // least time.
        std::vector<Operand> outputs(results);
        std::vector<Input> made(results);
        Placement at = placement_for(dtypes[0], out_shape);
        // Outputs written through views of one tensor stay together when it moves.
        const auto moved = [&](size_t k, const Tensor& to) {
            const Tensor from = into[k].base;
            for (Input& other : into) {
                if (other && same_tensor(other.base, from)) {
                    other.base = to;
                }
            }
        };
        if (given(0)) {
            outputs[0] = target(into[0]);
            moved(0, outputs[0].base);
            at = outputs[0].placement;
            ++counters_.calls;
        } else if (!inputs.empty()) {
            std::vector<Way> ways;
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
                    if (now.kept && !(now.at == kSame)) {
                        way(now.at);
                    }
                }
                for (int i = 0; i < out_shape.size(); ++i) {
                    const bool pixels = image && i > 0 && i + 1 < out_shape.size();
                    if (out_shape[i] >= cards_ && !pixels) {
                        way(Placement::split(i));
                        break;
                    }
                }
            }
            way(kSame);
            const double steps = static_cast<double>(program.steps.size()) + 1;
            at = choose(ways, aligned, out_shape.count() * steps / rates_.elements).out;
        }
        // Outputs elsewhere are made new: a whole one replaces its tensor, a view is
        // written after.
        std::vector<bool> after(results, false);
        const auto wide = [&](const Input& in) {
            return is_float(in.dtype()) && in.shape() == out_shape;
        };
        const bool rows = std::any_of(aligned.begin(), aligned.end(), wide) &&
            std::all_of(aligned.begin(), aligned.end(), [&](const Input& in) {
                return !wide(in) || in_rows(in);
            });
        for (size_t k = 0; k < results; ++k) {
            if (k > 0 && given(k) && lies(into[k], cards_).at == at) {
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
                after[k] = given(k) && !is_whole(into[k]);
                made[k] = (
                    image && !given(k)
                        ? fresh_image(dtypes[k], out_shape, at)
                        : Input(fresh(dtypes[k], out_shape, at, rows))
                );
                outputs[k] = located(made[k], at);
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
                                ? same_places(in.view, into[k].view) ||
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
        device_->map(program, operands, outputs);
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
        }
        return out;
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
        return image_of(out);
    }

    Input Bridge::rows(const Input& in) {
        const Dims& shape = in.shape();
        const int64_t wide = shape.back(), rows = shape.count() / wide;
        const Lies now = lies(usable(in), cards_);
        const Placement first = Placement::split(0);
        const bool halves = now.kept && now.at == first && shape[0] % cards_ == 0;
        const Placement at = halves ? first : kSame;
        const Tensor made = fresh(in.dtype(), {rows, wide}, at);
        if (made.layout != Layout::tile) {
            return {};
        }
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
        Expr e;
        Value v = e.input(in.dtype());
        e.output(is_float(dtype) ? to_f(v) : to_i(v));
        return map(e, {&in, 1}, {&dtype, 1})[0];
    }

    Tensor Bridge::filled(DType dtype, const Dims& shape, double value) {
        Expr e;
        e.output(e.scalar(value, is_float(dtype) ? Kind::f : Kind::i));
        return map(e, {}, {&dtype, 1}, &shape)[0].base;
    }

    // ---- reduce ----

    Tensor Bridge::reduce(
        ReduceOp op,
        const Input& in,
        uint32_t dims,
        bool keep,
        DType dtype,
        double correction,
        bool open
    ) {
        usable(in);
        const Dims& shape = in.shape();
        const Dims out_shape = reduced(shape, dims, keep);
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
        const Way way = choose(ways, {&in, 1}, shape.count() / rates_.elements);
        const Operand from = operand(in, way.inputs[0], Call::reduce, 0);
        const bool partial = way.out.kind == Placement::kPartial;
        const Tensor out = (
            fresh(partial ? term_type(dtype) : dtype, out_shape, way.out)
        );
        device_->reduce(op, from, dims, correction, out);
        return partial ? combined(out, dtype, open) : out;
    }

    Tensor Bridge::own(
        std::span<const OwnCall> each, Inputs inputs, DType dtype, const Dims& shape
    ) {
        ++counters_.calls;
        if (static_cast<int>(each.size()) != cards_) {
            throw Error("a class of your own is made for every card");
        }
        std::vector<Tensor> from;  // whole on every card, as the result
        for (const Input& in : inputs) {
            const Operand at = operand(in, kSame, Call::reduce, 0);
            from.push_back(at.whole() ? at.base : contiguous(at));
        }
        const Tensor out = fresh(dtype, shape, kSame);
        for (const Tensor& tensor : from) {
            if (tensor.layout != Layout::tile || out.layout != Layout::tile) {
                throw Error("a class of your own takes and gives tensors in tiles");
            }
        }
        device_->own(each, from, out);
        return out;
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
        device_->norms(term, from, out);
        return split ? combined(out, DType::fp32) : out;
    }

    Placement Bridge::along(const Input& in, int dim, double steps) {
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
        return choose(ways, {&in, 1}, in.shape().count() * steps / rates_.elements).out;
    }

    Tensor Bridge::softmax(const Input& in, int dim, bool log, DType dtype) {
        const Placement at = along(in, dim, 8);
        const Tensor out = fresh(dtype, in.shape(), at);
        if (out.count()) {
            device_->softmax(operand(in, at, Call::softmax, 0), dim, log, out);
        }
        return out;
    }

    Tensor Bridge::softmax_backward(
        const Input& g, const Input& y, int dim, bool log, DType dtype
    ) {
        const Placement at = along(y, dim, 4);
        const Tensor dx = fresh(dtype, y.shape(), at);
        if (dx.count()) {
            const Call call = Call::softmax_backward;
            device_->softmax_backward(
                operand(g, at, call, 0), operand(y, at, call, 1), dim, log, dx
            );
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
            const Dims& shape, uint32_t dims, const Lies& now, int cards, int64_t stats
        ) {
            std::vector<Way> ways;
            for (int i = 0; i < shape.size(); ++i) {
                const Placement at = Placement::split(i);
                const double part = (
                    static_cast<double>(extent(shape[i], cards, 0).size) / shape[i]
                );
                if (!(dims >> i & 1) && shape[i] >= cards) {
                    ways.push_back({{at}, at, part});
                } else if (now.kept && now.at == at) {
                    ways.push_back({{at}, at, 3 * part, 8.0 * stats});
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
        bool ones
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
                ones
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
        device_->statistics(
            operand(in, at, Call::normalize, 0),
            over,
            Operand(mean, cards_),
            Operand(var, cards_)
        );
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
        bool ones
    ) {
        usable(x);
        const Dims& shape = x.shape();
        const Dims stats = reduced(shape, dims, true);
        const DType f = DType::fp32, like = x.dtype();
        if (shape.count() == 0) {
            const Tensor none = filled(f, stats, kNaN);
            return {fresh(to, shape, kSame), center ? Input(none) : Input{}, none};
        }
        const auto ways = (
            normalize_ways(shape, dims, lies(x, cards_), cards_, stats.count())
        );
        const Placement at = choose(ways, {&x, 1}, 8.0 * shape.count() / rates_.elements).out;
        Normalized out;
        if (at.kind == Placement::kSplit && (dims >> at.at & 1)) {
            std::vector<Input> read{x};
            if (center) {
                out.mean = reduce(ReduceOp::mean, x, dims, true, f);
                read.push_back(out.mean);
            }
            Expr square;
            Value v = square.input(like);
            v = center ? v - square.input(f) : v;
            square.output(v * v);
            const Input squares = map(square, read, {&f, 1})[0];
            const Input var = reduce(ReduceOp::mean, squares, dims, true, f);
            Expr root;
            root.output(rsqrt(root.input(f) + eps));
            out.rstd = map(root, {&var, 1}, {&f, 1})[0];
            Expr scale;
            v = scale.input(like);
            v = center ? v - scale.input(f) : v;
            v = v * scale.input(f);
            read.push_back(out.rstd);
            if (weight) {
                const Value given = scale.input(weight.dtype());
                v = v * (ones ? given + 1.0 : given);
                read.push_back(weight);
            }
            if (bias) {
                v = v + scale.input(bias.dtype());
                read.push_back(bias);
            }
            scale.output(tail_of(v, tail, to == DType::bf16));
            out.y = map(scale, read, {&to, 1})[0];
            return out;
        }
        const Call call = Call::normalize;
        const Operand from = operand(x, at, call, 0);
        const auto affine = [&](const Input& in, int position) {
            if (!in) {
                return Operand{};
            }
            const Placement there = beside(in.shape(), at);
            const int64_t count = in.shape().count();
            if (
                in.base.layout == Layout::tile && count != in.shape().back() &&
                in.base.count() <= 16 * count && !grouped(shape, dims)
            ) {  // rows of their own: a slice of what one
                                          // product made for many norms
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
        const Operand y = fresh_as(x, at, call, 3, to);
        // over the last dim the rows' statistics are kept 32 rows to a line, those of a
        // matrix from a line's beginning, as a tile row's are made
        const int rank = shape.size(), rows = rank - 2;
        Dims lines = stats;
        if (
            rank > 1 && dims == 1u << (rank - 1) &&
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
            return Input(fresh(f, lines, at), View{stats, lines.strides(), 0});
        };
        const Input mean = center ? statistic() : Input{}, rstd = statistic();
        device_->normalize(
            from,
            by,
            plus,
            dims,
            eps,
            y,
            center ? operand(mean, at, call, 4) : Operand{},
            operand(rstd, at, call, 5),
            tail,
            ones
        );
        return {as_seen(y, x), mean, rstd};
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
        const auto ways = (
            normalize_ways(shape, dims, lies(x, cards_), cards_, rstd.shape().count())
        );
        const Placement at = choose(ways, {&x, 1}, 12.0 * shape.count() / rates_.elements).out;
        const bool split = at.kind == Placement::kSplit;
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
        // of groups of columns they are a line to the caller, a value a channel
        const bool line = grouped(shape, dims) && (summed & dims) != 0;
        auto grad_out = [&](bool asked) {
            return !asked ? Tensor{}
                : terms   ? fresh(f, affine, Placement::partial())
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
        const Operand dx = wanted[0] ? fresh_as(x, at, call, 5) : Operand{};
        Tensor dw = grad_out(wanted[1]), db = grad_out(wanted[2]);
        device_->normalize_backward(
            from[0], from[1], from[2], from[3], from[4], dims, dx, dw, db
        );
        if (terms) {
            dw = dw ? combined(dw, sums, open) : Tensor{};
            db = db ? combined(db, sums, open) : Tensor{};
        }
        return {dx ? as_seen(dx, x) : Input{}, dw, db};
    }

    // ---- contract ----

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

    Input Bridge::matmul(
        const Input& a_in,
        const Input& b_in,
        const Input& bias,
        DType dtype,
        bool open,
        const Input& plus,
        nn::Tail tail,
        const Input& gate,
        const Input& gate_bias
    ) {
        require(
            a_in.shape().size() >= 2 && b_in.shape().size() >= 2,
            "matmul: an operand has less than 2 dims"
        );
        const int rank = std::max(a_in.shape().size(), b_in.shape().size());
        const bool alike = !plus || plus.shape().size() == rank;
        if (b_in.shape().size() == 2 && alike && rows_apart(a_in)) {
            // One matrix for all rows: taken as they lie, and the result lies so too.
            const Dims order = order_of(a_in.view);
            const Input rows = permuted(a_in, order);
            if (order.back() == rank - 1 && !rows_apart(rows)) {
                const Input more = plus ? permuted(plus, order) : plus;
                return permuted(
                    matmul(
                        rows, b_in, bias, dtype, open, more, tail, gate, gate_bias
                    ),
                    inverse(order)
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
        require(
            !gate || (
                bs.size() == 2 && gate.shape() == bs && gate.dtype() == b.dtype() &&
                !gate_bias == !bias && !plus &&
                (
                    !bias || (
                        gate_bias.shape() == bias.shape() &&
                        gate_bias.dtype() == bias.dtype()
                    )
                )
            ),
            "a product's gate is a matrix as its second operand, its bias as the bias, "
            "and nothing else is added"
        );
        if (shape.count() == 0) {
            return fresh(dtype, shape, kSame);
        }
        // A sum of what is there of a product, bias and plus, and its tail, by a map.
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
            e.output(tail_of(v, tail, dtype == DType::bf16));
            return map(e, terms, {&dtype, 1})[0].base;
        };
        if (as[col] == 0 && gate) {
            const Input first = matmul(a, b, bias, dtype);
            const Input second = matmul(a, gate, gate_bias, dtype, false, {}, tail);
            Expr e;
            e.output(e.input(dtype) * e.input(dtype));
            const Input both[] = {first, second};
            return map(e, both, {&dtype, 1})[0].base;
        }
        if (as[col] == 0) {
            return (
                plus || tail != nn::Tail::None
                    ? sum(plus ? Input{} : filled(DType::fp32, shape, 0))
                    : bias
                        ? move(cast(expanded(bias, shape), dtype))
                        : filled(dtype, shape, 0)
            );
        }
        // Whether a gate goes on where the first weight ends, and its bias too.
        const auto goes_on = [&](const Input& first, const Input& second) {
            View next = first.view;
            next.offset += next.sizes.back() * next.strides.back();
            return !second || (
                second.base.storage == first.base.storage &&
                second.base.offset == first.base.offset && second.view == next
            );
        };
        const bool halves = gate && goes_on(b, gate) && goes_on(bias, gate_bias);
        // The result by products that end nothing, of two halves by one, and a map.
        const auto ended_by_map = [&] {
            std::vector<Input> made;
            if (halves) {
                const auto both = [](Input half) {
                    if (half) {
                        half.view.sizes[half.view.sizes.size() - 1] *= 2;
                    }
                    return half;
                };
                const Input whole = matmul(a, both(b), both(bias), dtype);
                for (int64_t i = 0; i < 2; ++i) {
                    made.push_back(whole);
                    made[i].view.sizes[col] = shape[col];
                    made[i].view.offset += i * shape[col] * whole.view.strides.back();
                }
            } else {
                made.push_back(matmul(a, b, bias, dtype, false, plus));
                if (gate) {
                    made.push_back(matmul(a, gate, gate_bias, dtype));
                }
            }
            Expr e;
            Value v = e.input(dtype);
            const bool half = dtype == DType::bf16;
            v = gate ? v * tail_of(e.input(dtype), tail, half) : tail_of(v, tail, half);
            e.output(v);
            return map(e, made, {&dtype, 1})[0].base;
        };
        if (dtype != DType::bf16 && tail != nn::Tail::None && tail != nn::Tail::Relu) {
            return ended_by_map();  // the product's own are as exact as a bf16
        }

        std::vector<Way> ways;
        for (int i = 0; i < row; ++i) {
            if (shape[i] > 1) {
                const Placement at = Placement::split(i);
                ways.push_back({
                    {
                        beside(as, at),
                        br == row ? beside(bs, at) : kSame,
                        kSame,
                        at,
                        kSame,
                        kSame
                    },
                    at,
                    share(shape[i])
                });
            }
        }
        const Placement on_row = Placement::split(row), on_col = Placement::split(col);
        ways.push_back({
            {on_row, kSame, kSame, on_row, kSame, kSame}, on_row, share(shape[row])
        });
        ways.push_back({
            {
                kSame,
                Placement::split(bc),
                Placement::split(0),
                on_col,
                Placement::split(bc),
                Placement::split(0)
            },
            on_col,
            share(shape[col])
        });
        ways.push_back({
            {on_col, Placement::split(br), kSame, kSame, kSame, kSame},
            Placement::partial(),
            share(as[col]),
            static_cast<double>(bytes_of(DType::fp32, shape.count())),
            open && !bias && !plus && tail == nn::Tail::None
        });
        if (gate) {
            ways.pop_back();  // both sums would have to be joined first
        }
        ways.push_back({{kSame, kSame, kSame, kSame, kSame, kSame}, kSame});
        if (
            lies(a, cards_).at == kSame && lies(b, cards_).at == kSame &&
            bytes_of(dtype, shape.count()) < split_from_
        ) {
            // A small result stays whole: every call that reads it would fetch it.
            ways.erase(ways.begin(), ways.end() - 1);
        }
        const Input inputs[] = {a, b, bias, plus, gate, gate_bias};
        const Way way = (
            choose(
                ways,
                inputs,
                static_cast<double>(shape.count()) * (gate ? 2 : 1) * as[col] /
                    rates_.multiplies
            )
        );
        const Operand from_a = operand(a, way.inputs[0], Call::matmul, 0);
        const auto ends = [&] {
            const int64_t n = way.out == on_col ? share(shape[col]) : shape[col];
            const int products = !gate ? 0 : halves ? 1 : 2;
            return device_->ends_sooner(
                from_a, n, dtype, static_cast<bool>(bias), tail, products
            );
        };
        const bool ended = tail != nn::Tail::None || gate;
        if (ended && !plus && bs.size() == 2 && !ends()) {
            return ended_by_map();
        }
        const Operand from_b = operand(b, way.inputs[1], Call::matmul, 1);
        if (way.out.kind == Placement::kPartial) {
            const Tensor part = fresh(DType::fp32, shape, way.out);
            device_->matmul(from_a, from_b, {}, {}, {}, part);
            return (
                bias || plus || tail != nn::Tail::None
                    ? sum(combined(part, DType::fp32))
                    : combined(part, dtype, open)
            );
        }
        const Operand row_of = operand(bias, way.inputs[2], Call::matmul, 2);
        const Operand more = operand(plus, way.inputs[3], Call::matmul, 3);
        const Tensor out = fresh(dtype, shape, way.out);
        const Ending end{
            tail,
            gate ? operand(gate, way.inputs[4], Call::matmul, 4) : Operand{},
            gate_bias ? operand(gate_bias, way.inputs[5], Call::matmul, 5) : Operand{}
        };
        device_->matmul(from_a, from_b, row_of, more, end, out);
        return out;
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
        const Input& a, const Input& b, DType dtype, bool open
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
                static_cast<double>(shape.count()) * as[0] * as[2] / rates_.multiplies
            )
        );
        const Operand from_a = operand(a, way.inputs[0], Call::matmul, 0);
        const Operand from_b = operand(b, way.inputs[1], Call::matmul, 1);
        const bool partial = way.out.kind == Placement::kPartial;
        const Tensor out = fresh(partial ? DType::fp32 : dtype, shape, way.out);
        device_->matmul(from_a, from_b, {}, {}, {}, out);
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
        const Dims &xs = x.shape(), &ws = w.shape();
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
        std::vector<Way> ways{{{s0, kSame, kSame, s0}, s0, share(xs[0])}};
        if (groups == 1) {
            ways.push_back({{kSame, s0, s0, s1}, s1, share(ws[0])});
        } else if (groups % cards_ == 0) {
            ways.push_back({{s1, s0, s0, s1}, s1, share(groups)});
        }
        ways.push_back({{kSame, kSame, kSame, kSame}, kSame});
        const Input inputs[] = {x, w, bias, plus};
        const double work = static_cast<double>(shape.count()) * count_from(ws, 1);
        const Way way = choose(ways, inputs, work / rates_.multiplies);
        const Operand from = image(x, way.inputs[0], Call::conv, 0);
        // else the planner's copy has every group's outputs in columns of their own
        const bool columns = groups == 1 || ws[0] / groups % 32 == 0;
        const bool halves = (
            x.dtype() == DType::bf16 && w.dtype() == DType::bf16 &&
            (!bias || bias.dtype() == DType::bf16)
        );
        const Operand by = (
            columns
                ? weight(w, way.inputs[1], halves ? device_->weight_bits() : 0)
                : operand(w, way.inputs[1], Call::conv, 1)
        );
        const Operand line = operand(bias, way.inputs[2], Call::conv, 2);
        const Operand more = plus ? image(plus, way.inputs[3], Call::conv, 3)
                                  : Operand{};
        const Operand out = new_image(dtype, shape, way.out);
        device_->conv(from, by, line, more, window, out);
        return image_of(out);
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
        const Way way = choose(ways, inputs, work / rates_.multiplies);
        const Operand from = image(grad, way.inputs[0], Call::conv_input_grad, 0);
        const Operand by = operand(w, way.inputs[1], Call::conv_input_grad, 1);
        const Operand out = new_image(dtype, x_shape, way.out);
        device_->conv_input_grad(from, by, window, out);
        return image_of(out);
    }

    Tensor Bridge::conv_weight_grad(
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
        const Way way = choose(ways, inputs, work / rates_.multiplies);
        const Operand from = image(grad, way.inputs[0], Call::conv_weight_grad, 0);
        const Operand by = image(x, way.inputs[1], Call::conv_weight_grad, 1);
        const bool partial = way.out.kind == Placement::kPartial;
        const Tensor out = fresh(partial ? DType::fp32 : dtype, w_shape, way.out);
        device_->conv_weight_grad(from, by, window, out);
        return partial ? combined(out, dtype, open) : out;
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
                attention_work(q, k, v) / rates_.multiplies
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
                device_->attention(from[0], from[1], from[2], a, out, lse);
                return {heads, lse};
            }
        }
        const Operand out = new_like(q, shape, way.out, Call::attention, 4);
        device_->attention(from[0], from[1], from[2], a, out, lse);
        return {result(out, q), lse};
    }

    std::array<Input, 3> Bridge::attention_backward(
        const Input& grad,
        const Input& q,
        const Input& k,
        const Input& v,
        const Input& out,
        const Input& lse,
        const AttentionCall& how_in
    ) {
        check_attention(q, k, v);
        AttentionCall how = how_in;
        if (how.mask) {
            how.mask = with_rank(how.mask, 4);
        }
        if (out.shape().count() == 0 || k.shape()[2] == 0) {
            return {
                filled(q.dtype(), q.shape(), 0),
                filled(k.dtype(), k.shape(), 0),
                filled(v.dtype(), v.shape(), 0)
            };
        }
        const Input inputs[] = {grad, q, k, v, out, lse, how.mask};
        const Way way = (
            choose(
                attention_ways(q, k, how, 6, cards_),
                inputs,
                2 * attention_work(q, k, v) / rates_.multiplies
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
            grads[2]
        );
        return {made[0], made[1], made[2]};
    }

    std::pair<Input, Input> Bridge::max_pool(
        const Input& x, const Dims& kernel, const Window& window, const Dims& spatial
    ) {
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
            steps / rates_.elements
        ).out;
        const Operand from = image(x, at, Call::max_pool, 0);
        const Operand out = new_image(x.dtype(), shape, at);
        const Operand indices = new_image(DType::i32, shape, at);
        device_->max_pool(from, kernel, window, out, indices);
        return {image_of(out), image_of(indices)};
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
            if (in.shape()[dim]) {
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
            return seen(move(parts[0]), order);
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
        const Placement at = choose(ways, parts, shape.count() / rates_.elements).out;
        std::vector<Operand> from;
        for (const Input& in : parts) {
            from.push_back(
                operand(in, at, Call::concat, static_cast<int>(from.size()))
            );
        }
        const bool rows = std::all_of(parts.begin(), parts.end(), in_rows);
        const Input made = (
            image ? fresh_image(dtype, shape, at) : fresh(dtype, shape, at, rows)
        );
        const Operand out = located(made, at);
        with_room([&] {
            device_->concat(from, dim, out);
        });
        return permuted(made, inverse(order));
    }

    Tensor Bridge::gather(const Input& in, int dim, const Input& index) {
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
        const Way way = choose(ways, inputs, 2.0 * shape.count() / rates_.elements);
        const Operand from = operand(in, way.inputs[0], Call::gather, 0);
        const Operand by = operand(index, way.inputs[1], Call::gather, 1);
        const Tensor out = fresh(in.dtype(), shape, way.out);
        with_room([&] {
            device_->gather(from, by, dim, out);
        });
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

    std::pair<Tensor, Tensor> Bridge::scan(
        ScanOp op, const Input& in, int dim, DType dtype
    ) {
        const Placement at = along(in, dim, 1);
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
        const Placement at = along(in, dim, 32);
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

    Tensor Bridge::nonzero(const Input& in) {
        ++counters_.calls;
        usable(in);
        if (in.shape().count() == 0) {
            return fresh(DType::i32, {0, in.shape().size()}, kSame);
        }
        return device_->nonzero(operand(in, kSame, Call::nonzero, 0));
    }

    // ---- random ----

    uint64_t Bridge::random_count(const Dims& shape) {
        if (shape.empty()) {
            return 2;
        }
        Dims even = shape;
        even[shape.size() - 1] = (shape.back() + 1) / 2 * 2;
        return static_cast<uint64_t>(even.count());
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

#include "face/kept.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <tuple>
#include <variant>

#include <c10/core/GradMode.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>

#include "bridge/numerics.hpp"
#include "face/line.hpp"
#include "face/random.hpp"
#include "face/recorded.hpp"
#include "kernels/plan/recent.hpp"

namespace knn::face::kept {

    struct Call {
        std::vector<uint64_t> words;
        std::shared_ptr<const Listed> list;  // null: it cannot be kept
        std::shared_ptr<const line::Single> single;  // null: it cannot be held
        // Each result: one of the list's, a number of a draw, or no tensor.
        enum class Kind : uint8_t { none, listed, drawn };
        std::vector<Kind> results;
        std::vector<int64_t> sizes;  // those among the results
    };

    namespace {

        enum class Mode : int { off, on, checked };

        std::atomic<Mode> g_mode{[] {
            const char* asked = std::getenv("KOMOREBI_NN_KEPT_CALLS");
            const std::string_view mode = asked != nullptr ? asked : "on";
            return (
                mode == "off"
                    ? Mode::off
                    : mode == "checked"
                        ? Mode::checked
                        : Mode::on
            );
        }()};

        // The calls by their words. One is kept at its second time: many come once.
        struct Store {
            using Calls = nn::plan::Recent<uint64_t, std::shared_ptr<const Call>>;

            // Of a generation: of the host's, and in each bank of a card the tables
            // that the lists name.
            static constexpr nn::plan::Weight kEach{128 << 20, 96 << 20};
            static constexpr size_t kSeen = 1 << 17;  // calls

            std::mutex lock;
            Calls calls{kEach};
            nn::plan::Recent<uint64_t, std::monostate> seen{{kSeen}};
            std::atomic<int64_t> given{0}, kept{0}, refused{0}, unchecked{0};
        };

        Store& store() {
            static Store made;
            return made;
        }

        void put_away(std::shared_ptr<Call> call, uint64_t hash) {
            nn::plan::Weight weight{sizeof(Call) + held_by(call->words)};
            if (call->list) {
                weight.host += call->list->bytes();
                weight.card = call->list->table_bytes();
            }
            Store& in = store();
            std::vector<Store::Calls::Generation> dropped;  // freed after the lock is
            const std::lock_guard hold(in.lock);
            in.calls.put(hash, std::move(call), weight);
            dropped = in.calls.dropped();
        }

    }  // namespace

    // ---- a call's words ----

    Words::Words(const void* op) {
        add(reinterpret_cast<uintptr_t>(op));
        const Numerics now = numerics::current();
        add(now.fidelity);
        put(uint64_t{now.approx} | uint64_t{now.strict} << 1 |
            uint64_t{c10::GradMode::is_enabled()} << 2 | uint64_t{sums_kept()} << 3 |
            uint64_t{TtStorage::everywhere_scope()} << 4 |
            static_cast<uint64_t>(at::get_default_dtype_as_scalartype()) << 8);
        add(reinterpret_cast<uintptr_t>(which_is_open()));
    }

    void Words::add(const at::Tensor& t) {
        if (!t.defined()) {
            return put(0);
        }
        const auto* impl = t.unsafeGetTensorImpl();
        const bool wrapped = impl->is_wrapped_number(), learns = t.requires_grad();
        const auto type = static_cast<uint64_t>(t.scalar_type());
        const uint64_t flags = uint64_t{wrapped} | uint64_t{learns} << 1 |
            uint64_t{t.is_conj()} << 2 | uint64_t{t.is_neg()} << 3;
        if (t.is_cpu()) {  // a number, which the operator reads
            fine = fine && t.numel() == 1 && t.layout() == at::kStrided;
            if (fine) {
                put(1 | flags << 8 | type << 16 | uint64_t(t.dim()) << 32);
                add(t.item());
            }
            return;
        }
        // below autograd, or with nothing for it to do: else its graph is the call's
        // too
        // (torch excludes autograd as a whole there, not one device's)
        const bool below = (
            c10::impl::tls_local_dispatch_key_set().excluded_.has(
                c10::DispatchKey::AutogradFunctionality
            )
        );
        const bool followed = (
            !below &&
            ((learns && c10::GradMode::is_enabled()) || t._fw_grad(0).defined())
        );
        if (!is_real(t) || followed) {
            fine = false;
            return;
        }
        const TtStorage& st = storage_of(t);
        if (is_new(t) && !learns) {  // the call's result, of an out= form
            put(3 | uint64_t{st.everywhere} << 8 | type << 16 |
                uint64_t(t.dim()) << 32);
            for (const int64_t size : t.sizes()) {
                add(size);
            }
            for (const int64_t stride : t.strides()) {
                add(stride);
            }
            return;
        }
        const std::lock_guard hold(st.latch);  // the words and the storage are of one
        const Tensor& base = st.base.base;
        if (
            !st.base || st.pending.defined() || Bridge::is_open(st.base) ||
            base.storage->failure() != nullptr
        ) {
            fine = false;
            return;
        }
        put(2 | flags << 8 | type << 16 | uint64_t{st.everywhere} << 24 |
            uint64_t{base.storage->by_rows} << 25 |
            static_cast<uint64_t>(st.dtype) << 32 | uint64_t(t.dim()) << 40);
        for (const int64_t size : t.sizes()) {
            add(size);
        }
        for (const int64_t stride : t.strides()) {
            add(stride);
        }
        add(t.storage_offset());
        add(t.storage().nbytes());
        const auto add_dims = [&](const Dims& dims) {
            for (const int64_t one : dims) {
                add(one);
            }
        };
        const View& view = st.base.view;
        put(
            static_cast<uint64_t>(base.dtype) |
            static_cast<uint64_t>(base.layout) << 8 |
            static_cast<uint64_t>(base.placement.kind) << 16 |
            static_cast<uint64_t>(base.placement.combine) << 24 |
            uint64_t(base.shape.size()) << 32 | uint64_t(view.sizes.size()) << 40
        );
        add(base.placement.at);
        add(base.offset);
        add(view.offset);
        add_dims(base.shape);
        add_dims(view.sizes);
        add_dims(view.strides);
        put(first_in(base.storage));
        inputs_.push_back(&t);
    }

    size_t Words::first_in(const std::shared_ptr<Storage>& storage) {
        constexpr size_t kFew = 16;
        const size_t next = storages_.size();
        storages_.push_back(storage);
        if (next < kFew) {
            return (
                std::find(storages_.begin(), storages_.end(), storage) -
                storages_.begin()
            );
        }
        for (size_t k = first_.empty() ? 0 : next; k < next; ++k) {
            first_.try_emplace(storages_[k].get(), k);
        }
        return first_.try_emplace(storage.get(), next).first->second;
    }

    void Words::add_held(const at::Tensor& output) {
        if (!fine) {
            return;
        }
        const TtStorage& st = storage_of(output);
        const std::lock_guard hold(st.latch);
        fine = !is_block_float(st.base.dtype());  // a write stores it in full
        const auto role = static_cast<uint64_t>(st.base.base.storage->role.load());
        put(5 | uint64_t{st.shared.use_count() > 1} << 8 | uint64_t{st.plain} << 9 |
            role << 16);
        for (size_t k = 0; k < inputs_.size(); k += 64) {
            uint64_t views = 0;
            for (size_t i = k; i < std::min(k + 64, inputs_.size()); ++i) {
                views |= uint64_t{inputs_[i]->is_alias_of(output)} << (i - k);
            }
            put(views);
        }
    }

    void Words::add(const at::Scalar& s) {
        put(static_cast<uint64_t>(s.type()));
        if (s.isIntegral(true)) {
            add(s.toLong());
        } else if (s.isFloatingPoint()) {
            add(s.toDouble());
        } else {
            const auto z = s.toComplexDouble();
            add(z.real());
            add(z.imag());
        }
    }

    void Words::add(at::TensorList list) {
        put(list.size());
        for (const at::Tensor& t : list) {
            add(t);
        }
    }

    void Words::add(const at::ITensorListRef& list) {
        put(list.size());
        for (const at::Tensor& t : list) {
            add(t);
        }
    }

    void Words::add(const c10::List<std::optional<at::Tensor>>& list) {
        put(list.size());
        for (size_t k = 0; fine && k < list.size(); ++k) {
            fine = false;  // its tensors are made as they are looked at
        }
    }

    void Words::add(std::string_view text) {
        put(text.size());
        put(std::hash<std::string_view>{}(text));
    }

    void Words::add(c10::Device device) {
        put(static_cast<uint64_t>(device.type()) << 32 | uint32_t(device.index()));
    }

    void Words::add(const c10::SymInt& size) {
        const auto known = size.maybe_as_int();
        fine = fine && known.has_value();
        put(known.value_or(0));
    }

    void Words::add_drawn(const at::Tensor& number) {
        if (!number.defined() || !number.is_cpu()) {
            return add(number);
        }
        fine = fine && number.scalar_type() == at::kLong && number.numel() == 1;
        put(4);
        drawn_.push_back(number);
    }

    void Words::add(const Changing& numbers) {
        for (const at::Tensor& seed : numbers.seeds()) {
            add_drawn(seed);
        }
        add_drawn(Changing::offset());
    }

    uint64_t Words::hash() const {
        uint64_t made = words_.size();
        for (const uint64_t word : words()) {
            made = (std::rotl(made, 23) ^ word) * 0x9E3779B97F4A7C15u;
        }
        return made ^ made >> 32;
    }

    // ---- the calls ----

    bool on() {
        if (
            g_mode == Mode::off || Recorder::current() != nullptr ||
            c10::impl::TorchDispatchModeTLS::any_modes_set()
        ) {  // a mode is to see what a call is made of
            return false;
        }
        const auto open = bridge_if_open();
        return open != nullptr && open->device().keeps_calls();
    }

    bool is_real(const at::Tensor& t) {
        return (
            t.is_privateuseone() && !t.unsafeGetTensorImpl()->is_python_dispatch() &&
            t.has_storage() && t.storage().data_ptr().get_context() != nullptr
        );
    }

    bool is_new(const at::Tensor& t) {
        return is_real(t) && is_blank(t) && (t.numel() == 0 || fills(t));
    }

    bool checks() {
        return g_mode == Mode::checked;
    }

    Found find(const Words& words) {
        const uint64_t hash = words.hash();
        Store& in = store();
        std::vector<Store::Calls::Generation> dropped;
        decltype(in.seen.dropped()) forgotten;
        const std::lock_guard hold(in.lock);
        const auto* const at = in.calls.find(hash);
        if (at != nullptr) {
            dropped = in.calls.dropped();
            const auto& then = (*at)->words;
            const auto now = words.words();
            if (std::equal(then.begin(), then.end(), now.begin(), now.end())) {
                return {(*at)->list ? *at : nullptr, false};
            }
        }
        const bool seen = in.seen.find(hash) != nullptr;
        if (!seen) {
            in.seen.put(hash, {}, {1});
        }
        forgotten = in.seen.dropped();
        return {nullptr, seen || checks()};
    }

    bool forget() {
        Store& in = store();
        std::vector<Store::Calls::Generation> dropped;
        const bool lists = line::forget();
        const std::lock_guard hold(in.lock);
        const bool any = in.calls.clear() || lists;
        dropped = in.calls.dropped();
        return any;
    }

    bool give(const Call& call, const Words& words, Outputs outputs, bool held) {
        if (
            call.single && !held &&
            line::hold(call.single, words.storages(), outputs)
        ) {
            ++store().given;
            return true;
        }
        const bool done = (
            call.list->run_into(
                words.inputs(), words.storages(), outputs, held, words.drawn()
            )
        );
        store().given += done;
        return done;
    }

    std::optional<std::vector<at::Tensor>> give(const Call& call, const Words& words) {
        std::vector<at::Tensor> listed, drawn;
        auto results = (
            call.single ? line::hold(call.single, words.storages()) : std::nullopt
        );
        if (results) {
            listed = std::move(*results);
        } else {
            auto made = (
                call.list->run_new(words.inputs(), words.storages(), words.drawn())
            );
            if (!made) {
                return std::nullopt;
            }
            std::tie(listed, drawn) = std::move(*made);
        }
        ++store().given;
        std::vector<at::Tensor> all;
        size_t next = 0, number = 0;
        for (const Call::Kind kind : call.results) {
            all.push_back(
                kind == Call::Kind::listed
                    ? std::move(listed[next++])
                    : kind == Call::Kind::drawn
                        ? std::move(drawn[number++])
                        : at::Tensor()
            );
        }
        return all;
    }

    const std::vector<int64_t>& sizes_of(const Call& call) {
        return call.sizes;
    }

    uint64_t numbers_used() {
        return default_generator().unsafeGetGeneratorImpl()->get_offset();
    }

    void check(
        const char* op,
        const Call& call,
        const Words& words,
        const std::vector<at::Tensor>& outputs,
        uint64_t used
    ) {
        std::vector<at::Tensor> inputs;
        for (const at::Tensor* const t : words.inputs()) {
            inputs.push_back(*t);
        }
        if (!call.list->fits(inputs)) {  // the operator has laid one anew
            ++store().unchecked;
            return;
        }
        auto* const generator = default_generator().unsafeGetGeneratorImpl();
        const uint64_t after = generator->get_offset();
        generator->set_offset(used);
        const auto again = give(call, words);
        bool same = !again || generator->get_offset() == after;
        generator->set_offset(after);
        const Recorder::Pause pause;
        for (size_t k = 0; again && same && k < outputs.size(); ++k) {
            const at::Tensor &a = outputs[k], &b = (*again)[k];
            same = a.defined() == b.defined();
            if (!same || !a.defined()) {
                continue;
            }
            same = (
                a.sizes() == b.sizes() && a.strides() == b.strides() &&
                a.scalar_type() == b.scalar_type()
            );
            if (same) {
                const at::Tensor x = a.cpu().contiguous(), y = b.cpu().contiguous();
                same = std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()) == 0;
            }
        }
        if (!same) {
            throw Error(
                std::string(op) +
                ": the call given from the kept ones is not the "
                "operator's own"
            );
        }
    }

    namespace {

        // All that `base` lies in, as it is held.
        std::vector<std::byte> values_of(const Input& base) {
            const auto bytes = bytes_of(base.dtype(), base.shape().count());
            std::vector<std::byte> values(static_cast<size_t>(bytes));
            bridge().download(base, values.data());
            return values;
        }

    }  // namespace

    Held::Held(Outputs outputs) {
        for (const at::Tensor* const output : outputs) {
            One& one = all_.emplace_back(output, storage_of(*output));
            one.shared = one.was.shared;
            one.was.shared.reset();  // held here it would be shared once more
            one.values = values_of(one.was.base);
        }
    }

    bool Held::fill(const Input& base, const std::vector<std::byte>& values) {
        Bridge& b = bridge();
        const Tensor from = (
            b.upload(values.data(), base.dtype(), base.shape(), base.base.placement)
        );
        return (
            b.write(WriteOp::put, base.base, base.view, from).storage ==
            base.base.storage
        );
    }

    void Held::check(
        const char* op, const Call& call, const Words& words, uint64_t used
    ) const {
        struct Right {
            Note note;
            std::vector<std::byte> values;
            TtStorage after;
            bool in_place;
        };

        std::vector<Right> right;
        std::vector<const at::Tensor*> outputs;
        for (const One& one : all_) {
            const TtStorage& st = storage_of(*one.output);
            right.push_back({
                Note::of(*one.output),
                values_of(st.base),
                st,
                st.base.base.storage == one.was.base.base.storage
            });
            outputs.push_back(one.output);
        }
        // what the operator has left, again
        const auto restore = [&] {
            for (size_t k = 0; k < all_.size(); ++k) {
                TtStorage& st = storage_of(*all_[k].output);
                st = right[k].after;
                if (right[k].in_place) {
                    fill(st.base, right[k].values);
                }
            }
        };
        for (const One& one : all_) {
            TtStorage& st = storage_of(*one.output);
            st = one.was;
            st.shared = one.shared.lock();
        }
        std::vector<at::Tensor> inputs;
        for (const at::Tensor* const t : words.inputs()) {
            inputs.push_back(*t);
        }
        bool begins = call.list->fits(inputs);
        for (size_t k = 0; begins && k < all_.size(); ++k) {
            begins = !right[k].in_place || fill(all_[k].was.base, all_[k].values);
        }
        if (!begins) {
            restore();
            ++store().unchecked;
            return;
        }
        auto* const generator = default_generator().unsafeGetGeneratorImpl();
        const uint64_t drawn = generator->get_offset();
        generator->set_offset(used);
        const bool again = give(call, words, outputs, true);
        bool alike = !again || generator->get_offset() == drawn;
        generator->set_offset(drawn);
        if (!again) {  // no room for it
            restore();
            return;
        }
        for (size_t k = 0; alike && k < all_.size(); ++k) {
            const at::Tensor& output = *all_[k].output;
            alike = (
                right[k].note.fits(output) &&
                values_of(storage_of(output).base) == right[k].values
            );
        }
        if (!alike) {
            throw Error(
                std::string(op) +
                ": the call given from the kept ones does not leave in its output "
                "what the operator does"
            );
        }
    }

    std::string set_mode(const std::string& mode) {
        if (mode != "on" && mode != "off" && mode != "checked") {
            throw std::invalid_argument("keep_calls: \"on\", \"off\" or \"checked\"");
        }
        const Mode was = (
            g_mode.exchange(
                mode == "on"
                    ? Mode::on
                    : mode == "off"
                        ? Mode::off
                        : Mode::checked
            )
        );
        return was == Mode::on ? "on" : was == Mode::off ? "off" : "checked";
    }

    std::vector<std::pair<std::string, int64_t>> counts() {
        const Store& in = store();
        std::vector<std::pair<std::string, int64_t>> all{
            {"given", in.given},
            {"kept", in.kept},
            {"refused", in.refused},
            {"unchecked", in.unchecked}
        };
        for (auto& one : line::counts()) {
            all.push_back(std::move(one));
        }
        return all;
    }

    // ---- keeping one ----

    Keeper::Keeper(const Words& words, Outputs held) :
        words_(words), held_(held), recorder_(std::make_unique<Recorder>()) {
        recorder_->eager = true;
        for (const at::Tensor* const t : words.inputs()) {
            inputs_.push_back(Note::of(*t));
        }
        for (const std::shared_ptr<Storage>& storage : words.storages()) {
            recorder_->know(static_cast<const CardStorage&>(*storage));
        }
        for (const at::Tensor* const output : held) {
            const Tensor& base = storage_of(*output).base.base;
            recorder_->writes_to(static_cast<const CardStorage&>(*base.storage));
        }
        for (const at::Tensor& number : words.drawn()) {
            const int place = static_cast<int>(recorder_->known.size());
            recorder_->known.emplace(number.data_ptr<int64_t>(), place);
        }
        Recorder::current() = recorder_.get();
    }

    Keeper::~Keeper() {
        if (recorder_ == nullptr) {
            return;
        }
        Recorder::current() = nullptr;  // it raised: it runs as it is from now on
        if (!words_.still_hold()) {
            return;
        }
        auto call = std::make_shared<Call>();
        call->words.assign(words_.words().begin(), words_.words().end());
        put_away(std::move(call), words_.hash());
        ++store().refused;
    }

    void Keeper::done(
        const std::vector<at::Tensor>& outputs, std::vector<int64_t> sizes
    ) {
        Recorder::current() = nullptr;
        const std::unique_ptr<Recorder> recorder = std::move(recorder_);
        if (!words_.still_hold()) {  // the calls may have read what the words do not
            return;                  // tell of: the next call like it is kept
        }
        auto call = std::make_shared<Call>();
        call->words.assign(words_.words().begin(), words_.words().end());
        bool keeps = recorder->broken().empty() && recorder->steps() != 0;
        call->sizes = std::move(sizes);
        std::vector<Note> notes;
        std::vector<at::Tensor> drawn;
        for (const at::Tensor& t : outputs) {
            if (keeps && t.defined() && t.is_cpu()) {  // a draw's seed or offset
                call->results.push_back(Call::Kind::drawn);
                keeps = (
                    t.scalar_type() == at::kLong && t.numel() == 1 &&
                    recorder->told.contains(t.data_ptr<int64_t>())
                );
                drawn.push_back(t);
                continue;
            }
            call->results.push_back(
                t.defined() ? Call::Kind::listed : Call::Kind::none
            );
            if (!keeps || !t.defined()) {
                continue;
            }
            if (t.numel() == 0 && is_new(t)) {  // it holds nothing: one of many
                notes.push_back(Note::of(t));
                continue;
            }
            keeps = t.is_privateuseone();
            const auto st = keeps ? std::optional(storage_of(t).lies()) : std::nullopt;
            keeps = (
                keeps && st->base && !Bridge::is_open(st->base) &&
                recorder->holds(st->base.base)
            );
            // a view of what it was given, or of another result
            const auto seen = [&](const at::Tensor& other) {
                return &other != &t && other.defined() && other.is_alias_of(t);
            };
            keeps = keeps && std::none_of(outputs.begin(), outputs.end(), seen);
            if (!held_.empty()) {  // of the sizes it had: a list does not resize it
                const at::Tensor* const held = held_[&t - outputs.data()];
                const auto at = std::ranges::find_if(
                    words_.inputs(), [&](const at::Tensor* from) {
                        return from->is_same(*held);
                    }
                );
                const Note& was = inputs_[at - words_.inputs().begin()];
                keeps = (
                    keeps && t.is_same(*held) && was.seen(t) &&
                    was.offset == t.storage_offset() &&
                    was.nbytes == t.storage().nbytes()
                );
            }
            for (const at::Tensor* const from : words_.inputs()) {
                keeps = keeps && (!held_.empty() || !from->is_alias_of(t));
            }
            if (keeps) {
                notes.push_back(Note::of(t));
            }
        }
        if (keeps) {
            call->list = (
                std::make_shared<const Listed>(
                    *recorder, std::move(inputs_), std::move(notes), drawn
                )
            );
            if (held_.empty()) {
                call->single = line::single_of(call->list, *recorder);
            }
        }
        ++(keeps ? store().kept : store().refused);
        put_away(std::move(call), words_.hash());
    }

}  // namespace knn::face::kept

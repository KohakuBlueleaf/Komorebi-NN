#include "face/kept.hpp"

#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include <c10/core/GradMode.h>
#include <c10/core/impl/LocalDispatchKeySet.h>

#include "bridge/numerics.hpp"
#include "face/random.hpp"
#include "face/recorded.hpp"

namespace knn::face::kept {

    struct Call {
        std::vector<uint64_t> words;
        std::unique_ptr<const Listed> list;  // null: it cannot be kept
        std::vector<bool> defined;           // which results are tensors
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
            static constexpr size_t kMost = 4096;

            std::mutex lock;
            std::unordered_map<uint64_t, std::shared_ptr<const Call>> calls;
            std::array<uint64_t, kMost> seen{};
            std::atomic<int64_t> given{0}, kept{0}, refused{0}, unchecked{0};
        };

        Store& store() {
            static Store made;
            return made;
        }

        // Whether `t` holds something of ours: a trace's tensors only say that they do.
        bool is_real(const at::Tensor& t) {
            return (
                t.is_privateuseone() &&
                !t.unsafeGetTensorImpl()->is_python_dispatch() && t.has_storage() &&
                t.storage().data_ptr().get_context() != nullptr
            );
        }

        void put_away(std::shared_ptr<Call> call, uint64_t hash) {
            Store& in = store();
            std::unordered_map<uint64_t, std::shared_ptr<const Call>> old;
            const std::lock_guard hold(in.lock);
            if (in.calls.size() >= Store::kMost) {
                old.swap(in.calls);  // freed after the lock is
            }
            in.calls.insert_or_assign(hash, std::move(call));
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
        add(reinterpret_cast<uintptr_t>(bridge_if_open().get()));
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
        if (!is_real(t) || (learns && !below) || given_ == kMostInputs) {
            fine = false;
            return;
        }
        const TtStorage& st = storage_of(t);
        const Tensor& base = st.base.base;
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
        size_t first = 0;  // the first input of the same memory
        while (
            first < given_ &&
            storage_of(*inputs_[first]).base.base.storage != base.storage
        ) {
            ++first;
        }
        put(first);
        inputs_[given_++] = &t;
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

    uint64_t Words::hash() const {
        uint64_t made = count_;
        for (const uint64_t word : words()) {
            made = (std::rotl(made, 23) ^ word) * 0x9E3779B97F4A7C15u;
        }
        return made ^ made >> 32;
    }

    // ---- the calls ----

    bool on() {
        if (g_mode == Mode::off || Recorder::current() != nullptr) {
            return false;
        }
        const auto open = bridge_if_open();
        return open != nullptr && open->device().keeps_calls();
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
        const std::lock_guard hold(in.lock);
        const auto at = in.calls.find(hash);
        const auto now = words.words();
        if (at != in.calls.end()) {
            const auto& then = at->second->words;
            if (std::equal(then.begin(), then.end(), now.begin(), now.end())) {
                return {at->second->list ? at->second : nullptr, false};
            }
        }
        uint64_t& seen = in.seen[hash % Store::kMost];
        return {nullptr, std::exchange(seen, hash) == hash || checks()};
    }

    bool give(const Call& call, const Words& words, const at::Tensor& output) {
        const at::Tensor* const outputs[] = {&output};
        const bool done = call.list->run_into(words.inputs(), outputs);
        store().given += done;
        return done;
    }

    std::optional<std::vector<at::Tensor>> give(const Call& call, const Words& words) {
        auto made = call.list->run_new(words.inputs());
        if (!made) {
            return std::nullopt;
        }
        ++store().given;
        std::vector<at::Tensor> all;
        size_t next = 0;
        for (const bool defined : call.defined) {
            all.push_back(defined ? std::move((*made)[next++]) : at::Tensor());
        }
        return all;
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
        return {
            {"given", in.given},
            {"kept", in.kept},
            {"refused", in.refused},
            {"unchecked", in.unchecked}
        };
    }

    // ---- keeping one ----

    Keeper::Keeper(const Words& words) :
        words_(words), recorder_(std::make_unique<Recorder>()) {
        for (const at::Tensor* const t : words.inputs()) {
            inputs_.push_back(Note::of(*t));
            if (const Tensor& base = storage_of(*t).base.base; base) {
                recorder_->know(static_cast<const CardStorage&>(*base.storage));
            }
        }
        Recorder::current() = recorder_.get();
    }

    Keeper::~Keeper() {
        if (recorder_ == nullptr) {
            return;
        }
        Recorder::current() = nullptr;  // it raised: it runs as it is from now on
        auto call = std::make_shared<Call>();
        call->words.assign(words_.words().begin(), words_.words().end());
        put_away(std::move(call), words_.hash());
        ++store().refused;
    }

    void Keeper::done(const std::vector<at::Tensor>& outputs) {
        Recorder::current() = nullptr;
        const std::unique_ptr<Recorder> recorder = std::move(recorder_);
        auto call = std::make_shared<Call>();
        call->words.assign(words_.words().begin(), words_.words().end());
        bool keeps = recorder->broken().empty() && recorder->steps() != 0;
        std::vector<Note> notes;
        for (const at::Tensor& t : outputs) {
            call->defined.push_back(t.defined());
            if (!keeps || !t.defined()) {
                continue;
            }
            keeps = t.is_privateuseone();
            const TtStorage* const st = keeps ? &storage_of(t) : nullptr;
            keeps = (
                keeps && st->base && !Bridge::is_open(st->base) &&
                recorder->holds(st->base.base)
            );
            // a view of what it was given, or of another result
            const auto seen = [&](const at::Tensor& other) {
                return &other != &t && other.defined() && other.is_alias_of(t);
            };
            keeps = keeps && std::none_of(outputs.begin(), outputs.end(), seen);
            for (const at::Tensor* const from : words_.inputs()) {
                keeps = keeps && !from->is_alias_of(t);
            }
            if (keeps) {
                notes.push_back(Note::of(t));
            }
        }
        if (keeps) {
            call->list = std::make_unique<const Listed>(
                *recorder,
                std::move(inputs_),
                std::move(notes),
                std::vector<at::Tensor>{}
            );
        }
        ++(keeps ? store().kept : store().refused);
        put_away(std::move(call), words_.hash());
    }

}  // namespace knn::face::kept

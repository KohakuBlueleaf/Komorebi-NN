// Eager calls kept: an operator called again with tensors that lie as they did, and
// with the same numbers, gives the same commands on other storages. So its commands are
// kept at its second call (listed.hpp) and given from then on without the operator's
// formula, the bridge and the planner, which make most of a small call's time on the
// host.
#pragma once

#include <array>
#include <bit>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <ATen/ATen.h>

#include "bridge/recorder.hpp"
#include "face/listed.hpp"
#include "face/tensor.hpp"

namespace knn::face::kept {

    // All that an operator's commands depend on but where its tensors are, as words. A
    // call with something else in it is not `fine` and runs as it is:
    // - a tensor of the host's (but for a number), one with nothing written or that
    //   holds terms of several cards;
    // - a generator, a size that is a symbol, a list with other than tensors and
    // numbers.
    class Words {
    public:
        // The state of the calling thread that operators read, and `op`.
        explicit Words(const void* op);

        bool fine = true;

        void add(const at::Tensor& t);
        void add(const at::Scalar& s);
        void add(at::TensorList list);
        void add(const at::ITensorListRef& list);
        void add(const c10::List<std::optional<at::Tensor>>& list);
        void add(std::string_view text);
        void add(c10::Device device);
        void add(const c10::SymInt& size);
        // `output`, one of those added, is written and holds something: how it is held,
        // and which of the others are views of it.
        void add_held(const at::Tensor& output);
        // A draw's seed or offset, another at every call: that it is there, not what.
        void add_drawn(const at::Tensor& number);

        template <class T>
            requires std::is_integral_v<T> || std::is_enum_v<T>
        void add(T word) {
            put(static_cast<uint64_t>(word));
        }

        void add(double value) {
            put(std::bit_cast<uint64_t>(value));
        }

        template <class T>
        void add(at::ArrayRef<T> list) {
            put(list.size());
            for (const T& one : list) {
                add(one);
            }
        }

        template <size_t N>
        void add(const std::array<bool, N>& list) {
            for (const bool one : list) {
                put(one);
            }
        }

        template <class T>
        void add(const std::optional<T>& some) {
            put(some.has_value());
            if (some) {
                add(*some);
            }
        }

        template <class T>
        void add(const at::OptionalArrayRef<T>& some) {
            put(some.has_value());
            if (some) {
                add(*some);
            }
        }

        template <class T>
            requires(
                !std::is_integral_v<T> && !std::is_enum_v<T> &&
                !std::is_convertible_v<const T&, const at::Tensor&>
            )
        void add(const T&) {
            fine = false;
        }

        std::span<const uint64_t> words() const {
            return {words_.data(), count_};
        }

        std::span<const at::Tensor* const> inputs() const {
            return {inputs_.data(), given_};
        }

        const std::vector<at::Tensor>& drawn() const {
            return drawn_;
        }

        uint64_t hash() const;

    private:
        static constexpr size_t kMostWords = 384, kMostInputs = 24;

        void put(uint64_t word) {
            if (count_ == kMostWords) {
                fine = false;
                return;
            }
            words_[count_++] = word;
        }

        std::array<uint64_t, kMostWords> words_;
        std::array<const at::Tensor*, kMostInputs> inputs_;
        std::vector<at::Tensor> drawn_;
        size_t count_ = 0, given_ = 0;
    };

    struct Call;

    // What to do with a call: give it from `call`, keep it as it runs, or neither.
    struct Found {
        std::shared_ptr<const Call> call;
        bool keep = false;
    };

    // Whether the calling thread's calls are kept now, on this device.
    bool on();
    // Whether `t` is a tensor of the device's: a trace's only say that they are.
    bool is_real(const at::Tensor& t);
    // Whether a call makes `t`: nothing is written in it yet, and it is all its
    // storage.
    bool is_new(const at::Tensor& t);
    Found find(const Words& words);

    // Give the call into `output`, or into new tensors. False or none, with nothing
    // done: there is no room. held: `output` holds something.
    bool give(
        const Call& call, const Words& words, const at::Tensor& output, bool held
    );
    std::optional<std::vector<at::Tensor>> give(const Call& call, const Words& words);
    const std::vector<int64_t>& sizes_of(const Call& call);

    // Calls are held against the operator itself, which has just made `outputs`:
    // raises where one bit differs. used: the generator's place before it.
    bool checks();
    uint64_t numbers_used();
    void check(
        const char* op,
        const Call& call,
        const Words& words,
        const std::vector<at::Tensor>& outputs,
        uint64_t used
    );

    // The same of a call into a tensor that holds something: made before the operator
    // writes it, for the kept call to begin from the same.
    class Held {
    public:
        explicit Held(const at::Tensor& output);
        void check(
            const char* op,
            const Call& call,
            const Words& words,
            const at::Tensor& output,
            uint64_t used
        ) const;

    private:
        // Puts `values` back into what `base` lies in; false: they would lie elsewhere.
        static bool fill(const Input& base, const std::vector<std::byte>& values);

        TtStorage was_;  // but for what it shares
        std::weak_ptr<bool> shared_;
        std::vector<std::byte> values_;
    };

    // "on", "off" or "checked"; returns what it was.
    std::string set_mode(const std::string& mode);
    std::vector<std::pair<std::string, int64_t>> counts();

    // Records the calls of its lifetime.
    class Keeper {
    public:
        // held: the output, if it holds something.
        explicit Keeper(const Words& words, const at::Tensor* held = nullptr);
        ~Keeper();
        Keeper(const Keeper&) = delete;
        Keeper& operator=(const Keeper&) = delete;

        // The operator has made `outputs`: keeps its commands, if they can be.
        // sizes: those among the results.
        void done(
            const std::vector<at::Tensor>& outputs, std::vector<int64_t> sizes = {}
        );

    private:
        const Words& words_;
        const at::Tensor* const held_;
        std::unique_ptr<Recorder> recorder_;
        std::vector<Note> inputs_;
    };

    // ---- the results of an operator ----

    template <class T>
    struct Results {
        static constexpr bool kKept = false;
    };

    // Of an out= form: the tensor it is given.
    template <>
    struct Results<at::Tensor&> {
        static constexpr bool kKept = true;
    };

    template <>
    struct Results<at::Tensor> {
        static constexpr bool kKept = true;

        static std::vector<at::Tensor> list(const at::Tensor& made) {
            return {made};
        }

        static std::vector<int64_t> sizes(const at::Tensor&) {
            return {};
        }

        static at::Tensor of(
            std::vector<at::Tensor>&& made, const std::vector<int64_t>&
        ) {
            return std::move(made[0]);
        }
    };

    // Tensors and sizes; a size is told by the arguments, so it is kept as it was.
    template <class... T>
        requires(
            ((std::is_same_v<T, at::Tensor> || std::is_same_v<T, c10::SymInt>) && ...)
        )
    struct Results<std::tuple<T...>> {
        static constexpr bool kKept = true;

        // A place for each result: of a size none.
        static std::vector<at::Tensor> list(const std::tuple<T...>& made) {
            return std::apply(
                [](const T&... one) {
                    return std::vector<at::Tensor>{tensor(one)...};
                },
                made
            );
        }

        static at::Tensor tensor(const at::Tensor& t) {
            return t;
        }

        static at::Tensor tensor(const c10::SymInt&) {
            return {};
        }

        static std::vector<int64_t> sizes(const std::tuple<T...>& made) {
            std::vector<int64_t> all;
            const auto add = [&](const auto& one) {
                if constexpr (!std::is_same_v<decltype(one), const at::Tensor&>) {
                    all.push_back(one.expect_int());
                }
            };
            std::apply(
                [&](const T&... one) {
                    (add(one), ...);
                },
                made
            );
            return all;
        }

        static std::tuple<T...> of(
            std::vector<at::Tensor>&& made, const std::vector<int64_t>& sizes
        ) {
            size_t place = 0, size = 0;
            const auto next = [&]<class One>(std::type_identity<One>) -> One {
                if constexpr (std::is_same_v<One, c10::SymInt>) {
                    ++place;
                    return sizes[size++];
                } else {
                    return std::move(made[place++]);
                }
            };
            return std::tuple<T...>{next(std::type_identity<T>())...};
        }
    };

    template <class... Args>
    consteval size_t outputs_among() {
        size_t count = 0;
        ((count += std::is_same_v<Args, at::Tensor&>), ...);
        return count;
    }

    // Which of an operator's arguments, by their places, are a draw's seed or offset.
    template <size_t... At>
    struct Drawn {
        static constexpr bool has(size_t place) {
            return ((place == At) || ...);
        }
    };

    // f(args...), or its commands given again.
    template <class R, class Numbers, class... Args, class F>
    R called(const char* op, const F& f, Args&... args) {
        constexpr bool kInto = std::is_same_v<R, at::Tensor&>;
        constexpr size_t kOutputs = outputs_among<Args...>();
        if constexpr (!Results<R>::kKept || kOutputs != (kInto ? 1 : 0)) {
            return f(args...);
        } else {
            if (!on()) {
                return f(args...);
            }
            const at::Tensor* output = nullptr;
            const auto find_output = [&]<class T>(std::type_identity<T>, auto& arg) {
                if constexpr (std::is_same_v<T, at::Tensor&>) {
                    output = &arg;
                }
            };
            (find_output(std::type_identity<Args>{}, args), ...);
            const bool held = output != nullptr && !is_new(*output);
            if (held && !is_real(*output)) {  // the host's, or a trace's
                return f(args...);
            }
            Words words(&f);
            [&]<size_t... I>(std::index_sequence<I...>) {
                const auto add = [&]<size_t At>(const auto& arg) {
                    if constexpr (Numbers::has(At)) {
                        words.add_drawn(arg);
                    } else {
                        words.add(arg);
                    }
                };
                (add.template operator()<I>(args), ...);
            }(std::index_sequence_for<Args...>());
            if (held) {
                words.add_held(*output);
            }
            if (!words.fine) {
                return f(args...);
            }
            const auto list = [](const auto& made) {
                if constexpr (kInto) {
                    return std::vector<at::Tensor>{made};
                } else {
                    return Results<R>::list(made);
                }
            };
            const bool checked = checks();
            const uint64_t used = checked ? numbers_used() : 0;
            std::optional<Held> before;
            if (checked && held) {
                before.emplace(*output);
            }
            Found found = find(words);
            if (found.call && !checked) {
                if constexpr (kInto) {
                    if (give(*found.call, words, *output, held)) {
                        return const_cast<at::Tensor&>(*output);
                    }
                } else if (auto made = give(*found.call, words)) {
                    return Results<R>::of(std::move(*made), sizes_of(*found.call));
                }
            }
            if (!found.keep && !(checked && found.call)) {
                return f(args...);
            }
            std::optional<Keeper> keeper;
            if (found.keep) {
                keeper.emplace(words, held ? output : nullptr);
            }
            R made = f(args...);
            if (keeper) {
                if constexpr (kInto) {
                    keeper->done(list(made));
                } else {
                    keeper->done(list(made), Results<R>::sizes(made));
                }
                found = checked ? find(words) : found;
            }
            if (before && found.call) {
                before->check(op, *found.call, words, *output, used);
            } else if (checked && found.call) {
                check(op, *found.call, words, list(made), used);
            }
            return static_cast<R>(made);
        }
    }

}  // namespace knn::face::kept

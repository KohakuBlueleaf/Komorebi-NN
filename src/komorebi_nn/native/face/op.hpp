// Registering operators: KNN_OPS(m) { op(m, "abs.out", &abs_out); } gives aten::abs.out
// its tt kernel, and every failure below it the operator's name and its tensors'
// shapes.
#pragma once

#include <algorithm>
#include <deque>
#include <sstream>

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/library.h>

#include "face/kept.hpp"
#include "face/outs.hpp"
#include "face/tensor.hpp"

namespace knn::face {

    namespace naming {

        inline void add(std::ostream& s, const at::Tensor& t) {
            if (t.defined()) {
                s << (s.tellp() > 0 ? ", " : "") << t.scalar_type() << " " << t.sizes();
            }
        }

        inline void add(std::ostream& s, const std::optional<at::Tensor>& t) {
            if (t) {
                add(s, *t);
            }
        }

        inline void add(std::ostream& s, at::TensorList list) {
            for (size_t k = 0; k < list.size() && k < 4; ++k) {
                add(s, list[k]);
            }
        }

        inline void add(std::ostream& s, const at::ITensorListRef& list) {
            for (const at::Tensor& t : list) {
                add(s, t);
            }
        }

        template <class T>
        void add(std::ostream&, const T&) {
        }

        // Which gradient the call is made for, as words of a message; else empty.
        std::string in_backward();

        [[noreturn]] void raise(
            const char* op, const std::string& tensors, const Error& error, bool memory
        );

        // Runs `op` on the CPU where that is allowed, else raises that it is missing.
        void missing(const c10::OperatorHandle& op, torch::jit::Stack* stack);
        // Counts a call that the CPU runs, and warns of the first of its operator.
        void fell_back(const std::string& name);
        // Warns, once for each operator, that the host device runs what no card does.
        void card_raises();

        // For an operator whose call the device has no kernel for.
        template <class R, class... Args>
        R on_cpu(const char* op, Args... args) {
            const std::string full = op;
            const size_t dot = full.find('.');
            const auto handle = (
                c10::Dispatcher::singleton().findSchemaOrThrow(
                    ("aten::" + full.substr(0, dot)).c_str(),
                    dot == std::string::npos ? "" : full.substr(dot + 1).c_str()
                )
            );
            return c10::KernelFunction::makeFromBoxedFunction<&missing>()
                .template call<R, Args...>(
                    handle,
                    c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                    std::forward<Args>(args)...
                );
        }

        // Whether `t` is an input: not one of a kernel's Tensor&, its results.
        template <class T>
        bool reads(const T& input, const at::Tensor& t) {
            if constexpr (std::is_same_v<T, at::Tensor>) {
                return input.is_same(t);
            } else if constexpr (std::is_same_v<T, std::optional<at::Tensor>>) {
                return input && input->is_same(t);
            } else if constexpr (
                std::is_same_v<T, at::TensorList> ||
                std::is_same_v<T, at::ITensorListRef>
            ) {
                return std::any_of(
                    input.begin(), input.end(), [&](const at::Tensor& x) {
                        return x.is_same(t);
                    }
                );
            }
            return false;
        }

        // Sets current_op() and current_reads() for its lifetime.
        struct Scope {
            const char* before;
            const Reads read;

            explicit Scope(const char* op, Reads reads = {}) :
                before(std::exchange(current_op(), op)),
                read(std::exchange(current_reads(), reads)) {
            }

            ~Scope() {
                current_op() = before;
                current_reads() = read;
            }
        };

    }  // namespace naming

    // f(args...) where a result is an input that takes other sizes: its results are
    // made anew, and then given to those asked for.
    template <class R, class... Args, class F>
    R made_anew(const F& f, Args&... args) {
        std::deque<std::pair<at::Tensor*, at::Tensor>> results;
        const auto anew = [&]<class T>(std::type_identity<T>, auto& arg) -> auto& {
            if constexpr (std::is_same_v<T, at::Tensor&>) {
                results.emplace_back(&arg, blank({0}, arg.scalar_type()));
                return results.back().second;
            } else {
                return arg;
            }
        };
        f(anew(std::type_identity<Args>{}, args)...);
        for (const auto& [given, made] : results) {
            given->resize_(made.sizes());
            given->copy_(made);
        }
        const auto kept = []<class T>(std::type_identity<T>, auto& arg) {
            if constexpr (std::is_same_v<T, at::Tensor&>) {
                return std::tuple<at::Tensor&>(arg);
            } else {
                return std::tuple<>();
            }
        };
        const auto all = std::tuple_cat(kept(std::type_identity<Args>{}, args)...);
        if constexpr (std::is_same_v<R, at::Tensor&>) {
            return std::get<0>(all);
        } else if constexpr (std::is_convertible_v<decltype(all), R>) {
            return all;
        }
        throw InputResized{};  // no out= form
    }

    template <class R, class Numbers, class... Args, class F>
    auto named(const char* op, F f) {
        return [op, f](Args... args) -> R {
            const auto among = [&](const at::Tensor& t) {
                return (
                    (!std::is_same_v<Args, at::Tensor&> && naming::reads(args, t)) ||...
                );
            };
            const auto ask = [](const void* f, const at::Tensor& t) {
                return (*static_cast<decltype(&among)>(f))(t);
            };
            naming::Scope scope(op, {ask, &among});
            auto shapes = [&] {
                std::ostringstream s;
                (naming::add(s, args), ...);
                return s.str();
            };
            try {
                return kept::called<R, Numbers, Args...>(op, f, args...);
            } catch (const InputResized&) {
                if constexpr ((std::is_same_v<Args, at::Tensor&> || ...)) {
                    return made_anew<R, Args...>(f, args...);
                }
                throw;
            } catch (const Unsupported&) {
                return naming::on_cpu<R, Args...>(op, std::forward<Args>(args)...);
            } catch (const OutOfMemory& e) {
                naming::raise(op, shapes(), e, true);
            } catch (const Error& e) {
                naming::raise(op, shapes(), e, false);
            }
        };
    }

    // The kernel f. A call whose results a caller gave is checked first, where f runs
    // for it: a kept one has been.
    template <class R, class Numbers, class... Args, class F>
    void add_kernel(torch::Library& m, const char* name, F f) {
        if constexpr ((std::is_same_v<Args, at::Tensor&> || ...)) {
            if (outs::given(name)) {
                const auto ask = (
                    reinterpret_cast<R (*)(Args...)>(
                        outs::asked(name, typeid(R(Args...)))
                    )
                );
                const auto checked = [f, ask](Args... args) -> R {
                    outs::check(ask, args...);
                    return f(std::forward<Args>(args)...);
                };
                m.impl(name, named<R, Numbers, Args...>(name, checked));
                return;
            }
        }
        m.impl(name, named<R, Numbers, Args...>(name, f));
    }

    // Numbers: which arguments are of a draw.
    template <class R, class... Args, class Numbers = kept::Drawn<>>
    void op(torch::Library& m, const char* name, R (*f)(Args...), Numbers = {}) {
        add_kernel<R, Numbers, Args...>(m, name, f);
    }

    template <class F, class R, class C, class... Args>
    void op_functor(torch::Library& m, const char* name, F f, R (C::*)(Args...) const) {
        add_kernel<R, kept::Drawn<>, Args...>(m, name, f);
    }

    // A lambda, with captures or without.
    template <class F>
        requires std::is_class_v<F>
    void op(torch::Library& m, const char* name, F f) {
        op_functor(m, name, f, &F::operator());
    }

    // From an out= kernel f(self, .., out): its functional form, a new tensor of self's
    // dtype; and its in-place form.
    template <class... A, size_t... I>
    void new_form(
        torch::Library& m,
        const char* name,
        at::Tensor& (*f)(A...),
        std::index_sequence<I...>
    ) {
        using All = std::tuple<A...>;
        op(m, name, [f](std::tuple_element_t<I, All>... args) -> at::Tensor {
            const at::Tensor& self = std::get<0>(std::tie(args...));
            at::Tensor out = blank({0}, self.scalar_type());
            f(args..., out);
            return out;
        });
    }

    template <class... A>
    void op_new(torch::Library& m, const char* name, at::Tensor& (*f)(A...)) {
        new_form(m, name, f, std::make_index_sequence<sizeof...(A) - 1>());
    }

    template <class... A, size_t... I>
    void in_place_form(
        torch::Library& m,
        const char* name,
        at::Tensor& (*f)(A...),
        std::index_sequence<I...>
    ) {
        using All = std::tuple<A...>;
        op(m,
           name,
           [f](
               at::Tensor & self, std::tuple_element_t<I + 1, All>... args
           ) -> at::Tensor& {
               return f(self, args..., self);
           });
    }

    template <class... A>
    void op_in_place(torch::Library& m, const char* name, at::Tensor& (*f)(A...)) {
        in_place_form(m, name, f, std::make_index_sequence<sizeof...(A) - 2>());
    }

    // The out= form of a functional kernel.
    template <class... A>
    void op_out(torch::Library& m, const char* name, at::Tensor (*f)(A...)) {
        op(m, name, [f](A... args, at::Tensor& out) -> at::Tensor& {
            const at::Tensor r = f(std::forward<A>(args)...);
            fit(out, r.sizes(), r.scalar_type());
            return out.copy_(r);
        });
    }

    // The arguments of a boxed call, by name.
    struct Arguments {
        const c10::FunctionSchema& schema;
        at::ArrayRef<c10::IValue> values;

        const c10::IValue& operator[](const char* name) const {
            for (size_t k = 0; k < values.size(); ++k) {
                if (schema.arguments()[k].name() == name) {
                    return values[k];
                }
            }
            TORCH_CHECK(false, schema.name(), " has no argument ", name);
        }
    };

#define KNN_OPS(m) TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)

    using OptInts = at::OptionalIntArrayRef;
    using Gen = std::optional<at::Generator>;
    using OptTensor = std::optional<at::Tensor>;

    // For operators written as other operators: autograd differentiates those.
#define KNN_COMPOSED(m)                                \
    static void composed_ops(torch::Library& m);       \
    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {         \
        composed_ops(m);                               \
    }                                                  \
    TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) { \
        composed_ops(m);                               \
    }                                                  \
    void composed_ops(torch::Library& m)

    inline bool given(const OptTensor& t) {
        return t && t->defined();
    }

    inline Input factor(const OptTensor& t) {
        return given(t) ? factor(*t) : Input{};
    }

    // The input, or none.
    inline Input input(const OptTensor& t) {
        return given(t) ? input(*t) : Input{};
    }

}  // namespace knn::face

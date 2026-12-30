// Registering operators: KNN_OPS(m) { op(m, "abs.out", &abs_out); } gives aten::abs.out
// its tt kernel, and every failure below it the operator's name and its tensors'
// shapes.
#pragma once

#include <sstream>

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/library.h>

#include "face/kept.hpp"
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

        // Sets current_op() for its lifetime.
        struct Scope {
            const char* before;

            explicit Scope(const char* op) : before(std::exchange(current_op(), op)) {
            }

            ~Scope() {
                current_op() = before;
            }
        };

    }  // namespace naming

    template <class R, class Numbers, class... Args, class F>
    auto named(const char* op, F f) {
        return [op, f](Args... args) -> R {
            naming::Scope scope(op);
            auto shapes = [&] {
                std::ostringstream s;
                (naming::add(s, args), ...);
                return s.str();
            };
            try {
                return kept::called<R, Numbers, Args...>(op, f, args...);
            } catch (const Unsupported&) {
                return naming::on_cpu<R, Args...>(op, std::forward<Args>(args)...);
            } catch (const OutOfMemory& e) {
                naming::raise(op, shapes(), e, true);
            } catch (const Error& e) {
                naming::raise(op, shapes(), e, false);
            }
        };
    }

    // Numbers: which arguments are of a draw.
    template <class R, class... Args, class Numbers = kept::Drawn<>>
    void op(torch::Library& m, const char* name, R (*f)(Args...), Numbers = {}) {
        m.impl(name, named<R, Numbers, Args...>(name, f));
    }

    template <class F, class R, class C, class... Args>
    void op_functor(torch::Library& m, const char* name, F f, R (C::*)(Args...) const) {
        m.impl(name, named<R, kept::Drawn<>, Args...>(name, f));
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
            fit(out, r.sizes());
            return out.copy_(r);
        });
    }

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

    // The input, or none.
    inline Input input(const OptTensor& t) {
        return given(t) ? input(*t) : Input{};
    }

}  // namespace knn::face

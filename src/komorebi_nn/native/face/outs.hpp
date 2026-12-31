// What torch checks of a call that is given its results (out=), in the part of a
// structured operator that a device's own kernel replaces: it is asked for it here.
#pragma once

#include <deque>
#include <optional>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/core/IListRef.h>
#include <ATen/core/List.h>

namespace knn::face::outs {

    using Indices = c10::List<std::optional<at::Tensor>>;

    // torch's own function that checks a call of the out= operator `name`, of the
    // kernel's type; null for one that is not structured.
    void* asked(const char* name, const std::type_info& type);
    // Whether aten::`name` is given its results.
    bool given(const char* name);

    // A call's tensors without values: what is one tensor or one storage stays one.
    class Shadows {
    public:
        at::Tensor& operator()(const at::Tensor& t);
        std::optional<at::Tensor> operator()(const std::optional<at::Tensor>& t);
        at::TensorList operator()(at::TensorList list);
        at::ITensorListRef operator()(const at::ITensorListRef& list);
        Indices operator()(const Indices& list);

        template <class T>
        const T& operator()(const T& other) {
            return other;
        }

    private:
        std::deque<std::pair<const c10::TensorImpl*, at::Tensor>> made_;
        std::vector<std::pair<const c10::StorageImpl*, c10::Storage>> storages_;
        std::deque<std::vector<at::Tensor>> lists_;
    };

    // Whether a caller gave `out`, one of a call's Tensor&. One that torch's functional
    // form has just made has no Python object.
    template <class... Args>
    bool by_caller(const at::Tensor& out, const std::type_identity_t<Args>&... args) {
        // torch's in-place form gives an input's own handle
        const auto is_out = [&]<class T>(std::type_identity<T>, const void* arg) {
            return std::is_same_v<T, const at::Tensor&> && arg == &out;
        };
        return out.unsafeGetTensorImpl()->pyobj_slot()->load_pyobj() != nullptr &&
            !(is_out(std::type_identity<Args>{}, &args) || ...);
    }

    // Raises what torch does of a call that is given its results, the Tensor& of its
    // arguments; ask: torch's own function, or null. Out of line: few calls come here.
    template <class R, class... Args>
    [[gnu::noinline, gnu::cold]] void ask_torch(
        R (*ask)(Args...), std::type_identity_t<Args>&... args
    ) {
        const auto one = []<class T>(std::type_identity<T>, const auto& arg) {
            if constexpr (std::is_same_v<T, at::Tensor&>) {
                at::assert_no_internal_overlap(arg);
            }
        };
        (one(std::type_identity<Args>{}, args), ...);
        if (ask != nullptr) {
            Shadows shadow;
            ask(shadow(args)...);
        }
    }

    // The same for a call whose results a caller gave: any other torch has checked.
    template <class R, class... Args>
    void check(R (*ask)(Args...), std::type_identity_t<Args>&... args) {
        const auto given = [&]<class T>(std::type_identity<T>, const auto& arg) {
            if constexpr (std::is_same_v<T, at::Tensor&>) {
                return by_caller<Args...>(arg, args...);
            }
            return false;
        };
        if ((given(std::type_identity<Args>{}, args) || ...)) {
            ask_torch(ask, args...);
        }
    }

}  // namespace knn::face::outs

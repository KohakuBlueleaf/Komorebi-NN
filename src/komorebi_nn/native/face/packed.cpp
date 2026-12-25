#include "face/packed.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;

        AttentionCall how(
            const OptTensor& mask,
            std::vector<int64_t> q,
            std::vector<int64_t> k,
            bool causal,
            double scale
        ) {
            AttentionCall call;
            if (given(mask)) {
                call.mask = input(mask->view({1, 1, 1, -1}));
            }
            call.causal = causal;
            call.scale = scale;
            call.offsets_q = std::move(q);
            call.offsets_k = std::move(k);
            return call;
        }

        // [T, H, D] as [1, H, T, D], and back.
        Input heads_first(const T& t) {
            return input(t.transpose(0, 1).unsqueeze(0));
        }

        T tokens_first(const Input& t, at::ScalarType dtype) {
            return make(t, dtype).squeeze(0).transpose(0, 1).contiguous();
        }

        // ---- torch.nn.attention.varlen, whose operators have these names ----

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

        std::vector<int64_t> offsets(
            const c10::IValue& value, std::vector<int64_t> none = {}
        ) {
            if (value.isNone()) {
                return none;
            }
            const T host = value.toTensor().to(at::kLong).cpu().contiguous();
            return {host.data_ptr<int64_t>(), host.data_ptr<int64_t>() + host.numel()};
        }

        struct Call {
            T q, k, v;
            std::vector<int64_t> at_q, at_k;
            bool causal;
            double scale;

            explicit Call(const Arguments& a) :
                q(a["query"].toTensor()),
                k(a["key"].toTensor()),
                v(a["value"].toTensor()),
                at_q(offsets(a["cu_seq_q"])),
                at_k(offsets(a["cu_seq_k"], at_q)),
                causal(a["is_causal"].toBool()),
                scale(
                    a["scale"].isNone()
                        ? 1 / std::sqrt(static_cast<double>(q.size(-1)))
                        : a["scale"].toDouble()
                ) {
                if (!a["window_size"].isNone()) {
                    const auto w = a["window_size"].toIntVector();
                    causal = causal || (w[0] == -1 && w[1] == 0);
                    if (w[0] != -1 || (w[1] != -1 && w[1] != 0)) {
                        unsupported(
                            c10::str(
                                "varlen_attn with window_size=",
                                w,
                                ": tt takes (-1, -1) and (-1, 0)"
                            )
                        );
                    }
                }
            }
        };

        void varlen(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
            const size_t n = op.schema().arguments().size();
            const Arguments a{op.schema(), torch::jit::last(*stack, n)};
            if (!a["seqused_k"].isNone()) {
                unsupported("varlen_attn with seqused_k");
            }
            const Call c(a);
            const auto [out, lse] = packed_attention(
                c.q, c.k, c.v, {}, c.at_q, c.at_k, c.causal, c.scale
            );
            torch::jit::drop(*stack, n);
            torch::jit::push(*stack, out, lse, blank({0}, at::kByte));
        }

        void varlen_backward(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
            const size_t n = op.schema().arguments().size();
            const Arguments a{op.schema(), torch::jit::last(*stack, n)};
            const Call c(a);
            const auto [q, k, v] = packed_attention_backward(
                a["grad_out"].toTensor(),
                c.q,
                c.k,
                c.v,
                a["out"].toTensor(),
                a["lse"].toTensor(),
                {},
                c.at_q,
                c.at_k,
                c.causal,
                c.scale
            );
            torch::jit::drop(*stack, n);
            torch::jit::push(*stack, q, k, v);
        }

    }  // namespace

    std::tuple<T, T> packed_attention(
        const T& q,
        const T& k,
        const T& v,
        const OptTensor& mask,
        std::vector<int64_t> at_q,
        std::vector<int64_t> at_k,
        bool causal,
        double scale
    ) {
        const naming::Scope scope("komorebi_nn.sdpa_varlen");
        const auto r = (
            bridge().attention(
                heads_first(q),
                heads_first(k),
                heads_first(v),
                how(mask, std::move(at_q), std::move(at_k), causal, scale),
                true
            )
        );
        return {
            tokens_first(r.out, q.scalar_type()),
            make(r.lse, at::kFloat).view({q.size(1), q.size(0)})
        };
    }

    std::tuple<T, T, T> packed_attention_backward(
        const T& grad,
        const T& q,
        const T& k,
        const T& v,
        const T& out,
        const T& lse,
        const OptTensor& mask,
        std::vector<int64_t> at_q,
        std::vector<int64_t> at_k,
        bool causal,
        double scale
    ) {
        const naming::Scope scope("komorebi_nn.sdpa_varlen");
        const auto g = bridge().attention_backward(
            heads_first(grad),
            heads_first(q),
            heads_first(k),
            heads_first(v),
            heads_first(out),
            input(lse.view({1, q.size(1), q.size(0), 1})),
            how(mask, std::move(at_q), std::move(at_k), causal, scale)
        );
        return {
            tokens_first(g[0], q.scalar_type()),
            tokens_first(g[1], k.scalar_type()),
            tokens_first(g[2], v.scalar_type())
        };
    }

    TORCH_LIBRARY_IMPL(torch_attn, PrivateUse1, m) {
        m.impl("_varlen_attn", torch::CppFunction::makeFromBoxedFunction<&varlen>());
        m.impl(
            "_varlen_attn_backward",
            torch::CppFunction::makeFromBoxedFunction<&varlen_backward>()
        );
    }

}  // namespace knn::face

// Systems of linear equations: LU with row exchanges, a few calls for each column.
#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;

        void check_real(const T& a) {
            if (a.is_complex()) {
                unsupported("linear equations in complex64");
            }
        }

        // M with row k and row `with` [.., 1, 1] exchanged.
        T exchanged(const T& M, int64_t k, const T& with) {
            Map m(M.sizes());
            const Value i = m.index(-2), p = m(with);
            const Value from = (
                where(
                    i == static_cast<double>(k), p, where(i == p, static_cast<double>(k), i)
                )
            );
            return M.gather(-2, m.result(at::kLong, from));
        }

        struct Factors {
            T lu, pivots, info;
        };

        // P A = L U in one matrix; pivots from 1; info the first column without one.
        Factors factored(const T& a, bool exchange) {
            check_real(a);
            const int64_t rows = a.size(-2), steps = std::min(rows, a.size(-1));
            const Ints batch = a.sizes().slice(0, a.dim() - 2);
            auto one = batch.vec();
            one.insert(one.end(), {1, 1});
            T M = a.clone(at::MemoryFormat::Contiguous);
            T info = at::zeros(one, a.options().dtype(at::kInt));
            std::vector<T> pivots;
            for (int64_t k = 0; k < steps; ++k) {
                T p = at::full(one, k, a.options().dtype(at::kInt));
                if (exchange && k + 1 < rows) {
                    const T size = M.narrow(-1, k, 1).narrow(-2, k, rows - k).abs();
                    p = (size.argmax(-2, true) + k).to(at::kInt);
                    M = exchanged(M, k, p);
                }
                pivots.push_back((p + 1).squeeze(-1));
                const T d = M.narrow(-2, k, 1).narrow(-1, k, 1);
                Map n(one);
                info = (
                    n.result(
                        at::kInt,
                        where(
                            (n(info) == 0) & (n(d) == 0),
                            static_cast<double>(k + 1),
                            n(info)
                        )
                    )
                );
                Map m(M.sizes());
                const Value i = m.index(-2), j = m.index(-1), v = m(M), top = m(d);
                const Value l = where(top == 0, 0, m(M.narrow(-1, k, 1)) / top);
                const Value next = (
                    where(
                        j > static_cast<double>(k),
                        v - l * m(M.narrow(-2, k, 1)),
                        where(j == static_cast<double>(k), l, v)
                    )
                );
                M = (
                    m.result(
                        a.scalar_type(), where(i > static_cast<double>(k), next, v)
                    )
                );
            }
            auto shape = batch.vec();
            shape.push_back(steps);
            const T all = (
                steps
                    ? at::cat(pivots, -1)
                    : at::empty(shape, a.options().dtype(at::kInt))
            );
            return {M, all, info.reshape(batch)};
        }

        // X of A X = B, A the lower or upper triangle of `a`; unit: ones on its
        // diagonal.
        T substituted(const T& a, const T& b, bool lower, bool unit) {
            const int64_t n = a.size(-1);
            T X = b;
            for (int64_t s = 0; s < n; ++s) {
                const int64_t k = lower ? s : n - 1 - s;
                Map m(X.sizes());
                const Value i = m.index(-2), v = m(X);
                Value row = m(X.narrow(-2, k, 1));
                row = unit ? row : row / m(a.narrow(-2, k, 1).narrow(-1, k, 1));
                const Value at = static_cast<double>(k) - i;
                const Value rest = v - m(a.narrow(-1, k, 1)) * row;
                X = (
                    m.result(
                        b.scalar_type(),
                        where(at == 0, row, where(lower ? at < 0 : at > 0, rest, v))
                    )
                );
            }
            return X;
        }

        // A X = B, or A' X = B when transposed, from A's factors.
        T solved(const T& lu, const T& pivots, const T& b, bool transposed) {
            const int64_t n = lu.size(-1);
            T X = b;
            const auto exchange = [&](int64_t k) {
                X = exchanged(X, k, pivots.narrow(-1, k, 1).unsqueeze(-1) - 1);
            };
            if (transposed) {
                X = substituted(lu.mT(), X, true, false);
                X = substituted(lu.mT(), X, false, true);
                for (int64_t k = n; k-- > 0;) {
                    exchange(k);
                }
                return X;
            }
            for (int64_t k = 0; k < n; ++k) {
                exchange(k);
            }
            return substituted(lu, substituted(lu, X, true, true), false, false);
        }

        // For batches of any leading dims; X A = B by its transpose.
        T solved_beside(
            const T& lu, const T& pivots, const T& b, bool left, bool transposed
        ) {
            const T rows = left ? b : b.mT();
            const auto batch = (
                at::infer_size(
                    lu.sizes().slice(0, lu.dim() - 2),
                    rows.sizes().slice(0, rows.dim() - 2)
                )
            );
            const auto wide = [&](const T& t, int64_t own) {
                auto sizes = batch;
                sizes.insert(sizes.end(), t.sizes().end() - own, t.sizes().end());
                return t.expand(sizes);
            };
            const T X = (
                solved(wide(lu, 2), wide(pivots, 1), wide(rows, 2), transposed == left)
            );
            return left ? X : X.mT();
        }

        void give(const T& out, const T& value) {
            fit(out, value.sizes());
            out.copy_(value);
        }

        std::tuple<T&, T&, T&> lu_factor_out(
            const T& a, bool pivot, bool, T& lu, T& pivots, T& info
        ) {
            const Factors f = factored(a, pivot);
            give(lu, f.lu);
            give(pivots, f.pivots);
            give(info, f.info);
            return {lu, pivots, info};
        }

        T& lu_solve_out(
            const T& lu, const T& pivots, const T& b, bool left, bool adjoint, T& out
        ) {
            check_real(lu);
            give(out, solved_beside(lu, pivots, b, left, adjoint));
            return out;
        }

        std::tuple<T&, T&, T&, T&> solve_out(
            const T& a, const T& b, bool left, bool, T& out, T& lu, T& pivots, T& info
        ) {
            const Factors f = factored(a, true);
            // torch's rule for a B of vectors.
            const bool vector = (
                b.dim() == 1 ||
                (a.dim() - 1 == b.dim() && b.sizes() == a.sizes().slice(0, a.dim() - 1))
            );
            const T rows = vector ? b.unsqueeze(-1) : b;
            const T X = solved_beside(f.lu, f.pivots, rows, left || vector, false);
            give(out, vector ? X.squeeze(-1) : X);
            give(lu, f.lu);
            give(pivots, f.pivots);
            give(info, f.info);
            return {out, lu, pivots, info};
        }

        std::tuple<T&, T&> inverse_out(const T& a, bool, T& out, T& info) {
            const Factors f = factored(a, true);
            const T one = at::eye(a.size(-1), a.options()).expand_as(a);
            give(out, solved(f.lu, f.pivots, one, false));
            give(info, f.info);
            return {out, info};
        }

        // -1 for each row exchanged.
        T exchanges(const Factors& f) {
            const T own = at::arange(1, f.pivots.size(-1) + 1, f.pivots.options());
            return (
                at::where(f.pivots != own, -1.0, 1.0).to(f.lu.scalar_type()).prod(-1)
            );
        }

        // A determinant's gradient takes the factors of A' when A is contiguous.
        Factors factored_for_gradient(const T& a) {
            return factored(a.is_contiguous() ? a.mT() : a, true);
        }

        std::tuple<T&, T&, T&> det_out(const T& a, T& out, T& lu, T& pivots) {
            const Factors f = factored_for_gradient(a);
            give(out, f.lu.diagonal(0, -2, -1).prod(-1) * exchanges(f));
            give(lu, f.lu);
            give(pivots, f.pivots);
            return {out, lu, pivots};
        }

        std::tuple<T&, T&, T&, T&> slogdet_out(
            const T& a, T& sign, T& size, T& lu, T& pivots
        ) {
            const Factors f = factored_for_gradient(a);
            const T d = f.lu.diagonal(0, -2, -1);
            give(sign, d.sign().prod(-1) * exchanges(f));
            give(size, d.abs().log().sum(-1));
            give(lu, f.lu);
            give(pivots, f.pivots);
            return {sign, size, lu, pivots};
        }

        std::tuple<T&, T&, T&> unpack_out(
            const T& lu, const T& pivots, bool data, bool order, T& P, T& L, T& U
        ) {
            const int64_t rows = lu.size(-2), steps = std::min(rows, lu.size(-1));
            if (order) {
                auto shape = lu.sizes().vec();
                shape.back() = rows;
                T turned = at::eye(rows, lu.options()).expand(shape);
                for (int64_t k = 0; k < steps; ++k) {
                    turned = (
                        exchanged(turned, k, pivots.narrow(-1, k, 1).unsqueeze(-1) - 1)
                    );
                }
                give(P, turned.mT());
            }
            if (data) {
                const T one = at::eye(rows, steps, lu.options());
                give(L, lu.narrow(-1, 0, steps).tril(-1) + one);
                give(U, lu.narrow(-2, 0, steps).triu());
            }
            return {P, L, U};
        }

        std::tuple<T&, T&, T&> lu_out(const T& a, bool pivot, T& P, T& L, T& U) {
            const Factors f = factored(a, pivot);
            return unpack_out(f.lu, f.pivots, true, pivot, P, L, U);
        }

        T triangular(const T& a, const T& b, bool upper, bool left, bool unit) {
            check_real(a);
            const T A = left ? a : a.mT(), B = left ? b : b.mT();
            auto sizes = (
                at::infer_size(
                    A.sizes().slice(0, A.dim() - 2), B.sizes().slice(0, B.dim() - 2)
                )
            );
            sizes.insert(sizes.end(), B.sizes().end() - 2, B.sizes().end());
            const T X = substituted(A, B.expand(sizes), upper != left, unit);
            return left ? X : X.mT();
        }

        T& triangular_out(
            const T& a, const T& b, bool upper, bool left, bool unit, T& out
        ) {
            give(out, triangular(a, b, upper, left, unit));
            return out;
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "linalg_lu_factor_ex.out", &lu_factor_out);
        op(m, "linalg_lu_solve.out", &lu_solve_out);
        op(m, "linalg_lu.out", &lu_out);
        op(m, "lu_unpack.out", &unpack_out);
        op(m, "_linalg_solve_ex.result", &solve_out);
        op(m, "linalg_inv_ex.inverse", &inverse_out);
        op(m, "_linalg_det.result", &det_out);
        op(m, "_linalg_slogdet.sign", &slogdet_out);
        op(m, "linalg_solve_triangular", &triangular);
        op(m, "linalg_solve_triangular.out", &triangular_out);
    }

}  // namespace knn::face

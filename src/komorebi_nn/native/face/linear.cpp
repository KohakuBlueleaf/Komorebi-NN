// Systems of linear equations: triangular ones by a kernel of their own; others as
// schedulers solve small ones, LU with row exchanges, a few calls a column.
#include <ATen/native/LinearAlgebraUtils.h>

#include "face/op.hpp"

namespace knn::face {
    namespace {

        using T = at::Tensor;
        using Ints = at::IntArrayRef;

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
        Factors factored(const T& a) {
            const int64_t rows = a.size(-2), steps = std::min(rows, a.size(-1));
            const Ints batch = a.sizes().slice(0, a.dim() - 2);
            auto one = batch.vec();
            one.insert(one.end(), {1, 1});
            T M = a.clone(at::MemoryFormat::Contiguous);
            T info = at::zeros(one, a.options().dtype(at::kInt));
            std::vector<T> pivots;
            for (int64_t k = 0; k < steps; ++k) {
                T p = at::full(one, k, a.options().dtype(at::kInt));
                if (k + 1 < rows) {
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
        T substituted(const T& a, const T& b, bool lower) {
            const int64_t n = a.size(-1);
            T X = b;
            for (int64_t s = 0; s < n; ++s) {
                const int64_t k = lower ? s : n - 1 - s;
                Map m(X.sizes());
                const Value i = m.index(-2), v = m(X);
                Value row = m(X.narrow(-2, k, 1));
                row = lower ? row : row / m(a.narrow(-2, k, 1).narrow(-1, k, 1));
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

        void give(const T& out, const T& value) {
            fit(out, value.sizes());
            out.copy_(value);
        }

        std::tuple<T&, T&, T&, T&> solve_out(
            const T& a, const T& b, bool left, bool, T& out, T& lu, T& pivots, T& info
        ) {
            if (!left || a.is_complex()) {
                unsupported("linalg.solve with left=False or in complex64");
            }
            const Factors f = factored(a);
            // torch's rule for a B of vectors.
            const bool vector = (
                b.dim() == 1 ||
                (a.dim() - 1 == b.dim() && b.sizes() == a.sizes().slice(0, a.dim() - 1))
            );
            T X = vector ? b.unsqueeze(-1) : b;
            const auto batch = (
                at::infer_size(
                    a.sizes().slice(0, a.dim() - 2), X.sizes().slice(0, X.dim() - 2)
                )
            );
            const auto wide = [&](const T& t, int64_t own) {
                auto sizes = batch;
                sizes.insert(sizes.end(), t.sizes().end() - own, t.sizes().end());
                return t.expand(sizes);
            };
            X = wide(X, 2);
            const T LU = wide(f.lu, 2), rows = wide(f.pivots, 1);
            for (int64_t k = 0; k < a.size(-1); ++k) {
                X = exchanged(X, k, rows.narrow(-1, k, 1).unsqueeze(-1) - 1);
            }
            X = substituted(LU, substituted(LU, X, true), false);
            give(out, vector ? X.squeeze(-1) : X);
            give(lu, f.lu);
            give(pivots, f.pivots);
            give(info, f.info);
            return {out, lu, pivots, info};
        }

        // ---- triangular ----

        // X of A X = B, both of one rank, B's batch that of the result.
        T solved(const T& A, const T& B, bool upper, bool unit) {
            const int64_t n = B.size(-2);
            if (n <= kSolveRows) {
                return (
                    make(
                        bridge().solve(input(A), input(B), upper, unit), B.scalar_type()
                    )
                );
            }
            // Halves, of whole blocks: the second one's rows less the first one's part.
            const int64_t top = (
                (n + 2 * kSolveRows - 1) / (2 * kSolveRows) * kSolveRows
            );
            const int64_t rest = n - top;
            const auto block = [&](int64_t row, int64_t column) {
                return (
                    A.narrow(-2, row, row ? rest : top)
                    .narrow(-1, column, column ? rest : top)
                );
            };
            const T above = B.narrow(-2, 0, top), below = B.narrow(-2, top, rest);
            if (upper) {
                const T last = solved(block(top, top), below, upper, unit);
                const T left = above - at::matmul(block(0, top), last);
                return at::cat({solved(block(0, 0), left, upper, unit), last}, -2);
            }
            const T first = solved(block(0, 0), above, upper, unit);
            const T left = below - at::matmul(block(top, 0), first);
            return at::cat({first, solved(block(top, top), left, upper, unit)}, -2);
        }

        T solve_triangular(const T& A, const T& B, bool upper, bool left, bool unit) {
            at::native::checkInputsSolver(A, B, left, "linalg.solve_triangular");
            TORCH_CHECK(
                A.scalar_type() == B.scalar_type(),
                "linalg.solve_triangular: Expected A and B to have the same dtype, but "
                "found A of type ",
                A.scalar_type(),
                " and B of type ",
                B.scalar_type(),
                " instead"
            );
            at::native::checkFloatingOrComplex(A, "linalg.solve_triangular");
            if (A.is_complex()) {
                unsupported("linalg.solve_triangular in complex64");
            }
            if (A.scalar_type() == at::kBFloat16 || A.scalar_type() == at::kHalf) {
                // which torch's CPU refuses: as fp32, and only X is rounded
                return (
                    solve_triangular(
                        A.to(at::kFloat), B.to(at::kFloat), upper, left, unit
                    )
                    .to(A.scalar_type())
                );
            }
            if (!left) {  // X A = B is A^T X^T = B^T
                return (
                    solve_triangular(A.mT(), B.mT(), !upper, true, unit)
                                   .mT()
                    .contiguous()
                );
            }
            const auto batch = (
                at::infer_size(
                    A.sizes().slice(0, A.dim() - 2), B.sizes().slice(0, B.dim() - 2)
                )
            );
            auto sizes = batch;
            sizes.insert(sizes.end(), B.sizes().end() - 2, B.sizes().end());
            if (c10::multiply_integers(sizes) == 0) {
                return at::empty(sizes, B.options());
            }
            T factors = A;
            while (factors.dim() < static_cast<int64_t>(sizes.size())) {
                factors = factors.unsqueeze(0);
            }
            return solved(factors, B.expand(sizes), upper, unit);
        }

        std::tuple<T&, T&> triangular_solve_out(
            const T& B, const T& A, bool upper, bool transpose, bool unit, T& X, T& M
        ) {
            if (A.is_complex()) {
                unsupported("triangular_solve in complex64");
            }
            give(
                X,
                solve_triangular(
                    transpose ? A.mT() : A, B, upper != transpose, true, unit
                )
            );
            // M is A, of the batch of both
            auto full = (
                at::infer_size(
                    A.sizes().slice(0, A.dim() - 2), B.sizes().slice(0, B.dim() - 2)
                )
            );
            full.insert(full.end(), A.sizes().end() - 2, A.sizes().end());
            give(M, A.expand(full));
            return {X, M};
        }

        // X of A X = B from A's factor: L L^T, or U^T U.
        T cholesky_solve(const T& B, const T& factor, bool upper) {
            if (B.is_complex()) {
                unsupported("cholesky_solve in complex64");
            }
            const T turned = factor.mT();
            const T first = (
                solve_triangular(upper ? turned : factor, B, false, true, false)
            );
            return solve_triangular(upper ? factor : turned, first, true, true, false);
        }

    }  // namespace

    KNN_OPS(m) {
        op(m, "linalg_solve_triangular", &solve_triangular);
        op_out(m, "linalg_solve_triangular.out", &solve_triangular);
        op(m, "triangular_solve.X", &triangular_solve_out);
        op(m, "_cholesky_solve_helper", &cholesky_solve);
        op(m, "_linalg_solve_ex.result", &solve_out);
    }

}  // namespace knn::face

#include "bridge/expr.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>

namespace knn {
    namespace {

        // What an operator takes and gives.
        enum class Takes : uint8_t { any, f, i };

        struct Shape {
            const char* name;
            uint8_t arity;
            Takes takes;
        };

        // In the order of Op.
        constexpr Shape kOps[] = {
            {"input", 0, Takes::any},
            {"index", 0, Takes::any},
            {"draw_bits", 0, Takes::any},
            {"draw_uniform", 0, Takes::any},
            {"draw_normal", 0, Takes::any},
            {"add", 2, Takes::any},
            {"sub", 2, Takes::any},
            {"mul", 2, Takes::any},
            {"min", 2, Takes::any},
            {"max", 2, Takes::any},
            {"rem", 2, Takes::any},
            {"fmod", 2, Takes::any},
            {"neg", 1, Takes::any},
            {"abs", 1, Takes::any},
            {"sign", 1, Takes::any},
            {"eq", 2, Takes::any},
            {"ne", 2, Takes::any},
            {"lt", 2, Takes::any},
            {"le", 2, Takes::any},
            {"where", 3, Takes::any},
            {"div", 2, Takes::f},
            {"pow", 2, Takes::f},
            {"atan2", 2, Takes::f},
            {"silu_grad_short", 2, Takes::f},
            {"gelu_grad_short", 2, Takes::f},
            {"gelu_tanh_grad_short", 2, Takes::f},
            {"sqrt", 1, Takes::f},
            {"rsqrt", 1, Takes::f},
            {"recip", 1, Takes::f},
            {"exp", 1, Takes::f},
            {"exp2", 1, Takes::f},
            {"expm1", 1, Takes::f},
            {"log", 1, Takes::f},
            {"log2", 1, Takes::f},
            {"log10", 1, Takes::f},
            {"log1p", 1, Takes::f},
            {"sin", 1, Takes::f},
            {"cos", 1, Takes::f},
            {"tan", 1, Takes::f},
            {"asin", 1, Takes::f},
            {"acos", 1, Takes::f},
            {"atan", 1, Takes::f},
            {"sinh", 1, Takes::f},
            {"cosh", 1, Takes::f},
            {"tanh", 1, Takes::f},
            {"asinh", 1, Takes::f},
            {"acosh", 1, Takes::f},
            {"atanh", 1, Takes::f},
            {"erf", 1, Takes::f},
            {"erfc", 1, Takes::f},
            {"erfinv", 1, Takes::f},
            {"lgamma", 1, Takes::f},
            {"digamma", 1, Takes::f},
            {"floor", 1, Takes::f},
            {"ceil", 1, Takes::f},
            {"trunc", 1, Takes::f},
            {"round", 1, Takes::f},
            {"silu_short", 1, Takes::f},
            {"gelu_short", 1, Takes::f},
            {"gelu_tanh_short", 1, Takes::f},
            {"tanh_short", 1, Takes::f},
            {"sigmoid_short", 1, Takes::f},
            {"exp_short", 1, Takes::f},
            {"idiv", 2, Takes::i},
            {"bit_and", 2, Takes::i},
            {"bit_or", 2, Takes::i},
            {"bit_xor", 2, Takes::i},
            {"shl", 2, Takes::i},
            {"shr", 2, Takes::i},
            {"gcd", 2, Takes::i},
            {"to_f", 1, Takes::i},
            {"to_i", 1, Takes::f},
            {"bits_f", 1, Takes::i},
            {"bits_i", 1, Takes::f},
            {"turn_pairs", 1, Takes::f},
            {"neg_first", 1, Takes::f},
        };
        static_assert(std::size(kOps) == static_cast<size_t>(Op::count_));

        const Shape& shape(Op op) {
            return kOps[static_cast<int>(op)];
        }

        Kind result_kind(Op op, Kind operand) {
            switch (op) {
                case Op::eq:
                case Op::ne:
                case Op::lt:
                case Op::le:
                case Op::to_i:
                case Op::bits_i:
                    return Kind::i;
                case Op::to_f:
                case Op::bits_f:
                    return Kind::f;
                default:
                    return operand;
            }
        }

    }  // namespace

    const char* name(Op op) {
        return shape(op).name;
    }

    int arity(Op op) {
        return shape(op).arity;
    }

    Value Expr::add(Node n) {
        nodes_.push_back(n);
        return {this, static_cast<int>(nodes_.size()) - 1, n.kind};
    }

    Value Expr::input(DType dtype) {
        Node n{Op::input, is_float(dtype) ? Kind::f : Kind::i};
        n.a = inputs_++;
        return add(n);
    }

    Value Expr::index(int dim) {
        Node n{Op::index, Kind::i};
        n.a = dim;
        return add(n);
    }

    Value Expr::draw(RandomKind kind, const Draw& how) {
        const Op op = (
            kind == RandomKind::bits
                ? Op::draw_bits
                : kind == RandomKind::uniform
                    ? Op::draw_uniform
                    : Op::draw_normal
        );
        Node n{op, kind == RandomKind::bits ? Kind::i : Kind::f};
        n.a = static_cast<int>(draws_.size());
        draws_.push_back(how);
        return add(n);
    }

    Value Expr::scalar(double v, Kind kind) {
        if (
            kind == Kind::i &&
            !(
                v >= std::numeric_limits<int32_t>::min() &&
                v <= std::numeric_limits<int32_t>::max()
            )
        ) {
            char text[32];
            std::snprintf(text, sizeof text, "%.0f", v);
            throw Error(
                std::string("the integer ") + text +
                " does not fit: tt holds int64 as 32 bits (-2147483648 to 2147483647)"
            );
        }
        Node n{Op::input, kind, true};
        n.value = v;
        return add(n);
    }

    Value Expr::changing(const void* of, uint64_t pair, bool high) {
        const auto at = std::find(pairs_of_.begin(), pairs_of_.end(), of);
        Node n{Op::input, Kind::f, true};
        n.a = static_cast<int>(at - pairs_of_.begin());
        n.b = high;
        n.value = std::bit_cast<float>(static_cast<uint32_t>(high ? pair >> 32 : pair));
        if (at == pairs_of_.end()) {
            pairs_of_.push_back(of);
            pairs_.push_back(pair);
        }
        return add(n);
    }

    std::vector<Draw> Program::drawn() const {
        std::vector<Draw> all = draws;
        for (const uint64_t pair : pairs) {
            all.push_back({pair, 0});
        }
        return all;
    }

    bool Program::halves() const {
        return std::ranges::any_of(steps, [](const Step& s) {
            return s.op == Op::neg_first || (s.op == Op::input && s.b != 0);
        });
    }

    Value Expr::swapped(Value v) {
        std::map<int, Value> made;
        const std::function<Value(int)> of = [&](int id) -> Value {
            if (const auto found = made.find(id); found != made.end()) {
                return found->second;
            }
            const Node n = nodes_[id];
            Value out{this, id, n.kind};
            if (n.op == Op::input && !n.is_scalar) {
                Node other = n;
                other.b = n.b == 1 ? 0 : 1;
                const auto there = std::ranges::find_if(nodes_, [&](const Node& one) {
                    return (
                        one.op == Op::input && !one.is_scalar && one.a == n.a &&
                        std::max(one.b, 0) == other.b
                    );
                });
                out = there == nodes_.end()
                    ? add(other)
                    : Value{this, static_cast<int>(there - nodes_.begin()), n.kind};
            } else if (n.op == Op::neg_first) {
                out = apply(Op::neg, apply(Op::neg_first, of(n.a)));
            } else if (arity(n.op) > 0) {
                const Value b = n.b < 0 ? Value{} : of(n.b);
                out = apply(n.op, of(n.a), b, n.c < 0 ? Value{} : of(n.c));
            } else if (!n.is_scalar) {
                throw Error("turn_halves of a place or of a random number");
            }
            made[id] = out;
            return out;
        };
        return of(v.id);
    }

    std::vector<Value> Expr::continued(
        const Program& p,
        std::span<const Value> in,
        std::span<const Value> others,
        int64_t half,
        int last
    ) {
        std::array<Value, kMapRegisters> held;
        const auto operand = [&](uint8_t code, Kind kind) {
            return (
                code < kScalar ? held[code] : scalar(p.scalars[code - kScalar], kind)
            );
        };
        for (const Step& s : p.steps) {
            if (s.op == Op::input) {
                held[s.dst] = (
                    s.b == 0
                        ? in[s.a]
                        : others.empty()
                            ? swapped(in[s.a])
                            : others[s.a]
                );
            } else if (s.op == Op::index) {
                held[s.dst] = index(s.a);
            } else if (s.op >= Op::draw_bits && s.op <= Op::draw_normal) {
                const int kind = (
                    static_cast<int>(s.op) - static_cast<int>(Op::draw_bits)
                );
                held[s.dst] = draw(static_cast<RandomKind>(kind), p.draws[s.a]);
            } else {
                const Kind first = s.op == Op::where ? Kind::i : s.kind;
                const Value a = operand(s.a, first);
                if (s.op == Op::neg_first && !others.empty()) {
                    const auto end = static_cast<double>(half);
                    held[s.dst] = where(index(last) < end, -a, a);
                    continue;
                }
                const Value b = arity(s.op) > 1 ? operand(s.b, s.kind) : Value{};
                const Value c = arity(s.op) > 2 ? operand(s.c, s.kind) : Value{};
                held[s.dst] = apply(s.op, a, b, c);
            }
        }
        std::vector<Value> out;
        for (size_t k = 0; k < p.outputs.size(); ++k) {
            out.push_back(operand(p.outputs[k], p.output_kinds[k]));
        }
        return out;
    }

    Value Expr::apply(Op op, Value a, Value b, Value c) {
        const Shape& s = shape(op);
        const Kind operand = op == Op::where ? b.kind : a.kind;
        const bool fits = (
            op == Op::where
                ? a.kind == Kind::i && b.kind == c.kind
                : (s.arity < 2 || a.kind == b.kind) &&
                    (s.takes == Takes::any ||
                     (s.takes == Takes::f) == (operand == Kind::f))
        );
        if (!fits) {
            throw Error(std::string("map: ") + s.name + " of the wrong kinds");
        }
        Node n{op, result_kind(op, operand)};
        n.a = a.id;
        n.b = s.arity > 1 ? b.id : -1;
        n.c = s.arity > 2 ? c.id : -1;
        Value v = add(n);
        v.truth = (
            op == Op::eq || op == Op::ne || op == Op::lt || op == Op::le ||
            (
                (op == Op::bit_and || op == Op::bit_or || op == Op::bit_xor) &&
                a.truth && b.truth
            )
        );
        return v;
    }

    void Expr::output(Value v) {
        outputs_.push_back(v.id);
    }

    namespace {

        // The operations a device keeps a value of its own for, in a register no value
        // of the program is in.
        bool wants_spare(Op op) {
            switch (op) {
                case Op::draw_normal:
                case Op::pow:
                case Op::asinh:
                case Op::acosh:
                case Op::atanh:
                case Op::erf:
                case Op::erfc:
                case Op::erfinv:
                case Op::lgamma:
                case Op::digamma:
                case Op::gelu_short:
                case Op::gelu_grad_short:
                case Op::idiv:
                case Op::gcd:
                    return true;
                default:
                    return false;
            }
        }

    }  // namespace

    Program Expr::lower() const {
        const std::optional<Program> once = lowered(kMapRegisters, false);
        const bool tight = !once ||
            (once->registers == kMapRegisters &&
             std::ranges::any_of(once->steps, [](const Step& step) {
                 return wants_spare(step.op);
             }));
        if (!tight) {
            return *once;
        }
        if (std::optional<Program> again = lowered(kMapRegisters - 1, true)) {
            return *again;
        }
        if (once) {
            return *once;
        }
        if (std::optional<Program> again = lowered(kMapRegisters, true)) {
            return *again;
        }
        throw Error("map: more than 8 values are alive at once");
    }

    std::optional<Program> Expr::lowered(int registers, bool again) const {
        const int n = static_cast<int>(nodes_.size());
        auto check = [](bool ok, const char* what) {
            if (!ok) {
                throw Error(std::string("map: more than the limit of ") + what);
            }
        };
        check(inputs_ <= kMapInputs, "inputs");
        check(static_cast<int>(outputs_.size()) <= kMapOutputs, "outputs");

        // The step that reads each value last; -1: not needed.
        std::vector<int> last(n, -1);
        for (int id : outputs_) {
            last[id] = n;
        }
        auto leaf = [&](int id) {
            return arity(nodes_[id].op) == 0;
        };
        for (int id = n - 1; id >= 0; --id) {
            if (last[id] >= 0 && !leaf(id)) {
                for (int used : {nodes_[id].a, nodes_[id].b, nodes_[id].c}) {
                    if (used >= 0) {
                        last[used] = std::max(last[used], id);
                    }
                }
            }
        }

        Program p;
        p.inputs = inputs_;
        p.draws = draws_;
        p.pairs = pairs_;
        std::vector<int> where(n, -1);  // operand code of each value made so far
        std::array<bool, kMapRegisters> taken{};
        // The next step from `from` on that reads the value; n: an output alone.
        auto next = [&](int id, int from) {
            for (int k = from; k < n; ++k) {
                const Node& at = nodes_[k];
                if (
                    last[k] >= 0 && !leaf(k) && (at.a == id || at.b == id || at.c == id)
                ) {
                    return k;
                }
            }
            return n;
        };
        // With `again`: the input that is read latest from step `from` on leaves its
        // register and is read again there; one that step `held` reads stays.
        auto drop = [&](int from, int held) {
            int out = -1, latest = -1;
            for (int id = 0; id < n; ++id) {
                const Op op = nodes_[id].op;
                const bool stays = (
                    nodes_[id].is_scalar || (op != Op::input && op != Op::index) ||
                    where[id] < 0 || last[id] < from ||
                    (
                        held >= 0 &&
                        (
                            nodes_[held].a == id || nodes_[held].b == id ||
                            nodes_[held].c == id
                        )
                    )
                );
                if (!stays && next(id, from) > latest) {
                    latest = next(id, from);
                    out = id;
                }
            }
            if (out >= 0) {
                taken[where[out]] = false;
                where[out] = -1;
            }
            return out >= 0;
        };
        bool fits = true;
        auto take = [&](int from, int held) -> uint8_t {
            for (int turn = 0; turn < 2; ++turn) {
                for (int r = 0; r < registers; ++r) {
                    if (!taken[r]) {
                        taken[r] = true;
                        p.registers = std::max(p.registers, r + 1);
                        return static_cast<uint8_t>(r);
                    }
                }
                if (!again || from >= n || !drop(from, held)) {
                    break;
                }
            }
            fits = false;
            return 0;
        };
        auto operand = [&](int id, int reader) -> uint8_t {
            if (id < 0) {
                return 0;
            }
            if (where[id] < 0) {
                const Node& leaf_node = nodes_[id];
                if (leaf_node.is_scalar) {
                    check(p.scalars.size() < kMapScalars, "scalars");
                    const auto number = static_cast<uint8_t>(p.scalars.size());
                    where[id] = kScalar + number;
                    p.scalars.push_back(leaf_node.value);
                    if (leaf_node.a >= 0) {
                        const auto pair = static_cast<uint8_t>(leaf_node.a);
                        p.changing.push_back({number, pair, leaf_node.b != 0});
                    }
                } else {
                    const uint8_t r = take(reader, reader);
                    p.steps.push_back({
                        leaf_node.op,
                        leaf_node.kind,
                        r,
                        static_cast<uint8_t>(leaf_node.a),
                        static_cast<uint8_t>(leaf_node.b == 1)
                    });
                    where[id] = r;
                }
            }
            return static_cast<uint8_t>(where[id]);
        };
        for (int id = 0; id < n; ++id) {
            if (last[id] < 0 || leaf(id)) {
                continue;
            }
            const Node& node = nodes_[id];
            Step step{node.op, nodes_[node.op == Op::where ? node.b : node.a].kind};
            step.a = operand(node.a, id);
            step.b = operand(node.b, id);
            step.c = operand(node.c, id);
            for (int used : {node.a, node.b, node.c}) {
                if (used >= 0 && last[used] == id && where[used] < kScalar) {
                    taken[where[used]] = false;
                }
            }
            step.dst = take(id + 1, -1);
            if (!fits) {
                return std::nullopt;
            }
            where[id] = step.dst;
            p.steps.push_back(step);
        }
        for (int id : outputs_) {
            p.outputs.push_back(operand(id, n));
            p.output_kinds.push_back(nodes_[id].kind);
        }
        if (!fits) {
            return std::nullopt;
        }
        check(p.steps.size() <= kMapSteps, "steps");
        return p;
    }

}  // namespace knn

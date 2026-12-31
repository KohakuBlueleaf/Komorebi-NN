#include "bridge/joined.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>

#include "kernels/plan/map.hpp"

namespace knn {

    namespace {

        bool makes(const HeldMap& map, const Tensor& tensor) {
            return std::any_of(
                map.outputs.begin(), map.outputs.end(), [&](const Operand& out) {
                    return out.base.storage == tensor.storage;
                }
            );
        }

        bool reads(const HeldMap& map, const Tensor& tensor) {
            return std::any_of(
                map.inputs.begin(), map.inputs.end(), [&](const Operand& in) {
                    return in.base.storage == tensor.storage;
                }
            );
        }

        // Whether two operands are the same elements in the same order.
        bool same(const Operand& a, const Operand& b) {
            return (
                a.base.storage == b.base.storage && a.base.offset == b.base.offset &&
                a.base.dtype == b.base.dtype && a.shape == b.shape &&
                a.placement == b.placement && a.views == b.views
            );
        }

        // Whether two outputs have an element of the same place in the same page.
        bool alike(const Operand& a, const Operand& b) {
            return (
                a.shape == b.shape && a.placement == b.placement &&
                a.base.layout == b.base.layout && a.base.shape == b.base.shape &&
                a.views == b.views
            );
        }

        // The outputs of a program over `in`, as values of `e`.
        std::vector<Value> continued(Expr& e, const Program& p, std::span<Value> in) {
            std::array<Value, kMapRegisters> held;
            const auto operand = [&](uint8_t code, Kind kind) {
                return (
                    code < kScalar
                        ? held[code]
                        : e.scalar(p.scalars[code - kScalar], kind)
                );
            };
            for (const Step& s : p.steps) {
                if (s.op == Op::input) {
                    held[s.dst] = in[s.a];
                } else if (s.op == Op::index) {
                    held[s.dst] = e.index(s.a);
                } else if (s.op >= Op::draw_bits && s.op <= Op::draw_normal) {
                    const int kind = (
                        static_cast<int>(s.op) - static_cast<int>(Op::draw_bits)
                    );
                    held[s.dst] = e.draw(static_cast<RandomKind>(kind), p.draws[s.a]);
                } else {
                    const Kind first = s.op == Op::where ? Kind::i : s.kind;
                    const Value a = operand(s.a, first);
                    const Value b = arity(s.op) > 1 ? operand(s.b, s.kind) : Value{};
                    const Value c = arity(s.op) > 2 ? operand(s.c, s.kind) : Value{};
                    held[s.dst] = e.apply(s.op, a, b, c);
                }
            }
            std::vector<Value> out;
            for (size_t k = 0; k < p.outputs.size(); ++k) {
                out.push_back(operand(p.outputs[k], p.output_kinds[k]));
            }
            return out;
        }

        // Whether a core would need both overlays of rare steps, which no map can have.
        bool in_two_overlays(const Program& p) {
            bool rare = false, special = false;
            for (const Step& s : p.steps) {
                const bool leaf = s.op == Op::input || s.op == Op::index;
                const bool drawn = s.op >= Op::draw_bits && s.op <= Op::draw_normal;
                if (leaf || drawn) {
                    rare = rare || s.op == Op::draw_normal;
                    continue;
                }
                const auto op = static_cast<nn::plan::Op>(s.op);  // numbered alike
                const uint8_t code = nn::plan::code_of(op, s.kind == Kind::i);
                (nn::special_step(code) ? special : rare) |= nn::rare_step(code);
            }
            return rare && special;
        }

    }  // namespace

    std::optional<Joint> joined(
        std::span<const HeldMap> maps,
        const std::function<bool(const Tensor& output)>& wanted
    ) {
        // those whose results are wanted, or read by one that is needed
        std::vector<bool> needed(maps.size(), false);
        for (size_t k = maps.size(); k-- > 0;) {
            for (const Operand& out : maps[k].outputs) {
                needed[k] = needed[k] || wanted(out.base);
                for (size_t later = k + 1; later < maps.size(); ++later) {
                    needed[k] = (
                        needed[k] || (needed[later] && reads(maps[later], out.base))
                    );
                }
            }
        }
        Expr e;
        Joint made;
        std::map<const Storage*, Value> values;  // made by a map before
        std::vector<Value> given;                // of made.inputs
        std::vector<Value> results;
        for (size_t k = 0; k < maps.size(); ++k) {
            if (!needed[k]) {
                continue;
            }
            std::vector<Value> in;
            for (const Operand& from : maps[k].inputs) {
                const auto before = values.find(from.base.storage.get());
                if (before != values.end()) {
                    const Value v = before->second;
                    in.push_back(from.dtype() == DType::u8 && !v.truth ? v & 255 : v);
                    continue;
                }
                size_t at = 0;
                while (at < made.inputs.size() && !same(made.inputs[at], from)) {
                    ++at;
                }
                if (at == made.inputs.size()) {
                    made.inputs.push_back(from);
                    given.push_back(e.input(from.dtype()));
                }
                in.push_back(given[at]);
            }
            const std::vector<Value> out = continued(e, maps[k].program, in);
            for (size_t i = 0; i < out.size(); ++i) {
                const Operand& to = maps[k].outputs[i];
                values.insert_or_assign(to.base.storage.get(), out[i]);
                if (wanted(to.base)) {
                    e.output(out[i]);
                    made.outputs.push_back(to);
                }
            }
        }
        // a planner takes a register for a step's own use, a fold two for its sums
        const bool folds = maps.back().fold.has_value();
        const int registers = (
            kMapRegisters - (maps.size() > 1 ? 1 : 0) - (folds ? 2 : 0)
        );
        try {
            made.program = e.lower();
        } catch (const Error&) {  // more than a program holds
            return std::nullopt;
        }
        if (made.program.registers > registers || in_two_overlays(made.program)) {
            return std::nullopt;
        }
        if (folds) {
            made.fold = maps.back().fold;
            const std::vector<Step>& steps = made.program.steps;
            const bool placed = std::any_of(
                steps.begin(), steps.end(), [](const Step& step) {
                    return step.op == Op::index;
                }
            );
            if (placed || made.inputs.empty() || !made.program.draws.empty()) {
                return std::nullopt;
            }
        }
        return made;
    }

    // ---- what is held ----

    size_t HeldMaps::maker(const Tensor& tensor) const {
        size_t k = 0;
        while (
            k < held_.size() &&
            std::none_of(
                held_[k].begin(),
                held_[k].end(),
                [&](const HeldMap& map) {
                    return makes(map, tensor);
                }
            )
        ) {
            ++k;
        }
        return k;
    }

    HeldMaps::Group HeldMaps::taken(size_t k) {
        Group group = std::move(held_[k]);
        held_.erase(held_.begin() + static_cast<std::ptrdiff_t>(k));
        return group;
    }

    void HeldMaps::hold(HeldMap map) {
        Group group;
        for (const Operand& in : map.inputs) {
            const size_t k = maker(in.base);
            if (k == held_.size()) {
                continue;
            }
            // read as it is made, wherever it is, for a result of the same places
            bool joins = true;
            for (const HeldMap& before : held_[k]) {
                for (const Operand& out : before.outputs) {
                    // a sum has other places than what it is of
                    joins = (
                        joins &&
                        (
                            before.fold
                                ? !reads(map, out.base)
                                : map.fold || alike(out, map.outputs[0])
                        )
                    );
                    for (const Operand& other : map.inputs) {
                        const bool of_it = other.base.storage == out.base.storage;
                        joins = joins && (!of_it || same(out, other));
                    }
                }
            }
            if (joins && !map.fold) {
                Group longer = group;
                longer.insert(longer.end(), held_[k].begin(), held_[k].end());
                longer.push_back(map);
                const auto last = [&](const Tensor& out) {
                    return makes(map, out);
                };
                joins = joined(longer, last).has_value();
            }
            Group before = taken(k);
            if (joins) {
                group.insert(
                    group.end(),
                    std::make_move_iterator(before.begin()),
                    std::make_move_iterator(before.end())
                );
            } else {
                give(std::move(before));
            }
        }
        group.push_back(std::move(map));
        held_.push_back(std::move(group));
        if (held_.size() > kMostHeld) {
            give(taken(0));
        }
    }

    void HeldMaps::give(Group group) {
        // The results that somebody but the group holds: they are read later.
        std::map<const Storage*, long> here;
        for (const HeldMap& map : group) {
            for (const auto* side : {&map.inputs, &map.outputs}) {
                for (const Operand& one : *side) {
                    ++here[one.base.storage.get()];
                }
            }
        }
        std::set<const Storage*> held;
        for (const HeldMap& map : group) {
            for (const Operand& out : map.outputs) {
                if (out.base.storage.use_count() > here[out.base.storage.get()]) {
                    held.insert(out.base.storage.get());
                }
            }
        }
        // The fold that alone needs a map, or none.
        const size_t none = group.size();
        std::vector<size_t> fold(group.size(), none);
        for (size_t k = group.size(); k-- > 0;) {
            if (group[k].fold) {
                fold[k] = k;
                continue;
            }
            std::set<size_t> of;
            for (const Operand& out : group[k].outputs) {
                if (held.contains(out.base.storage.get())) {
                    of.insert(none);
                }
                for (size_t later = k + 1; later < group.size(); ++later) {
                    if (reads(group[later], out.base)) {
                        of.insert(fold[later]);
                    }
                }
            }
            fold[k] = of.size() == 1 ? *of.begin() : none;
        }
        Group line;  // what no fold has to itself, then each fold with what it has
        std::vector<size_t> ends;
        for (size_t part = 0; part <= group.size(); ++part) {
            const size_t of = part == 0 ? none : part - 1, from = line.size();
            for (size_t k = 0; k < group.size(); ++k) {
                if (fold[k] == of) {
                    line.push_back(group[k]);
                }
            }
            if (line.size() != from) {
                ends.push_back(line.size());
            }
        }
        size_t from = 0;
        for (const size_t end : ends) {
            while (from < end) {
                size_t to = end;
                std::optional<Joint> made;
                for (; to > from && !made; --to) {
                    const std::span<const HeldMap> part(&line[from], to - from);
                    made = joined(part, [&](const Tensor& out) {
                        return held.contains(out.storage.get()) ||
                            std::any_of(
                                line.begin() + static_cast<std::ptrdiff_t>(to),
                                line.end(),
                                [&](const HeldMap& later) {
                                    return reads(later, out);
                                }
                            );
                    });
                }
                if (!made) {
                    throw Error("a map that was held is more than a program holds");
                }
                ++to;
                std::string op;
                std::vector<int> nodes;
                for (size_t k = from; k < to; ++k) {
                    op += (op.empty() ? "" : "+") + line[k].op;
                    nodes.push_back(line[k].node);
                }
                if (!made->outputs.empty()) {
                    give_(*made, op, nodes);
                }
                from = to;
            }
        }
    }

    void HeldMaps::give_maker(const Tensor& tensor) {
        if (const size_t k = maker(tensor); k != held_.size()) {
            give(taken(k));
        }
    }

    void HeldMaps::give_readers(const Tensor& tensor) {
        for (size_t k = 0; k < held_.size();) {
            const Group& group = held_[k];
            if (std::any_of(group.begin(), group.end(), [&](const HeldMap& map) {
                return reads(map, tensor);
            })) {
                give(taken(k));
                k = 0;
            } else {
                ++k;
            }
        }
    }

    void HeldMaps::give_all() {
        while (!held_.empty()) {
            give(taken(0));
        }
    }

}  // namespace knn

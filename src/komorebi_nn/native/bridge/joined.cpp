#include "bridge/joined.hpp"

#include <algorithm>
#include <array>
#include <map>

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
        try {
            made.program = e.lower();
        } catch (const Error&) {  // more than a program holds
            return std::nullopt;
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
                    joins = joins && alike(out, map.outputs[0]);
                    for (const Operand& other : map.inputs) {
                        const bool of_it = other.base.storage == out.base.storage;
                        joins = joins && (!of_it || same(out, other));
                    }
                }
            }
            if (joins) {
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
        // Whether somebody but the group holds a result: it is read later.
        std::map<const Storage*, long> here;
        for (const HeldMap& map : group) {
            for (const auto* side : {&map.inputs, &map.outputs}) {
                for (const Operand& one : *side) {
                    ++here[one.base.storage.get()];
                }
            }
        }
        size_t from = 0;
        while (from < group.size()) {
            size_t to = group.size();
            std::optional<Joint> made;
            for (; to > from && !made; --to) {
                const std::span<const HeldMap> part(&group[from], to - from);
                made = joined(part, [&](const Tensor& out) {
                    return out.storage.use_count() > here[out.storage.get()] ||
                        std::any_of(
                            group.begin() + to,
                            group.end(),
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
                op += (op.empty() ? "" : "+") + group[k].op;
                nodes.push_back(group[k].node);
            }
            if (!made->outputs.empty()) {
                give_(*made, op, nodes);
            }
            from = to;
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

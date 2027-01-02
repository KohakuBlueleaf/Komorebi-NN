#include "bridge/joined.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <set>
#include <utility>

#include "bridge/placing.hpp"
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

        // Whether two outputs have an element of the same place in the same page.
        bool alike(const Operand& a, const Operand& b) {
            return (
                a.shape == b.shape && a.placement == b.placement &&
                a.base.layout == b.base.layout && a.base.shape == b.base.shape &&
                a.views == b.views
            );
        }

        // Adds a call to those that are made as one.
        void add(Whose& whose, const auto& call) {
            whose.op += (whose.op.empty() ? "" : "+") + call.op;
            whose.nodes.push_back(call.node);
            if constexpr (requires { call.also; }) {
                whose.nodes.insert(
                    whose.nodes.end(), call.also.begin(), call.also.end()
                );
            }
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

    bool same(const Operand& a, const Operand& b) {
        return (
            a.base.storage == b.base.storage && a.base.offset == b.base.offset &&
            a.base.dtype == b.base.dtype && a.shape == b.shape &&
            a.placement == b.placement && a.views == b.views
        );
    }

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
            std::vector<Value> out;
            try {
                out = e.continued(maps[k].program, in);
            } catch (const Error&) {  // turned halves of places
                return std::nullopt;
            }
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
            if (
                placed || made.inputs.empty() || !made.program.draws.empty() ||
                made.program.halves()
            ) {
                return std::nullopt;
            }
        }
        if (maps.size() > 1 && made.program.halves()) {  // one alone is as it is
            std::vector<DType> dtypes;
            for (const auto* const all : {&made.inputs, &made.outputs}) {
                for (const Operand& one : *all) {
                    dtypes.push_back(one.dtype());
                }
            }
            const int64_t width = maps.back().outputs[0].shape.back();
            if (!halves_together(dtypes, width)) {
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

    bool HeldMaps::may_end(const HeldMap& map) const {
        const bool full = std::ranges::any_of(map.program.steps, [](const Step& step) {
            return step.op >= Op::sqrt && step.op <= Op::round;
        });
        return !full && !map.fold && map.outputs.size() == 1 &&
            std::ranges::all_of(map.inputs, [&](const Operand& in) {
                return product_of(in.base) != products_.size() || has_maker(in.base);
            });
    }

    void HeldMaps::hold(HeldMap map) {
        if (!may_end(map)) {  // the products it reads need not wait
            for (const Operand& in : map.inputs) {
                if (const size_t k = product_of(in.base); k != products_.size()) {
                    give_product(k);
                }
            }
        }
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

    void HeldMaps::hold(HeldProduct product) {
        products_.push_back(std::move(product));
        if (products_.size() > kMostHeld) {
            give_product(0);
        }
    }

    size_t HeldMaps::product_of(const Tensor& tensor) const {
        size_t k = 0;
        while (k < products_.size() && products_[k].out.storage != tensor.storage) {
            ++k;
        }
        return k;
    }

    void HeldMaps::give_product(size_t k) {
        const HeldProduct product = std::move(products_[k]);
        products_.erase(products_.begin() + static_cast<std::ptrdiff_t>(k));
        Whose whose;
        add(whose, product);

        struct Making {
            const Storage*& now;
            const Storage* const before;

            ~Making() {
                now = before;
            }
        };

        const Making making{making_, std::exchange(making_, product.out.storage.get())};
        give_product_(product, whose);
    }

    void HeldMaps::give_products(Group& group, const std::set<const Storage*>& held) {
        const auto is_held = [&](const Tensor& tensor) {
            return held.contains(tensor.storage.get());
        };
        // The longest formula of products alone first: its last map is the latest.
        for (size_t last = group.size(); last-- > 0 && !products_.empty();) {
            std::vector<bool> of(group.size(), false);  // the maps that it is made of
            std::vector<size_t> products;
            bool whole = !group[last].fold && group[last].outputs.size() == 1;
            of[last] = true;
            for (size_t k = last + 1; k-- > 0 && whole;) {
                if (!of[k]) {
                    continue;
                }
                for (const Operand& in : group[k].inputs) {
                    const size_t product = product_of(in.base);
                    size_t maker = 0;
                    while (maker < k && !makes(group[maker], in.base)) {
                        ++maker;
                    }
                    if (maker < k) {
                        of[maker] = true;
                    } else if (product == products_.size()) {
                        whole = false;
                    } else if (std::ranges::count(products, product) == 0) {
                        products.push_back(product);
                    }
                }
            }
            // What stands between is read by these maps alone.
            const auto between = [&](const Tensor& tensor) {
                bool alone = !is_held(tensor);
                for (size_t k = 0; k < group.size(); ++k) {
                    alone = alone && (of[k] || !reads(group[k], tensor));
                }
                return alone;
            };
            for (size_t k = 0; k < last && whole; ++k) {
                for (const Operand& out : group[k].outputs) {
                    whole = whole && (!of[k] || between(out.base));
                }
            }
            std::vector<const HeldProduct*> sums;
            for (const size_t k : products) {
                whole = whole && between(products_[k].out);
                sums.push_back(&products_[k]);
            }
            if (!whole || sums.empty() || sums.size() > 2) {
                continue;
            }
            Group some;
            Whose whose;
            for (const HeldProduct* const product : sums) {
                add(whose, *product);
            }
            for (size_t k = 0; k <= last; ++k) {
                if (of[k]) {
                    some.push_back(group[k]);
                    add(whose, group[k]);
                }
            }
            const auto made = joined(some, [&](const Tensor& out) {
                return makes(group[last], out);
            });
            if (!made || !give_ended_(sums, *made, whose)) {
                continue;
            }
            std::ranges::sort(products, std::greater<>());
            for (const size_t k : products) {
                products_.erase(products_.begin() + static_cast<std::ptrdiff_t>(k));
            }
            for (size_t k = last + 1; k-- > 0;) {
                if (of[k]) {
                    group.erase(group.begin() + static_cast<std::ptrdiff_t>(k));
                }
            }
            last = group.size();
        }
        for (size_t k = 0; k < products_.size();) {
            const bool read = std::ranges::any_of(group, [&](const HeldMap& map) {
                return reads(map, products_[k].out);
            });
            if (read) {
                give_product(k);
                k = 0;
            } else {
                ++k;
            }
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
        const auto others = [&](const Tensor& out, long own) {
            if (out.storage.use_count() > here[out.storage.get()] + own) {
                held.insert(out.storage.get());
            }
        };
        for (const HeldMap& map : group) {
            for (const Operand& out : map.outputs) {
                others(out.base, 0);
            }
        }
        for (const HeldProduct& product : products_) {
            others(product.out, 1);
        }
        give_products(group, held);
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
                Whose whose;
                for (size_t k = from; k < to; ++k) {
                    add(whose, line[k]);
                }
                if (!made->outputs.empty()) {
                    give_(*made, whose);
                }
                from = to;
            }
        }
    }

    void HeldMaps::give_maker(const Tensor& tensor) {
        if (const size_t k = maker(tensor); k != held_.size()) {
            give(taken(k));
        }
        if (const size_t k = product_of(tensor); k != products_.size()) {
            give_product(k);
        }
    }

    void HeldMaps::give_readers(const Tensor& tensor) {
        if (tensor.storage.get() == making_) {
            return;
        }
        const auto of = [&](const Operand& in) {
            return in && in.base.storage == tensor.storage;
        };
        for (size_t k = 0; k < products_.size();) {
            const HeldProduct& one = products_[k];
            if (of(one.a) || of(one.b) || of(one.bias)) {
                give_product(k);
                k = 0;
            } else {
                ++k;
            }
        }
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
        while (!products_.empty()) {
            give_product(0);
        }
    }

}  // namespace knn

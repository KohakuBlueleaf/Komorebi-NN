// Plans a reduction: which pages a program's values are made in, and how many cores
// take part (reduce/fold_abi.h).
#pragma once

#include "reduce_tiles.hpp"
#include "space.hpp"

namespace nn::plan {

    // A program written step by step with its registers.
    struct Steps {
        Program program;
        std::vector<View> inputs;

        void read(uint8_t dst, const View& input) {
            const uint8_t number = inputs.size();
            inputs.push_back(input);
            program.steps.push_back({Op::input, false, dst, number});
        }

        void step(Op op, uint8_t dst, uint8_t a, uint8_t b = 0) {
            program.steps.push_back({op, false, dst, a, b});
        }

        uint8_t scalar(double value) {
            program.scalars.push_back(value);
            return kScalarBit | (program.scalars.size() - 1);
        }

        // dst = dst op input, by way of the register `by`.
        void with(Op op, uint8_t dst, const View* input, uint8_t by) {
            if (input != nullptr) {
                read(by, *input);
                step(op, dst, dst, by);
            }
        }

        const Program& give(uint8_t output) {
            program.outputs = {output};
            program.integer = {false};
            return program;
        }
    };

    // The space whose pages are the quickest to read.
    inline Space space_of(
        const Axes& axes,
        const std::vector<View>& inputs,
        int64_t cores,
        bool places,
        bool variance
    ) {
        std::vector<Space> spaces = {as_lanes(axes), as_rows(axes), as_runs(axes)};
        for (const View& input : inputs) {
            if (input.store.tiles) {
                spaces.push_back(as_tiles(axes));
                break;
            }
        }
        if (!places) {
            const Store* tiles = nullptr;
            for (const View& input : inputs) {
                if (input.store.tiles && in_order(input)) {
                    tiles = &input.store;
                }
            }
            for (const Store* store : {static_cast<const Store*>(nullptr), tiles}) {
                const Space period = as_period(axes, store);
                if (period.groups != 0) {
                    spaces.push_back(period);
                }
            }
        }
        Space* best = nullptr;
        for (Space& space : spaces) {
            if (!periodic(space.shape)) {
                space.pages = 0;
                for (const FoldZone& zone : space.zones) {
                    space.pages += zone.pages;
                }
            }
            std::vector<PageCost> costs;
            double bytes = 0;
            for (const View& input : inputs) {
                costs.push_back(cost_of(spread(input, axes.sizes), space.place));
                const bool shared = costs.back().each < 1;  // one page serves many
                bytes += shared ? 0 : kPageItems << item_shift(input.store.type);
                if (input.store.type == kU8) {  // half a page's bytes, twice its time
                    costs.back().each *= 2;
                }
            }
            share(space, costs, bytes, variance, cores);
            if (best == nullptr || space.cost < best->cost) {
                best = &space;
            }
        }
        return *best;
    }

    // Whether a reduction's own program holds it: basic steps, two registers left.
    inline bool folds(const Program& program) {
        return std::all_of(
            program.steps.begin(), program.steps.end(), [](const Step& step) {
                const uint8_t code = code_of(step.op, step.integer);
                const bool holds = step.op == Op::input || basic_step(code);
                return step.dst < kMapRegisters - 2 && holds;
            }
        );
    }

    // What plan_reduce reduces, its outputs of the kept dimensions alone.
    struct Reduced {
        uint32_t dims;
        std::vector<int64_t> sizes;
        std::vector<View> inputs, outputs;
    };

    // The same with other dimensions: groups[i] are those that dimension i is made of,
    // each going on where the one after it ends.
    inline Reduced regrouped(
        const Reduced& from, const std::vector<std::vector<size_t>>& groups
    ) {
        const Axes axes(from.sizes, from.dims);
        Reduced to = from;
        const auto clear = [](View& view) {
            view.sizes.clear();
            view.strides.clear();
        };
        to.dims = 0;
        to.sizes.clear();
        std::for_each(to.inputs.begin(), to.inputs.end(), clear);
        std::for_each(to.outputs.begin(), to.outputs.end(), clear);
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto one = [](
                View& made, const View& view, int64_t size, size_t dim
            ) {
                made.sizes.push_back(size);
                made.strides.push_back(view.strides[dim]);
            };
            const size_t last = groups[i].back();
            int64_t size = 1;
            for (const size_t dim : groups[i]) {
                size *= from.sizes[dim];
            }
            to.sizes.push_back(size);
            for (size_t k = 0; k < from.inputs.size(); ++k) {
                const View& input = from.inputs[k];
                const bool alone = groups[i].size() == 1;
                one(to.inputs[k], input, alone ? input.sizes[last] : size, last);
            }
            if (axes.reduced[last]) {
                to.dims |= 1u << i;
                continue;
            }
            const auto begin = axes.reduced.begin();
            const size_t kept = std::count(begin, begin + last, false);
            for (size_t k = 0; k < from.outputs.size(); ++k) {
                one(to.outputs[k], from.outputs[k], size, kept);
            }
        }
        return to;
    }

    // The dimensions as the storage of a tiled input has them, where that is otherwise:
    // the outermost first, those of its height one and those of its width one. An
    // image's channels lie last, its rows and columns are the height.
    inline std::optional<Reduced> as_stored(const Reduced& call) {
        const View& input = call.inputs.at(0);
        const std::vector<int64_t>& sizes = call.sizes;
        if (!input.store.tiles || input.sizes != sizes) {
            return std::nullopt;
        }
        const Axes axes(sizes, call.dims);
        std::vector<size_t> order;
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i] != 1) {
                if (input.strides[i] <= 0) {
                    return std::nullopt;
                }
                order.push_back(i);
            }
        }
        std::vector<size_t> sorted = order;
        std::stable_sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
            return input.strides[a] > input.strides[b];
        });
        // whether dimension a goes on where b ends, for all that is read and written
        const auto goes_on = [&](size_t a, size_t b) {
            const auto in = [&](const View& view, size_t a, size_t b, int64_t size) {
                return view.strides[a] == view.strides[b] * size;
            };
            const auto begin = axes.reduced.begin();
            const size_t to_a = std::count(begin, begin + a, false);
            const size_t to_b = std::count(begin, begin + b, false);
            bool on = axes.reduced[a] == axes.reduced[b];
            for (const View& view : call.inputs) {
                on = on && view.sizes == sizes && in(view, a, b, sizes[b]);
            }
            for (const View& view : call.outputs) {
                on = on && (axes.reduced[a] || in(view, to_a, to_b, sizes[b]));
            }
            return on;
        };
        std::vector<std::vector<size_t>> groups;  // the innermost first
        size_t left = sorted.size();
        bool merged = false;
        for (const int64_t side : {input.store.width(), input.store.height()}) {
            if (side == 1 || left == 0) {
                break;
            }
            std::vector<size_t> group{sorted[--left]};
            int64_t size = sizes[group[0]];
            while (size < side && left > 0 && goes_on(sorted[left - 1], group[0])) {
                size *= sizes[sorted[--left]];
                group.insert(group.begin(), sorted[left]);
            }
            if (size != side && group.size() > 1) {  // it is no side of the storage
                left += group.size() - 1;
                group = {group.back()};
            }
            merged = merged || group.size() > 1;
            groups.push_back(group);
        }
        if (sorted == order && !merged) {
            return std::nullopt;
        }
        while (left > 0) {
            groups.push_back({sorted[--left]});
        }
        std::reverse(groups.begin(), groups.end());
        return regrouped(call, groups);
    }

    // Reduces program(inputs), of `sizes`, to outputs[0]; outputs[1], if given, takes
    // max's and min's places (i32), or a var's mean. Reduced sizes are 1 or left out.
    inline void plan_reduce(
        const Reduction& how,
        const Program& program,
        const std::vector<View>& inputs,
        const std::vector<int64_t>& sizes,
        std::vector<View> outputs,
        const Card& card,
        std::vector<Command>& commands
    ) {
        const Axes axes(sizes, how.dims);
        if (axes.out == 0 || axes.in == 0) {
            if (axes.out != 0) {
                throw std::invalid_argument(
                    "a reduction over no elements: fill the output with the "
                    "operation's neutral value"
                );
            }
            return;
        }
        for (const Step& step : program.steps) {
            if (step.op != Op::input && step.op <= Op::draw_normal) {
                throw std::invalid_argument(
                    "a reduced program has no index and no draw: give them as an input"
                );
            }
        }
        if (axes.in > INT32_MAX) {
            throw std::invalid_argument(
                "a reduction of 2^31 elements or more to one. Reduce one dimension first"
            );
        }
        for (View& output : outputs) {
            output = without(output, axes);
        }
        const bool integer = program.integer.at(0);
        const bool place = how.op == ReduceOp::argmax || how.op == ReduceOp::argmin;
        const bool places = place || (outputs.size() > 1 && how.op != ReduceOp::var);
        const double count = how.count != 0 ? how.count : double(axes.in);
        // one of the heads that share a tile row: its tiles are brought together first
        const View& input = inputs.at(0);
        const size_t rank = sizes.size();
        if (
            inputs.size() == 1 && input.store.tiles && how.dims == 1u << (rank - 1) &&
            input.sizes == sizes && sizes.back() < input.store.width()
        ) {
            Store store{0, input.store.type, true, sizes};
            store.address = scratch_of(store, card);
            const View heads = View::whole(store);
            if (jumped(input, heads)) {
                plan_move(sizes, input, heads, card, commands);
                plan_reduce(how, program, {heads}, sizes, outputs, card, commands);
                return;
            }
        }
        if (!places) {  // which are numbered as the call has the dimensions
            if (const auto call = as_stored({how.dims, sizes, inputs, outputs})) {
                Reduction as = how;
                as.dims = call->dims;
                as.count = count;
                plan_reduce(
                    as,
                    program,
                    call->inputs,
                    call->sizes,
                    call->outputs,
                    card,
                    commands
                );
                return;
            }
        }
        if (!folds(program)) {
            // its values first, unrounded, as a tensor
            const bool tiles = std::any_of(
                inputs.begin(), inputs.end(), [](const View& input) {
                    return input.store.tiles;
                }
            );
            Store store{0, integer ? kI32 : kFp32, tiles, sizes};
            store.address = scratch_of(store, card);
            const View values = View::whole(store);
            plan_map(program, inputs, {values}, {}, card, commands);
            Program one;
            one.steps = {{Op::input, integer, 0, 0}};
            one.outputs = {0};
            one.integer = {integer};
            plan_reduce(how, one, {values}, sizes, outputs, card, commands);
            return;
        }
        const auto is = [&](ReduceOp op) {
            return how.op == op;
        };
        const auto floats = [](const View& view) {
            return view.store.type == kBf16 || view.store.type == kFp32;
        };
        if (
            program.steps.size() == 1 && !integer && outputs.size() == 1 &&
            (
                is(ReduceOp::sum) || is(ReduceOp::mean) || is(ReduceOp::max) ||
                is(ReduceOp::min)
            ) &&
            floats(inputs.at(0)) && floats(outputs[0]) &&
            plan_tiles(
                axes,
                is(ReduceOp::max) || is(ReduceOp::min),
                is(ReduceOp::mean)
                    ? 1 / count
                    : is(ReduceOp::min)
                        ? -1
                        : 1,
                spread(inputs[0], sizes),
                outputs[0],
                card,
                commands
            )
        ) {
            return;
        }
        Space space = space_of(axes, inputs, card.cores, places, is(ReduceOp::var));
        std::vector<uint8_t> in_types;
        for (const View& input : inputs) {
            in_types.push_back(input.store.type);
        }
        const uint8_t wide_type = integer ? kI32 : kFp32;
        Lowering lowered(program, space.place.store, {}, {}, in_types, {wide_type});
        if (lowered.registers > kMapRegisters - 2) {
            throw std::invalid_argument(
                "a reduced program has six registers, two gather its values: split it"
            );
        }
        FoldHead head{};
        head.value = lowered.from[0];
        double scale = 1;
        switch (how.op) {
            case ReduceOp::sum:
                head.op = integer ? kFoldAddI : kFoldAdd;
                break;
            case ReduceOp::mean:
                head.op = kFoldAdd;
                scale = 1 / count;
                break;
            case ReduceOp::prod:
                head.op = integer ? kFoldMulI : kFoldMul;
                break;
            case ReduceOp::var:
                head.op = kFoldSpread;
                scale = (
                    count > how.correction
                        ? 1 / (count - how.correction)
                        : double(INFINITY)
                );
                break;
            default: {
                const bool least = (
                    how.op == ReduceOp::min || how.op == ReduceOp::argmin
                );
                head.op = place || outputs.size() > 1 ? kFoldPlace : kFoldMost;
                head.key = (integer ? kPlain : kFloatMost) + least;
                if (head.key == kPlainLeast) {
                    lowered.steps.push_back({kNotI, head.value, head.value, 0, 0});
                }
            }
        }
        const float scaled = static_cast<float>(scale);
        std::memcpy(&head.scale, &scaled, 4);
        head.shape = space.shape;
        head.zones = space.zones.size();
        head.kept = space.kept.size();
        head.reduced = space.reduced.size();
        head.groups = space.groups;
        head.pages = space.pages;
        head.line_place = space.line_place;
        head.lane_place = space.lane_place;
        head.row_place = space.row_place;
        head.column_place = space.column_place;
        head.bundle = space.bundle;
        head.values = space.values;
        head.whole = space.whole;
        head.lines = (
            space.width == 0 && !space.result.store.tiles
                ? parts_of(axes.out, 32)
                : parts_of(space.groups, space.bundle) * parts_of(space.values, 32)
        );
        const uint32_t cores = space.cores;
        if (uint64_t(space.groups * space.pages) * cores > UINT32_MAX) {
            throw std::invalid_argument(
                "a reduction of more than 2^32 pages: split the tensor"
            );
        }

        const View lines = lines_of(axes, space);

        // the results' storages, and what is moved where it belongs after
        std::vector<MapOutput> results;
        std::vector<std::pair<View, View>> after;
        for (size_t k = 0; k < outputs.size(); ++k) {
            const View& output = outputs[k];
            View result = lines;
            result.store.type = output.store.type;
            const uint8_t kind = place || k == 1 ? kSecond : kValue;
            int64_t page = home_of(output, space, lines, head.homes[k]);
            if (head.homes[k].to == kTileColumns && space.values > 32) {
                page = -1;  // a page for each line: more than a batch has room for
            }
            if (page < 0) {
                head.homes[k] = {kLines, 1, 1};
                result.store.address = scratch_of(result.store, card);
                after.push_back({result, output});
            }
            results.push_back({
                page < 0 ? result.store.address : output.store.address,
                static_cast<uint32_t>(std::max<int64_t>(page, 0)),
                output.store.type,
                kind,
                0
            });
        }
        const size_t fixed = (
            sizeof(MapHead) + results.size() * sizeof(MapOutput) +
            lowered.scalars.size() * 4 + lowered.steps.size() * sizeof(MapStep) + 3 +
            sizeof(FoldHead) + space.zones.size() * sizeof(FoldZone) +
            (space.kept.size() + space.reduced.size()) * sizeof(FoldLoop) +
            sizeof(FoldPeriod)
        );
        Feed feed(sizes, inputs, space.place, fixed, card, commands);
        Command command;
        uint32_t bytes = 0;
        for (const MapOutput& write : results) {
            bytes += kPageItems << item_shift(write.type);
        }
        // of a page less than a line of results comes, but where a line takes a page
        const bool few = (
            space.shape != kEach && !periodic(space.shape) &&
            head.homes[0].to != kTileColumns && head.homes[1].to != kTileColumns
        );
        append_program(
            command,
            space.place.store,
            feed,
            results,
            lowered,
            kFoldBatchBytes,
            few ? results.size() * kFoldLine : bytes,
            0,
            few ? kFoldLine : 0
        );
        command.block.resize((command.block.size() + 3) / 4 * 4);
        append(command.block, &head, 1);
        append(command.block, space.zones.data(), space.zones.size());
        append(command.block, space.kept.data(), space.kept.size());
        append(command.block, space.reduced.data(), space.reduced.size());
        if (periodic(space.shape)) {
            append(command.block, &space.period, 1);
        }
        command.kernel = Kernel::reduce;
        command.cores = cores;
        // a core writes into the memory of those it shares a bundle with
        const FoldShares shares(head, cores);
        for (uint32_t rank = 1; rank < cores; ++rank) {
            command.exclusive |= shares.first(rank) % shares.each != 0;
        }
        command.anywhere = !command.exclusive;
        commands.push_back(std::move(command));
        for (const auto& [result, output] : after) {
            plan_move(output.sizes, result, output, card, commands);
        }
    }

    // Whether a view has every element of its storage once, in some order.
    inline bool covers(const View& view) {
        std::vector<std::pair<int64_t, int64_t>> steps;
        for (size_t i = 0; i < view.sizes.size(); ++i) {
            if (view.sizes[i] != 1) {
                steps.push_back({view.strides[i], view.sizes[i]});
            }
        }
        std::sort(steps.begin(), steps.end());
        int64_t step = 1;
        for (const auto& [stride, size] : steps) {
            if (stride != step) {
                return false;
            }
            step *= size;
        }
        return view.offset == 0 && step == view.store.count();
    }

    // What is gathered of each element of a tensor: its square, its size, or the
    // largest size.
    enum class NormTerm : uint8_t { square, size, largest };

    constexpr size_t kMostTensors = 72;  // a command's block has room for

    // Element k of `out`, dense: the term of all elements of inputs[k], none empty and
    // all of one type.
    inline void plan_tensors(
        NormTerm term,
        const std::vector<View>& inputs,
        const View& out,
        const Card& card,
        std::vector<Command>& commands
    ) {
        Command command;
        std::vector<FoldTensor> tensors;
        uint32_t pages = 0;
        for (const View& input : inputs) {
            Store store = input.store;
            const int64_t height = store.height(), width = store.width();
            // a matrix whose edges the table cannot say is laid out anew, dense
            const bool far = (
                store.tiles && (width % 32 || height % 32) &&
                (width > 2047 * 32 || height > 2047 * 32)
            );
            if (!covers(input) || far) {
                store = {0, input.store.type, false, input.sizes};
                store.address = scratch_of(store, card);
                plan_move(input.sizes, input, View::whole(store), card, commands);
            }
            FoldTensor tensor{};
            tensor.address = store.address;
            tensor.start = pages;
            if (!store.tiles) {
                tensor.high = (store.count() - 1) % kPageItems;
            } else {
                const bool whole = width % 32 == 0 && height % 32 == 0;
                tensor.wide = whole ? 1 : parts_of(width, 32);
                tensor.high = whole ? 1 : parts_of(height, 32);
                tensor.lines = (height - 1) % 32;
                tensor.lanes = (width - 1) % 32;
            }
            tensors.push_back(tensor);
            command.reads.push_back(store.address);
            pages += pages_of(store);
        }
        tensors.push_back({0, pages, 0, 0, 0, 0});

        const uint8_t type = inputs.at(0).store.type;
        const Store place{
            tensors[0].address, type, false, {int64_t(pages), int64_t(kPageItems)}
        };
        Steps steps;
        steps.read(0, View::whole(place));
        steps.step(term == NormTerm::square ? Op::mul : Op::abs, 0, 0, 0);
        const Program program = steps.give(0);
        const Lowering lowered(program, place, {}, {}, {type}, {kFp32});
        FoldHead head{};
        head.op = term == NormTerm::largest ? kFoldMost : kFoldAdd;
        head.key = term == NormTerm::largest ? kFloatMost : kPlain;
        head.shape = kTensors;
        head.value = lowered.from[0];
        head.groups = inputs.size();
        head.pages = 1;
        head.bundle = head.groups > 1 ? 32 : 1;
        head.values = head.bundle;
        head.lines = parts_of(inputs.size(), 32);
        head.homes[0] = {kLines, 1, 1};
        const float one = 1;
        std::memcpy(&head.scale, &one, 4);

        const std::vector<MapOutput> results{{out.store.address, 0, kFp32, kValue, 0}};
        Feed feed(
            place.shape, {View::whole(place)}, View::whole(place), 0, card, commands
        );
        append_program(
            command,
            place,
            feed,
            results,
            lowered,
            kFoldBatchBytes,
            kFoldLine,
            0,
            kFoldLine
        );
        command.block.resize((command.block.size() + 3) / 4 * 4);
        append(command.block, &head, 1);
        append(command.block, tensors.data(), tensors.size());
        command.kernel = Kernel::reduce;
        command.cores = std::min(card.cores, pages);
        const FoldShares shares(head, command.cores, tensors.data());
        for (uint32_t rank = 1; rank < command.cores; ++rank) {
            const uint32_t first = shares.first(rank);
            command.exclusive |= shares.start_of(shares.bundle_of(first)) != first;
        }
        command.anywhere = !command.exclusive;
        commands.push_back(std::move(command));
    }

}  // namespace nn::plan

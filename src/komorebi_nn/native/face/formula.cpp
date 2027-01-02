#include "face/formula.hpp"

#include <ATen/ExpandUtils.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/custom_class.h>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>

#include "face/op.hpp"
#include "face/tensor.hpp"
#include "face/values.hpp"

namespace knn::face {

    namespace {

        namespace py = pybind11;
        using T = at::Tensor;

        Value square(Value x) {
            return x * x;
        }

        Value relu(Value x) {
            return max(x, 0.0);
        }

        Value negative(Value x) {
            return -x;
        }

        using Unary = Value (*)(Value);
        using Binary = Value (*)(Value, Value);

        const std::map<std::string, Unary>& unaries() {
            static const std::map<std::string, Unary> all{
                {"neg", &negative},
                {"abs", &abs},
                {"exp", &exp},
                {"exp2", &exp2},
                {"sigmoid", &sigmoid},
                {"silu", &silu},
                {"silu_short", &silu_short},
                {"tanh_short", &tanh_short},
                {"sigmoid_short", &sigmoid_short},
                {"exp_short", &exp_short},
                {"tanh", &tanh},
                {"erf", &erf},
                {"log", &log},
                {"sqrt", &sqrt},
                {"rsqrt", &rsqrt},
                {"recip", &recip},
                {"relu", &relu},
                {"square", &square},
                {"turn_halves", &turn_halves},
                {"turn_pairs", &turn_pairs},
            };
            return all;
        }

        template <class Operator>
        Value by(Value a, Value b) {
            return Operator()(a, b);
        }

        const std::map<std::string, Binary>& binaries() {
            static const std::map<std::string, Binary> all{
                {"add", &by<std::plus<>>},
                {"sub", &by<std::minus<>>},
                {"mul", &by<std::multiplies<>>},
                {"div", &by<std::divides<>>},
                {"gt", &by<std::greater<>>},
                {"lt", &by<std::less<>>},
                {"ge", &by<std::greater_equal<>>},
                {"le", &by<std::less_equal<>>},
                {"eq", &by<std::equal_to<>>},
                {"ne", &by<std::not_equal_to<>>},
                {"max", &max},
                {"min", &min},
            };
            return all;
        }

        // What an element reads of its row: one value of all the row's, in fp32.
        using Row = T (*)(const T&);

        const std::map<std::string, Row>& rows() {
            static const std::map<std::string, Row> all{
                {
                    "row_sum",
                    [](const T& x) { return at::sum(x, {-1}, true, at::kFloat); }
                },
                {
                    "row_mean",
                    [](const T& x) { return at::mean(x, {-1}, true, at::kFloat); }
                },
                {
                    "row_max",
                    [](const T& x) { return at::amax(x, {-1}, true); }
                },
                {
                    "row_min",
                    [](const T& x) { return at::amin(x, {-1}, true); }
                },
            };
            return all;
        }

        // A formula's steps, those it reads before it. "tensor" and "given" bring the
        // call's tensor and number of that place, "number" a number of the formula's.
        // What a row's value is made of is a program of its own, whose results are
        // reduced before the next reads them.
        class Steps {
        public:
            using Written = std::tuple<std::string, std::vector<int>, double>;

            Steps() = default;

            explicit Steps(const std::vector<Written>& written) {
                for (const auto& [op, operands, number] : written) {
                    Line line{kind_of(op), operands, number};
                    if (line.kind == Line::kUnary) {
                        line.unary = unaries().at(op);
                    } else if (line.kind == Line::kBinary) {
                        line.binary = binaries().at(op);
                    } else if (line.kind == Line::kRow) {
                        line.row = rows().at(op);
                    }
                    if (line.kind >= Line::kRow) {
                        for (const int from : operands) {
                            line.level = std::max(line.level, lines_.at(from).level);
                        }
                        line.level += line.kind == Line::kRow;
                    }
                    lines_.push_back(std::move(line));
                }
            }

            // The values of the steps `wanted`, each a new tensor of `sizes`; only what
            // these need is read and computed.
            std::vector<T> run(
                at::IntArrayRef sizes,
                const std::vector<T>& tensors,
                const std::vector<double>& numbers,
                const std::vector<int>& wanted,
                const std::vector<at::ScalarType>& dtypes
            ) const {
                std::vector<T> made(lines_.size());  // the rows' values
                const std::vector<bool> needed = behind(wanted, made);
                int levels = 0;
                for (size_t k = 0; k < lines_.size(); ++k) {
                    levels = std::max(levels, needed[k] ? lines_[k].level : 0);
                }
                if (levels > 0 && sizes.empty()) {
                    throw Error("a row's value needs a tensor with a dimension");
                }
                for (int level = 1; level <= levels; ++level) {
                    make_rows(level, sizes.back(), tensors, numbers, needed, made);
                }
                return run(sizes, tensors, numbers, wanted, dtypes, made);
            }

            // Which of the call's tensors the steps `wanted` read.
            std::set<int> read_by(const std::vector<int>& wanted) const {
                const auto needed = behind(wanted, std::vector<T>(lines_.size()));
                std::set<int> out;
                for (size_t k = 0; k < lines_.size(); ++k) {
                    if (needed[k] && lines_[k].kind == Line::kTensor) {
                        out.insert(lines_[k].operands[0]);
                    }
                }
                return out;
            }

            // The tensor of the call that step `k` is, as it was given; -1: a value.
            int given_as(int k) const {
                const Line& line = lines_.at(k);
                return line.kind == Line::kTensor ? line.operands[0] : -1;
            }

            // Whether a result reads whole rows.
            bool reads_rows(const std::vector<int>& results) const {
                return std::ranges::any_of(results, [&](int k) {
                    return lines_.at(k).level > 0;
                });
            }

        private:
            // The steps that `wanted` are made of; not those before a row's value that
            // is made already.
            std::vector<bool> behind(
                const std::vector<int>& wanted, const std::vector<T>& made
            ) const {
                std::vector<bool> needed(lines_.size());
                for (const int k : wanted) {
                    needed.at(k) = true;
                }
                for (size_t k = lines_.size(); k-- > 0;) {
                    if (
                        needed[k] && lines_[k].kind >= Line::kRow && !made[k].defined()
                    ) {
                        for (const int from : lines_[k].operands) {
                            needed.at(from) = true;
                        }
                    }
                }
                return needed;
            }

            // The values of a level's rows: what has the same shape by one map.
            void make_rows(
                int level,
                int64_t columns,
                const std::vector<T>& tensors,
                const std::vector<double>& numbers,
                const std::vector<bool>& needed,
                std::vector<T>& made
            ) const {
                std::map<std::vector<int64_t>, std::vector<int>> by_shape;
                for (size_t k = 0; k < lines_.size(); ++k) {
                    const Line& line = lines_[k];
                    if (!needed[k] || line.kind != Line::kRow || line.level != level) {
                        continue;
                    }
                    const Line& of = lines_[line.operands[0]];
                    if (of.kind == Line::kTensor) {
                        const T& x = tensors.at(of.operands[0]);
                        if (
                            x.dim() > 0 && x.size(-1) == columns &&
                            x.is_floating_point()
                        ) {
                            made[k] = line.row(x);
                            continue;
                        }
                    }
                    std::vector<int64_t> sizes{1};
                    const auto parts = behind({line.operands[0]}, made);
                    for (size_t i = 0; i < lines_.size(); ++i) {
                        if (parts[i] && made[i].defined()) {
                            sizes = at::infer_size(sizes, made[i].sizes());
                        } else if (parts[i] && lines_[i].kind == Line::kTensor) {
                            const T& x = tensors.at(lines_[i].operands[0]);
                            sizes = at::infer_size(sizes, x.sizes());
                        }
                    }
                    sizes.back() = columns;
                    by_shape[sizes].push_back(static_cast<int>(k));
                }
                for (const auto& [sizes, some] : by_shape) {
                    std::vector<int> of;
                    for (const int k : some) {
                        of.push_back(lines_[k].operands[0]);
                    }
                    const std::vector<at::ScalarType> types(of.size(), at::kFloat);
                    const auto values = run(sizes, tensors, numbers, of, types, made);
                    for (size_t i = 0; i < some.size(); ++i) {
                        made[some[i]] = lines_[some[i]].row(values[i]);
                    }
                }
            }

            // run() where the rows' values are `made`.
            std::vector<T> run(
                at::IntArrayRef sizes,
                const std::vector<T>& tensors,
                const std::vector<double>& numbers,
                const std::vector<int>& wanted,
                const std::vector<at::ScalarType>& dtypes,
                const std::vector<T>& made
            ) const {
                const std::vector<bool> needed = behind(wanted, made);
                Map m(sizes);
                std::vector<Value> values(lines_.size());
                for (size_t k = 0; k < lines_.size(); ++k) {
                    if (needed[k]) {
                        values[k] = (
                            made[k].defined()
                                ? m.f(made[k])
                                : value(m, lines_[k], values, tensors, numbers)
                        );
                    }
                }
                std::vector<T> out;
                for (size_t k = 0; k < wanted.size(); ++k) {
                    out.push_back(m.make(dtypes.at(k), values[wanted[k]]));
                }
                m.run();
                return out;
            }

            struct Line {
                enum Kind : uint8_t {
                    kTensor,
                    kGiven,
                    kNumber,
                    kRow,
                    kUnary,
                    kBinary,
                    kWhere
                };

                Kind kind;
                std::vector<int> operands;
                double number;
                Unary unary = nullptr;
                Binary binary = nullptr;
                Row row = nullptr;
                int level = 0;  // the rows' values that stand one behind another to it
            };

            static Line::Kind kind_of(const std::string& op) {
                static const std::map<std::string, Line::Kind> others{
                    {"tensor", Line::kTensor},
                    {"given", Line::kGiven},
                    {"number", Line::kNumber},
                    {"where", Line::kWhere},
                };
                if (unaries().contains(op)) {
                    return Line::kUnary;
                }
                if (binaries().contains(op)) {
                    return Line::kBinary;
                }
                if (rows().contains(op)) {
                    return Line::kRow;
                }
                return others.at(op);
            }

            static Value value(
                Map& m,
                const Line& line,
                const std::vector<Value>& values,
                const std::vector<T>& tensors,
                const std::vector<double>& numbers
            ) {
                const auto of = [&](int i) {
                    return values[line.operands[i]];
                };
                switch (line.kind) {
                    case Line::kTensor:
                        return m.f(tensors.at(line.operands[0]));
                    case Line::kGiven:
                        return m.f(numbers.at(line.operands[0]));
                    case Line::kNumber:
                        return m.f(line.number);
                    case Line::kUnary:
                        return line.unary(of(0));
                    case Line::kBinary:
                        return line.binary(of(0), of(1));
                    default:
                        return where(of(0), of(1), of(2));
                }
            }

            std::vector<Line> lines_;
        };

        // The inputs of a call: which are tensors, these, and the numbers.
        struct Given {
            std::vector<bool> kinds;
            std::vector<T> tensors;
            std::vector<double> numbers;
        };

        // A name that outlives its formula: what the cards' times are listed by.
        const char* kept(const std::string& name) {
            static auto* all = new std::set<std::string>;
            static std::mutex lock;
            const std::lock_guard<std::mutex> hold(lock);
            return all->insert(name).first->c_str();
        }

        // A formula traced for one mix of tensors and numbers: all that a call needs.
        struct Traced {
            const char* name;
            std::string text;  // the kernel in an error
            std::optional<at::ScalarType> dtype;
            Steps full, half;  // half: for bf16 in and out, below HiFi4
            std::vector<int> results;
            bool several = false, rows = false;  // rows: a result reads whole ones
            int64_t grad = -1;  // its gradient's place among the formulas of graphs
            std::vector<int> learned;  // each tensor's gradient among its results
            std::vector<Steps::Written> written = {};  // `full`, for one who reads it

            at::ScalarType type(at::TensorList tensors) const;
            // The results numbered `wanted` in `dtypes`, or all in the call's own type.
            std::vector<T> run(
                const std::vector<T>& tensors,
                const std::vector<double>& numbers,
                const std::vector<int>* wanted = nullptr,
                const std::vector<at::ScalarType>* dtypes = nullptr
            ) const;
        };

        using Kept = std::shared_ptr<Traced>;

        // The formulas that graphs call, by the number a graph has of one: they stay,
        // for a graph may outlive the kernel.
        class Listed {
        public:
            int64_t add(Kept one) {
                const std::lock_guard<std::mutex> hold(lock_);
                all_.push_back(std::move(one));
                return static_cast<int64_t>(all_.size()) - 1;
            }

            Kept at(int64_t which) const {
                const std::lock_guard<std::mutex> hold(lock_);
                return all_.at(which);
            }

        private:
            mutable std::mutex lock_;
            std::vector<Kept> all_;
        };

        Listed& listed() {
            static auto* all = new Listed;
            return *all;
        }

        class Formula : public torch::CustomClassHolder {
        public:
            // `text`: the kernel in an error; `trace`: the steps for a mix (kinds) as
            // (steps, steps for bf16, results, several); `grad`: its gradient's
            // formula, or None: then `outside` is called with this and the inputs for a
            // call that needs a gradient.
            Formula(
                const std::string& name,
                std::string text,
                std::vector<std::string> parameters,
                std::optional<at::ScalarType> dtype,
                py::object grad,
                py::function trace,
                py::function outside
            ) :
                name_(kept(name)),
                text_(std::move(text)),
                parameters_(std::move(parameters)),
                dtype_(dtype),
                grad_(grad.is_none() ? nullptr : grad.cast<Formula*>()),
                held_{std::move(grad), std::move(trace), std::move(outside)} {
            }

            // The last holder may be a backward graph, on a thread without the GIL.
            ~Formula() override {
                if (Py_IsInitialized()) {
                    const py::gil_scoped_acquire hold;
                    held_ = {};
                } else {
                    for (py::object& one : held_) {
                        one.release();
                    }
                }
            }

            // What Python's collector asks of an object: a tile function holds its
            // module, and that the kernel. A formula a graph holds too is not garbage.
            static void collected(PyHeapTypeObject* heap) {
                PyTypeObject& type = heap->ht_type;
                type.tp_flags |= Py_TPFLAGS_HAVE_GC;
                type.tp_traverse = [](PyObject* self, visitproc visit, void* arg) {
                    Py_VISIT(Py_TYPE(self));
                    if (Formula* formula = alone(self)) {
                        for (const py::object& one : formula->held_) {
                            Py_VISIT(one.ptr());
                        }
                    }
                    return 0;
                };
                type.tp_clear = [](PyObject* self) {
                    if (Formula* formula = alone(self)) {
                        formula->grad_ = nullptr;
                        const auto held = std::exchange(formula->held_, {});
                    }
                    return 0;
                };
            }

            py::object call(const py::tuple& values);

            // Python's hold on the interpreter is needed where the mix is new.
            Kept traced(const std::vector<bool>& kinds);

            // The number a graph calls it by for inputs of these kinds.
            int64_t entry(const std::vector<bool>& kinds);

            Formula* grad() const {
                return grad_;
            }

        private:
            // The formula of a Python object that alone holds it; null: not so.
            static Formula* alone(PyObject* self) {
                auto* object = reinterpret_cast<py::detail::instance*>(self);
                const auto made = object->get_value_and_holder();
                if (!made.holder_constructed()) {
                    return nullptr;
                }
                const auto& holder = made.holder<c10::intrusive_ptr<Formula>>();
                return holder.use_count() == 1 ? holder.get() : nullptr;
            }

            Given given(const py::tuple& values) const;
            // Finds each tensor's gradient in the gradient's formula; raises where that
            // does not fit a call of these kinds.
            void check_grad(const std::vector<bool>& kinds, size_t results);

            Kept known(const std::vector<bool>& kinds) const {
                const std::lock_guard<std::mutex> hold(lock_);
                const auto at = traced_.find(kinds);
                return at == traced_.end() ? nullptr : at->second;
            }

            const char* name_;
            std::string text_;
            std::vector<std::string> parameters_;
            std::optional<at::ScalarType> dtype_;
            Formula* grad_;                   // held_'s
            std::array<py::object, 3> held_;  // the gradient's formula, trace, outside
            mutable std::mutex lock_;
            std::map<std::vector<bool>, Kept> traced_;
            std::map<std::vector<bool>, int64_t> entries_;
        };

        // What a backward keeps of its call beside the tensors.
        struct Called : torch::CustomClassHolder {
            Kept traced;
            std::vector<double> numbers;
            // of a call in eager: its gradient is run at once, not as an operator
            c10::intrusive_ptr<Formula> formula;
            std::vector<bool> kinds;
        };

        // The kinds of the gradient's inputs: each result's gradient, then the inputs.
        std::vector<bool> behind(size_t results, const std::vector<bool>& kinds) {
            std::vector<bool> all(results, true);
            all.insert(all.end(), kinds.begin(), kinds.end());
            return all;
        }

        // Every input of the gradient in its order, for a gradient of the gradient.
        std::vector<T> through_python(Formula& grad, const Given& given) {
            const py::gil_scoped_acquire hold;
            py::tuple values(given.kinds.size());
            size_t tensor = 0, number = 0;
            for (size_t k = 0; k < given.kinds.size(); ++k) {
                values[k] = (
                    given.kinds[k]
                        ? py::cast(given.tensors[tensor++])
                        : py::object(py::float_(given.numbers[number++]))
                );
            }
            const py::object made = grad.call(values);
            return py::isinstance<py::tuple>(made) ? made.cast<std::vector<T>>()
                                                   : std::vector<T>{made.cast<T>()};
        }

        // The types of the gradients `wanted`, of a gradient's inputs: the results'
        // gradients, then the tensors. One that is summed later is not rounded before.
        std::vector<at::ScalarType> gradient_types(
            at::TensorList inputs, size_t results, const std::vector<int>& wanted
        ) {
            std::vector<at::ScalarType> types;
            for (const int k : wanted) {
                const T& x = inputs[results + k];
                const bool same = x.sym_sizes() == inputs[0].sym_sizes();
                types.push_back(same ? x.scalar_type() : at::kFloat);
            }
            return types;
        }

        // The gradients `wanted` of a call in eager. One that is a result's gradient as it
        // came, as that of x in x + y, is that tensor and no copy.
        std::vector<T> gradients_of(
            const Traced& grad,
            const std::vector<T>& given,
            const std::vector<double>& numbers,
            size_t results,
            const std::vector<int>& wanted,
            const std::vector<int>& places
        ) {
            const auto types = gradient_types(given, results, wanted);
            std::vector<T> made(wanted.size());
            std::vector<int> others;
            std::vector<at::ScalarType> other_types;
            for (size_t k = 0; k < wanted.size(); ++k) {
                const int as = grad.full.given_as(grad.results.at(places[k]));
                if (
                    as >= 0 && as < static_cast<int>(results) &&
                    given[as].scalar_type() == types[k] &&
                    given[as].sizes() == given[results + wanted[k]].sizes()
                ) {
                    made[k] = given[as];
                } else {
                    others.push_back(places[k]);
                    other_types.push_back(types[k]);
                }
            }
            if (!others.empty()) {
                auto rest = grad.run(given, numbers, &others, &other_types);
                size_t next = 0;
                for (T& one : made) {
                    if (!one.defined()) {
                        one = std::move(rest[next++]);
                    }
                }
            }
            return made;
        }

        using Tensors = std::vector<T>;
        using One = T(at::TensorList, at::ArrayRef<double>, int64_t);
        using Several = Tensors(at::TensorList, at::ArrayRef<double>, int64_t);
        using Gradients = Tensors(
            at::TensorList,
            at::ArrayRef<double>,
            int64_t,
            int64_t,
            at::IntArrayRef,
            at::IntArrayRef
        );

        template <class F, bool rows = false>  // once for each name
        auto& operator_of(const char* name, const char* form) {
            static const auto found = (
                c10::Dispatcher::singleton().findSchemaOrThrow(name, form).typed<F>()
            );
            return found;
        }

        struct Differentiated : torch::autograd::Function<Differentiated> {
            // A list and no std::vector, in which torch would see no tensors.
            static std::vector<T> forward(
                torch::autograd::AutogradContext* ctx,
                const at::TensorList& tensors,
                const c10::intrusive_ptr<Called>& called,
                int64_t which
            ) {
                ctx->save_for_backward(
                    called->formula ? read_later(tensors, *called) : tensors.vec()
                );
                ctx->saved_data["called"] = c10::IValue::make_capsule(called);
                const Traced& steps = *called->traced;
                if (which < 0) {
                    return steps.run(tensors.vec(), called->numbers);
                }
                const at::AutoDispatchBelowADInplaceOrView below;
                const auto call = [&]<bool rows>(std::bool_constant<rows>) {
                    const char* const name = (
                        rows ? "komorebi_nn::formula_rows" : "komorebi_nn::formula"
                    );
                    if (steps.several) {
                        return (
                            operator_of<Several, rows>(name, "several")
                                .call(tensors, called->numbers, which)
                        );
                    }
                    return Tensors{operator_of<One, rows>(name, "").call(
                        tensors, called->numbers, which
                    )};
                };
                return steps.rows ? call(std::true_type{}) : call(std::false_type{});
            }

            // The tensors as the backward of a call in eager takes them: of one that no
            // gradient asked for reads, its shape and type alone, over one element.
            static std::vector<T> read_later(
                const at::TensorList& tensors, const Called& called
            ) {
                const size_t results = called.traced->results.size();
                const Kept grad = (
                    called.formula->grad()->traced(behind(results, called.kinds))
                );
                std::vector<int> wanted;
                for (size_t k = 0; k < tensors.size(); ++k) {
                    if (tensors[k].requires_grad()) {
                        wanted.push_back(
                            grad->results.at(called.traced->learned.at(k))
                        );
                    }
                }
                const std::set<int> read = grad->full.read_by(wanted);
                std::vector<T> out = tensors.vec();
                for (size_t k = 0; k < out.size(); ++k) {
                    if (
                        out[k].numel() > 1 && !read.contains(static_cast<int>(results + k))
                    ) {
                        out[k] = (
                            at::empty({1}, out[k].options()).expand(out[k].sizes())
                        );
                    }
                }
                return out;
            }

            static std::vector<T> backward(
                torch::autograd::AutogradContext* ctx, const std::vector<T>& gradients
            ) {
                const auto capsule = ctx->saved_data["called"].toCapsule();
                const Called& called = static_cast<const Called&>(*capsule);
                const std::vector<T> inputs = ctx->get_saved_variables();
                std::vector<T> given = gradients;
                given.insert(given.end(), inputs.begin(), inputs.end());
                std::vector<int> wanted;
                for (size_t k = 0; k < inputs.size(); ++k) {
                    if (ctx->needs_input_grad(k)) {
                        wanted.push_back(static_cast<int>(k));
                    }
                }
                const size_t results = gradients.size();
                std::vector<int> places;
                for (const int k : wanted) {
                    places.push_back(called.traced->learned.at(k));
                }
                std::vector<T> made;
                if (!called.formula) {
                    const int64_t which = called.traced->grad;
                    const auto& call =
                        (
                            listed().at(which)->rows
                                ? operator_of<Gradients, true>(
                                    "komorebi_nn::formula_rows_gradients", ""
                                )
                                : operator_of<Gradients>(
                                    "komorebi_nn::formula_gradients", ""
                                )
                        );
                    made = (
                        call.call(
                            given,
                            called.numbers,
                            which,
                            static_cast<int64_t>(results),
                            std::vector<int64_t>(wanted.begin(), wanted.end()),
                            std::vector<int64_t>(places.begin(), places.end())
                        )
                    );
                } else {
                    Formula& grad = *called.formula->grad();
                    const std::vector<bool> kinds = behind(results, called.kinds);
                    if (at::GradMode::is_enabled()) {
                        const auto all = through_python(
                            grad, {kinds, given, called.numbers}
                        );
                        for (const int k : places) {
                            made.push_back(all.at(k));
                        }
                    } else {
                        made = gradients_of(
                            *grad.traced(kinds),
                            given,
                            called.numbers,
                            results,
                            wanted,
                            places
                        );
                    }
                }
                std::vector<T> out(inputs.size() + 2);  // and none for the last two
                for (size_t k = 0; k < wanted.size(); ++k) {
                    const T& x = inputs[wanted[k]];
                    out[wanted[k]] = (
                        at::sum_to(made[k], x.sym_sizes()).to(x.scalar_type())
                    );
                }
                return out;
            }
        };

        Given Formula::given(const py::tuple& values) const {
            Given out;
            for (size_t k = 0; k < values.size(); ++k) {
                PyObject* value = PyTuple_GET_ITEM(values.ptr(), k);
                const bool is_tensor = THPVariable_Check(value);
                out.kinds.push_back(is_tensor);
                if (is_tensor) {
                    const T& t = THPVariable_Unpack(value);
                    if (t.device().type() != at::kPrivateUse1 && t.dim() > 0) {
                        throw py::value_error(
                            c10::str(
                                text_,
                                ": ",
                                parameters_[k],
                                " is a tensor of ",
                                t.sizes(),
                                " on ",
                                t.device(),
                                ": move it with .to(\"tt\")"
                            )
                        );
                    }
                    if (t.is_complex()) {
                        throw py::type_error(
                            text_ + ": " + parameters_[k] +
                            " is a complex tensor: give its two parts"
                        );
                    }
                    out.tensors.push_back(t);
                    continue;
                }
                double number = -1;
                if (PyFloat_Check(value) || PyNumber_Check(value)) {
                    number = PyFloat_AsDouble(value);
                } else {
                    PyErr_SetNone(PyExc_TypeError);
                }
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    throw py::type_error(
                        text_ + ": " + parameters_[k] + " is " +
                        std::string(py::repr(value)) + ": a tensor or a number"
                    );
                }
                out.numbers.push_back(number);
            }
            if (out.tensors.empty()) {
                throw py::type_error(
                    text_ + ": at least one of its inputs is a tensor"
                );
            }
            return out;
        }

        // What `trace` gives: Traced, not yet made.
        using Written = std::tuple<
            std::vector<Steps::Written>,
            std::vector<Steps::Written>,
            std::vector<int>,
            bool>;

        Kept Formula::traced(const std::vector<bool>& kinds) {
            if (Kept at = known(kinds)) {
                return at;
            }
            const auto [full, half, results, several] = held_[1](kinds).cast<Written>();
            const auto made = std::make_shared<Traced>(
                Traced{name_, text_, dtype_, Steps(full), Steps(half), results, several}
            );
            made->written = full;
            made->rows = made->full.reads_rows(results);
            const std::lock_guard<std::mutex> hold(lock_);
            return traced_.emplace(kinds, made).first->second;
        }

        int64_t Formula::entry(const std::vector<bool>& kinds) {
            const auto at = entries_.find(kinds);  // the interpreter is held
            if (at != entries_.end()) {
                return at->second;
            }
            const Kept steps = traced(kinds);
            if (grad_) {
                const size_t results = steps->results.size();
                check_grad(kinds, results);
                steps->grad = grad_->entry(behind(results, kinds));
            }
            return entries_[kinds] = listed().add(steps);
        }

        void Formula::check_grad(const std::vector<bool>& kinds, size_t results) {
            const size_t takes = results + kinds.size();
            if (grad_->parameters_.size() != takes) {
                throw py::type_error(
                    c10::str(
                        text_,
                        ": its grad ",
                        grad_->text_,
                        " takes ",
                        grad_->parameters_.size(),
                        " arguments, and is given ",
                        takes,
                        ": the gradient of each result (",
                        results,
                        "), then the inputs (",
                        kinds.size(),
                        ")"
                    )
                );
            }
            const size_t gives = grad_->traced(behind(results, kinds))->results.size();
            const size_t tensors = std::count(kinds.begin(), kinds.end(), true);
            if (gives != tensors && gives != kinds.size()) {
                throw py::type_error(
                    c10::str(
                        text_,
                        ": its grad gives ",
                        gives,
                        " gradients, and it is called with ",
                        kinds.size(),
                        " inputs, ",
                        tensors,
                        " of them tensors: one for each input, or for each tensor"
                    )
                );
            }
            std::vector<int>& learned = traced(kinds)->learned;
            for (size_t k = 0; k < kinds.size() && learned.size() < tensors; ++k) {
                if (kinds[k]) {
                    const size_t place = gives == kinds.size() ? k : learned.size();
                    learned.push_back(static_cast<int>(place));
                }
            }
        }

        // The type torch computes these in: a lone element does not widen it.
        at::ScalarType Traced::type(at::TensorList tensors) const {
            if (dtype) {
                return *dtype;
            }
            std::optional<at::ScalarType> many, lone;
            for (const T& t : tensors) {
                auto& common = t.dim() > 0 ? many : lone;
                const auto one = t.scalar_type();
                common = common ? c10::promoteTypes(*common, one) : one;
            }
            const at::ScalarType own = many ? *many : *lone;
            return (
                at::isFloatingType(own)
                    ? own
                    : at::typeMetaToScalarType(at::get_default_dtype())
            );
        }

        std::vector<T> Traced::run(
            const std::vector<T>& tensors,
            const std::vector<double>& numbers,
            const std::vector<int>* wanted,
            const std::vector<at::ScalarType>* dtypes
        ) const {
            const naming::Scope scope(name);
            std::vector<int64_t> sizes;
            bool halves = true;
            for (const T& t : tensors) {
                sizes = at::infer_size(sizes, t.sizes());
                halves = halves && (t.scalar_type() == at::kBFloat16 || number(t));
            }
            std::vector<int> places = results;
            if (wanted) {
                for (size_t k = 0; k < wanted->size(); ++k) {
                    places[k] = results.at((*wanted)[k]);
                }
                places.resize(wanted->size());
            }
            const std::vector<at::ScalarType> types = (
                dtypes
                    ? *dtypes
                    : std::vector<at::ScalarType>(places.size(), type(tensors))
            );
            halves = halves && numerics::shortens();
            halves = halves && std::ranges::all_of(types, [](at::ScalarType type) {
                return type == at::kBFloat16;
            });
            const auto said = [&](const std::exception& e) {
                std::ostringstream shapes;
                naming::add(shapes, at::TensorList(tensors));
                return (
                    c10::str(
                        text,
                        " of ",
                        shapes.str(),
                        naming::in_backward(),
                        ": ",
                        e.what()
                    )
                );
            };
            try {
                return (
                    (halves ? half : full).run(sizes, tensors, numbers, places, types)
                );
            } catch (const OutOfMemory& e) {
                TORCH_CHECK_WITH(OutOfMemoryError, false, said(e));
            } catch (const Error& e) {
                TORCH_CHECK(false, said(e));
            }
        }

        py::object Formula::call(const py::tuple& values) {
            const auto self = (
                c10::intrusive_ptr<Formula>::unsafe_reclaim_from_nonowning(this)
            );
            const Given in = given(values);
            const Kept steps = traced(in.kinds);
            const bool learns = at::GradMode::is_enabled() &&
                std::ranges::any_of(in.tensors, [](const T& t) {
                    return t.requires_grad();
                });
            if (learns && !grad_) {
                return held_[2](self, values);
            }
            if (learns) {
                check_grad(in.kinds, steps->results.size());
            }
            std::vector<T> made;
            {
                const py::gil_scoped_release free;
                if (learns) {
                    auto called = c10::make_intrusive<Called>();
                    called->traced = steps;
                    called->formula = self;
                    called->kinds = in.kinds;
                    called->numbers = in.numbers;
                    made = (
                        Differentiated::apply(at::TensorList(in.tensors), called, -1)
                    );
                } else {
                    made = steps->run(in.tensors, in.numbers);
                }
            }
            if (!steps->several) {
                return py::cast(made[0]);
            }
            return py::tuple(py::cast(made));
        }

        // ---- in a graph: operators, which name a formula by its number ----

        Tensors in_graph(
            at::TensorList tensors, at::ArrayRef<double> numbers, int64_t which
        ) {
            return listed().at(which)->run(tensors.vec(), numbers.vec());
        }

        Tensors gradients_in_graph(
            at::TensorList tensors,
            at::ArrayRef<double> numbers,
            int64_t which,
            int64_t results,
            at::IntArrayRef asked,
            at::IntArrayRef at
        ) {
            const std::vector<int> wanted(asked.begin(), asked.end());
            const std::vector<int> places(at.begin(), at.end());
            const auto types = gradient_types(tensors, results, wanted);
            return (
                listed().at(which)->run(tensors.vec(), numbers.vec(), &places, &types)
            );
        }

        // What a trace asks for: tensors of the results' shape and types.
        Tensors like(at::TensorList tensors, const std::vector<at::ScalarType>& types) {
            c10::SymDimVector sizes;
            for (const T& t : tensors) {
                sizes = at::infer_size_symdimvector(sizes, t.sym_sizes());
            }
            Tensors out;
            for (const at::ScalarType type : types) {
                out.push_back(
                    at::empty_symint(sizes, tensors[0].options().dtype(type))
                );
            }
            return out;
        }

        Tensors shapes(at::TensorList tensors, at::ArrayRef<double>, int64_t which) {
            const Kept one = listed().at(which);
            return like(tensors, {one->results.size(), one->type(tensors)});
        }

        Tensors gradient_shapes(
            at::TensorList tensors,
            at::ArrayRef<double>,
            int64_t,
            int64_t results,
            at::IntArrayRef asked,
            at::IntArrayRef
        ) {
            const std::vector<int> wanted(asked.begin(), asked.end());
            return like(tensors, gradient_types(tensors, results, wanted));
        }

        Tensors learned(
            at::TensorList tensors, at::ArrayRef<double> numbers, int64_t which
        ) {
            auto called = c10::make_intrusive<Called>();
            called->traced = listed().at(which);
            called->numbers = numbers.vec();
            const bool learns = at::GradMode::is_enabled() &&
                std::ranges::any_of(tensors, [](const T& t) {
                    return t.requires_grad();
                });
            TORCH_CHECK(
                !learns || called->traced->grad >= 0,
                called->traced->text,
                " has no gradient: give kernel(..., grad=)"
            );
            return Differentiated::apply(tensors, called, which);
        }

        template <Tensors (*F)(at::TensorList, at::ArrayRef<double>, int64_t)>
        T first(at::TensorList tensors, at::ArrayRef<double> numbers, int64_t which) {
            return F(tensors, numbers, which)[0];
        }

    }  // namespace

    TORCH_LIBRARY_FRAGMENT(komorebi_nn, m) {
        // one that reads whole rows is another operator: it is no map
        for (const std::string name : {"formula", "formula_rows"}) {
            const std::vector<at::Tag> tags(name == "formula", at::Tag::pointwise);
            const std::string given = "(Tensor[] tensors, float[] numbers, int which";
            m.def((name + given + ") -> Tensor").c_str(), tags);
            m.def((name + ".several" + given + ") -> Tensor[]").c_str(), tags);
            m.def(
                (
                    name + "_gradients" + given +
                    ", int results, int[] wanted, int[] places) -> Tensor[]"
                )
                    .c_str(),
                tags
            );
        }
    }

    TORCH_LIBRARY_IMPL(komorebi_nn, PrivateUse1, m) {
        for (const std::string name : {"formula", "formula_rows"}) {
            m.impl(name.c_str(), &first<&in_graph>);
            m.impl((name + ".several").c_str(), &in_graph);
            m.impl((name + "_gradients").c_str(), &gradients_in_graph);
        }
    }

    TORCH_LIBRARY_IMPL(komorebi_nn, Meta, m) {
        for (const std::string name : {"formula", "formula_rows"}) {
            m.impl(name.c_str(), &first<&shapes>);
            m.impl((name + ".several").c_str(), &shapes);
            m.impl((name + "_gradients").c_str(), &gradient_shapes);
        }
    }

    TORCH_LIBRARY_IMPL(komorebi_nn, AutogradPrivateUse1, m) {
        for (const std::string name : {"formula", "formula_rows"}) {
            m.impl(name.c_str(), &first<&learned>);
            m.impl((name + ".several").c_str(), &learned);
        }
    }

    void bind_formula(py::module_& m) {
        using Name = const std::string&;
        using Names = std::vector<std::string>;
        using Type = std::optional<at::ScalarType>;
        using Call = py::function;
        py::class_<Formula, c10::intrusive_ptr<Formula>> made(
            m, "Formula", py::custom_type_setup(&Formula::collected)
        );
        made.def(py::init<Name, std::string, Names, Type, py::object, Call, Call>());
        m.def("formula_steps", [](int64_t which) {
            const Kept one = listed().at(which);
            return std::make_pair(one->written, one->results);
        });
        made.def("__call__", &Formula::call);
        made.def("entry", &Formula::entry);
        made.def("shape", [](Formula& formula, const std::vector<bool>& kinds) {
            const Kept one = formula.traced(kinds);
            return std::make_pair(one->several, one->rows);
        });
    }

}  // namespace knn::face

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
                {"tanh", &tanh},
                {"erf", &erf},
                {"log", &log},
                {"sqrt", &sqrt},
                {"rsqrt", &rsqrt},
                {"recip", &recip},
                {"relu", &relu},
                {"square", &square},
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

        // A formula's steps, those it reads before it. "tensor" and "given" bring the
        // call's tensor and number of that place, "number" a number of the formula's.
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
                std::vector<bool> needed(lines_.size());
                for (const int k : wanted) {
                    needed.at(k) = true;
                }
                for (size_t k = lines_.size(); k-- > 0;) {
                    if (needed[k] && lines_[k].kind >= Line::kUnary) {
                        for (const int from : lines_[k].operands) {
                            needed.at(from) = true;
                        }
                    }
                }
                Map m(sizes);
                std::vector<Value> values(lines_.size());
                for (size_t k = 0; k < lines_.size(); ++k) {
                    if (needed[k]) {
                        values[k] = value(m, lines_[k], values, tensors, numbers);
                    }
                }
                std::vector<T> out;
                for (size_t k = 0; k < wanted.size(); ++k) {
                    out.push_back(m.make(dtypes.at(k), values[wanted[k]]));
                }
                m.run();
                return out;
            }

        private:
            struct Line {
                enum Kind : uint8_t {
                    kTensor,
                    kGiven,
                    kNumber,
                    kUnary,
                    kBinary,
                    kWhere
                };

                Kind kind;
                std::vector<int> operands;
                double number;
                Unary unary = nullptr;
                Binary binary = nullptr;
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

        // A formula traced for one mix of tensors and numbers.
        struct Traced {
            Steps full, half;  // half: for bf16 in and out
            std::vector<int> results;
            bool several = false;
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

            // The results numbered `wanted` in `dtypes`, or all in the call's own.
            std::vector<T> run(
                const Given& given,
                const std::vector<int>* wanted = nullptr,
                const std::vector<at::ScalarType>* dtypes = nullptr
            ) const;

            const Traced& traced(const std::vector<bool>& kinds);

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
            // Whether the gradient's formula fits a call of these kinds; raises if not.
            void check_grad(const std::vector<bool>& kinds, size_t results);

            const Traced* known(const std::vector<bool>& kinds) const {
                const std::lock_guard<std::mutex> hold(lock_);
                const auto at = traced_.find(kinds);
                return at == traced_.end() ? nullptr : &at->second;
            }

            const char* name_;
            std::string text_;
            std::vector<std::string> parameters_;
            std::optional<at::ScalarType> dtype_;
            Formula* grad_;                   // held_'s
            std::array<py::object, 3> held_;  // the gradient's formula, trace, outside
            mutable std::mutex lock_;
            std::map<std::vector<bool>, Traced> traced_;
        };

        // What a backward keeps of its call beside the tensors.
        struct Called : torch::CustomClassHolder {
            c10::intrusive_ptr<Formula> formula;
            std::vector<bool> kinds;
            std::vector<double> numbers;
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

        struct Differentiated : torch::autograd::Function<Differentiated> {
            // A list and no std::vector, in which torch would see no tensors.
            static std::vector<T> forward(
                torch::autograd::AutogradContext* ctx,
                const at::TensorList& tensors,
                const c10::intrusive_ptr<Called>& called
            ) {
                ctx->save_for_backward(tensors.vec());
                ctx->saved_data["called"] = c10::IValue::make_capsule(called);
                return called->formula->run({
                    called->kinds,
                    tensors.vec(),
                    called->numbers
                });
            }

            static std::vector<T> backward(
                torch::autograd::AutogradContext* ctx, const std::vector<T>& gradients
            ) {
                const auto capsule = ctx->saved_data["called"].toCapsule();
                const Called& called = static_cast<const Called&>(*capsule);
                Formula& grad = *called.formula->grad();
                const std::vector<T> inputs = ctx->get_saved_variables();
                Given given{
                    behind(gradients.size(), called.kinds), gradients, called.numbers
                };
                given.tensors.insert(given.tensors.end(), inputs.begin(), inputs.end());
                std::vector<int> wanted;
                std::vector<at::ScalarType> dtypes;
                for (size_t k = 0; k < inputs.size(); ++k) {
                    if (ctx->needs_input_grad(k)) {
                        const T& x = inputs[k];
                        // one that is summed below is not rounded before
                        const bool same = x.sizes() == gradients[0].sizes();
                        wanted.push_back(static_cast<int>(k));
                        dtypes.push_back(same ? x.scalar_type() : at::kFloat);
                    }
                }
                std::vector<T> made;
                if (at::GradMode::is_enabled()) {
                    const std::vector<T> all = through_python(grad, given);
                    for (const int k : wanted) {
                        made.push_back(all.at(k));
                    }
                } else {
                    made = grad.run(given, &wanted, &dtypes);
                }
                std::vector<T> out(inputs.size() + 1);  // and none for `called`
                for (size_t k = 0; k < wanted.size(); ++k) {
                    const T& x = inputs[wanted[k]];
                    out[wanted[k]] = at::sum_to(made[k], x.sizes()).to(x.scalar_type());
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

        const Traced& Formula::traced(const std::vector<bool>& kinds) {
            if (const Traced* at = known(kinds)) {
                return *at;
            }
            const auto [full, half, results, several] = held_[1](kinds).cast<Written>();
            Traced made{Steps(full), Steps(half), results, several};
            const std::lock_guard<std::mutex> hold(lock_);
            return traced_.emplace(kinds, std::move(made)).first->second;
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
            const size_t gives = grad_->traced(behind(results, kinds)).results.size();
            const size_t tensors = std::count(kinds.begin(), kinds.end(), true);
            if (gives != tensors) {
                throw py::type_error(
                    c10::str(
                        text_,
                        ": its grad gives ",
                        gives,
                        " gradients, and it is called with ",
                        tensors,
                        " tensors: one for each, in their order"
                    )
                );
            }
        }

        std::vector<T> Formula::run(
            const Given& given,
            const std::vector<int>* wanted,
            const std::vector<at::ScalarType>* dtypes
        ) const {
            const naming::Scope scope(name_);
            const Traced& steps = *known(given.kinds);
            std::vector<int64_t> sizes;
            // the type torch computes these in: a lone element does not widen it
            std::optional<at::ScalarType> many, lone;
            bool halves = true;
            for (const T& t : given.tensors) {
                sizes = at::infer_size(sizes, t.sizes());
                auto& common = t.dim() > 0 ? many : lone;
                const auto type = t.scalar_type();
                common = common ? c10::promoteTypes(*common, type) : type;
                halves = halves && (type == at::kBFloat16 || number(t));
            }
            at::ScalarType own = dtype_.value_or(many ? *many : *lone);
            if (!at::isFloatingType(own)) {
                own = at::typeMetaToScalarType(at::get_default_dtype());
            }
            std::vector<int> places = steps.results;
            if (wanted) {
                for (size_t k = 0; k < wanted->size(); ++k) {
                    places[k] = steps.results.at((*wanted)[k]);
                }
                places.resize(wanted->size());
            }
            const std::vector<at::ScalarType> types = (
                dtypes ? *dtypes : std::vector<at::ScalarType>(places.size(), own)
            );
            halves = halves && std::ranges::all_of(types, [](at::ScalarType type) {
                return type == at::kBFloat16;
            });
            const auto said = [&](const std::exception& e) {
                std::ostringstream shapes;
                naming::add(shapes, at::TensorList(given.tensors));
                return (
                    c10::str(
                        text_,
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
                    (halves ? steps.half : steps.full)
                        .run(sizes, given.tensors, given.numbers, places, types)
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
            const Traced& steps = traced(in.kinds);
            const bool learns = at::GradMode::is_enabled() &&
                std::ranges::any_of(in.tensors, [](const T& t) {
                    return t.requires_grad();
                });
            if (learns && !grad_) {
                return held_[2](self, values);
            }
            if (learns) {
                check_grad(in.kinds, steps.results.size());
            }
            std::vector<T> made;
            {
                const py::gil_scoped_release free;
                if (learns) {
                    auto called = c10::make_intrusive<Called>();
                    called->formula = self;
                    called->kinds = in.kinds;
                    called->numbers = in.numbers;
                    made = Differentiated::apply(at::TensorList(in.tensors), called);
                } else {
                    made = run(in);
                }
            }
            if (!steps.several) {
                return py::cast(made[0]);
            }
            return py::tuple(py::cast(made));
        }

    }  // namespace

    void bind_formula(py::module_& m) {
        using Name = const std::string&;
        using Names = std::vector<std::string>;
        using Type = std::optional<at::ScalarType>;
        using Call = py::function;
        py::class_<Formula, c10::intrusive_ptr<Formula>> made(
            m, "Formula", py::custom_type_setup(&Formula::collected)
        );
        made.def(py::init<Name, std::string, Names, Type, py::object, Call, Call>());
        made.def("__call__", &Formula::call);
    }

}  // namespace knn::face

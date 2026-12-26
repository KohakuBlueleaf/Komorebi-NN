// torch.compile's lists for Python (komorebi_nn/compiled.py): a graph's first run is
// recorded, and stretches of it are kept as calls to be given again with other tensors.
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/pybind.h>

#include "bridge/card/memory.hpp"
#include "bridge/card/plans.hpp"
#include "bridge/recorder.hpp"
#include "face/random.hpp"
#include "face/recorded.hpp"
#include "face/tensor.hpp"

namespace knn::face {

    namespace py = pybind11;

    namespace {

        // The storage of `t`, with a base from now on.
        const TtStorage& based(const at::Tensor& t) {
            if (!closed(t).base) {
                elements(t);
            }
            return storage_of(t);
        }

        // A tensor as it lay, without its values: sizes over a storage, and what lay
        // in that. Its memory is not held.
        struct Note {
            std::vector<int64_t> sizes, strides;
            int64_t offset = 0;
            size_t nbytes = 0;
            at::ScalarType dtype = at::kFloat, element = at::kFloat;
            Input base;       // its storage left out
            uint64_t id = 0;  // of that; 0: there is no element and no storage
            std::vector<uint64_t> bytes;
            bool everywhere = false;

            // Whether `t` lies the same way.
            bool fits(const at::Tensor& t) const {
                if (
                    !t.is_privateuseone() || t.scalar_type() != dtype ||
                    t.sizes() != at::IntArrayRef(sizes) ||
                    t.strides() != at::IntArrayRef(strides) ||
                    t.storage_offset() != offset
                ) {
                    return false;
                }
                const TtStorage& st = based(t);
                const Tensor &was = base.base, &is = st.base.base;
                if (!st.base || id == 0) {
                    return !st.base && id == 0;
                }
                return (
                    st.dtype == element && st.base.view == base.view &&
                    is.dtype == was.dtype && is.layout == was.layout &&
                    is.placement == was.placement && is.shape == was.shape &&
                    is.offset == was.offset
                );
            }

            // Whether `t` is seen the same way, wherever it lies in whatever storage.
            bool seen(const at::Tensor& t) const {
                return (
                    t.is_privateuseone() && t.scalar_type() == dtype &&
                    t.sizes() == at::IntArrayRef(sizes) &&
                    t.strides() == at::IntArrayRef(strides)
                );
            }

            // A tensor lying so over `storage`.
            at::Tensor over(std::shared_ptr<Storage> storage) const {
                const at::Tensor t = blank({0}, dtype);
                auto* impl = t.unsafeGetTensorImpl();
                impl->unsafe_storage().unsafeGetStorageImpl()->set_nbytes(nbytes);
                impl->set_sizes_and_strides(sizes, strides, offset);
                TtStorage& st = storage_of(t);
                st.base = base;
                st.base.base.storage = std::move(storage);
                st.owner = bridge_if_open();
                st.dtype = element;
                st.everywhere = everywhere;
                return t;
            }
        };

        Note note_of(const at::Tensor& t) {
            const TtStorage& st = based(t);
            Note note{
                t.sizes().vec(),
                t.strides().vec(),
                t.storage_offset(),
                t.storage().nbytes(),
                t.scalar_type(),
                st.dtype,
                st.base,
                0,
                {},
                st.everywhere
            };
            if (!st.base) {
                return note;
            }
            const auto& held = static_cast<const CardStorage&>(*st.base.base.storage);
            note.id = held.id;
            for (const auto& part : held.parts) {
                note.bytes.push_back(part.bytes);
            }
            note.base.base.storage.reset();
            return note;
        }

        // A stretch of a graph as one list of commands.
        class Listed {
        public:
            Listed(
                const Recorder& from,
                std::vector<Note> inputs,
                std::vector<Note> outputs,
                const std::vector<at::Tensor>& told
            ) :
                inputs_(std::move(inputs)),
                outputs_(std::move(outputs)),
                drawn_(from.drawn),
                owner_(bridge_if_open()) {
                for (const at::Tensor& numbers : told) {
                    Numbers& one = told_.emplace_back(numbers.sizes().vec());
                    const auto* const at = numbers.data_ptr<int64_t>();
                    for (int64_t k = 0; k < numbers.numel(); ++k) {
                        one.which.push_back(from.told.at(at + k));
                    }
                }
                for (const auto* notes : {&inputs_, &outputs_}) {
                    for (const Note& note : *notes) {
                        if (note.id == 0) {
                            place_.push_back(kNone);
                            continue;
                        }
                        const auto at = std::find(ids_.begin(), ids_.end(), note.id);
                        place_.push_back(at - ids_.begin());
                        if (at == ids_.end()) {
                            ids_.push_back(note.id);
                        }
                    }
                }
                for (Recorder::Copy& copy : from.copies()) {
                    const auto of = std::find(ids_.begin(), ids_.end(), copy.of);
                    if (of == ids_.end()) {
                        throw Error("a list is not given what a copy it uses is of");
                    }
                    const auto at = static_cast<size_t>(of - ids_.begin());
                    ids_.push_back(copy.id);
                    copies_.push_back({at, std::move(copy)});
                }
                list_ = from.list(ids_);
            }

            // Whether every input lies as it did.
            bool fits(const std::vector<at::Tensor>& given) const {
                if (
                    given.size() != inputs_.size() || owner_.lock() != bridge_if_open()
                ) {
                    return false;
                }
                for (size_t k = 0; k < given.size(); ++k) {
                    if (!inputs_[k].fits(given[k])) {
                        return false;
                    }
                }
                return true;
            }

            // The inputs that are seen as they were but lie elsewhere.
            std::vector<size_t> moved(const std::vector<at::Tensor>& given) const {
                std::vector<size_t> found;
                for (size_t k = 0; k < std::min(given.size(), inputs_.size()); ++k) {
                    if (inputs_[k].seen(given[k]) && !inputs_[k].fits(given[k])) {
                        found.push_back(k);
                    }
                }
                return found;
            }

            // The outputs, once the calls are given; none, with nothing done, where a
            // tensor lies in another way than the one recorded or there is no room; and
            // the numbers told. `numbers`: those of the host that the list is given.
            using Made = std::pair<std::vector<at::Tensor>, std::vector<at::Tensor>>;

            std::optional<Made> run(
                const std::vector<at::Tensor>& given,
                const std::vector<at::Tensor>& numbers
            ) const {
                if (!fits(given)) {
                    return std::nullopt;
                }
                std::vector<Tensor> outside(ids_.size());
                for (size_t k = 0; k < given.size(); ++k) {
                    if (place_[k] == kNone) {
                        continue;
                    }
                    auto& storage = outside[place_[k]].storage;
                    const auto& held = storage_of(given[k]).base.base.storage;
                    if (storage != nullptr && storage != held) {
                        return std::nullopt;  // one storage then, two now
                    }
                    storage = held;
                }
                auto* const generator = (
                    static_cast<Generator*>(
                        default_generator().unsafeGetGeneratorImpl()
                    )
                );
                const uint64_t used = generator->used;
                const std::vector<Draw> draws = drawn(*generator, numbers);
                try {
                    give(outside, draws);
                } catch (
                    const OutOfMemory&
                ) {  // all is allocated before the first call
                    generator->used = used;
                    return std::nullopt;
                }
                std::vector<at::Tensor> tells;
                for (const Numbers& one : told_) {
                    tells.push_back(at::empty(one.sizes, at::kLong));
                    for (size_t k = 0; k < one.which.size(); ++k) {
                        const Draw& draw = draws[one.which[k].draw];
                        const uint64_t word = (
                            one.which[k].offset ? draw.offset : draw.seed
                        );
                        tells.back().data_ptr<int64_t>()[k] = (static_cast<int64_t>(
                            word
                        ));
                    }
                }
                std::vector<at::Tensor> made;
                std::vector<const at::Tensor*> holds(ids_.size());
                for (size_t k = 0; k < given.size(); ++k) {
                    if (place_[k] != kNone) {
                        holds[place_[k]] = &given[k];
                    }
                }
                made.reserve(outputs_.size());
                for (size_t k = 0; k < outputs_.size(); ++k) {
                    const size_t at = place_[inputs_.size() + k];
                    if (at == kNone) {
                        made.push_back(outputs_[k].over(nullptr));
                        continue;
                    }
                    made.push_back(outputs_[k].over(outside[at].storage));
                    if (holds[at] != nullptr) {
                        share(storage_of(*holds[at]), storage_of(made.back()));
                    }
                    holds[at] = &made.back();
                }
                return Made(std::move(made), std::move(tells));
            }

            size_t steps() const {
                return list_.steps.size();
            }

            std::vector<uint64_t> inside() const {
                return list_.inside;
            }

        private:
            static constexpr size_t kNone = SIZE_MAX;  // of a tensor with no element

            // The list's draws at this run.
            std::vector<Draw> drawn(
                Generator& generator, const std::vector<at::Tensor>& numbers
            ) const {
                std::vector<uint64_t> given;
                for (const at::Tensor& some : numbers) {
                    const auto* const at = some.data_ptr<int64_t>();
                    given.insert(given.end(), at, at + some.numel());
                }
                std::vector<Draw> draws;
                for (const Recorder::Drawn& one : drawn_) {
                    draws.push_back(
                        one.count != 0 ? generator.take(one.count)
                                       : Draw{given.at(one.seed), given.at(one.offset)}
                    );
                }
                return draws;
            }

            // Gives the calls: the kept copies looked up, the outputs' memory
            // allocated.
            void give(
                std::vector<Tensor>& outside, const std::vector<Draw>& draws
            ) const {
                std::vector<uint32_t> words;
                for (const Draw& draw : draws) {
                    for (int which = 0; which < kDrawWords; ++which) {
                        words.push_back(word_of(draw, which));
                    }
                }
                for (size_t k = 0; k < copies_.size(); ++k) {
                    const Recorder::Copy& copy = copies_[k].copy;
                    Tensor base = copy.base;
                    base.storage = outside[copies_[k].of].storage;
                    outside[ids_.size() - copies_.size() + k] = (bridge().kept(
                        base, copy.at, copy.order, copy.bits
                    ));
                }
                Queue& queue = static_cast<CardMemory&>(bridge().device()).queue();
                for (size_t k = 0; k < outputs_.size(); ++k) {
                    if (place_[inputs_.size() + k] == kNone) {
                        continue;
                    }
                    auto& storage = outside[place_[inputs_.size() + k]].storage;
                    if (storage == nullptr) {
                        storage = queue.allocate(outputs_[k].bytes);
                    }
                }
                queue.replay(list_, outside, words);
            }

            struct Copy {
                size_t of;  // the storage's place in `ids_`
                Recorder::Copy copy;
            };

            // A tensor of the host's that says which numbers were drawn.
            struct Numbers {
                std::vector<int64_t> sizes;
                std::vector<Recorder::Told> which = {};
            };

            std::vector<Note> inputs_, outputs_;
            std::vector<Recorder::Drawn> drawn_;
            std::vector<Numbers> told_;
            // The storages outside: the inputs', the outputs' own, the kept copies'.
            std::vector<uint64_t> ids_;
            std::vector<Copy> copies_;
            std::vector<size_t> place_;  // of each input and output among them
            Recording list_;
            std::weak_ptr<Bridge> owner_;
        };

        // Whether `t` is a view of a part of a tensor on the device.
        bool is_part(const at::Tensor& t) {
            return (
                t.is_privateuseone() && t.numel() != 0 &&
                size_t(t.numel()) * t.element_size() < t.storage().nbytes()
            );
        }

        // The places of the parts with up to `few` elements among `values`.
        std::vector<size_t> small_parts(const py::list& values, int64_t few) {
            std::vector<size_t> found;
            for (size_t k = 0; k < values.size(); ++k) {
                PyObject* const one = PyList_GET_ITEM(values.ptr(), k);
                if (THPVariable_Check(one)) {
                    const at::Tensor& t = THPVariable_Unpack(one);
                    if (t.numel() <= few && is_part(t)) {
                        found.push_back(k);
                    }
                }
            }
            return found;
        }

        // Puts a recorder in the thread's place and takes it away again.
        void record(Recorder* recorder) {
            Recorder::current() = recorder;
        }

    }  // namespace

    void bind_recorded(py::module_& m) {
        const auto free = py::call_guard<py::gil_scoped_release>();
        py::class_<Note>(m, "Note")
            .def_readonly("id", &Note::id)
            .def("fits", &Note::fits)
            .def("seen", &Note::seen)
            .def_property_readonly("bytes", [](const Note& n) {
                return n.bytes;
            });
        py::class_<Recorder>(m, "Recorder")
            .def(py::init<>())
            .def_readwrite("where", &Recorder::where)
            .def_readwrite("node", &Recorder::node)
            .def_readwrite("joins", &Recorder::joins)
            .def(
                "give_held",
                [](Recorder& r) {
                    if (r.held != nullptr) {
                        r.held->give_all();
                    }
                }
            ).def_property_readonly(
                "together",
                [](const Recorder& r) {
                    std::vector<std::tuple<size_t, size_t, std::vector<int>>> all;
                    for (const auto& one : r.together) {
                        all.emplace_back(one.first, one.last, one.nodes);
                    }
                    return all;
                }
            ).def_property_readonly("steps", &Recorder::steps)
            .def("broken", &Recorder::broken)
            .def(
                "know_numbers",
                [](Recorder& r, const std::vector<at::Tensor>& given) {
                    for (const at::Tensor& some : given) {
                        for (int64_t k = 0; k < some.numel(); ++k) {
                            const int number = static_cast<int>(r.known.size());
                            r.known.emplace(some.data_ptr<int64_t>() + k, number);
                        }
                    }
                }
            ).def(
                "tells",
                [](const Recorder& r, const at::Tensor& t) {
                    bool all = t.is_cpu() && t.dtype() == at::kLong;
                    for (int64_t k = 0; all && k < t.numel(); ++k) {
                        all = r.told.contains(t.data_ptr<int64_t>() + k);
                    }
                    return all;
                }
            ).def(
                "holds",
                [](const Recorder& r, const at::Tensor& t) {
                    const TtStorage& st = storage_of(t);
                    return !st.base || r.holds(st.base.base);
                }
            ).def("know", [](Recorder& r, const at::Tensor& t) {
                if (Bridge::is_open(storage_of(t).base)) {
                    return;  // a call that reads it is one across cards
                }
                if (const TtStorage& st = based(t); st.base) {
                    r.know(static_cast<const CardStorage&>(*st.base.base.storage));
                }
            });
        m.def("keep_sums", [](bool on) {
            return std::exchange(sums_kept(), on);
        });
        m.def("record", &record, py::arg("recorder").none(true));
        m.def("note", &note_of);
        m.def("is_part", &is_part);
        m.def("small_parts", &small_parts);
        m.def("is_open", [](const at::Tensor& t) {
            return Bridge::is_open(storage_of(t).base);
        });
        py::class_<Listed>(m, "Listed")
            .def(
                py::init<
                    const Recorder&,
                    std::vector<Note>,
                std::vector<Note>,
                const std::vector<at::Tensor>&>(),
                free
            ).def("fits", &Listed::fits, free).def("run", &Listed::run, free)
            .def("moved", &Listed::moved, free)
            .def_property_readonly("steps", &Listed::steps)
            .def_property_readonly("inside", &Listed::inside);
    }

}  // namespace knn::face

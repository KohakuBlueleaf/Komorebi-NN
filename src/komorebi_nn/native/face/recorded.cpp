// torch.compile's lists for Python (komorebi_nn/compiled.py): a graph's first run is
// recorded, and stretches of it are kept as calls to be given again with other tensors.
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/pybind.h>

#include "bridge/recorder.hpp"
#include "face/kept.hpp"
#include "face/line.hpp"
#include "face/listed.hpp"
#include "face/recorded.hpp"
#include "face/tensor.hpp"

namespace knn::face {

    namespace py = pybind11;

    namespace {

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
            .def("fits", [](const Note& of, const at::Tensor& given) {
                return of.fits(given);
            })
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
                    const Lies st = storage_of(t).lies();
                    return !st.base || r.holds(st.base.base);
                }
            ).def("know", [](Recorder& r, const at::Tensor& t) {
                if (Bridge::is_open(storage_of(t).lies().base)) {
                    return;  // a call that reads it is one across cards
                }
                if (const Lies st = based(t); st.base) {
                    r.know(static_cast<const CardStorage&>(*st.base.base.storage));
                }
            });
        m.def("keep_sums", [](bool on) {
            return std::exchange(sums_kept(), on);
        });
        m.def("record", &record, py::arg("recorder").none(true));
        // Eager's calls kept and given again: "on", "off", or "checked" against the
        // call itself; returns what it was. The counts are of this process.
        m.def("keep_calls", &kept::set_mode);
        m.def("kept_calls", &kept::counts);
        // Whether eager's calls are held back and joined; returns what it was.
        m.def("hold_calls", &line::set_on, free);
        m.def("hold_behind", &line::set_behind, free);
        m.def("note", &Note::of);
        m.def("is_part", &is_part);
        m.def("small_parts", &small_parts);
        m.def("is_open", [](const at::Tensor& t) {
            return Bridge::is_open(storage_of(t).lies().base);
        });
        using Made = std::pair<std::vector<at::Tensor>, std::vector<at::Tensor>>;
        py::class_<Listed>(m, "Listed")
            .def(
                py::init<
                    const Recorder&,
                    std::vector<Note>,
                std::vector<Note>,
                const std::vector<at::Tensor>&>(),
                free
            ).def("fits", [](const Listed& of, const Listed::Tensors& given) {
                return of.fits(given);
            }, free).def("run", &Listed::run, free)
            .def("moved", &Listed::moved, free)
            .def_property_readonly("steps", &Listed::steps)
            .def_property_readonly("inside", &Listed::inside)
            .def_property_readonly(
                "calls",
                [](const Listed& l) {
                    using Seen = std::vector<uint32_t>;
                    std::vector<
                        std::tuple<std::string, Seen, Seen, Seen, std::vector<int>>>
                        all;
                    for (const Listed::Seen& one : l.calls()) {
                        all.emplace_back(
                            one.op, one.reads, one.writes, one.named, one.after
                        );
                    }
                    return all;
                }
            ).def_property_readonly("values", [](const Listed& l) {
                std::vector<std::pair<bool, std::vector<std::pair<uint64_t, uint64_t>>>>
                    all;
                for (const Listed::Lying& one : l.values()) {
                    all.emplace_back(one.given, one.at);
                }
                return all;
            });
    }

}  // namespace knn::face

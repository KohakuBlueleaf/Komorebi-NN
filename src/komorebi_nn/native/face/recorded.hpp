#pragma once

#include <pybind11/pybind11.h>

namespace knn::face {

    // Whether the calling thread's attention keeps what its gradient needs: in a graph
    // no tensor says that one follows.
    bool& sums_kept();
    // Adds Recorder, Note and Listed to the module.
    void bind_recorded(pybind11::module_& m);

}  // namespace knn::face

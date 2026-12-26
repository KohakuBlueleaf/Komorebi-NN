// A user's formula of elements (komorebi_nn/formula.py) as one map, with its gradient.
#pragma once

#include <pybind11/pybind11.h>

namespace knn::face {

    // The class `Formula` of komorebi_nn._C.
    void bind_formula(pybind11::module_& m);

}  // namespace knn::face

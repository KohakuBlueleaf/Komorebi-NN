#pragma once

#include <vector>

#include "bridge/crossings.hpp"

namespace knn::face {

    // The calling thread runs the module of this number (-1: none) from now on; gives
    // the one before. Called only while crossings are noted.
    int enter_module(int module);

    // crossings::note(), with the modules told by enter_module().
    std::vector<crossings::Crossing> note_crossings(bool on);

}  // namespace knn::face

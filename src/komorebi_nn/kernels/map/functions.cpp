// The overlay of a map's rare functions, compute's part alone: math calls it for each
// such step of each page (MapCompute::steps), the other two hold nothing here.
#include <stdint.h>

#include "komorebi/device/km_worker.hpp"
#include "functions.hpp"

void km_overlay(km::Compute&, const nn::RareStep& rare) {
    MATH((nn::run_rare(rare.step, rare.scalars)));
}

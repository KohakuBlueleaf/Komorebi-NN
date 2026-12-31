// The overlay of a map's special functions, as functions.cpp is of its other rare ones.
#include <stdint.h>

#include "komorebi/device/km_worker.hpp"
#include "special.hpp"

void km_overlay(km::Compute&, const nn::RareStep& rare) {
    MATH((nn::run_special(rare.step, rare.scalars)));
}

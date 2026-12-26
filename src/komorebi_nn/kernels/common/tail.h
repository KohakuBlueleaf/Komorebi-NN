// What a normalisation of groups makes of its y before it writes it.
#pragma once

#include <stdint.h>

namespace nn {

    enum class Tail : uint8_t { None, Silu, Gelu, Relu };

}  // namespace nn

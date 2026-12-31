// A tile as block floats and back, in whole numbers: the host's own code and the
// cards', so that both make the same bits.
#pragma once

#include <stdint.h>

namespace nn {

    // A page of block floats: an exponent, a byte, for each 16 elements of a row of a
    // face; then for each element its sign over `bits` bits, 7 of bfp8 and 3 of bfp4.
    constexpr uint32_t kExponentWords = 16;
    constexpr uint32_t kTileItems = 1024;

    // Whether element `k` of a face's order is among the tile's first rows and columns.
    constexpr bool holds_item(uint32_t k, uint32_t rows, uint32_t columns) {
        const uint32_t row = (k >> 9) * 16 + (k >> 4 & 15);
        return row < rows && (k >> 8 & 1) * 16 + (k & 15) < columns;
    }

    // The sign and size of the fp32 `word` in units of its row's exponent: to nearest,
    // ties to even; what is too large takes the largest, and 0 has no sign.
    inline uint32_t block_code(uint32_t word, uint32_t shared, uint32_t bits) {
        const uint32_t exponent = word >> 23 & 0xFF;
        const uint32_t shift = 24 - bits + shared - exponent;
        if (exponent == 0 || shift > 24) {
            return 0;
        }
        const uint32_t whole = (word & 0x7FFFFF) | 1u << 23;
        const uint32_t rest = whole & ((1u << shift) - 1), half = 1u << (shift - 1);
        uint32_t code = whole >> shift;
        code += rest > half || (rest == half && (code & 1));
        const uint32_t most = (1u << bits) - 1;
        code = code > most ? most : code;
        return code == 0 ? 0 : code | word >> 31 << bits;
    }

    // `at(k)` is element k of the tile, in the order of its faces, as an fp32's bits.
    // What is past its `rows` and `columns` is 0 in the page.
    template <class At>
    inline void to_block_float(
        At at, uint32_t* page, uint32_t bits, uint32_t rows, uint32_t columns
    ) {
        const bool part = rows < 32 || columns < 32;
        uint32_t* out = page + kExponentWords;
        for (uint32_t first = 0; first < kTileItems; first += 16) {
            uint32_t words[16], shared = 0;
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t k = first + i;
                words[i] = part && !holds_item(k, rows, columns) ? 0 : at(k);
                const uint32_t exponent = words[i] >> 23 & 0xFF;
                shared = exponent > shared ? exponent : shared;
            }
            const uint32_t row = first / 16;
            const uint32_t others = row % 4 == 0 ? 0 : page[row / 4];
            page[row / 4] = others | shared << 8 * (row % 4);
            uint32_t made = 0, held = 0;
            for (uint32_t i = 0; i < 16; ++i) {
                made |= block_code(words[i], shared, bits) << held;
                held += bits + 1;
                if (held == 32) {
                    *out++ = made;
                    made = held = 0;
                }
            }
        }
    }

    // The fp32 of a code: its lower 16 bits are 0, so it is a bf16 as well.
    inline uint32_t block_value(uint32_t code, uint32_t shared, uint32_t bits) {
        const uint32_t sign = code >> bits << 31, size = code & ((1u << bits) - 1);
        if (size == 0) {
            return sign;
        }
        uint32_t top = 0;
        while (size >> (top + 1) != 0) {
            ++top;
        }
        const uint32_t exponent = shared + 1 + top;  // and `bits` more than its own
        if (exponent <= bits) {
            return sign | size << (shared + 23 - bits);
        }
        if (exponent - bits >= 255) {
            return sign | 0x7F800000;
        }
        return sign | (exponent - bits) << 23 | (size << (23 - top) & 0x7FFFFF);
    }

    // put(k, word) for each element of the page.
    template <class Put>
    inline void from_block_float(const uint32_t* page, uint32_t bits, Put put) {
        const uint32_t* from = page + kExponentWords;
        const uint32_t each = 32 / (bits + 1), mask = (2u << bits) - 1;
        for (uint32_t k = 0; k < kTileItems; k += each) {
            const uint32_t shared = page[k / 64] >> k / 16 % 4 * 8 & 0xFF;
            uint32_t codes = *from++;
            for (uint32_t i = 0; i < each; ++i, codes >>= bits + 1) {
                put(k + i, block_value(codes & mask, shared, bits));
            }
        }
    }

}  // namespace nn

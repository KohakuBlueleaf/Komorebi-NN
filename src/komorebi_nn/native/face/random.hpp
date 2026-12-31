// tt's generator: a seed and how far its numbers have been used. Draws depend on these
// two alone, not on the number of cards.
#pragma once

#include <initializer_list>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/core/Generator.h>

#include "bridge/bridge.hpp"

namespace knn::face {

    struct Generator final : c10::GeneratorImpl {
        uint64_t key = c10::default_rng_seed_val;
        uint64_t used = 0;

        Generator();
        void set_current_seed(uint64_t seed) override;
        void set_offset(uint64_t offset) override;
        uint64_t get_offset() const override;
        uint64_t current_seed() const override;
        uint64_t seed() override;
        void set_state(const c10::TensorImpl& state) override;
        c10::intrusive_ptr<c10::TensorImpl> get_state() const override;
        Generator* clone_impl() const override;
        // The next `count` numbers.
        Draw take(uint64_t count);
    };

    const at::Generator& default_generator();

    // The next numbers of `gen` (none: the default one), for elements of `shape`.
    // shares: two elements to a word (expr.hpp).
    Draw next_draw(
        const Dims& shape, const std::optional<at::Generator>& gen, bool shares = false
    );

    // Which numbers a draw had, kept on the host for its gradient, which draws them
    // again: in a list of calls they are others at every run.
    void tell(const Draw& draw, const int64_t* seed, const int64_t* offset);
    Draw told(const int64_t* seed, const int64_t* offset);

    // Floats that the host works out anew for every call. In a map (Map::f) they are
    // not part of what is kept: they go to the cards as draws' seeds do, two in one.
    class Changing {
    public:
        explicit Changing(std::initializer_list<double> values);

        // The seeds, and the offset of all: a number each, on the host.
        const std::vector<at::Tensor>& seeds() const {
            return seeds_;
        }

        static const at::Tensor& offset();

    private:
        std::vector<at::Tensor> seeds_;
    };

}  // namespace knn::face

// The attention's planners for attention_times.py, a strip height alone where asked.
#include "api.cpp"

#include "../../src/komorebi_nn/kernels/plan/attention.hpp"

namespace {

    double expected = 0;  // cycles, the last plan's

    Card whole(const Card& card) {
        Card made = card;
        made.columns = 12;
        made.panels = {0, 7};
        return made;
    }

    Rates only(int strip) {
        Rates rates;
        rates.strip = strip;
        return rates;
    }

    Weighing weighing(int causal) {
        Weighing how;
        how.causal = causal != 0;
        return how;
    }

}  // namespace

extern "C" {

// The call in `words` (q, k, v, out, lse): how many commands it has; -1: refused.
int nn_plan_attention(
    const int64_t* words,
    int causal,
    int with_lse,
    double scale,
    int strip,
    uint32_t cores,
    uint32_t scratch
) {
    const View q = view_of(words), k = view_of(words), v = view_of(words);
    const View out = view_of(words), lse = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        expected = (
            plan_attention(
                q,
                k,
                v,
                out,
                with_lse != 0 ? &lse : nullptr,
                scale,
                weighing(causal),
                nn::kHiFi2,
                whole(card),
                commands,
                only(strip)
            )
        );
    });
}

// Its gradients' (g, q, k, v, out, lse, dq, dk, dv).
int nn_plan_attention_backward(
    const int64_t* words,
    int causal,
    double scale,
    int strip,
    uint32_t cores,
    uint32_t scratch
) {
    const View g = view_of(words), q = view_of(words), k = view_of(words);
    const View v = view_of(words), out = view_of(words), lse = view_of(words);
    const View dq = view_of(words), dk = view_of(words), dv = view_of(words);
    return planned(cores, scratch, [&](const Card& card) {
        expected = (
            plan_attention_backward(
                g,
                q,
                k,
                v,
                out,
                lse,
                scale,
                weighing(causal),
                nn::kHiFi2,
                dq,
                dk,
                dv,
                whole(card),
                commands,
                only(strip)
            )
        );
    });
}

double nn_estimate() {
    return expected;
}

int nn_exclusive(int i) {
    return commands[i].exclusive;
}

// The strip height of an attention's command, or 0 of another.
int nn_strip(int i) {
    const Command& command = commands[i];
    if (command.kernel == Kernel::attention) {
        nn::Attention p;
        std::memcpy(&p, command.block.data(), sizeof(p));
        return p.strip;
    }
    if (command.kernel == Kernel::attention_backward) {
        nn::AttentionBackward p;
        std::memcpy(&p, command.block.data(), sizeof(p));
        return p.strip;
    }
    if (command.kernel == Kernel::attention_long_backward) {
        nn::LongBackward p;
        std::memcpy(&p, command.block.data(), sizeof(p));
        return p.strip;
    }
    return 0;
}
}

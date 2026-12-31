#include <numbers>
#include <numeric>

#include "bridge/host/host.hpp"

namespace knn::host {
    // Threefry-2x32, 13 rounds.
    std::array<uint32_t, 2> threefry(uint64_t counter, uint64_t seed) {
        constexpr int turns[] = {13, 15, 26, 6, 17, 29, 16, 24};
        const uint32_t k0 = static_cast<uint32_t>(seed);
        const uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        const uint32_t key[] = {k0, k1, 0x1BD11BDAu ^ k0 ^ k1};
        uint32_t a = static_cast<uint32_t>(counter) + key[0];
        uint32_t b = static_cast<uint32_t>(counter >> 32) + key[1];
        for (uint32_t round = 0; round < 13; ++round) {
            a += b;
            b = std::rotl(b, turns[round % 8]) ^ a;
            if (round % 4 == 3) {
                const uint32_t s = round / 4 + 1;
                a += key[s % 3];
                b += key[(s + 1) % 3] + s;
            }
        }
        return {a, b};
    }

    namespace {

        constexpr int kLanes = 256;

        union Lane {
            float f;
            int32_t i;
        };

        using Register = std::array<Lane, kLanes>;

        // Integer arithmetic modulo 2^32.
        int32_t wrap(int64_t v) {
            return static_cast<int32_t>(static_cast<uint32_t>(v));
        }

        float erfinv(float y) {
            if (std::abs(y) >= 1) {
                return std::abs(y) == 1 ? std::copysign(INFINITY, y) : NAN;
            }
            // Giles' first guess, then Newton on erf (erfc near 1) in float64.
            const double w = -std::log((1.0 - y) * (1.0 + y));
            double x = y * std::sqrt(std::numbers::pi) / 2;
            if (w > 0.1) {
                const double a = 2 / (std::numbers::pi * 0.147) - w / 2;
                x = std::copysign(std::sqrt(std::sqrt(a * a + w / 0.147) - a), y);
            }
            for (int k = 0; k < 4; ++k) {
                const double miss = (
                    std::abs(y) <= 0.5
                        ? std::erf(x) - y
                        : y > 0
                            ? 1.0 - y - std::erfc(x)
                            : std::erfc(-x) - 1.0 - y
                );
                x -= miss / (2 / std::sqrt(std::numbers::pi) * std::exp(-x * x));
            }
            return static_cast<float>(x);
        }

        float digamma(float v) {
            double x = v;
            if (x == 0) {
                return -std::copysign(INFINITY, v);
            }
            if (x < 0 && x == std::floor(x)) {
                return NAN;
            }
            double shift = 0;
            if (x < 0) {
                shift = (
                    -std::numbers::pi / std::tan(std::numbers::pi * (x - std::floor(x)))
                );
                x = 1 - x;
            }
            for (; x < 10; x += 1) {
                shift -= 1 / x;
            }
            const double r = 1 / (x * x);
            const double tail = (
                r *
                (
                    1.0 / 12 -
                    r * (1.0 / 120 - r * (1.0 / 252 - r * (1.0 / 240 - r / 132)))
                )
            );
            return static_cast<float>(shift + std::log(x) - 0.5 / x - tail);
        }

        float run_f(Op op, float a, float b) {
            switch (op) {
                case Op::add:
                    return a + b;
                case Op::sub:
                    return a - b;
                case Op::mul:
                    return a * b;
                case Op::div:
                    return a / b;
                case Op::min:
                    return std::isnan(a) || std::isnan(b) ? NAN : std::min(a, b);
                case Op::max:
                    return std::isnan(a) || std::isnan(b) ? NAN : std::max(a, b);
                case Op::rem: {
                    const float r = std::fmod(a, b);
                    return r != 0 && (r < 0) != (b < 0) ? r + b : r;
                }
                case Op::fmod:
                    return std::fmod(a, b);
                case Op::neg:
                    return -a;
                case Op::abs:
                    return std::abs(a);
                case Op::sign:
                    return std::isnan(a) ? a : static_cast<float>((a > 0) - (a < 0));
                case Op::pow:
                    return std::pow(a, b);
                case Op::atan2:
                    return std::atan2(a, b);
                case Op::silu_grad_short: {
                    const double s = 1 / (1 + std::exp(-double(b)));
                    return static_cast<float>(a * (s * (1 + b * (1 - s))));
                }
                case Op::gelu_tanh_grad_short: {
                    const double z = (b + 0.044715 * b * b * b) * 1.5957691216057307;
                    const double s = 1 / (1 + std::exp(-z));
                    const double dz = 1.5957691216057307 * (1 + 0.134145 * b * b);
                    return static_cast<float>(a * (s + b * s * (1 - s) * dz));
                }
                case Op::gelu_grad_short: {
                    const double cdf = 0.5 * std::erfc(b * -0.70710678118654752);
                    const double density = std::exp(-0.5 * b * b) * 0.3989422804014327;
                    return static_cast<float>(a * (cdf + b * density));
                }
                case Op::sqrt:
                    return std::sqrt(a);
                case Op::rsqrt:
                    return static_cast<float>(1 / std::sqrt(static_cast<double>(a)));
                case Op::recip:
                    return 1 / a;
                case Op::exp:
                    return std::exp(a);
                case Op::exp2:
                    return std::exp2(a);
                case Op::expm1:
                    return std::expm1(a);
                case Op::log:
                    return std::log(a);
                case Op::log2:
                    return std::log2(a);
                case Op::log10:
                    return std::log10(a);
                case Op::log1p:
                    return std::log1p(a);
                case Op::sin:
                    return std::sin(a);
                case Op::cos:
                    return std::cos(a);
                case Op::tan:
                    return std::tan(a);
                case Op::asin:
                    return std::asin(a);
                case Op::acos:
                    return std::acos(a);
                case Op::atan:
                    return std::atan(a);
                case Op::sinh:
                    return std::sinh(a);
                case Op::cosh:
                    return std::cosh(a);
                case Op::tanh:
                    return std::tanh(a);
                case Op::asinh:
                    return std::asinh(a);
                case Op::acosh:
                    return std::acosh(a);
                case Op::atanh:
                    return std::atanh(a);
                case Op::erf:
                    return std::erf(a);
                case Op::erfc:
                    return std::erfc(a);
                case Op::erfinv:
                    return erfinv(a);
                case Op::lgamma: {
                    int sign;
                    return static_cast<float>(::lgamma_r(a, &sign));
                }
                case Op::digamma:
                    return digamma(a);
                case Op::floor:
                    return std::floor(a);
                case Op::ceil:
                    return std::ceil(a);
                case Op::trunc:
                    return std::trunc(a);
                case Op::round:
                    return std::nearbyint(a);
                case Op::silu_short:
                    return a / (1.0 + std::exp(-double(a)));
                case Op::gelu_short:
                    return a * 0.5 * std::erfc(a * -0.70710678118654752);
                case Op::gelu_tanh_short: {
                    const double t = (a + 0.044715 * a * a * a) * 1.5957691216057307;
                    return a / (1.0 + std::exp(-t));
                }
                case Op::tanh_short:
                    return std::tanh(a);
                case Op::sigmoid_short:
                    return 1.0 / (1.0 + std::exp(-double(a)));
                case Op::exp_short:
                    return std::exp(a);
                default:
                    throw Error(std::string("host: map step ") + name(op));
            }
        }

        int32_t run_i(Op op, int32_t a, int32_t b) {
            const int64_t x = a, y = b;
            switch (op) {
                case Op::add:
                    return wrap(x + y);
                case Op::sub:
                    return wrap(x - y);
                case Op::mul:
                    return wrap(x * y);
                case Op::min:
                    return std::min(a, b);
                case Op::max:
                    return std::max(a, b);
                case Op::rem:
                    return y == 0 ? 0 : wrap(((x % y) + y) % y);
                case Op::fmod:
                    return y == 0 ? 0 : wrap(x % y);
                case Op::idiv:
                    return y == 0 ? 0 : wrap(x / y);
                case Op::neg:
                    return wrap(-x);
                case Op::abs:
                    return wrap(std::abs(x));
                case Op::sign:
                    return (a > 0) - (a < 0);
                case Op::bit_and:
                    return a & b;
                case Op::bit_or:
                    return a | b;
                case Op::bit_xor:
                    return a ^ b;
                case Op::shl:
                    return y < 0 || y > 31 ? 0 : wrap(x << y);
                case Op::shr:
                    return static_cast<int32_t>(x >> (y < 0 || y > 31 ? 31 : y));
                case Op::gcd:
                    return wrap(std::gcd(x, y));
                default:
                    throw Error(std::string("host: map step ") + name(op));
            }
        }

        template <class T>
        bool compare(Op op, T a, T b) {
            return (
                op == Op::eq
                    ? a == b
                    : op == Op::ne
                        ? a != b
                        : op == Op::lt
                            ? a < b
                            : a <= b
            );
        }

        int32_t to_int(float v) {
            if (std::isnan(v)) {
                return 0;
            }
            constexpr float limit = 2147483648.0f;
            return (
                v >= limit
                    ? INT32_MAX
                    : v < -limit
                        ? INT32_MIN
                        : static_cast<int32_t>(v)
            );
        }

        // Element n of a draw.
        Lane drawn(Op op, const Draw& draw, uint64_t n) {
            const uint64_t e = draw.offset + n;
            if (draw.shares) {
                const uint64_t from = (n >> 5 << 3) + (n >> 1 & 7);
                const auto w = threefry((draw.offset >> 1) + from, draw.seed);
                const uint32_t word = std::rotl(w[n & 1], n & 16 ? 16 : 0);
                Lane out;
                out.f = static_cast<float>((word >> 8) * 0x1p-24);
                return out;
            }
            const auto w = threefry(e >> 1, draw.seed);
            constexpr double unit = 0x1p-24;
            Lane out;
            if (op == Op::draw_bits) {
                out.i = static_cast<int32_t>(w[e & 1]);
            } else if (op == Op::draw_uniform) {
                uint32_t bits = w[e & 1] >> 8;
                if (draw.halves && bits) {
                    const int extra = 32 - std::countl_zero(bits) - 8;
                    bits = extra > 0 ? bits >> extra << extra : bits;
                }
                out.f = static_cast<float>(bits * unit);
            } else {
                const double r = std::sqrt(-2 * std::log(((w[0] >> 8) + 1) * unit));
                const double t = 2 * std::numbers::pi * (w[1] >> 8) * unit;
                out.f = static_cast<float>(r * (e & 1 ? std::sin(t) : std::cos(t)));
            }
            return out;
        }

        void run(const Step& s, Lane& out, Lane a, Lane b, Lane c) {
            const bool f = s.kind == Kind::f;
            switch (s.op) {
                case Op::eq:
                case Op::ne:
                case Op::lt:
                case Op::le:
                    out.i = f ? compare(s.op, a.f, b.f) : compare(s.op, a.i, b.i);
                    return;
                case Op::where:
                    out = a.i ? b : c;
                    return;
                case Op::to_f:
                    out.f = static_cast<float>(a.i);
                    return;
                case Op::to_i:
                    out.i = to_int(a.f);
                    return;
                case Op::bits_f:
                case Op::bits_i:
                    out = a;
                    return;
                default:
                    if (f) {
                        out.f = run_f(s.op, a.f, b.f);
                    } else {
                        out.i = run_i(s.op, a.i, b.i);
                    }
            }
        }

    }  // namespace

    void HostDevice::map(const Program& program, Operands inputs, Operands outputs) {
        count("map");
        for (int c = 0; c < cards_; ++c) {
            const Dims shape = outputs[0].local(c);
            const Dims start = outputs[0].start(c);
            const int64_t count = shape.count();
            std::vector<Part> in, out;
            std::vector<Dims> steps;
            for (const Operand& o : inputs) {
                const Part& p = in.emplace_back(o, c);
                steps.push_back(spread(p.shape, shape, p.strides));
            }
            for (const Operand& o : outputs) {
                out.emplace_back(o, c);
            }
            std::vector<Register> r(kMapRegisters);
            std::array<std::array<int32_t, kMaxRank>, kLanes> x{};
            Dims at = start;
            for (int64_t first = 0; first < count; first += kLanes) {
                const int lanes = (
                    static_cast<int>(std::min<int64_t>(kLanes, count - first))
                );
                for (int l = 0; l < lanes; ++l) {
                    for (int i = 0; i < shape.size(); ++i) {
                        x[l][i] = static_cast<int32_t>(at[i]);
                    }
                    for (int i = shape.size() - 1; i >= 0; --i) {
                        if (++at[i] < start[i] + shape[i]) {
                            break;
                        }
                        at[i] = start[i];
                    }
                }
                for (const Step& s : program.steps) {
                    if (s.op == Op::index) {
                        for (int l = 0; l < lanes; ++l) {
                            r[s.dst][l].i = x[l][s.a];
                        }
                        continue;
                    }
                    if (s.op >= Op::draw_bits && s.op <= Op::draw_normal) {
                        const Draw& draw = program.draws[s.a];
                        for (int l = 0; l < lanes; ++l) {
                            uint64_t n = 0;
                            for (int i = 0; i < shape.size(); ++i) {
                                n += static_cast<uint64_t>(x[l][i] * draw.steps[i]);
                            }
                            r[s.dst][l] = drawn(s.op, draw, n);
                        }
                        continue;
                    }
                    if (s.op == Op::input) {
                        const Part& p = in[s.a];
                        for (int l = 0; l < lanes; ++l) {
                            int64_t e = p.first;
                            for (int i = 0; i < shape.size(); ++i) {
                                e += (x[l][i] - start[i]) * steps[s.a][i];
                            }
                            if (s.b != 0) {  // no map splits a row whose halves turn
                                const int64_t half = shape.back() / 2;
                                const bool first = x[l][shape.size() - 1] < half;
                                e += (first ? half : -half) * steps[s.a].back();
                            }
                            if (s.kind == Kind::f) {
                                r[s.dst][l].f = p.f(e);
                            } else {
                                r[s.dst][l].i = p.i(e);
                            }
                        }
                        continue;
                    }
                    auto operand = [&](uint8_t code, Kind kind, int l) {
                        if (code < kScalar) {
                            return r[code][l];
                        }
                        Lane v;
                        const double number = program.scalars[code - kScalar];
                        if (kind == Kind::f) {
                            v.f = static_cast<float>(number);
                        } else {
                            v.i = static_cast<int32_t>(number);
                        }
                        return v;
                    };
                    if (s.op == Op::turn_pairs) {
                        Register was;
                        for (int l = 0; l < lanes; ++l) {
                            was[l] = operand(s.a, s.kind, l);
                        }
                        // the last dim is even: a pair lies in two lanes side by side
                        for (int l = 0; l < lanes; l += 2) {
                            r[s.dst][l].f = -was[l + 1].f;
                            r[s.dst][l + 1].f = was[l].f;
                        }
                        continue;
                    }
                    if (s.op == Op::neg_first) {
                        for (int l = 0; l < lanes; ++l) {
                            const float v = operand(s.a, s.kind, l).f;
                            const bool first = (
                                x[l][shape.size() - 1] < shape.back() / 2
                            );
                            r[s.dst][l].f = first ? -v : v;
                        }
                        continue;
                    }
                    const Kind condition = s.op == Op::where ? Kind::i : s.kind;
                    for (int l = 0; l < lanes; ++l) {
                        const Lane a = operand(s.a, condition, l);
                        const Lane b = arity(s.op) > 1 ? operand(s.b, s.kind, l) : a;
                        const Lane d = arity(s.op) > 2 ? operand(s.c, s.kind, l) : a;
                        run(s, r[s.dst][l], a, b, d);
                    }
                }
                for (size_t k = 0; k < out.size(); ++k) {
                    const uint8_t code = program.outputs[k];
                    const Part& p = out[k];
                    for (int l = 0; l < lanes; ++l) {
                        int64_t e = p.first;
                        for (int i = 0; i < shape.size(); ++i) {
                            e += (x[l][i] - start[i]) * p.strides[i];
                        }
                        if (code >= kScalar) {
                            p.put(e, program.scalars[code - kScalar]);
                        } else if (is_float(p.dtype)) {
                            p.put_f(e, r[code][l].f);
                        } else {
                            p.put_i(e, r[code][l].i);
                        }
                    }
                }
            }
        }
        for (const Operand& o : outputs) {
            if (o.dtype() == DType::bfp8 || o.dtype() == DType::bfp4) {
                // Through upload(), which rounds rows to what the format holds.
                std::vector<float> whole(o.base.count());
                download(o.base, whole.data());
                upload(whole.data(), o.base);
            }
        }
    }

}  // namespace knn::host

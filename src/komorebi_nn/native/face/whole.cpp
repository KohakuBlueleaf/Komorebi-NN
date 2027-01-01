// Operators that torch gives in two calls: it asks the device for a new tensor, then
// for the values in it (`out=`), which is the form the other files register. Registered
// here as one: torch's own two calls the first times, and a kept call (kept.hpp) from
// then on, which makes the result with its commands.
#include <string>

#include <ATen/CompositeExplicitAutogradNonFunctionalFunctions.h>
#include <ATen/Operators.h>

#include "bridge/recorder.hpp"
#include "face/op.hpp"

namespace knn::face {
    namespace {

        namespace made = at::compositeexplicitautogradnonfunctional;

        template <class Op>
        void whole(torch::Library& m, typename Op::schema* call) {
            std::string name = std::string(Op::name).substr(sizeof("aten::") - 1);
            if (*Op::overload_name != 0) {
                name += std::string(".") + Op::overload_name;
            }
            op(m, lasting(name), call);
        }

    }  // namespace

    TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
        whole<at::_ops::acos>(m, &made::acos);
        whole<at::_ops::acosh>(m, &made::acosh);
        whole<at::_ops::adaptive_max_pool2d>(m, &made::adaptive_max_pool2d);
        whole<at::_ops::adaptive_max_pool2d_backward>(
            m, &made::adaptive_max_pool2d_backward
        );
        whole<at::_ops::adaptive_max_pool3d>(m, &made::adaptive_max_pool3d);
        whole<at::_ops::adaptive_max_pool3d_backward>(
            m, &made::adaptive_max_pool3d_backward
        );
        whole<at::_ops::add_Tensor>(m, &made::add);
        whole<at::_ops::addcdiv>(m, &made::addcdiv);
        whole<at::_ops::addcmul>(m, &made::addcmul);
        whole<at::_ops::addmm>(m, &made::addmm);
        whole<at::_ops::_addmm_activation>(m, &made::_addmm_activation);
        whole<at::_ops::addmv>(m, &made::addmv);
        whole<at::_ops::all>(m, &made::all);
        whole<at::_ops::all_dim>(m, &made::all);
        whole<at::_ops::all_dims>(m, &made::all);
        whole<at::_ops::amax>(m, &made::amax);
        whole<at::_ops::amin>(m, &made::amin);
        whole<at::_ops::aminmax>(m, &made::aminmax);
        whole<at::_ops::any>(m, &made::any);
        whole<at::_ops::any_dim>(m, &made::any);
        whole<at::_ops::any_dims>(m, &made::any);
        whole<at::_ops::argmax>(m, &made::argmax);
        whole<at::_ops::argmin>(m, &made::argmin);
        whole<at::_ops::asin>(m, &made::asin);
        whole<at::_ops::asinh>(m, &made::asinh);
        whole<at::_ops::atan>(m, &made::atan);
        whole<at::_ops::atan2>(m, &made::atan2);
        whole<at::_ops::atanh>(m, &made::atanh);
        whole<at::_ops::avg_pool2d>(m, &made::avg_pool2d);
        whole<at::_ops::avg_pool2d_backward>(m, &made::avg_pool2d_backward);
        whole<at::_ops::avg_pool3d>(m, &made::avg_pool3d);
        whole<at::_ops::avg_pool3d_backward>(m, &made::avg_pool3d_backward);
        whole<at::_ops::bitwise_and_Tensor>(m, &made::bitwise_and);
        whole<at::_ops::bitwise_left_shift_Tensor>(m, &made::bitwise_left_shift);
        whole<at::_ops::bitwise_not>(m, &made::bitwise_not);
        whole<at::_ops::bitwise_or_Tensor>(m, &made::bitwise_or);
        whole<at::_ops::bitwise_right_shift_Tensor>(m, &made::bitwise_right_shift);
        whole<at::_ops::bitwise_xor_Tensor>(m, &made::bitwise_xor);
        whole<at::_ops::bmm>(m, &made::bmm);
        whole<at::_ops::cat>(m, &made::cat);
        whole<at::_ops::ceil>(m, &made::ceil);
        whole<at::_ops::clamp>(m, &made::clamp);
        whole<at::_ops::clamp_Tensor>(m, &made::clamp);
        whole<at::_ops::clamp_max>(m, &made::clamp_max);
        whole<at::_ops::clamp_max_Tensor>(m, &made::clamp_max);
        whole<at::_ops::clamp_min>(m, &made::clamp_min);
        whole<at::_ops::clamp_min_Tensor>(m, &made::clamp_min);
        whole<at::_ops::copysign_Tensor>(m, &made::copysign);
        whole<at::_ops::cos>(m, &made::cos);
        whole<at::_ops::cosh>(m, &made::cosh);
        whole<at::_ops::cumprod>(m, &made::cumprod);
        whole<at::_ops::cumsum>(m, &made::cumsum);
        whole<at::_ops::digamma>(m, &made::digamma);
        whole<at::_ops::div_Tensor>(m, &made::div);
        whole<at::_ops::div_Tensor_mode>(m, &made::div);
        whole<at::_ops::elu>(m, &made::elu);
        whole<at::_ops::elu_backward>(m, &made::elu_backward);
        whole<at::_ops::eq_Scalar>(m, &made::eq);
        whole<at::_ops::eq_Tensor>(m, &made::eq);
        whole<at::_ops::erf>(m, &made::erf);
        whole<at::_ops::erfc>(m, &made::erfc);
        whole<at::_ops::erfinv>(m, &made::erfinv);
        whole<at::_ops::exp>(m, &made::exp);
        whole<at::_ops::exp2>(m, &made::exp2);
        whole<at::_ops::expm1>(m, &made::expm1);
        whole<at::_ops::floor>(m, &made::floor);
        whole<at::_ops::fmax>(m, &made::fmax);
        whole<at::_ops::fmin>(m, &made::fmin);
        whole<at::_ops::fmod_Tensor>(m, &made::fmod);
        whole<at::_ops::frac>(m, &made::frac);
        whole<at::_ops::gather>(m, &made::gather);
        whole<at::_ops::gcd>(m, &made::gcd);
        whole<at::_ops::ge_Scalar>(m, &made::ge);
        whole<at::_ops::ge_Tensor>(m, &made::ge);
        whole<at::_ops::gelu>(m, &made::gelu);
        whole<at::_ops::gelu_backward>(m, &made::gelu_backward);
        whole<at::_ops::glu>(m, &made::glu);
        whole<at::_ops::gt_Scalar>(m, &made::gt);
        whole<at::_ops::gt_Tensor>(m, &made::gt);
        whole<at::_ops::hardshrink>(m, &made::hardshrink);
        whole<at::_ops::hardshrink_backward>(m, &made::hardshrink_backward);
        whole<at::_ops::hardsigmoid>(m, &made::hardsigmoid);
        whole<at::_ops::hardsigmoid_backward>(m, &made::hardsigmoid_backward);
        whole<at::_ops::heaviside>(m, &made::heaviside);
        whole<at::_ops::hypot>(m, &made::hypot);
        whole<at::_ops::i0>(m, &made::i0);
        whole<at::_ops::index_add>(m, &made::index_add);
        whole<at::_ops::index_copy>(m, &made::index_copy);
        whole<at::_ops::index_reduce>(m, &made::index_reduce);
        whole<at::_ops::isin_Scalar_Tensor>(m, &made::isin);
        whole<at::_ops::isin_Tensor_Scalar>(m, &made::isin);
        whole<at::_ops::isin_Tensor_Tensor>(m, &made::isin);
        whole<at::_ops::isneginf>(m, &made::isneginf);
        whole<at::_ops::isposinf>(m, &made::isposinf);
        whole<at::_ops::lcm>(m, &made::lcm);
        whole<at::_ops::le_Scalar>(m, &made::le);
        whole<at::_ops::le_Tensor>(m, &made::le);
        whole<at::_ops::leaky_relu>(m, &made::leaky_relu);
        whole<at::_ops::leaky_relu_backward>(m, &made::leaky_relu_backward);
        whole<at::_ops::lerp_Scalar>(m, &made::lerp);
        whole<at::_ops::lerp_Tensor>(m, &made::lerp);
        whole<at::_ops::lgamma>(m, &made::lgamma);
        whole<at::_ops::linalg_cross>(m, &made::linalg_cross);
        whole<at::_ops::_linalg_solve_ex>(m, &made::_linalg_solve_ex);
        whole<at::_ops::linalg_vector_norm>(m, &made::linalg_vector_norm);
        whole<at::_ops::log>(m, &made::log);
        whole<at::_ops::log10>(m, &made::log10);
        whole<at::_ops::log1p>(m, &made::log1p);
        whole<at::_ops::log2>(m, &made::log2);
        whole<at::_ops::_log_softmax>(m, &made::_log_softmax);
        whole<at::_ops::_log_softmax_backward_data>(
            m, &made::_log_softmax_backward_data
        );
        whole<at::_ops::logaddexp>(m, &made::logaddexp);
        whole<at::_ops::logaddexp2>(m, &made::logaddexp2);
        whole<at::_ops::logit_backward>(m, &made::logit_backward);
        whole<at::_ops::lt_Scalar>(m, &made::lt);
        whole<at::_ops::lt_Tensor>(m, &made::lt);
        whole<at::_ops::max_dim>(m, &made::max);
        whole<at::_ops::max_pool2d_with_indices>(m, &made::max_pool2d_with_indices);
        whole<at::_ops::max_pool2d_with_indices_backward>(
            m, &made::max_pool2d_with_indices_backward
        );
        whole<at::_ops::maximum>(m, &made::maximum);
        whole<at::_ops::mean_dim>(m, &made::mean);
        whole<at::_ops::min_dim>(m, &made::min);
        whole<at::_ops::minimum>(m, &made::minimum);
        whole<at::_ops::mish>(m, &made::mish);
        whole<at::_ops::mm>(m, &made::mm);
        whole<at::_ops::mul_Tensor>(m, &made::mul);
        whole<at::_ops::ne_Scalar>(m, &made::ne);
        whole<at::_ops::ne_Tensor>(m, &made::ne);
        whole<at::_ops::neg>(m, &made::neg);
        whole<at::_ops::nextafter>(m, &made::nextafter);
        whole<at::_ops::nll_loss_backward>(m, &made::nll_loss_backward_symint);
        whole<at::_ops::nll_loss_forward>(m, &made::nll_loss_forward_symint);
        whole<at::_ops::norm_ScalarOpt_dim>(m, &made::norm);
        whole<at::_ops::norm_ScalarOpt_dim_dtype>(m, &made::norm);
        whole<at::_ops::polygamma>(m, &made::polygamma);
        whole<at::_ops::pow_Scalar>(m, &made::pow);
        whole<at::_ops::pow_Tensor_Scalar>(m, &made::pow);
        whole<at::_ops::pow_Tensor_Tensor>(m, &made::pow);
        whole<at::_ops::prod_dim_int>(m, &made::prod);
        whole<at::_ops::reciprocal>(m, &made::reciprocal);
        whole<at::_ops::reflection_pad1d>(m, &made::reflection_pad1d_symint);
        whole<at::_ops::reflection_pad1d_backward>(
            m, &made::reflection_pad1d_backward_symint
        );
        whole<at::_ops::reflection_pad3d>(m, &made::reflection_pad3d_symint);
        whole<at::_ops::reflection_pad3d_backward>(
            m, &made::reflection_pad3d_backward_symint
        );
        whole<at::_ops::remainder_Tensor>(m, &made::remainder);
        whole<at::_ops::renorm>(m, &made::renorm);
        whole<at::_ops::replication_pad1d>(m, &made::replication_pad1d_symint);
        whole<at::_ops::replication_pad1d_backward>(
            m, &made::replication_pad1d_backward_symint
        );
        whole<at::_ops::replication_pad2d>(m, &made::replication_pad2d_symint);
        whole<at::_ops::replication_pad3d>(m, &made::replication_pad3d_symint);
        whole<at::_ops::round>(m, &made::round);
        whole<at::_ops::round_decimals>(m, &made::round);
        whole<at::_ops::rsqrt>(m, &made::rsqrt);
        whole<at::_ops::scatter_reduce>(m, &made::scatter);
        whole<at::_ops::scatter_src>(m, &made::scatter);
        whole<at::_ops::scatter_value>(m, &made::scatter);
        whole<at::_ops::scatter_value_reduce>(m, &made::scatter);
        whole<at::_ops::scatter_add>(m, &made::scatter_add);
        whole<at::_ops::scatter_reduce_two>(m, &made::scatter_reduce);
        whole<at::_ops::sgn>(m, &made::sgn);
        whole<at::_ops::sigmoid>(m, &made::sigmoid);
        whole<at::_ops::sigmoid_backward>(m, &made::sigmoid_backward);
        whole<at::_ops::sign>(m, &made::sign);
        whole<at::_ops::signbit>(m, &made::signbit);
        whole<at::_ops::silu>(m, &made::silu);
        whole<at::_ops::sin>(m, &made::sin);
        whole<at::_ops::sinc>(m, &made::sinc);
        whole<at::_ops::sinh>(m, &made::sinh);
        whole<at::_ops::_softmax>(m, &made::_softmax);
        whole<at::_ops::_softmax_backward_data>(m, &made::_softmax_backward_data);
        whole<at::_ops::softplus>(m, &made::softplus);
        whole<at::_ops::softplus_backward>(m, &made::softplus_backward);
        whole<at::_ops::softshrink>(m, &made::softshrink);
        whole<at::_ops::softshrink_backward>(m, &made::softshrink_backward);
        whole<at::_ops::sort_stable>(m, &made::sort);
        whole<at::_ops::special_entr>(m, &made::special_entr);
        whole<at::_ops::special_i0e>(m, &made::special_i0e);
        whole<at::_ops::special_i1>(m, &made::special_i1);
        whole<at::_ops::special_i1e>(m, &made::special_i1e);
        whole<at::_ops::special_modified_bessel_i0>(
            m, &made::special_modified_bessel_i0
        );
        whole<at::_ops::special_modified_bessel_i1>(
            m, &made::special_modified_bessel_i1
        );
        whole<at::_ops::special_ndtri>(m, &made::special_ndtri);
        whole<at::_ops::special_xlog1py>(m, &made::special_xlog1py);
        whole<at::_ops::special_zeta>(m, &made::special_zeta);
        whole<at::_ops::sqrt>(m, &made::sqrt);
        whole<at::_ops::sub_Tensor>(m, &made::sub);
        whole<at::_ops::sum_dim_IntList>(m, &made::sum);
        whole<at::_ops::tan>(m, &made::tan);
        whole<at::_ops::tanh>(m, &made::tanh);
        whole<at::_ops::tanh_backward>(m, &made::tanh_backward);
        whole<at::_ops::threshold>(m, &made::threshold);
        whole<at::_ops::threshold_backward>(m, &made::threshold_backward);
        whole<at::_ops::topk>(m, &made::topk_symint);
        whole<at::_ops::triangular_solve>(m, &made::triangular_solve);
        whole<at::_ops::tril>(m, &made::tril_symint);
        whole<at::_ops::triu>(m, &made::triu_symint);
        whole<at::_ops::trunc>(m, &made::trunc);
        whole<at::_ops::upsample_bicubic2d>(m, &made::upsample_bicubic2d_symint);
        whole<at::_ops::_upsample_bicubic2d_aa>(
            m, &made::_upsample_bicubic2d_aa_symint
        );
        whole<at::_ops::_upsample_bicubic2d_aa_backward>(
            m, &made::_upsample_bicubic2d_aa_backward_symint
        );
        whole<at::_ops::upsample_bicubic2d_backward>(
            m, &made::upsample_bicubic2d_backward_symint
        );
        whole<at::_ops::upsample_bilinear2d>(m, &made::upsample_bilinear2d_symint);
        whole<at::_ops::_upsample_bilinear2d_aa>(
            m, &made::_upsample_bilinear2d_aa_symint
        );
        whole<at::_ops::_upsample_bilinear2d_aa_backward>(
            m, &made::_upsample_bilinear2d_aa_backward_symint
        );
        whole<at::_ops::upsample_bilinear2d_backward>(
            m, &made::upsample_bilinear2d_backward_symint
        );
        whole<at::_ops::upsample_linear1d>(m, &made::upsample_linear1d_symint);
        whole<at::_ops::upsample_linear1d_backward>(
            m, &made::upsample_linear1d_backward_symint
        );
        whole<at::_ops::upsample_nearest1d>(m, &made::upsample_nearest1d_symint);
        whole<at::_ops::upsample_nearest1d_backward>(
            m, &made::upsample_nearest1d_backward_symint
        );
        whole<at::_ops::upsample_nearest2d>(m, &made::upsample_nearest2d_symint);
        whole<at::_ops::upsample_nearest2d_backward>(
            m, &made::upsample_nearest2d_backward_symint
        );
        whole<at::_ops::upsample_nearest3d>(m, &made::upsample_nearest3d_symint);
        whole<at::_ops::upsample_nearest3d_backward>(
            m, &made::upsample_nearest3d_backward_symint
        );
        whole<at::_ops::_upsample_nearest_exact1d>(
            m, &made::_upsample_nearest_exact1d_symint
        );
        whole<at::_ops::_upsample_nearest_exact1d_backward>(
            m, &made::_upsample_nearest_exact1d_backward_symint
        );
        whole<at::_ops::_upsample_nearest_exact2d>(
            m, &made::_upsample_nearest_exact2d_symint
        );
        whole<at::_ops::_upsample_nearest_exact2d_backward>(
            m, &made::_upsample_nearest_exact2d_backward_symint
        );
        whole<at::_ops::_upsample_nearest_exact3d>(
            m, &made::_upsample_nearest_exact3d_symint
        );
        whole<at::_ops::_upsample_nearest_exact3d_backward>(
            m, &made::_upsample_nearest_exact3d_backward_symint
        );
        whole<at::_ops::upsample_trilinear3d>(m, &made::upsample_trilinear3d_symint);
        whole<at::_ops::upsample_trilinear3d_backward>(
            m, &made::upsample_trilinear3d_backward_symint
        );
        whole<at::_ops::xlogy_Tensor>(m, &made::xlogy);
    }

}  // namespace knn::face

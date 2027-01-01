#include "face/outs.hpp"

#include <map>
#include <string>
#include <typeinfo>

#include <ATen/MemoryOverlap.h>
#include <ATen/MetaFunctions.h>
#include <ATen/Operators.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/native/Resize.h>

namespace knn::face::outs {

    namespace {

        struct Asked {
            void* function;
            const std::type_info* type;
        };

        // A schema's type with its sizes as numbers, as kernels take them.
        template <class T>
        struct Plain {
            using type = T;
        };

        template <>
        struct Plain<c10::SymInt> {
            using type = int64_t;
        };

        template <>
        struct Plain<c10::SymIntArrayRef> {
            using type = at::IntArrayRef;
        };

        template <class R, class... Args>
        struct Plain<R(Args...)> {
            using type = R(typename Plain<Args>::type...);
        };

        template <class Op, class F = typename Plain<typename Op::schema>::type>
        void add(std::map<std::string, Asked>& to, F* f) {
            to[std::string(Op::name) + "." + Op::overload_name] = {
                reinterpret_cast<void*>(f), &typeid(F)
            };
        }

        // torch's own asks the meta device for the first slice of a source without one.
        at::Tensor& index_add(
            const at::Tensor& self,
            int64_t dim,
            const at::Tensor& index,
            const at::Tensor& source,
            const at::Scalar& alpha,
            at::Tensor& out
        ) {
            if (index.numel() != 0) {
                return at::meta::index_add_outf(self, dim, index, source, alpha, out);
            }
            at::maybe_wrap_dim(dim, self.dim());
            at::native::resize_output(out, self.sizes());
            return out;
        }

        // Every structured operator whose out= form has a kernel here.
        const std::map<std::string, Asked>& structured() {
            static const auto all = [] {
                std::map<std::string, Asked> to;
                add<at::_ops::acos_out>(to, &at::meta::acos_outf);
                add<at::_ops::acosh_out>(to, &at::meta::acosh_outf);
                add<at::_ops::adaptive_max_pool2d_out>(
                    to, &at::meta::adaptive_max_pool2d_outf
                );
                add<at::_ops::adaptive_max_pool2d_backward_grad_input>(
                    to, &at::meta::adaptive_max_pool2d_backward_outf
                );
                add<at::_ops::adaptive_max_pool3d_out>(
                    to, &at::meta::adaptive_max_pool3d_outf
                );
                add<at::_ops::adaptive_max_pool3d_backward_grad_input>(
                    to, &at::meta::adaptive_max_pool3d_backward_outf
                );
                add<at::_ops::add_out>(to, &at::meta::add_outf);
                add<at::_ops::addcdiv_out>(to, &at::meta::addcdiv_outf);
                add<at::_ops::addcmul_out>(to, &at::meta::addcmul_outf);
                add<at::_ops::addmm_out>(to, &at::meta::addmm_outf);
                add<at::_ops::_addmm_activation_out>(
                    to, &at::meta::_addmm_activation_outf
                );
                add<at::_ops::addmv_out>(to, &at::meta::addmv_outf);
                add<at::_ops::all_all_out>(to, &at::meta::all_outf);
                add<at::_ops::all_dims_out>(to, &at::meta::all_outf);
                add<at::_ops::all_out>(to, &at::meta::all_outf);
                add<at::_ops::amax_out>(to, &at::meta::amax_outf);
                add<at::_ops::amin_out>(to, &at::meta::amin_outf);
                add<at::_ops::aminmax_out>(to, &at::meta::aminmax_outf);
                add<at::_ops::any_all_out>(to, &at::meta::any_outf);
                add<at::_ops::any_dims_out>(to, &at::meta::any_outf);
                add<at::_ops::any_out>(to, &at::meta::any_outf);
                add<at::_ops::argmax_out>(to, &at::meta::argmax_outf);
                add<at::_ops::argmin_out>(to, &at::meta::argmin_outf);
                add<at::_ops::asin_out>(to, &at::meta::asin_outf);
                add<at::_ops::asinh_out>(to, &at::meta::asinh_outf);
                add<at::_ops::atan_out>(to, &at::meta::atan_outf);
                add<at::_ops::atan2_out>(to, &at::meta::atan2_outf);
                add<at::_ops::atanh_out>(to, &at::meta::atanh_outf);
                add<at::_ops::avg_pool2d_out>(to, &at::meta::avg_pool2d_outf);
                add<at::_ops::avg_pool2d_backward_grad_input>(
                    to, &at::meta::avg_pool2d_backward_outf
                );
                add<at::_ops::avg_pool3d_out>(to, &at::meta::avg_pool3d_outf);
                add<at::_ops::avg_pool3d_backward_grad_input>(
                    to, &at::meta::avg_pool3d_backward_outf
                );
                add<at::_ops::baddbmm_out>(to, &at::meta::baddbmm_outf);
                add<at::_ops::bitwise_and_Tensor_out>(to, &at::meta::bitwise_and_outf);
                add<at::_ops::bitwise_left_shift_Tensor_out>(
                    to, &at::meta::bitwise_left_shift_outf
                );
                add<at::_ops::bitwise_not_out>(to, &at::meta::bitwise_not_outf);
                add<at::_ops::bitwise_or_Tensor_out>(to, &at::meta::bitwise_or_outf);
                add<at::_ops::bitwise_right_shift_Tensor_out>(
                    to, &at::meta::bitwise_right_shift_outf
                );
                add<at::_ops::bitwise_xor_Tensor_out>(to, &at::meta::bitwise_xor_outf);
                add<at::_ops::bmm_out>(to, &at::meta::bmm_outf);
                add<at::_ops::cat_out>(to, &at::meta::cat_outf);
                add<at::_ops::ceil_out>(to, &at::meta::ceil_outf);
                add<at::_ops::clamp_Tensor_out>(to, &at::meta::clamp_outf);
                add<at::_ops::clamp_out>(to, &at::meta::clamp_outf);
                add<at::_ops::clamp_max_Tensor_out>(to, &at::meta::clamp_max_outf);
                add<at::_ops::clamp_max_out>(to, &at::meta::clamp_max_outf);
                add<at::_ops::clamp_min_Tensor_out>(to, &at::meta::clamp_min_outf);
                add<at::_ops::clamp_min_out>(to, &at::meta::clamp_min_outf);
                add<at::_ops::copysign_out>(to, &at::meta::copysign_outf);
                add<at::_ops::cos_out>(to, &at::meta::cos_outf);
                add<at::_ops::cosh_out>(to, &at::meta::cosh_outf);
                add<at::_ops::cumprod_out>(to, &at::meta::cumprod_outf);
                add<at::_ops::cumsum_out>(to, &at::meta::cumsum_outf);
                add<at::_ops::digamma_out>(to, &at::meta::digamma_outf);
                add<at::_ops::div_out>(to, &at::meta::div_outf);
                add<at::_ops::div_out_mode>(to, &at::meta::div_outf);
                add<at::_ops::elu_out>(to, &at::meta::elu_outf);
                add<at::_ops::elu_backward_grad_input>(
                    to, &at::meta::elu_backward_outf
                );
                add<at::_ops::eq_Scalar_out>(to, &at::meta::eq_outf);
                add<at::_ops::eq_Tensor_out>(to, &at::meta::eq_outf);
                add<at::_ops::erf_out>(to, &at::meta::erf_outf);
                add<at::_ops::erfc_out>(to, &at::meta::erfc_outf);
                add<at::_ops::erfinv_out>(to, &at::meta::erfinv_outf);
                add<at::_ops::exp_out>(to, &at::meta::exp_outf);
                add<at::_ops::exp2_out>(to, &at::meta::exp2_outf);
                add<at::_ops::expm1_out>(to, &at::meta::expm1_outf);
                add<at::_ops::floor_out>(to, &at::meta::floor_outf);
                add<at::_ops::fmax_out>(to, &at::meta::fmax_outf);
                add<at::_ops::fmin_out>(to, &at::meta::fmin_outf);
                add<at::_ops::fmod_Tensor_out>(to, &at::meta::fmod_outf);
                add<at::_ops::frac_out>(to, &at::meta::frac_outf);
                add<at::_ops::gather_out>(to, &at::meta::gather_outf);
                add<at::_ops::gcd_out>(to, &at::meta::gcd_outf);
                add<at::_ops::ge_Scalar_out>(to, &at::meta::ge_outf);
                add<at::_ops::ge_Tensor_out>(to, &at::meta::ge_outf);
                add<at::_ops::gelu_out>(to, &at::meta::gelu_outf);
                add<at::_ops::gelu_backward_grad_input>(
                    to, &at::meta::gelu_backward_outf
                );
                add<at::_ops::glu_out>(to, &at::meta::glu_outf);
                add<at::_ops::gt_Scalar_out>(to, &at::meta::gt_outf);
                add<at::_ops::gt_Tensor_out>(to, &at::meta::gt_outf);
                add<at::_ops::hardshrink_out>(to, &at::meta::hardshrink_outf);
                add<at::_ops::hardshrink_backward_grad_input>(
                    to, &at::meta::hardshrink_backward_outf
                );
                add<at::_ops::hardsigmoid_out>(to, &at::meta::hardsigmoid_outf);
                add<at::_ops::hardsigmoid_backward_grad_input>(
                    to, &at::meta::hardsigmoid_backward_outf
                );
                add<at::_ops::heaviside_out>(to, &at::meta::heaviside_outf);
                add<at::_ops::hypot_out>(to, &at::meta::hypot_outf);
                add<at::_ops::i0_out>(to, &at::meta::i0_outf);
                add<at::_ops::index_Tensor_out>(to, &at::meta::index_outf);
                add<at::_ops::index_add_out>(to, &index_add);
                add<at::_ops::index_copy_out>(to, &at::meta::index_copy_outf);
                add<at::_ops::index_reduce_out>(to, &at::meta::index_reduce_outf);
                add<at::_ops::isin_Scalar_Tensor_out>(to, &at::meta::isin_outf);
                add<at::_ops::isin_Tensor_Scalar_out>(to, &at::meta::isin_outf);
                add<at::_ops::isin_Tensor_Tensor_out>(to, &at::meta::isin_outf);
                add<at::_ops::isneginf_out>(to, &at::meta::isneginf_outf);
                add<at::_ops::isposinf_out>(to, &at::meta::isposinf_outf);
                add<at::_ops::lcm_out>(to, &at::meta::lcm_outf);
                add<at::_ops::le_Scalar_out>(to, &at::meta::le_outf);
                add<at::_ops::le_Tensor_out>(to, &at::meta::le_outf);
                add<at::_ops::leaky_relu_out>(to, &at::meta::leaky_relu_outf);
                add<at::_ops::leaky_relu_backward_grad_input>(
                    to, &at::meta::leaky_relu_backward_outf
                );
                add<at::_ops::lerp_Scalar_out>(to, &at::meta::lerp_outf);
                add<at::_ops::lerp_Tensor_out>(to, &at::meta::lerp_outf);
                add<at::_ops::lgamma_out>(to, &at::meta::lgamma_outf);
                add<at::_ops::linalg_cross_out>(to, &at::meta::linalg_cross_outf);
                add<at::_ops::_linalg_solve_ex_result>(
                    to, &at::meta::_linalg_solve_ex_outf
                );
                add<at::_ops::linalg_vector_norm_out>(
                    to, &at::meta::linalg_vector_norm_outf
                );
                add<at::_ops::log_out>(to, &at::meta::log_outf);
                add<at::_ops::log10_out>(to, &at::meta::log10_outf);
                add<at::_ops::log1p_out>(to, &at::meta::log1p_outf);
                add<at::_ops::log2_out>(to, &at::meta::log2_outf);
                add<at::_ops::_log_softmax_out>(to, &at::meta::_log_softmax_outf);
                add<at::_ops::_log_softmax_backward_data_out>(
                    to, &at::meta::_log_softmax_backward_data_outf
                );
                add<at::_ops::logaddexp_out>(to, &at::meta::logaddexp_outf);
                add<at::_ops::logaddexp2_out>(to, &at::meta::logaddexp2_outf);
                add<at::_ops::logit_backward_grad_input>(
                    to, &at::meta::logit_backward_outf
                );
                add<at::_ops::lt_Scalar_out>(to, &at::meta::lt_outf);
                add<at::_ops::lt_Tensor_out>(to, &at::meta::lt_outf);
                add<at::_ops::max_dim_max>(to, &at::meta::max_outf);
                add<at::_ops::max_pool2d_with_indices_out>(
                    to, &at::meta::max_pool2d_with_indices_outf
                );
                add<at::_ops::max_pool2d_with_indices_backward_grad_input>(
                    to, &at::meta::max_pool2d_with_indices_backward_outf
                );
                add<at::_ops::maximum_out>(to, &at::meta::maximum_outf);
                add<at::_ops::mean_out>(to, &at::meta::mean_outf);
                add<at::_ops::min_dim_min>(to, &at::meta::min_outf);
                add<at::_ops::minimum_out>(to, &at::meta::minimum_outf);
                add<at::_ops::mish_out>(to, &at::meta::mish_outf);
                add<at::_ops::mm_out>(to, &at::meta::mm_outf);
                add<at::_ops::mse_loss_out>(to, &at::meta::mse_loss_outf);
                add<at::_ops::mul_out>(to, &at::meta::mul_outf);
                add<at::_ops::ne_Scalar_out>(to, &at::meta::ne_outf);
                add<at::_ops::ne_Tensor_out>(to, &at::meta::ne_outf);
                add<at::_ops::neg_out>(to, &at::meta::neg_outf);
                add<at::_ops::nextafter_out>(to, &at::meta::nextafter_outf);
                add<at::_ops::nll_loss_backward_grad_input>(
                    to, &at::meta::nll_loss_backward_outf
                );
                add<at::_ops::nll_loss_forward_output>(
                    to, &at::meta::nll_loss_forward_outf
                );
                add<at::_ops::norm_dtype_out>(to, &at::meta::norm_outf);
                add<at::_ops::norm_out>(to, &at::meta::norm_outf);
                add<at::_ops::polygamma_out>(to, &at::meta::polygamma_outf);
                add<at::_ops::pow_Scalar_out>(to, &at::meta::pow_outf);
                add<at::_ops::pow_Tensor_Scalar_out>(to, &at::meta::pow_outf);
                add<at::_ops::pow_Tensor_Tensor_out>(to, &at::meta::pow_outf);
                add<at::_ops::prod_int_out>(to, &at::meta::prod_outf);
                add<at::_ops::reciprocal_out>(to, &at::meta::reciprocal_outf);
                add<at::_ops::reflection_pad1d_out>(
                    to, &at::meta::reflection_pad1d_outf
                );
                add<at::_ops::reflection_pad1d_backward_grad_input>(
                    to, &at::meta::reflection_pad1d_backward_outf
                );
                add<at::_ops::reflection_pad3d_out>(
                    to, &at::meta::reflection_pad3d_outf
                );
                add<at::_ops::reflection_pad3d_backward_grad_input>(
                    to, &at::meta::reflection_pad3d_backward_outf
                );
                add<at::_ops::remainder_Tensor_out>(to, &at::meta::remainder_outf);
                add<at::_ops::renorm_out>(to, &at::meta::renorm_outf);
                add<at::_ops::replication_pad1d_out>(
                    to, &at::meta::replication_pad1d_outf
                );
                add<at::_ops::replication_pad1d_backward_grad_input>(
                    to, &at::meta::replication_pad1d_backward_outf
                );
                add<at::_ops::replication_pad2d_out>(
                    to, &at::meta::replication_pad2d_outf
                );
                add<at::_ops::replication_pad3d_out>(
                    to, &at::meta::replication_pad3d_outf
                );
                add<at::_ops::round_decimals_out>(to, &at::meta::round_outf);
                add<at::_ops::round_out>(to, &at::meta::round_outf);
                add<at::_ops::rsqrt_out>(to, &at::meta::rsqrt_outf);
                add<at::_ops::scatter_reduce_out>(to, &at::meta::scatter_outf);
                add<at::_ops::scatter_src_out>(to, &at::meta::scatter_outf);
                add<at::_ops::scatter_value_out>(to, &at::meta::scatter_outf);
                add<at::_ops::scatter_value_reduce_out>(to, &at::meta::scatter_outf);
                add<at::_ops::scatter_add_out>(to, &at::meta::scatter_add_outf);
                add<at::_ops::scatter_reduce_two_out>(
                    to, &at::meta::scatter_reduce_outf
                );
                add<at::_ops::sgn_out>(to, &at::meta::sgn_outf);
                add<at::_ops::sigmoid_out>(to, &at::meta::sigmoid_outf);
                add<at::_ops::sigmoid_backward_grad_input>(
                    to, &at::meta::sigmoid_backward_outf
                );
                add<at::_ops::sign_out>(to, &at::meta::sign_outf);
                add<at::_ops::signbit_out>(to, &at::meta::signbit_outf);
                add<at::_ops::silu_out>(to, &at::meta::silu_outf);
                add<at::_ops::silu_backward_grad_input>(
                    to, &at::meta::silu_backward_outf
                );
                add<at::_ops::sin_out>(to, &at::meta::sin_outf);
                add<at::_ops::sinc_out>(to, &at::meta::sinc_outf);
                add<at::_ops::sinh_out>(to, &at::meta::sinh_outf);
                add<at::_ops::smooth_l1_loss_out>(to, &at::meta::smooth_l1_loss_outf);
                add<at::_ops::_softmax_out>(to, &at::meta::_softmax_outf);
                add<at::_ops::_softmax_backward_data_out>(
                    to, &at::meta::_softmax_backward_data_outf
                );
                add<at::_ops::softplus_out>(to, &at::meta::softplus_outf);
                add<at::_ops::softplus_backward_grad_input>(
                    to, &at::meta::softplus_backward_outf
                );
                add<at::_ops::softshrink_out>(to, &at::meta::softshrink_outf);
                add<at::_ops::softshrink_backward_grad_input>(
                    to, &at::meta::softshrink_backward_outf
                );
                add<at::_ops::sort_values_stable>(to, &at::meta::sort_outf);
                add<at::_ops::special_entr_out>(to, &at::meta::special_entr_outf);
                add<at::_ops::special_i0e_out>(to, &at::meta::special_i0e_outf);
                add<at::_ops::special_i1_out>(to, &at::meta::special_i1_outf);
                add<at::_ops::special_i1e_out>(to, &at::meta::special_i1e_outf);
                add<at::_ops::special_modified_bessel_i0_out>(
                    to, &at::meta::special_modified_bessel_i0_outf
                );
                add<at::_ops::special_modified_bessel_i1_out>(
                    to, &at::meta::special_modified_bessel_i1_outf
                );
                add<at::_ops::special_ndtri_out>(to, &at::meta::special_ndtri_outf);
                add<at::_ops::special_xlog1py_out>(to, &at::meta::special_xlog1py_outf);
                add<at::_ops::special_zeta_out>(to, &at::meta::special_zeta_outf);
                add<at::_ops::sqrt_out>(to, &at::meta::sqrt_outf);
                add<at::_ops::sub_out>(to, &at::meta::sub_outf);
                add<at::_ops::sum_IntList_out>(to, &at::meta::sum_outf);
                add<at::_ops::tan_out>(to, &at::meta::tan_outf);
                add<at::_ops::tanh_out>(to, &at::meta::tanh_outf);
                add<at::_ops::tanh_backward_grad_input>(
                    to, &at::meta::tanh_backward_outf
                );
                add<at::_ops::threshold_out>(to, &at::meta::threshold_outf);
                add<at::_ops::threshold_backward_grad_input>(
                    to, &at::meta::threshold_backward_outf
                );
                add<at::_ops::topk_values>(to, &at::meta::topk_outf);
                add<at::_ops::triangular_solve_X>(
                    to, &at::meta::triangular_solve_outf
                );
                add<at::_ops::tril_out>(to, &at::meta::tril_outf);
                add<at::_ops::triu_out>(to, &at::meta::triu_outf);
                add<at::_ops::trunc_out>(to, &at::meta::trunc_outf);
                add<at::_ops::upsample_bicubic2d_out>(
                    to, &at::meta::upsample_bicubic2d_outf
                );
                add<at::_ops::_upsample_bicubic2d_aa_out>(
                    to, &at::meta::_upsample_bicubic2d_aa_outf
                );
                add<at::_ops::_upsample_bicubic2d_aa_backward_grad_input>(
                    to, &at::meta::_upsample_bicubic2d_aa_backward_outf
                );
                add<at::_ops::upsample_bicubic2d_backward_grad_input>(
                    to, &at::meta::upsample_bicubic2d_backward_outf
                );
                add<at::_ops::upsample_bilinear2d_out>(
                    to, &at::meta::upsample_bilinear2d_outf
                );
                add<at::_ops::_upsample_bilinear2d_aa_out>(
                    to, &at::meta::_upsample_bilinear2d_aa_outf
                );
                add<at::_ops::_upsample_bilinear2d_aa_backward_grad_input>(
                    to, &at::meta::_upsample_bilinear2d_aa_backward_outf
                );
                add<at::_ops::upsample_bilinear2d_backward_grad_input>(
                    to, &at::meta::upsample_bilinear2d_backward_outf
                );
                add<at::_ops::upsample_linear1d_out>(
                    to, &at::meta::upsample_linear1d_outf
                );
                add<at::_ops::upsample_linear1d_backward_grad_input>(
                    to, &at::meta::upsample_linear1d_backward_outf
                );
                add<at::_ops::upsample_nearest1d_out>(
                    to, &at::meta::upsample_nearest1d_outf
                );
                add<at::_ops::upsample_nearest1d_backward_grad_input>(
                    to, &at::meta::upsample_nearest1d_backward_outf
                );
                add<at::_ops::upsample_nearest2d_out>(
                    to, &at::meta::upsample_nearest2d_outf
                );
                add<at::_ops::upsample_nearest2d_backward_grad_input>(
                    to, &at::meta::upsample_nearest2d_backward_outf
                );
                add<at::_ops::upsample_nearest3d_out>(
                    to, &at::meta::upsample_nearest3d_outf
                );
                add<at::_ops::upsample_nearest3d_backward_grad_input>(
                    to, &at::meta::upsample_nearest3d_backward_outf
                );
                add<at::_ops::_upsample_nearest_exact1d_out>(
                    to, &at::meta::_upsample_nearest_exact1d_outf
                );
                add<at::_ops::_upsample_nearest_exact1d_backward_grad_input>(
                    to, &at::meta::_upsample_nearest_exact1d_backward_outf
                );
                add<at::_ops::_upsample_nearest_exact2d_out>(
                    to, &at::meta::_upsample_nearest_exact2d_outf
                );
                add<at::_ops::_upsample_nearest_exact2d_backward_grad_input>(
                    to, &at::meta::_upsample_nearest_exact2d_backward_outf
                );
                add<at::_ops::_upsample_nearest_exact3d_out>(
                    to, &at::meta::_upsample_nearest_exact3d_outf
                );
                add<at::_ops::_upsample_nearest_exact3d_backward_grad_input>(
                    to, &at::meta::_upsample_nearest_exact3d_backward_outf
                );
                add<at::_ops::upsample_trilinear3d_out>(
                    to, &at::meta::upsample_trilinear3d_outf
                );
                add<at::_ops::upsample_trilinear3d_backward_grad_input>(
                    to, &at::meta::upsample_trilinear3d_backward_outf
                );
                add<at::_ops::xlogy_OutTensor>(to, &at::meta::xlogy_outf);
                return to;
            }();
            return all;
        }

    }  // namespace

    void* asked(const char* name, const std::type_info& type) {
        const auto at = structured().find(std::string("aten::") + name);
        if (at == structured().end()) {
            return nullptr;
        }
        TORCH_INTERNAL_ASSERT(*at->second.type == type, name, ": of another type");
        return at->second.function;
    }

    bool given(const char* name) {
        const std::string full = std::string("aten::") + name;
        const size_t dot = full.find('.');
        if (dot == std::string::npos) {
            return false;
        }
        const auto op = c10::Dispatcher::singleton().findSchema({
            full.substr(0, dot),
            full.substr(dot + 1)
        });
        return op && op->schema().arguments().back().is_out();
    }

    at::Tensor& Shadows::operator()(const at::Tensor& t) {
        const c10::TensorImpl* const impl = t.unsafeGetTensorImpl();
        for (auto& [of, shadow] : made_) {
            if (of == impl) {
                return shadow;
            }
        }
        if (!t.defined() || !t.is_privateuseone()) {
            return made_.emplace_back(impl, t).second;
        }
        const c10::StorageImpl* const storage = t.storage().unsafeGetStorageImpl();
        auto at = std::find_if(storages_.begin(), storages_.end(), [&](const auto& s) {
            return s.first == storage;
        });
        if (at == storages_.end()) {
            storages_.emplace_back(
                storage,
                c10::Storage(
                    c10::Storage::use_byte_size_t(),
                    storage->nbytes(),
                    c10::DataPtr(nullptr, at::Device(at::kMeta)),
                    c10::GetAllocator(at::kMeta),
                    true
                )
            );
            at = storages_.end() - 1;
        }
        auto shadow = (
            at::detail::make_tensor<c10::TensorImpl>(
                c10::Storage(at->second),
                c10::DispatchKeySet(c10::DispatchKey::Meta),
                t.dtype()
            )
        );
        shadow.unsafeGetTensorImpl()->set_sizes_and_strides(
            t.sizes(), t.strides(), t.storage_offset()
        );
        return made_.emplace_back(impl, std::move(shadow)).second;
    }

    std::optional<at::Tensor> Shadows::operator()(const std::optional<at::Tensor>& t) {
        return t ? std::optional((*this)(*t)) : std::nullopt;
    }

    at::TensorList Shadows::operator()(at::TensorList list) {
        std::vector<at::Tensor>& all = lists_.emplace_back();
        for (const at::Tensor& t : list) {
            all.push_back((*this)(t));
        }
        return all;
    }

    at::ITensorListRef Shadows::operator()(const at::ITensorListRef& list) {
        std::vector<at::Tensor>& all = lists_.emplace_back();
        for (const at::Tensor& t : list) {
            all.push_back((*this)(t));
        }
        return at::ITensorListRef(all);
    }

    Indices Shadows::operator()(const Indices& list) {
        Indices all;
        for (const std::optional<at::Tensor> t : list) {
            all.push_back((*this)(t));
        }
        return all;
    }

}  // namespace knn::face::outs

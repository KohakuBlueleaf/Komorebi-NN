# What does not run on a card

Written by `python tests/face/what_runs.py`, which runs torch's own samples of 669
operators (its table `op_db`) and their gradients; those not listed run. A call that is
listed raises `NotImplementedError`. Sparse, quantized and nested tensors and the float8
dtypes are not held at all.

## On a card only

The host device runs these, and warns.

| Without a kernel | Raises in |
|---|---|
| `adaptive_max_pool2d` | `nn.functional.adaptive_max_pool1d`, `nn.functional.adaptive_max_pool2d` |
| `adaptive_max_pool3d` | `nn.functional.adaptive_max_pool3d` |
| `komorebi_nn.sdpa_varlen` | `komorebi_nn.sdpa_varlen` |
| `max_pool2d_with_indices` | `max_pool2d_with_indices_backward`, `nn.functional.max_pool1d`, `nn.functional.max_pool2d` |
| `max_pool3d_with_indices` | `nn.functional.max_pool3d` |

## On no device

`cdouble`, `chalf`, `cholesky_inverse`, `cholesky_solve`, `geqrf`, `hash_tensor`, `histogram`, `histogramdd`, `igamma`, `igammac`, `linalg.cholesky`, `linalg.cholesky_ex`, `linalg.cond`, `linalg.det`, `linalg.eig`, `linalg.eigh`, `linalg.eigvals`, `linalg.eigvalsh`, `linalg.householder_product`, `linalg.inv`, `linalg.inv_ex`, `linalg.ldl_factor`, `linalg.ldl_factor_ex`, `linalg.ldl_solve`, `linalg.lstsq`, `linalg.lstsq.grad_oriented`, `linalg.lu`, `linalg.lu_factor`, `linalg.lu_factor_ex`, `linalg.lu_solve`, `linalg.matrix_sqrth`, `linalg.pinv`, `linalg.pinv.hermitian`, `linalg.pinv.singular`, `linalg.polar`, `linalg.qr`, `linalg.slogdet`, `linalg.solve_triangular`, `linalg.svd`, `linalg.svdvals`, `linalg.tensorinv`, `logdet`, `lu`, `lu_solve`, `lu_unpack`, `matrix_exp`, `nn.functional.fractional_max_pool2d`, `nn.functional.fractional_max_pool3d`, `norm.nuc`, `ormqr`, `pca_lowrank`, `pinverse`, `special.airy_ai`, `special.bessel_j0`, `special.bessel_j1`, `special.bessel_y0`, `special.bessel_y1`, `special.chebyshev_polynomial_t`, `special.chebyshev_polynomial_u`, `special.chebyshev_polynomial_v`, `special.chebyshev_polynomial_w`, `special.erfcx`, `special.hermite_polynomial_h`, `special.hermite_polynomial_he`, `special.laguerre_polynomial_l`, `special.legendre_polynomial_p`, `special.log_ndtr`, `special.modified_bessel_k0`, `special.modified_bessel_k1`, `special.scaled_modified_bessel_k0`, `special.scaled_modified_bessel_k1`, `special.shifted_chebyshev_polynomial_t`, `special.shifted_chebyshev_polynomial_u`, `special.shifted_chebyshev_polynomial_v`, `special.shifted_chebyshev_polynomial_w`, `special.spherical_bessel_j0`, `svd`, `svd_lowrank`, `to_sparse`, `triangular_solve`

## With some arguments

`grid_sampler_2d`, `linalg.matrix_norm`, `linalg.matrix_power`, `linalg.matrix_rank`, `linalg.matrix_rank.hermitian`, `linalg.norm`, `linalg.norm.subgradients_at_zero`, `nn.functional.grid_sample`

## Their gradient

None.

## With integers

`nn.functional.avg_pool1d`, `nn.functional.avg_pool2d`, `nn.functional.avg_pool3d`, `nn.functional.conv1d`, `nn.functional.conv2d`, `nn.functional.conv3d`, `nn.functional.conv_transpose1d`, `nn.functional.conv_transpose2d`, `nn.functional.conv_transpose3d`, `nn.functional.local_response_norm`

## With complex64

`acos`, `acosh`, `addcdiv`, `addcmul`, `all`, `any`, `argwhere`, `asin`, `asinh`, `atan`, `atanh`, `block_diag`, `cos`, `cosh`, `count_nonzero`, `cross`, `cumprod`, `cumsum`, `cumulative_trapezoid`, `exp2`, `expm1`, `float_power`, `istft`, `ldexp`, `lerp`, `linalg.cross`, `linalg.vander`, `log`, `log10`, `log1p`, `log2`, `logaddexp`, `logcumsumexp`, `logical_and`, `logical_not`, `logical_or`, `logical_xor`, `logsumexp`, `masked.cumprod`, `masked.cumsum`, `masked.logsumexp`, `masked.prod`, `masked.std`, `masked_fill`, `mean`, `nan_to_num`, `nn.functional.l1_loss`, `nn.functional.pad.reflect`, `nn.functional.pad.replicate`, `nn.functional.pad.replicate_negative`, `nn.functional.rms_norm`, `nn.functional.silu.complex`, `nn.functional.tanhshrink`, `nonzero`, `nonzero_static`, `pow`, `prod`, `reciprocal`, `rsqrt`, `sigmoid`, `sin`, `sinc`, `sinh`, `sqrt`, `square`, `std`, `std.unbiased`, `std_mean`, `std_mean.unbiased`, `stft`, `tan`, `tanh`, `var`, `var.unbiased`, `var_mean`, `var_mean.unbiased`

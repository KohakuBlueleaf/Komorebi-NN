"""What test_operators.py treats apart, and why."""

import torch

#: Their values are random or undefined; test_cards.py checks the distributions.
RANDOM = {
    "bernoulli",
    "cauchy",
    "empty",
    "empty_like",
    "empty_permuted",
    "empty_strided",
    "exponential",
    "geometric",
    "log_normal",
    "multinomial",
    "new_empty",
    "new_empty_strided",
    "nn.functional.alpha_dropout",
    "nn.functional.dropout",
    "nn.functional.dropout2d",
    "nn.functional.dropout3d",
    "nn.functional.feature_alpha_dropout.with_train",
    "nn.functional.rrelu",
    "normal",
    "normal.in_place",
    "normal.number_mean",
    "rand_like",
    "randint",
    "randint_like",
    "randn",
    "randn_like",
    "uniform",
    "native_dropout_backward",
}

#: Not a comparison of the same thing.
SKIP = {
    "as_strided.partial_views",  # reads its input's base, which .to() leaves behind
    "argsort",  # positions of equal values; test_order_is_of_the_values has them
    "half",  # float16 is held as bfloat16
    "linalg.solve",  # as samplers call it: from the left, without a gradient
    "linalg.solve_ex",
    "linalg.tensorsolve",
    "sparse.mm.reduce",  # sparse layouts are not held on tt
    "sparse.sampled_addmm",
    "tensor_split",  # wants its indices on the CPU, whatever the device
}

#: Only the first result: the positions of equal values may differ. Norms: the
#: statistics are float32 on tt.
BY_VALUE = {
    "kthvalue",
    "mode",
    "sort",
    "topk",
    "msort",
    "_batch_norm_with_update",
    "_native_batch_norm_legit",
    "native_batch_norm",
    "native_group_norm",
    "native_layer_norm",
}

#: (rtol, atol).
LOOSE = {
    # bfloat16, where torch rounds between the parts or adds up in it.
    ("logspace", torch.bfloat16): (4e-2, 2e-2),
    ("logspace.tensor_overload", torch.bfloat16): (4e-2, 2e-2),
    ("nn.functional.linear_cross_entropy", torch.bfloat16): (6e-2, 2e-2),
    ("nn.functional.linear_cross_entropy.chunked", torch.bfloat16): (6e-2, 2e-2),
    ("addr", torch.bfloat16): (2e-2, 5e-2),
    ("nn.functional.linear_cross_entropy.chunked_none", torch.bfloat16): (2e-2, 1.0),
    ("native_layer_norm", torch.float32): (1e-3, 1e-3),  # one element: 0 but for noise
}

#: CTC: the CPU returns the gradient as it is after a log_softmax, tt the plain one;
#: test_models.py checks both behind a log_softmax.
NO_GRADIENT = {"nn.functional.ctc_loss"}

#: Raise NotImplementedError for some or all samples that are not complex.
MISSING = {
    "_segment_reduce.lengths",
    "_segment_reduce.offsets",
    "cdouble",
    "chalf",
    "cholesky",  # of torch before 2.15, as "qr"
    "cholesky_inverse",
    "cholesky_solve",
    "geqrf",
    "grid_sampler_2d",
    "hash_tensor",
    "histogram",
    "histogramdd",
    "igamma",
    "igammac",
    "linalg.cholesky",
    "linalg.cholesky_ex",
    "linalg.cond",
    "linalg.det",
    "linalg.eig",
    "linalg.eigh",
    "linalg.eigvals",
    "linalg.eigvalsh",
    "linalg.householder_product",
    "linalg.inv",
    "linalg.inv_ex",
    "linalg.ldl_factor",
    "linalg.ldl_factor_ex",
    "linalg.ldl_solve",
    "linalg.lstsq",
    "linalg.lstsq.grad_oriented",
    "linalg.lu",
    "linalg.lu_factor",
    "linalg.lu_factor_ex",
    "linalg.lu_solve",
    "linalg.matrix_norm",
    "linalg.matrix_power",  # a negative power takes the inverse
    "linalg.matrix_rank",
    "linalg.matrix_rank.hermitian",
    "linalg.matrix_sqrth",
    "linalg.norm",
    "linalg.norm.subgradients_at_zero",
    "linalg.pinv",
    "linalg.pinv.hermitian",
    "linalg.pinv.singular",
    "linalg.polar",
    "linalg.qr",
    "linalg.slogdet",
    "linalg.solve_triangular",
    "linalg.svd",
    "linalg.svdvals",
    "linalg.tensorinv",
    "logdet",
    "lu",
    "lu_solve",
    "lu_unpack",
    "matrix_exp",
    "nn.functional.fractional_max_pool2d",
    "nn.functional.fractional_max_pool3d",
    "nn.functional.grid_sample",
    "nn.functional.interpolate.inter-area",  # torch: CPU only
    "norm.nuc",
    "ormqr",
    "pca_lowrank",
    "pinverse",
    "special.airy_ai",
    "special.bessel_j0",
    "special.bessel_j1",
    "special.bessel_y0",
    "special.bessel_y1",
    "special.chebyshev_polynomial_t",
    "special.chebyshev_polynomial_u",
    "special.chebyshev_polynomial_v",
    "special.chebyshev_polynomial_w",
    "special.erfcx",
    "special.hermite_polynomial_h",
    "special.hermite_polynomial_he",
    "special.laguerre_polynomial_l",
    "special.legendre_polynomial_p",
    "special.log_ndtr",
    "special.modified_bessel_k0",
    "special.modified_bessel_k1",
    "special.scaled_modified_bessel_k0",
    "special.scaled_modified_bessel_k1",
    "special.shifted_chebyshev_polynomial_t",
    "special.shifted_chebyshev_polynomial_u",
    "special.shifted_chebyshev_polynomial_v",
    "special.shifted_chebyshev_polynomial_w",
    "special.spherical_bessel_j0",
    "svd",
    "svd_lowrank",
    "to_sparse",
    "torch.ops.aten._scaled_dot_product_flash_attention_for_cpu",
    "qr",
    "triangular_solve",
    # of integers
    "nn.functional.avg_pool1d",
    "nn.functional.avg_pool2d",
    "nn.functional.avg_pool3d",
    "nn.functional.conv1d",
    "nn.functional.conv2d",
    "nn.functional.conv3d",
    "nn.functional.conv_transpose1d",
    "nn.functional.conv_transpose2d",
    "nn.functional.conv_transpose3d",
    "nn.functional.local_response_norm",
}

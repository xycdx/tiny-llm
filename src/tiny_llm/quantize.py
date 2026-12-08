from typing import Any

import mlx.core as mx

from extensions.tiny_llm_ext import _ext as tiny_llm_ext_private

def dequantize_linear(mx_layer: Any) -> mx.array:
    w = mx.dequantize(
        mx_layer.weight,
        mx_layer.scales,
        mx_layer.biases,
        mx_layer.group_size,
        mx_layer.bits,
    )
    return w.astype(mx.bfloat16)


class QuantizedWeights:
    def __init__(
        self,
        scales: mx.array,
        biases: mx.array,
        group_size: int,
        bits: int,
        weight: mx.array,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ):
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits
        self.weight = weight
        self.use_simdgroup_matmul = use_simdgroup_matmul
        self.use_simdgroup_matvec = use_simdgroup_matvec
        self.use_split_k_matmul = use_split_k_matmul
        self.use_mlx_quantized_linear = use_mlx_quantized_linear

    @staticmethod
    def from_mlx_layer(
        mlx_layer: Any,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ) -> "QuantizedWeights":
        biases = mlx_layer.biases
        return QuantizedWeights(
            scales=mlx_layer.scales.astype(mx.bfloat16),
            biases=None if biases is None else biases.astype(mx.bfloat16),
            group_size=mlx_layer.group_size,
            bits=mlx_layer.bits,
            weight=mlx_layer.weight,
            use_simdgroup_matmul=use_simdgroup_matmul,
            use_simdgroup_matvec=use_simdgroup_matvec,
            use_split_k_matmul=use_split_k_matmul,
            use_mlx_quantized_linear=use_mlx_quantized_linear,
        )


def mlx_quantized_linear(x, w, bias=None):
    out = mx.quantized_matmul(
        x, w.weight, w.scales, w.biases,
        transpose=True, group_size=w.group_size, bits=w.bits,
    )
    return out if bias is None else out + bias


def quantized_matmul(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
    use_simdgroup: bool = False,
    use_split_k: bool = False,
) -> mx.array:
    """C = A Bᵀ with W4 weights.

    Flattens every leading dimension of ``a`` into M, makes each buffer
    row-contiguous (Metal sees raw buffers, not strides), calls the extension,
    then restores the leading dimensions.
    """
    *leading, n = a.shape
    a_flat = mx.contiguous(a.reshape(-1, n))
    out = tiny_llm_ext_private.quantized_matmul(
        scales=mx.contiguous(scales),
        biases=mx.contiguous(biases),
        group_size=group_size,
        bits=bits,
        a=a_flat,
        b=mx.contiguous(b),
        transpose_b=transpose_b,
        use_simdgroup=use_simdgroup,
        use_split_k=use_split_k,
    )
    return out.reshape(*leading, out.shape[-1])


def dequantize_weights(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    group_size: int,
    bits: int,
) -> mx.array:
    _, N = weight.shape
    weight = weight.reshape(-1, group_size // 8)
    weight = mx.stack([(weight >> 0) & 0xF, (weight >> 4) & 0xF, (weight >> 8) & 0xF, (weight >> 12) & 0xF, (weight >> 16) & 0xF, (weight >> 20) & 0xF, (weight >> 24) & 0xF, (weight >> 28) & 0xF], axis=-1).reshape(-1, group_size)
    scales = scales.reshape(-1, 1)
    biases = biases.reshape(-1, 1)
    return (weight * scales + biases).reshape(-1, N * 8)



def quantized_matvec_custom(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """Decode path: at most 8 rows go to the SIMD-group matvec kernel."""
    num_rows = a.size // a.shape[-1]
    if num_rows > 8:
        raise ValueError(
            f"quantized_matvec_custom: expected at most 8 rows, got {num_rows}"
        )
    return quantized_matmul(
        scales=scales,
        biases=biases,
        group_size=group_size,
        bits=bits,
        a=a,
        b=b,
        transpose_b=transpose_b,
        use_simdgroup=True,
    )


def quantized_matmul_vanilla(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """Always reach the simple one-thread-per-output kernel, for comparisons."""
    return quantized_matmul(
        scales=scales,
        biases=biases,
        group_size=group_size,
        bits=bits,
        a=a,
        b=b,
        transpose_b=transpose_b,
        use_simdgroup=False,
    )


def quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    if w.use_mlx_quantized_linear:
        return mlx_quantized_linear(x, w, bias)
    num_rows = x.size // x.shape[-1]
    if num_rows <= 8 and w.use_simdgroup_matvec:
        out = quantized_matvec_custom(
            scales=w.scales,
            biases=w.biases,
            group_size=w.group_size,
            bits=w.bits,
            a=x,
            b=w.weight,
            transpose_b=True,
        )
        return out if bias is None else out + bias
    out = quantized_matmul(
        scales=w.scales,
        biases=w.biases,
        group_size=w.group_size,
        bits=w.bits,
        a=x,
        b=w.weight,
        transpose_b=True,
        use_simdgroup=w.use_simdgroup_matmul,
        use_split_k=w.use_split_k_matmul,
    )
    return out if bias is None else out + bias

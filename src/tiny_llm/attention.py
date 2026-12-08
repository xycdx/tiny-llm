import math

import mlx.core as mx
from .basics import softmax, linear


def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    if scale is None:
        scale = 1 / math.sqrt(query.shape[-1])
    if mask is not None:
        return mx.matmul(softmax(scale * mx.matmul(query, key.swapaxes(-2, -1)) + mask, -1), value)
    else:
        return mx.matmul(softmax(scale * mx.matmul(query, key.swapaxes(-2, -1)), -1), value)

class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
    ):
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        N, L, _ = query.shape
        S = key.shape[-2]
        H, D = self.num_heads, self.head_size

        mh_query = linear(query, self.wq).reshape(N, L, H, D).swapaxes(-3, -2)
        mh_key = linear(key, self.wk).reshape(N, S, H, D).swapaxes(-3, -2)
        mh_value = linear(value, self.wv).reshape(N, S, H, D).swapaxes(-3, -2)

        attention = scaled_dot_product_attention_simple(
            mh_query, mh_key, mh_value, mask=mask
        )
        attention = attention.swapaxes(-3, -2).reshape(N, L, self.hidden_size)
        return linear(attention, self.wo)

def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    if S < L:
        raise ValueError(f"causal attention requires S >= L, got L={L}, S={S}")
    allowed = mx.tril(mx.ones((L, S), dtype=mx.bool_), k=S - L)
    return mx.where(allowed, 0, -mx.inf).astype(dtype)


def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    Hq, L, D = query.shape[-3:]
    prefix = query.shape[:-3]
    H, S = key.shape[-3], key.shape[-2]
    if Hq % H != 0:
        raise ValueError(f"H_q={Hq} is not a multiple of H={H}")
    n = Hq // H
    query = query.reshape(*prefix, H, n, L, D)
    key = mx.expand_dims(key, -3)  # [N, H, 1, S, D]
    value = mx.expand_dims(value, -3)  # [N, H, 1, S, D]
    if mask == "causal":
        mask = causal_mask(L, S, query.dtype)
    elif mask is not None:
        mask = mask.reshape(*prefix, H, n, L, S)
    return scaled_dot_product_attention_simple(query, key, value, scale, mask).reshape(*prefix, H * n, L, D)

def paged_attention(
    query: mx.array,
    key_pages: mx.array,
    value_pages: mx.array,
    block_table: mx.array,
    context_lens: mx.array,
    page_size: int,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Attend to paged K/V storage without reconstructing a dense cache.

    Week 3 Day 4 owns the correctness-first decode and long-prefill paths for
    both float32 and BF16. Day 5 optimizes the same public boundary.
    """
    pass

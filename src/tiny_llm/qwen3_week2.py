from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

import mlx.core as mx

from .embedding import Embedding, QuantizedEmbedding  # noqa: F401 - learner checkpoint dependency
from .kv_cache import TinyKvCache, TinyKvFullCache
from .quantize import QuantizedWeights, dequantize_linear, quantized_linear  # noqa: F401
from .week2_kernels import (
    FastRMSNorm,  # noqa: F401 - learner checkpoint dependency
    FastRoPE,  # noqa: F401 - learner checkpoint dependency
    scaled_dot_product_attention,  # noqa: F401 - learner checkpoint dependency
    swiglu,  # noqa: F401 - learner checkpoint dependency
)
from .layer_norm import RMSNorm
from .positional_encoding import RoPE
from .basics import linear, silu
from .attention import scaled_dot_product_attention_grouped


@dataclass(frozen=True)
class Week2CheckpointFeatures:
    bounded_kv_capacity: bool = False
    quantized_weights: bool = False
    fast_rms_norm: bool = False
    fast_rope: bool = False
    fast_swiglu: bool = False
    simdgroup_matvec: bool = False
    simdgroup_matmul: bool = False
    tiled_prefill_attention: bool = False


WEEK2_CHECKPOINT_FEATURES = MappingProxyType(
    {
        "kv-cache": Week2CheckpointFeatures(),
        "packed-weights": Week2CheckpointFeatures(quantized_weights=True),
        "quantized-matvec": Week2CheckpointFeatures(
            quantized_weights=True, simdgroup_matvec=True
        ),
        "simd-matmul": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
        ),
        "rmsnorm": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
        ),
        "rope": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
        ),
        "swiglu": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
        ),
        "tiled-prefill": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
            tiled_prefill_attention=True,
        ),
        "selected": Week2CheckpointFeatures(
            quantized_weights=True,
            simdgroup_matvec=True,
            simdgroup_matmul=True,
            fast_rms_norm=True,
            fast_rope=True,
            fast_swiglu=True,
            tiled_prefill_attention=True,
        ),
    }
)
WEEK2_CHECKPOINTS = tuple(WEEK2_CHECKPOINT_FEATURES)
# Old cache commands select the same evolving cache, never a second cache policy.
WEEK2_CHECKPOINT_ALIASES = MappingProxyType({"capacity-cache": "kv-cache"})
WEEK2_CHECKPOINT_CHOICES = (*WEEK2_CHECKPOINTS, *WEEK2_CHECKPOINT_ALIASES)


def canonical_week2_checkpoint(checkpoint: str) -> str:
    return WEEK2_CHECKPOINT_ALIASES.get(checkpoint, checkpoint)


def _linear(x: mx.array, weight: mx.array | QuantizedWeights) -> mx.array:
    """Dispatch on the weight type, so one layer serves both checkpoints.

    ``kv-cache`` keeps dense BF16 weights and the Week 1 ``linear``;
    ``packed-weights`` onward holds ``QuantizedWeights`` and goes to the
    extension.
    """
    if isinstance(weight, QuantizedWeights):
        return quantized_linear(x, weight)
    return linear(x, weight)


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: mx.array | QuantizedWeights,
        wk: mx.array | QuantizedWeights,
        wv: mx.array | QuantizedWeights,
        wo: mx.array | QuantizedWeights,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
        use_fast_rms_norm: bool = True,
        use_fast_rope: bool = True,
        use_tiled_prefill_attention: bool = False,
    ):
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
        self.q_norm = RMSNorm(head_dim, q_norm, rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, k_norm, rms_norm_eps)
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.rms_norm_eps = rms_norm_eps
        self.scale = 1 / math.sqrt(self.head_dim)
        self.rope = RoPE(head_dim, max_seq_len, theta)

    def __call__(
        self,
        x: mx.array,
        offsets: int | list[int] | mx.array,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        B, L, E = x.shape
        dtype = x.dtype
        q = _linear(x, self.wq).reshape(B, L, self.num_heads, self.head_dim)
        k = _linear(x, self.wk).reshape(B, L, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        positions = slice(offsets, offsets + L)
        q = self.rope(q, positions).transpose(0, 2, 1, 3)
        k = self.rope(k, positions).transpose(0, 2, 1, 3)
        v = _linear(x, self.wv).reshape(B, L, self.num_kv_heads, self.head_dim)
        v = v.transpose(0, 2, 1, 3)
        try: 
            k, v, _, _ = cache.update_and_fetch(k, v, mask_length=L, mask=mask)
        except ValueError as e:
            raise ValueError(f"layer cache rejected {L} tokens: {e}") from e
        o = scaled_dot_product_attention_grouped(
            q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), self.scale, mask).astype(dtype).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return _linear(o, self.wo)


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: mx.array | QuantizedWeights,
        w_up: mx.array | QuantizedWeights,
        w_down: mx.array | QuantizedWeights,
        use_fast_swiglu: bool = True,
    ):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down

    def __call__(self, x: mx.array) -> mx.array:
        z = silu(_linear(x, self.w_gate)) * _linear(x, self.w_up)
        return _linear(z, self.w_down)


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: mx.array | QuantizedWeights,
        wk: mx.array | QuantizedWeights,
        wv: mx.array | QuantizedWeights,
        wo: mx.array | QuantizedWeights,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: mx.array | QuantizedWeights,
        w_up: mx.array | QuantizedWeights,
        w_down: mx.array | QuantizedWeights,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        use_fast_rms_norm: bool = True,
        use_fast_rope: bool = True,
        use_fast_swiglu: bool = True,
        use_tiled_prefill_attention: bool = False,
    ):
        self.Qwen3MultiHeadAttention = Qwen3MultiHeadAttention(hidden_size, num_attention_heads, num_kv_heads, head_dim, wq, wk, wv, wo, q_norm, k_norm, max_seq_len, theta, rms_norm_eps)
        self.mlp = Qwen3MLP(hidden_size, intermediate_size, w_gate, w_up, w_down)
        self.input_rmsnorm = RMSNorm(hidden_size, w_input_layernorm, rms_norm_eps)
        self.post_attention_rmsnorm = RMSNorm(hidden_size, w_post_attention_layernorm, rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        offset: int,
        cache: TinyKvCache,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        input = x
        x = self.input_rmsnorm(x)
        attention = self.Qwen3MultiHeadAttention(x, offset, cache, mask)
        res = input + attention
        x = self.post_attention_rmsnorm(res)
        x = self.mlp(x)
        return res + x

class Qwen3ModelWeek2:
    def __init__(
        self,
        mlx_model: Any,
        checkpoint: str = "selected",
        use_mlx_quantized_linear: bool = False,
        use_bounded_kv_capacity: bool | None = None,
        use_register_cached_rms_norm: bool | None = None,
        use_tiled_prefill_attention: bool | None = None,
    ):
        checkpoint = canonical_week2_checkpoint(checkpoint)
        if checkpoint not in WEEK2_CHECKPOINT_FEATURES:
            raise ValueError(
                f"unknown Week 2 checkpoint {checkpoint!r}; "
                f"choose one of {WEEK2_CHECKPOINTS}"
            )
        self.checkpoint = checkpoint
        features = WEEK2_CHECKPOINT_FEATURES[checkpoint]
        # An explicit constructor flag wins; otherwise the checkpoint decides.
        if use_bounded_kv_capacity is None:
            use_bounded_kv_capacity = features.bounded_kv_capacity
        if use_register_cached_rms_norm is None:
            use_register_cached_rms_norm = features.fast_rms_norm
        if use_tiled_prefill_attention is None:
            use_tiled_prefill_attention = features.tiled_prefill_attention
        self.use_bounded_kv_capacity = use_bounded_kv_capacity
        self.use_register_cached_rms_norm = use_register_cached_rms_norm
        self.use_tiled_prefill_attention = use_tiled_prefill_attention
        self.num_hidden_layers = mlx_model.args.num_hidden_layers
        args = mlx_model.args

        # One place decides dense vs. packed, so `kv-cache` stays a fair
        # BF16 control and every later checkpoint turns kernels on by feature.
        def model_weight(layer: Any) -> mx.array | QuantizedWeights:
            if not features.quantized_weights:
                return dequantize_linear(layer).astype(mx.bfloat16)
            return QuantizedWeights.from_mlx_layer(
                layer,
                use_simdgroup_matmul=features.simdgroup_matmul,
                use_simdgroup_matvec=features.simdgroup_matvec,
                use_mlx_quantized_linear=use_mlx_quantized_linear,
            )

        embedding_weight = model_weight(mlx_model.model.embed_tokens)
        if isinstance(embedding_weight, QuantizedWeights):
            self.embedding = QuantizedEmbedding(
                args.vocab_size, args.hidden_size, embedding_weight
            )
        else:
            self.embedding = Embedding(
                args.vocab_size, args.hidden_size, embedding_weight
            )
        self.layers = []
        for layer in mlx_model.model.layers:
            self.layers.append(
                Qwen3TransformerBlock(
                    num_attention_heads=args.num_attention_heads,
                    num_kv_heads=args.num_key_value_heads,
                    hidden_size=args.hidden_size,
                    head_dim=args.head_dim,
                    intermediate_size=args.intermediate_size,
                    rms_norm_eps=args.rms_norm_eps,
                    wq=model_weight(layer.self_attn.q_proj),
                    wk=model_weight(layer.self_attn.k_proj),
                    wv=model_weight(layer.self_attn.v_proj),
                    wo=model_weight(layer.self_attn.o_proj),
                    q_norm=layer.self_attn.q_norm.weight,
                    k_norm=layer.self_attn.k_norm.weight,
                    w_gate=model_weight(layer.mlp.gate_proj),
                    w_up=model_weight(layer.mlp.up_proj),
                    w_down=model_weight(layer.mlp.down_proj),
                    w_input_layernorm=layer.input_layernorm.weight,
                    w_post_attention_layernorm=layer.post_attention_layernorm.weight,
                    max_seq_len=args.max_position_embeddings,
                    theta=args.rope_theta,
                )
            )
        self.norm = RMSNorm(
            args.hidden_size, mlx_model.model.norm.weight, args.rms_norm_eps
        )
        # The lm_head is a projection, not a lookup: it stays a weight either way.
        self.w_lm_head = (
            None if args.tie_word_embeddings else model_weight(mlx_model.lm_head)
        )


    def create_kv_cache(self, capacity: int | None = None) -> list[TinyKvCache]:
        return [TinyKvFullCache(capacity) for _ in range(self.num_hidden_layers)]

    def __call__(
        self,
        inputs: mx.array,
        offset: int,
        cache: list[TinyKvCache],
        logits_to_keep: int | None = None,
    ) -> mx.array:
        h = self.embedding(inputs)
        for layer_cache in cache:
            if layer_cache.offset != offset:
                raise ValueError("kv cache offset dismatched")
        for layer_id, layer in enumerate(self.layers):
            h = layer(h, offset, cache[layer_id], mask="causal")
        if logits_to_keep is not None:
            if logits_to_keep <= 0:
                raise ValueError("logits_to_keep must be positive")
            h = h[:, -logits_to_keep:, :]
        h = self.norm(h)
        if self.w_lm_head is None:
            return self.embedding.as_linear(h)
        return _linear(h, self.w_lm_head)

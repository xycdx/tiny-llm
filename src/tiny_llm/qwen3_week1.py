import math
import mlx.core as mx
from .basics import linear, silu
from .attention import scaled_dot_product_attention_grouped
from .layer_norm import RMSNorm
from .positional_encoding import RoPE
from typing import Any
from .embedding import Embedding
from .quantize import dequantize_linear


class Qwen3MultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
        rms_norm_eps: float = 1e-5,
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
        mask: mx.array | str | None = None,
    ) -> mx.array:
        B, L, E = x.shape
        dtype = x.dtype
        q = linear(x, self.wq).reshape(B, L, self.num_heads, self.head_dim)
        k = linear(x, self.wk).reshape(B, L, self.num_kv_heads, self.head_dim)
        v = linear(x, self.wv).reshape(B, L, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rope(q, offset=slice(0, L)).transpose(0, 2, 1, 3)
        k = self.rope(k, offset=slice(0, L)).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        o = scaled_dot_product_attention_grouped(
            q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), self.scale, mask).astype(dtype).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return linear(o, self.wo)
    


class Qwen3MLP:
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
    ):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down

    def __call__(self, x: mx.array) -> mx.array:
        z = silu(linear(x, self.w_gate)) * linear(x, self.w_up)
        return linear(z, self.w_down)


class Qwen3TransformerBlock:
    def __init__(
        self,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        wq: mx.array,
        wk: mx.array,
        wv: mx.array,
        wo: mx.array,
        q_norm: mx.array,
        k_norm: mx.array,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
        w_input_layernorm: mx.array,
        w_post_attention_layernorm: mx.array,
        max_seq_len: int = 32768,
        theta: int = 1000000,
    ):
        self.Qwen3MultiHeadAttention = Qwen3MultiHeadAttention(hidden_size, num_attention_heads, num_kv_heads, head_dim, wq, wk, wv, wo, q_norm, k_norm, max_seq_len, theta, rms_norm_eps)
        self.mlp = Qwen3MLP(hidden_size, intermediate_size, w_gate, w_up, w_down)
        self.input_rmsnorm = RMSNorm(hidden_size, w_input_layernorm, rms_norm_eps)
        self.post_attention_rmsnorm = RMSNorm(hidden_size, w_post_attention_layernorm, rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
    ) -> mx.array:
        input = x
        x = self.input_rmsnorm(x)
        attention = self.Qwen3MultiHeadAttention(x, mask)
        res = input + attention
        x = self.post_attention_rmsnorm(res)
        x = self.mlp(x)
        return res + x


class Qwen3ModelWeek1:
    def __init__(self, mlx_model: Any):
        args = mlx_model.args
        self.embedding = Embedding(
            args.vocab_size,
            args.hidden_size,
            dequantize_linear(mlx_model.model.embed_tokens),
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
                    wq=dequantize_linear(layer.self_attn.q_proj),
                    wk=dequantize_linear(layer.self_attn.k_proj),
                    wv=dequantize_linear(layer.self_attn.v_proj),
                    wo=dequantize_linear(layer.self_attn.o_proj),
                    q_norm=layer.self_attn.q_norm.weight,
                    k_norm=layer.self_attn.k_norm.weight,
                    w_gate=dequantize_linear(layer.mlp.gate_proj),
                    w_up=dequantize_linear(layer.mlp.up_proj),
                    w_down=dequantize_linear(layer.mlp.down_proj),
                    w_input_layernorm=layer.input_layernorm.weight,
                    w_post_attention_layernorm=layer.post_attention_layernorm.weight,
                    max_seq_len=args.max_position_embeddings,
                    theta=args.rope_theta,
                )
            )
        self.norm = RMSNorm(
            args.hidden_size, mlx_model.model.norm.weight, args.rms_norm_eps
        )
        self.w_lm_head = (
            None if args.tie_word_embeddings else dequantize_linear(mlx_model.lm_head)
        )

    def __call__(
        self,
        inputs: mx.array,
    ) -> mx.array:
        h = self.embedding(inputs)
        for layer in self.layers:
            h = layer(h, mask="causal")
        h = self.norm(h)
        if self.w_lm_head is None:
            return self.embedding.as_linear(h)
        return linear(h, self.w_lm_head)

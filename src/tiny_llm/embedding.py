import mlx.core as mx

from .basics import linear
from .quantize import QuantizedWeights, dequantize_weights, quantized_linear


class Embedding:
    def __init__(self, vocab_size: int, embedding_dim: int, weight: mx.array):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        return self.weight[x, :]

    def as_linear(self, x: mx.array) -> mx.array:
        return linear(x, self.weight)


class QuantizedEmbedding:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        weight: QuantizedWeights,
        use_custom_kernel: bool = False,
    ):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = weight
        self.use_custom_kernel = use_custom_kernel

    def __call__(self, x: mx.array) -> mx.array:
        # Gather the packed rows first, then dequantize only those. Dequantizing
        # the whole table would materialize the full BF16 vocab matrix per call
        # and give back every byte the packed weights saved.
        flat = x.reshape(-1)
        rows = dequantize_weights(
            self.weight.weight[flat],
            self.weight.scales[flat],
            self.weight.biases[flat],
            self.weight.group_size,
            self.weight.bits,
        )
        return rows.reshape(*x.shape, self.embedding_dim)

    def as_linear(self, x: mx.array) -> mx.array:
        return quantized_linear(x, self.weight)

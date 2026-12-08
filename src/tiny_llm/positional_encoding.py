import mlx.core as mx


class RoPE:
    def __init__(
        self,
        dims: int,
        seq_len: int,
        base: int = 10000,
        traditional: bool = False,
    ):
        theta = mx.power(base, -mx.arange(0, dims // 2, dtype=mx.float32) / (dims // 2))
        t = mx.arange(seq_len)
        theta = mx.outer(t, theta)
        self.cos_freqs = mx.cos(theta)
        self.sin_freqs = mx.sin(theta)
        self.traditional = traditional
    def __call__(
        self, x: mx.array, offset: list[slice] | slice | None = None
    ) -> mx.array:

        (N, L, H, D) = x.shape
        x = x.swapaxes(1, 2)
        if self.traditional:
            x = x.reshape(N, H, L, D // 2, 2)
            x1 = x[..., 0]
            x2 = x[..., 1]
        else:
            x1 = x[..., 0 : D // 2]
            x2 = x[..., D // 2:]
        if offset is not None:
            if isinstance(offset, slice):
                assert offset.stop - offset.start == L, f"offset must be of length {L}"
            elif isinstance(offset, list):
                assert len(offset) == N, (
                    f"offsets must have the same length as batch size {N}"
                )
                for o in offset:
                    assert o.stop - o.start == L, f"offset must be of length {L}"
                offset = mx.array([list(range(i.start, i.stop)) for i in offset])

        cos_freq = self.cos_freqs[:L, :] if offset is None else self.cos_freqs[offset, :]
        sin_freq = self.sin_freqs[:L, :] if offset is None else self.sin_freqs[offset, :]
        cos_freq = cos_freq.reshape(1, 1, L, -1)
        sin_freq = sin_freq.reshape(1, 1, L, -1)
        y1 = (mx.multiply(x1, cos_freq) - mx.multiply(x2, sin_freq))
        y2 = (mx.multiply(x2, cos_freq) + mx.multiply(x1, sin_freq))
        if self.traditional:
            y = mx.stack([y1, y2], axis=-1).reshape(N, H, L, D).swapaxes(1, 2)
        else:
            y = mx.concat([y1, y2], axis=-1).reshape(N, H, L, D).swapaxes(1, 2)
        return y.astype(x.dtype)

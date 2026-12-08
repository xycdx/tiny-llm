import mlx.core as mx


def _top_k(logprobs: mx.array, top_k: int) -> mx.array:
    # argpartition on the negated values puts the largest top_k entries first,
    # so everything from top_k onwards is outside the kept set.
    mask_idx = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., top_k:]
    return mx.put_along_axis(
        logprobs, mask_idx, mx.array(-mx.inf, logprobs.dtype), axis=-1
    )


def _top_p(logprobs: mx.array, top_p: float) -> mx.array:
    order = mx.argsort(-logprobs, axis=-1)  # highest log probability first
    ordered = mx.take_along_axis(logprobs, order, axis=-1)
    # Accumulate in float32: the product feeds BF16 log probabilities over a
    # 150k-token vocabulary, where a BF16 running sum loses the tail entirely.
    probs = mx.exp(ordered.astype(mx.float32))
    cumulative_before = mx.cumsum(probs, axis=-1, inclusive=False)
    kept = mx.where(cumulative_before < top_p, ordered, -mx.inf)
    return mx.put_along_axis(logprobs, order, kept, axis=-1)


def make_sampler(temp: float, top_p: float | None, top_k: int | None):
    def sample(logprobs: mx.array):
        if temp == 0:
            return mx.argmax(logprobs, axis=-1)
        if top_k is not None and top_k > 0:
            logprobs = _top_k(logprobs, top_k)
        if top_p is not None and top_p > 0:
            logprobs = _top_p(logprobs, top_p)
        return mx.random.categorical(logprobs / temp, axis=-1)

    return sample

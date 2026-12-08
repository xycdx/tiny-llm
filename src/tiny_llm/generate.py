import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper
from .qwen3_week1 import Qwen3ModelWeek1
from .qwen3_week2 import Qwen3ModelWeek2
from typing import Callable


def _release_kv_cache(kv_cache):
    if kv_cache is None:
        return
    for layer in kv_cache:
        layer.release()


def simple_generate(
    model: Qwen3ModelWeek1,
    tokenizer: TokenizerWrapper,
    prompt: str,
    sampler: Callable[[mx.array], mx.array] | None,
    max_tokens: int = 256,
) -> None:
    def _step(model, y):
        y = mx.array(y)
        y = mx.expand_dims(y, axis=0)
        output_logits = model(y)
        return output_logits[:, -1, :]

    token_ids = mx.array(tokenizer.encode(prompt, add_special_tokens=False))
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()

    next_token_id = -1
    generated_tokens = 0
    while generated_tokens < max_tokens:
        logits = _step(model, token_ids)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        if sampler is None:
            next_token_id = mx.argmax(logprobs, axis=-1)
        else:
            next_token_id = sampler(logprobs)
        if next_token_id.item() == tokenizer.eos_token_id:
            break
        generated_tokens += 1
        token_ids = mx.concat([token_ids, next_token_id])
        detokenizer.add_token(next_token_id.item())
        print(detokenizer.last_segment, end="", flush=True)
    detokenizer.finalize()
    print(detokenizer.last_segment, end="", flush=True)

def simple_generate_with_kv_cache(
    model: Qwen3ModelWeek2,
    tokenizer: TokenizerWrapper,
    prompt: str,
    max_tokens: int = 256,
    use_bounded_kv_capacity: bool | None = None,
) -> str:
    def _step(model, y, offset, kv_cache):
        y = mx.array(y)
        y = mx.expand_dims(y, axis=0)
        output_logits = model(y, offset, kv_cache)
        return output_logits[:, -1, :]

    token_ids = mx.array(tokenizer.encode(prompt, add_special_tokens=False))
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    kv_cache = model.create_kv_cache(token_ids.shape[0]+ max_tokens)
    next_token_id = -1
    generated_tokens = 0
    while generated_tokens < max_tokens:
        if generated_tokens == 0:
            logits = _step(model, token_ids, 0, kv_cache)
        else:
            logits = _step(model, token_ids[-1:], offset=token_ids.shape[0] - 1, kv_cache=kv_cache)
        next_token_id = mx.argmax(logits, axis=-1)
        if next_token_id.item() == tokenizer.eos_token_id:
            break
        generated_tokens += 1
        token_ids = mx.concat([token_ids, next_token_id])
        detokenizer.add_token(next_token_id.item())
        print(detokenizer.last_segment, end="", flush=True)
    detokenizer.finalize()
    print(detokenizer.last_segment, end="", flush=True)
    _release_kv_cache(kv_cache)

def speculative_generate(
    draft_model: Qwen3ModelWeek2,
    model: Qwen3ModelWeek2,
    draft_tokenizer: TokenizerWrapper,
    tokenizer: TokenizerWrapper,
    prompt: str,
    proposal_length: int = 4,
    max_tokens: int = 256,
) -> str:
    pass

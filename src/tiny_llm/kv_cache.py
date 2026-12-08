from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import mlx.core as mx

if TYPE_CHECKING:
    from .paged_kv_cache import PagedKvMetadata


class TinyKvCache(ABC):
    @abstractmethod
    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        """
        Update the key-value cache and fetch the updated key-value cache.

        Args:
            key: The key to update the cache with.
            value: The value to update the cache with.
            mask_length: The length of the mask (only used in batching mode)
            mask: The mask to use (only used in batching mode)

        Returns:
            The updated keys, updated values, sequence length, and mask. On
            On Week 2 Day 1, the mask is passed through unchanged. Week 3 Day 1
            uses the sequence length and mask to construct a dense batch.
        """

    def release(self):
        pass

    def materialize(self):
        """Evaluate owned K/V storage without changing its logical layout."""
        pass

    def update_and_fetch_paged(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def rewind(self, n: int):
        pass


class BatchingKvCache(TinyKvCache):
    def __init__(self, max_active_requests: int, max_seq_len: int | None = None):
        self.max_active_requests = max_active_requests
        self.max_seq_len = max_seq_len

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        pass

    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def add_request(self, prefilled: TinyKvCache, id: int):
        pass

    def remove_request(self, id: int):
        pass


class TinyKvFullCache(TinyKvCache):
    def __init__(self, capacity: int | None = None, growth_step: int = 256):
        if capacity is not None and (
            not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0
        ):
            raise ValueError("capacity must be a non-negative integer or None")
        if type(growth_step) is not int or growth_step <= 0:
            raise ValueError("growth_step must be a positive integer")
        self.key_values = None
        self.offset = 0
        self.capacity = capacity
        self.growth_step = growth_step
        self.logical_copy_bytes = 0
        self.physical_growth_copy_bytes = 0
        self.slice_write_bytes = 0
        self.growth_copy_bytes = 0

    @property
    def uses_capacity(self) -> bool:
        return self.capacity is not None

    @property
    def allocated_capacity(self) -> int:
        """Number of allocated slots; distinct from the optional hard bound."""
        if self.key_values is None:
            return 0
        return self.key_values[0].shape[2]

    def _logical_key_values(self) -> tuple[mx.array, mx.array]:
        """Return only initialized tokens, never the unused physical tail."""
        k, v = self.key_values
        return k[:, :, : self.offset, :], v[:, :, : self.offset, :]

    def _grow(self, key: mx.array, value: mx.array, end: int) -> None:
        """Reallocate storage with room for `end` tokens and keep the prefix."""
        B, H, _, D = key.shape
        target = -(-end // self.growth_step) * self.growth_step
        if self.uses_capacity:
            target = min(target, self.capacity)
        new_key = mx.zeros((B, H, target, D), key.dtype)
        new_value = mx.zeros((B, H, target, D), value.dtype)
        if self.key_values is not None:
            old_key, old_value = self._logical_key_values()
            start = mx.array([0])
            new_key = mx.slice_update(new_key, old_key, start, axes=(2,))
            new_value = mx.slice_update(new_value, old_value, start, axes=(2,))
            copied = old_key.nbytes + old_value.nbytes
            self.logical_copy_bytes += copied
            self.physical_growth_copy_bytes += copied
            self.growth_copy_bytes += copied
        self.key_values = (new_key, new_value)

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        L = key.shape[2]
        end = self.offset + L
        if self.uses_capacity and end > self.capacity:
            raise ValueError(f"capacity {self.capacity} exceeded, {L}")

        if end > self.allocated_capacity:
            self._grow(key, value, end)

        start = mx.array([self.offset])
        self.key_values = (
            mx.slice_update(self.key_values[0], key, start, axes=(2,)),
            mx.slice_update(self.key_values[1], value, start, axes=(2,)),
        )
        self.slice_write_bytes += key.nbytes + value.nbytes
        self.offset = end
        return *self._logical_key_values(), self.offset, mask

    def materialize(self):
        if self.key_values is not None:
            mx.eval(self.key_values)

    def reset(self):
        """Reset logical length while retaining the allocated chunks."""
        self.offset = 0

    def rewind(self, n: int):
        if type(n) is not int:
            raise ValueError("n must be an integer")
        if n < 0 or n > self.offset:
            raise ValueError(f"cannot rewind {n} of {self.offset} cached tokens")
        self.offset -= n

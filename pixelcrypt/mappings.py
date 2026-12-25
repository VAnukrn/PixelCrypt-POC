# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import threading
import numpy as np


class HilbertMapper:
    _INDEX_CACHE: dict[int, np.ndarray] = {}
    _CACHE_LOCK = threading.Lock()

    @classmethod
    def _next_power_of_two_side(cls, n: int) -> int:
        side = 1
        while side * side < n:
            side *= 2
        return side

    @classmethod
    def _hilbert_order_for_length(cls, n: int) -> np.ndarray:
        side = cls._next_power_of_two_side(n)
        indices = cls._generate_indices(side)
        if n < side * side:
            return indices[indices < n]
        return indices

    @classmethod
    def apply(cls, data: bytes) -> bytes:
        n = len(data)
        if n <= 1:
            return data
        arr = np.frombuffer(data, dtype=np.uint8)
        order = cls._hilbert_order_for_length(n)
        return arr[order].tobytes()

    @classmethod
    def undo(cls, data: bytes, original_len: int) -> bytes:
        if original_len <= 1:
            return data[:original_len]
        arr = np.frombuffer(data, dtype=np.uint8)[:original_len]
        order = cls._hilbert_order_for_length(original_len)
        output = np.empty(original_len, dtype=np.uint8)
        output[order] = arr
        return output.tobytes()

    @classmethod
    def _generate_indices(cls, side: int) -> np.ndarray:
        cached = cls._INDEX_CACHE.get(side)
        if cached is not None:
            return cached

        n = side * side
        d = np.arange(n, dtype=np.int32)
        x = np.zeros(n, dtype=np.int32)
        y = np.zeros(n, dtype=np.int32)
        t = d.copy()
        s = 1

        while s < side:
            rx = (t >> 1) & 1
            ry = (t ^ rx) & 1

            mask0 = ry == 0
            mask1 = mask0 & (rx == 1)
            x_rot = np.where(mask1, s - 1 - x, x)
            y_rot = np.where(mask1, s - 1 - y, y)
            x = np.where(mask0, y_rot, x)
            y = np.where(mask0, x_rot, y)

            x += s * rx
            y += s * ry
            t >>= 2
            s <<= 1

        indices = y * side + x
        if side <= 1024:
            indices.setflags(write=False)
            with cls._CACHE_LOCK:
                cached = cls._INDEX_CACHE.get(side)
                if cached is not None:
                    return cached
                cls._INDEX_CACHE[side] = indices
        return indices

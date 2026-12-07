# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

from functools import lru_cache
import numpy as np

MAX_TILE_SIDE = 1024
LEGACY_SINGLE_TILE_LIMIT = 65536
TAIL_TILE_THRESHOLD = 1024


class HilbertMapper:
    """Maps 1D byte sequences along 2D power-of-2 Hilbert space-filling tiles."""

    @staticmethod
    def _tile_plan(total_len: int) -> list[tuple[int, int]]:
        """Compute deterministic (slice_len, side) tiles from total_len."""
        if total_len <= 0:
            return []
        if total_len <= LEGACY_SINGLE_TILE_LIMIT:
            side = 1
            while side * side < total_len:
                side *= 2
            return [(total_len, side)]

        plan: list[tuple[int, int]] = []
        rem = total_len
        while rem > TAIL_TILE_THRESHOLD:
            side = MAX_TILE_SIDE
            while side * side > rem:
                side //= 2
            tile_bytes = side * side
            plan.append((tile_bytes, side))
            rem -= tile_bytes
        if rem > 0:
            side = 1
            while side * side < rem:
                side *= 2
            plan.append((rem, side))
        return plan

    @staticmethod
    def padded_length(original_len: int) -> int:
        """Return total padded byte length required to decode original_len."""
        return sum(side * side for _, side in HilbertMapper._tile_plan(original_len))

    @staticmethod
    def apply(data: bytes) -> bytes:
        n = len(data)
        if n == 0:
            return b""

        arr = np.frombuffer(data, dtype=np.uint8)
        plan = HilbertMapper._tile_plan(n)

        parts = []
        offset = 0
        for slice_len, side in plan:
            tile = arr[offset:offset + slice_len]
            offset += slice_len
            tile_n = side * side
            if len(tile) < tile_n:
                tile = np.pad(tile, (0, tile_n - len(tile)), 'constant')
            parts.append(tile[HilbertMapper._generate_indices(side)])

        return (parts[0] if len(parts) == 1 else np.concatenate(parts)).tobytes()

    @staticmethod
    def undo(data: bytes, original_len: int) -> bytes:
        if original_len <= 0:
            return b""

        arr = np.frombuffer(data, dtype=np.uint8)
        plan = HilbertMapper._tile_plan(original_len)
        expected_padded = sum(side * side for _, side in plan)
        if len(arr) < expected_padded:
            raise ValueError(f"Truncated Hilbert data: expected {expected_padded} bytes, got {len(arr)}")

        parts = []
        offset = 0
        for slice_len, side in plan:
            tile_n = side * side
            tile_mapped = arr[offset:offset + tile_n]
            offset += tile_n
            indices = HilbertMapper._generate_indices(side)
            restored = np.empty(tile_n, dtype=np.uint8)
            restored[indices] = tile_mapped
            parts.append(restored[:slice_len])

        return (parts[0] if len(parts) == 1 else np.concatenate(parts)).tobytes()

    @staticmethod
    @lru_cache(maxsize=16)
    def _generate_indices(side: int) -> np.ndarray:
        """Vectorized, cached Hilbert curve index map for a power-of-2 side."""
        if side < 1 or (side & (side - 1)) != 0:
            raise ValueError(f"Hilbert side must be a positive power of 2, got {side}")

        n = side * side
        t = np.arange(n, dtype=np.int32)
        x = np.zeros(n, dtype=np.int32)
        y = np.zeros(n, dtype=np.int32)
        s = 1

        while s < side:
            rx = 1 & (t >> 1)
            ry = 1 & (t ^ rx)
            rot_mask = ry == 0
            flip_mask = rot_mask & (rx == 1)
            x = np.where(flip_mask, (s - 1) - x, x)
            y = np.where(flip_mask, (s - 1) - y, y)
            x, y = np.where(rot_mask, y, x), np.where(rot_mask, x, y)
            x += s * rx
            y += s * ry
            t >>= 2
            s <<= 1

        indices = y * side + x
        indices.setflags(write=False)
        return indices

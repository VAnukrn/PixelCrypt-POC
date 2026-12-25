# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import numpy as np


class DataFilters:
    SUPPORTED_STRIDES = (1, 2, 4, 8)

    @staticmethod
    def delta_encode(data: bytes, stride: int = 1) -> bytes:
        if not data:
            return b""
        arr = np.frombuffer(data, dtype=np.uint8)
        if stride <= 1:
            return np.diff(arr, prepend=np.uint8(0)).astype(np.uint8).tobytes()
        if len(arr) <= stride:
            return data
        out = arr.copy()
        out[stride:] = arr[stride:] - arr[:-stride]
        return out.tobytes()

    @staticmethod
    def delta_decode(data: bytes, stride: int = 1) -> bytes:
        if not data:
            return b""
        arr = np.frombuffer(data, dtype=np.uint8)
        if stride <= 1:
            return np.cumsum(arr, dtype=np.uint8).tobytes()
        n = len(arr)
        if n <= stride:
            return data
        full_rows = n // stride
        rem = n % stride
        out = arr.copy()
        grid = out[: full_rows * stride].reshape(full_rows, stride)
        grid[:] = np.cumsum(grid, axis=0, dtype=np.uint8)
        if rem > 0:
            prev_row = out[(full_rows - 1) * stride : (full_rows - 1) * stride + rem]
            out[full_rows * stride :] = out[full_rows * stride :] + prev_row
        return out.tobytes()

    @classmethod
    def choose_best_stride(cls, data: bytes) -> int:
        """Select the 2D row-stride (1, 2, 4, or 8) that yields the lowest estimated GrayQOI cost."""
        n = len(data)
        if n < 64:
            return 1

        # Sample start, middle, and end (up to 16 KB total) for fast chunk-wide estimation
        sample_parts = []
        slice_len = 5120
        if n <= slice_len * 3:
            sample_arr = np.frombuffer(data, dtype=np.uint8)
        else:
            mid = (n // 2) - (slice_len // 2)
            sample_parts.append(np.frombuffer(data, dtype=np.uint8, count=slice_len, offset=0))
            sample_parts.append(np.frombuffer(data, dtype=np.uint8, count=slice_len, offset=mid))
            sample_parts.append(np.frombuffer(data, dtype=np.uint8, count=slice_len, offset=n - slice_len))
            sample_arr = np.concatenate(sample_parts)

        best_stride = 1
        best_score = None

        for stride in cls.SUPPORTED_STRIDES:
            if len(sample_arr) <= stride + 2:
                continue
            deltas = sample_arr[stride:] - sample_arr[:-stride]
            same_as_prev = deltas[1:] == deltas[:-1]
            runs = int(np.count_nonzero(same_as_prev))
            large_non_runs = int(
                np.count_nonzero((~same_as_prev) & (deltas[1:] > 63) & (deltas[1:] < 192))
            )
            score = len(deltas) - runs + large_non_runs
            if best_score is None or score < best_score:
                best_score = score
                best_stride = stride

        return best_stride

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import numpy as np


class DataFilters:
    @staticmethod
    def delta_encode_array(data: bytes) -> np.ndarray:
        """Compute mod-256 byte deltas directly into a uint8 NumPy array."""
        if not data:
            return np.empty(0, dtype=np.uint8)
        arr = np.frombuffer(data, dtype=np.uint8)
        out = np.empty_like(arr)
        out[0] = arr[0]
        if len(arr) > 1:
            np.subtract(arr[1:], arr[:-1], out=out[1:])
        return out

    @staticmethod
    def delta_encode(data: bytes) -> bytes:
        if not data:
            return b""
        return DataFilters.delta_encode_array(data).tobytes()

    @staticmethod
    def delta_decode(data: bytes) -> bytes:
        if not data:
            return b""
        arr = np.frombuffer(data, dtype=np.uint8)
        return np.cumsum(arr, dtype=np.uint8).tobytes()

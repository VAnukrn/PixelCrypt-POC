# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import numpy as np

class DataFilters:
    @staticmethod
    def delta_encode(data: bytes) -> bytes:
        if not data: return b""
        arr = np.frombuffer(data, dtype=np.uint8)
        delta = np.diff(arr, prepend=0).astype(np.uint8)
        return delta.tobytes()

    @staticmethod
    def delta_decode(data: bytes) -> bytes:
        if not data: return b""
        arr = np.frombuffer(data, dtype=np.uint8)
        original = np.cumsum(arr).astype(np.uint8)
        return original.tobytes()
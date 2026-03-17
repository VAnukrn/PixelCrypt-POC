# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import numpy as np

class HilbertMapper:
    @staticmethod
    def apply(data: bytes) -> bytes:
        n = len(data)
        side = 1
        while side * side < n:
            side *= 2

        N = side * side
        arr = np.frombuffer(data, dtype=np.uint8)
        if len(arr) < N:
            arr = np.pad(arr, (0, N - len(arr)), 'constant')

        indices = HilbertMapper._generate_indices(side)
        return arr[indices].tobytes()

    @staticmethod
    def undo(data: bytes, original_len: int) -> bytes:
        arr = np.frombuffer(data, dtype=np.uint8)
        side = int(np.sqrt(len(arr)))
        indices = HilbertMapper._generate_indices(side)

        output = np.zeros_like(arr)
        output[indices] = arr
        return output[:original_len].tobytes()

    @staticmethod
    def _generate_indices(side):
        n = side * side
        if side > 256:
            return np.arange(n)  # Fallback to linear for massive grids to save RAM

        indices = np.zeros(n, dtype=int)

        def rot(n, x, y, rx, ry):
            if ry == 0:
                if rx == 1:
                    x = n - 1 - x
                    y = n - 1 - y
                return y, x
            return x, y

        for d in range(n):
            t = d
            x = y = 0
            s = 1
            while s < side:
                rx = 1 & (t // 2)
                ry = 1 & (t ^ rx)
                x, y = rot(s, x, y, rx, ry)
                x += s * rx
                y += s * ry
                t //= 4
                s *= 2
            indices[d] = y * side + x

        return indices
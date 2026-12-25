# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import struct
import numpy as np


class GrayQOI:
    TAG_LITERAL = 0xC0
    TAG_RUN_U16 = 0xC1
    TAG_RUN_U32 = 0xC2

    @staticmethod
    def _emit_run(output: bytearray, run: int):
        while run > 0:
            if run >= 65536:
                chunk_run = min(run, 0xFFFFFFFF)
                output.append(GrayQOI.TAG_RUN_U32)
                output.extend(struct.pack("<I", chunk_run))
                run -= chunk_run
            elif run >= 65:
                output.append(GrayQOI.TAG_RUN_U16)
                output.extend(struct.pack("<H", run))
                run = 0
            else:
                output.append(0x80 | (run - 1))
                run = 0

    @classmethod
    def encode(cls, data: bytes) -> bytes:
        n_pixels = len(data)
        if n_pixels == 0:
            return b""

        arr = np.frombuffer(data, dtype=np.uint8)
        changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1

        starts = np.empty(len(changes) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = changes

        ends = np.empty(len(changes) + 1, dtype=np.int64)
        ends[:-1] = changes
        ends[-1] = n_pixels

        vals = arr[starts].tolist()
        lens = (ends - starts).tolist()

        output = bytearray()
        prev = 0

        for idx, curr in enumerate(vals):
            count = lens[idx]
            if idx == 0 and curr == 0:
                cls._emit_run(output, count)
                prev = 0
                continue

            diff = curr - prev
            if diff > 127:
                diff -= 256
            elif diff < -128:
                diff += 256

            if -64 <= diff <= 63:
                output.append(diff + 64)
            else:
                output.append(cls.TAG_LITERAL)
                output.append(curr)

            prev = curr
            if count > 1:
                cls._emit_run(output, count - 1)

        return bytes(output)

    @classmethod
    def decode(cls, data: bytes, expected_size: int) -> bytes:
        output = bytearray()
        stream = memoryview(data)
        n_stream = len(stream)
        prev = 0
        i = 0

        while i < n_stream and len(output) < expected_size:
            tag = stream[i]
            i += 1

            if tag < 128:
                val = (prev + (tag - 64)) & 0xFF
                output.append(val)
                prev = val
            elif tag < 192:
                count = (tag & 0x3F) + 1
                output.extend(bytes((prev,)) * count)
            elif tag == cls.TAG_LITERAL:
                if i >= n_stream:
                    raise ValueError("Truncated GrayQOI literal pixel.")
                val = stream[i]
                i += 1
                output.append(val)
                prev = val
            elif tag == cls.TAG_RUN_U16:
                if i + 2 > n_stream:
                    raise ValueError("Truncated GrayQOI u16 run.")
                count = int.from_bytes(stream[i : i + 2], "little")
                i += 2
                output.extend(bytes((prev,)) * count)
            elif tag == cls.TAG_RUN_U32:
                if i + 4 > n_stream:
                    raise ValueError("Truncated GrayQOI u32 run.")
                count = int.from_bytes(stream[i : i + 4], "little")
                i += 4
                output.extend(bytes((prev,)) * count)
            else:
                raise ValueError(f"Invalid GrayQOI opcode: 0x{tag:02X}")

            if len(output) > expected_size:
                raise ValueError(
                    f"GrayQOI decoded size overflow: expected {expected_size} bytes, got {len(output)}."
                )

        if len(output) != expected_size:
            raise ValueError(
                f"GrayQOI decoded size mismatch: expected {expected_size} bytes, got {len(output)}."
            )
        if i != n_stream:
            raise ValueError(
                f"GrayQOI stream has {n_stream - i} unexpected trailing bytes."
            )
        return bytes(output)

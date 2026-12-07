# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

class GrayQOI:
    @staticmethod
    def encode(data: bytes) -> bytes:
        output = bytearray()
        pixels = memoryview(data)
        n_pixels = len(pixels)
        prev = 0
        run = 0
        i = 0

        while i < n_pixels:
            curr = pixels[i]
            if curr == prev:
                run += 1
                if run == 64:
                    output.append(0x80 | (run - 1))
                    run = 0
                i += 1
                continue

            if run > 0:
                output.append(0x80 | (run - 1))
                run = 0

            diff = curr - prev
            if diff > 127: diff -= 256
            if diff < -128: diff += 256

            if -64 <= diff <= 63:
                output.append(diff + 64)
            else:
                output.append(0xC0)
                output.append(curr)

            prev = curr
            i += 1

        if run > 0:
            output.append(0x80 | (run - 1))

        return bytes(output)

    @staticmethod
    def decode(data: bytes, expected_size: int) -> bytes:
        output = bytearray()
        stream = memoryview(data)
        n_stream = len(stream)
        prev = 0
        i = 0

        while i < n_stream and len(output) < expected_size:
            tag = stream[i]
            i += 1

            if tag < 128:
                diff = tag - 64
                val = (prev + diff) & 0xFF
                output.append(val)
                prev = val
            elif tag < 192:
                count = (tag & 0x3F) + 1
                output.extend([prev] * count)
            else:
                if i < n_stream:
                    val = stream[i]
                    i += 1
                    output.append(val)
                    prev = val

        return bytes(output[:expected_size])
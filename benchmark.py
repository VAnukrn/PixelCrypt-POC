# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import argparse
import io
import lzma
import os
import tarfile
import tempfile
import time
import zlib
from collections import Counter

import numpy as np
import zstandard as zstd

from pixelcrypt.core import PixelCryptStream
from pixelcrypt.filters import DataFilters


def build_synthetic_datasets(size_bytes: int) -> dict[str, bytes]:
    rng = np.random.default_rng(12345)

    # 1. Constant stride-10 bytes
    stride_10 = bytes((i * 10) & 0xFF for i in range(size_bytes))

    # 2. 2D 1024x1024 block-structured image (or cropped/tiled to size_bytes)
    side = 1024
    grid = np.zeros((side, side), dtype=np.uint8)
    for by in range(side // 64):
        for bx in range(side // 64):
            grid[by * 64:(by + 1) * 64, bx * 64:(bx + 1) * 64] = (by * 19 + bx * 37) & 0xFF
    grid_bytes = grid.tobytes()
    if len(grid_bytes) < size_bytes:
        grid_bytes = (grid_bytes * ((size_bytes // len(grid_bytes)) + 1))
    blocks_2d = grid_bytes[:size_bytes]

    # 3. 8-bit smooth noisy sensor wave (small deltas around slow curve)
    t = np.linspace(0, 16 * np.pi, size_bytes)
    wave = np.clip(128 + 100 * np.sin(t) + rng.integers(-2, 3, size=size_bytes), 0, 255).astype(np.uint8)
    sensor_wave = wave.tobytes()

    # 4. Structured JSON/log text
    lines = [
        f'{{"ts": "2026-12-05T19:{i % 60:02d}:00Z", "node": "pxc-{i % 8}", "status": "ok", "bytes": {i * 13}}}\n'.encode()
        for i in range(max(1, size_bytes // 80))
    ]
    text_data = b"".join(lines)[:size_bytes]

    # 5. High-entropy random bytes
    random_data = rng.integers(0, 256, size=size_bytes, dtype=np.uint8).tobytes()

    return {
        "stride_10": stride_10,
        "2d_blocks": blocks_2d,
        "sensor_wave": sensor_wave,
        "json_logs": text_data,
        "random_high_ent": random_data,
    }


def inspect_first_chunk_candidates(chunk: bytes) -> tuple[float, float, dict[str, int]]:
    """Measure active strategy payload sizes and entropy on a single sample chunk."""
    stream = PixelCryptStream()
    delta = DataFilters.delta_encode(chunk)
    raw_ent = stream._calculate_entropy(chunk)
    delta_ent = stream._calculate_entropy(delta)
    results = {
        "RAW": len(chunk),
        "LZMA": len(lzma.compress(chunk, preset=1)),
        "DELTA_LZMA": len(lzma.compress(delta, preset=1)),
        "ZSTD": len(stream._zstd_compressor.compress(chunk)),
        "DELTA_ZSTD": len(stream._zstd_compressor.compress(delta)),
    }
    return raw_ent, delta_ent, results


def benchmark_payload(
    name: str,
    data: bytes,
    show_candidates: bool = False,
    chunk_modes: list[str] | None = None,
):
    chunk_modes = chunk_modes or ["auto"]
    zstd_comp = zstd.ZstdCompressor(level=3)
    orig_len = len(data)

    t0 = time.perf_counter()
    zlib_len = len(zlib.compress(data, level=6))
    zlib_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    lzma_len = len(lzma.compress(data, preset=1))
    lzma_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    zstd_len = len(zstd_comp.compress(data))
    zstd_ms = (time.perf_counter() - t0) * 1000

    def _ratio(comp_len: int) -> float:
        return (orig_len / comp_len) if comp_len > 0 and orig_len > 0 else 0.0

    print(f"\n=== {name} ({orig_len:,} bytes) ===")
    print(f"  zlib (lvl 6) : {zlib_len:>10,} B  ({_ratio(zlib_len):6.2f}x)  {zlib_ms:7.1f} ms")
    print(f"  lzma (pre 1) : {lzma_len:>10,} B  ({_ratio(lzma_len):6.2f}x)  {lzma_ms:7.1f} ms")
    print(f"  zstd (lvl 3) : {zstd_len:>10,} B  ({_ratio(zstd_len):6.2f}x)  {zstd_ms:7.1f} ms")

    for mode in chunk_modes:
        if mode.lower() == "auto":
            stream = PixelCryptStream()
            label = "PixelCrypt (auto)"
        else:
            chunk_mb = float(mode)
            chunk_bytes = max(1, int(chunk_mb * 1024 * 1024))
            stream = PixelCryptStream(chunk_size=chunk_bytes)
            label = f"PixelCrypt ({chunk_mb:g}MB)"

        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.bin")
            pxc = os.path.join(tmp, "out.pxc")
            dst = os.path.join(tmp, "restored.bin")
            with open(src, "wb") as f:
                f.write(data)

            t0 = time.perf_counter()
            stream.compress_file(src, pxc)
            pxc_enc_ms = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            stream.decompress_file(pxc, dst)
            pxc_dec_ms = (time.perf_counter() - t0) * 1000

            with open(dst, "rb") as f:
                ok = f.read() == data
            pxc_len = os.path.getsize(pxc)
            chunks = PixelCryptStream.inspect_chunks(pxc)

        counts = Counter(PixelCryptStream.STRAT_NAMES.get(flag, str(flag)) for flag, _, _ in chunks)
        winners = ", ".join(f"{k}:{v}" for k, v in counts.items())
        print(
            f"  {label:<17}: {pxc_len:>10,} B  ({_ratio(pxc_len):6.2f}x)  "
            f"enc {pxc_enc_ms:6.1f} ms / dec {pxc_dec_ms:6.1f} ms  "
            f"[{'OK' if ok else 'FAIL'} | {winners or 'none'}]"
        )

    if show_candidates and data:
        first_chunk = data[:PixelCryptStream.CHUNK_SIZE]
        raw_ent, delta_ent, cands = inspect_first_chunk_candidates(first_chunk)
        ranked = " | ".join(f"{k}={v:,}B" for k, v in sorted(cands.items(), key=lambda kv: kv[1]))
        print(f"  Chunk 0 ent      : raw={raw_ent:.2f}, delta={delta_ent:.2f} -> {ranked}")


def _load_target_bytes(target_path: str) -> tuple[str, bytes]:
    abs_path = os.path.abspath(target_path)
    base_name = os.path.basename(abs_path)
    if os.path.isdir(target_path):
        raw_bytes = sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, _, filenames in os.walk(target_path)
            for filename in filenames
        )
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            tar.add(target_path, arcname=base_name)
        data = buf.getvalue()
        return f"{base_name}/ (tar stream, {raw_bytes:,} B files)", data

    with open(target_path, "rb") as f:
        return base_name, f.read()


def main():
    parser = argparse.ArgumentParser(description="Benchmark PixelCrypt Fixes 2 & 3")
    parser.add_argument("--file", "--path", dest="target", help="Optional path to a real file or folder to benchmark")
    parser.add_argument("--size-mb", type=float, default=1.0, help="Size in MB for synthetic datasets (default: 1.0)")
    parser.add_argument(
        "--chunk-mb",
        nargs="+",
        default=["auto"],
        help="Chunk modes to test: 'auto' and/or sizes in MB (e.g. --chunk-mb auto 1 8)",
    )
    parser.add_argument("--details", action="store_true", help="Show per-candidate byte sizes on chunk 0")
    args = parser.parse_args()

    if args.target:
        if not os.path.exists(args.target):
            parser.error(f"Path not found: '{args.target}'")
        label, data = _load_target_bytes(args.target)
        benchmark_payload(label, data, show_candidates=args.details, chunk_modes=args.chunk_mb)
    else:
        size_bytes = max(1, int(args.size_mb * 1024 * 1024))
        for name, data in build_synthetic_datasets(size_bytes).items():
            benchmark_payload(name, data, show_candidates=args.details, chunk_modes=args.chunk_mb)


if __name__ == "__main__":
    main()

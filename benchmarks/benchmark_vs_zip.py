# SPDX-License-Identifier: MIT

import argparse
import json
import math
import os
import random
import struct
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pixelcrypt.core import PixelCryptStream

DEFAULT_BASELINE_PATH = Path(__file__).resolve().parent / "baseline.json"

STRATEGY_NAMES = {
    PixelCryptStream.STRAT_PXC_LINEAR: "LINEAR",
    PixelCryptStream.STRAT_PXC_HILBERT: "HILBERT",
    PixelCryptStream.STRAT_LZMA: "LZMA",
    PixelCryptStream.STRAT_RAW: "RAW",
}


def build_datasets(work_dir: Path) -> list[dict]:
    """Create deterministic benchmark payloads of varied data types inside work_dir."""
    datasets = []

    # 1. Structured arithmetic jumps (512 KB)
    jumps_path = work_dir / "structured_jumps.bin"
    jumps_data = bytes((i * 10) % 256 for i in range(512 * 1024))
    jumps_path.write_bytes(jumps_data)
    datasets.append({"name": "structured_jumps", "path": jumps_path, "is_dir": False})

    # 2. 2D grayscale image-like gradient (256 KB = 512x512)
    grad_path = work_dir / "gradient_2d.raw"
    grad_buf = bytearray()
    for y in range(512):
        row = bytes(((x + y) // 4) % 256 for x in range(512))
        grad_buf.extend(row)
    grad_path.write_bytes(bytes(grad_buf))
    datasets.append({"name": "gradient_2d", "path": grad_path, "is_dir": False})

    # 3. Sparse / zero-heavy binary with periodic markers (1 MB)
    sparse_path = work_dir / "sparse_zeros.bin"
    sparse_buf = bytearray(1024 * 1024)
    for idx, offset in enumerate(range(0, len(sparse_buf), 4096)):
        struct.pack_into("<I", sparse_buf, offset, idx + 1)
    sparse_path.write_bytes(bytes(sparse_buf))
    datasets.append({"name": "sparse_zeros", "path": sparse_path, "is_dir": False})

    # 4. Repetitive text / source code (512 KB)
    text_path = work_dir / "text_code.py"
    snippet = (
        "def process_record(record_id, value, status='ok'):\n"
        "    # Sample deterministic source code block for compression benchmarking\n"
        "    return {'id': record_id, 'value': value * 2, 'status': status}\n\n"
    ).encode("utf-8")
    text_target = 512 * 1024
    text_data = (snippet * (text_target // len(snippet) + 1))[:text_target]
    text_path.write_bytes(text_data)
    datasets.append({"name": "text_code", "path": text_path, "is_dir": False})

    # 5. Multi-byte structured records (512 KB of 8-byte structs: uint32 + uint16 + uint16)
    structs_path = work_dir / "multibyte_structs.bin"
    struct_buf = bytearray()
    for i in range((512 * 1024) // 8):
        struct_buf.extend(struct.pack("<IHH", i * 4, (i * 3) % 65536, (i * 7) % 65536))
    structs_path.write_bytes(bytes(struct_buf))
    datasets.append({"name": "multibyte_structs", "path": structs_path, "is_dir": False})

    # 6. High-entropy random bytes simulating encrypted/video data (512 KB)
    entropy_path = work_dir / "high_entropy.bin"
    entropy_data = random.Random(42).randbytes(512 * 1024)
    entropy_path.write_bytes(entropy_data)
    datasets.append({"name": "high_entropy", "path": entropy_path, "is_dir": False})

    # 7. Mixed-content folder (~768 KB across nested files)
    mixed_dir = work_dir / "mixed_folder"
    (mixed_dir / "assets").mkdir(parents=True)
    (mixed_dir / "src").mkdir(parents=True)
    (mixed_dir / "assets" / "pattern.bin").write_bytes(jumps_data[: 256 * 1024])
    (mixed_dir / "assets" / "media.bin").write_bytes(entropy_data[: 128 * 1024])
    (mixed_dir / "assets" / "zeros.bin").write_bytes(bytes(sparse_buf[: 128 * 1024]))
    (mixed_dir / "src" / "app.py").write_bytes(text_data[: 256 * 1024])
    datasets.append({"name": "mixed_folder", "path": mixed_dir, "is_dir": True})

    # --- SMALL REAL-WORLD DATASETS (< 64 KB) ---

    # 8. Small JSON application config (~4 KB)
    config_obj = {
        "service": "pixelcrypt-sync-api",
        "version": "2.4.1",
        "environment": "production",
        "endpoints": [
            {"name": f"worker-{i}", "host": f"10.24.{i}.12", "port": 8000 + i, "tls": True}
            for i in range(24)
        ],
        "features": {
            f"flag_{k}": (k % 2 == 0) for k in range(30)
        },
        "retry_policy": {"max_attempts": 5, "backoff_ms": [100, 250, 500, 1000, 2500]},
    }
    config_path = work_dir / "small_config.json"
    config_path.write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
    datasets.append({"name": "small_config_json", "path": config_path, "is_dir": False})

    # 9. Small IoT sensor waveform (32 KB, smooth slowly varying stream < 64 KB)
    sensor_path = work_dir / "small_sensor.bin"
    rng_sensor = random.Random(101)
    sensor_bytes = bytes(
        max(0, min(255, int(128 + 90 * math.sin(i / 48.0) + rng_sensor.choice((-1, 0, 0, 1)))))
        for i in range(32 * 1024)
    )
    sensor_path.write_bytes(sensor_bytes)
    datasets.append({"name": "small_sensor_wave", "path": sensor_path, "is_dir": False})

    # 10. Small CSV telemetry export (~48 KB)
    csv_path = work_dir / "small_telemetry.csv"
    csv_lines = ["timestamp,device_id,region,cpu_pct,mem_mb,latency_ms,status\n"]
    regions = ("us-east", "eu-west", "ap-south", "us-west")
    statuses = ("OK", "OK", "OK", "WARN", "RETRY")
    for i in range(850):
        csv_lines.append(
            f"2026-12-25T12:{(i // 60) % 60:02d}:{i % 60:02d}Z,"
            f"dev-{(i % 25) + 1:03d},{regions[i % 4]},"
            f"{20.5 + (i % 65):.1f},{512 + (i * 3) % 1024},{12 + (i * 7) % 180},{statuses[i % 5]}\n"
        )
    csv_bytes = "".join(csv_lines).encode("utf-8")
    csv_path.write_bytes(csv_bytes)
    datasets.append({"name": "small_csv_export", "path": csv_path, "is_dir": False})

    # --- LARGE REAL-WORLD DATASETS (MULTI-MB, MULTI-CHUNK) ---

    # 11. Large application server logs (~3 MB, varied timestamps/request IDs)
    logs_path = work_dir / "large_app.log"
    methods = ("GET", "POST", "PUT", "DELETE")
    routes = ("/api/v1/users", "/api/v1/orders", "/api/v1/files/upload", "/healthz", "/metrics")
    log_chunks = []
    log_total = 0
    log_target = 3 * 1024 * 1024
    line_idx = 0
    while log_total < log_target:
        line = (
            f"2026-12-25T{(line_idx // 3600) % 24:02d}:{(line_idx // 60) % 60:02d}:{line_idx % 60:02d}.{line_idx % 1000:03d}Z "
            f"INFO req_id={line_idx:08x} {methods[line_idx % 4]} {routes[line_idx % 5]} "
            f"status={200 if line_idx % 11 else 503} duration_ms={4 + (line_idx * 13) % 240}\n"
        ).encode("utf-8")
        log_chunks.append(line)
        log_total += len(line)
        line_idx += 1
    logs_data = b"".join(log_chunks)[:log_target]
    logs_path.write_bytes(logs_data)
    datasets.append({"name": "large_app_logs", "path": logs_path, "is_dir": False})

    # 12. Large uncompressed audio-like PCM waveform (2.5 MB across 3 chunks)
    audio_path = work_dir / "large_audio.pcm"
    audio_target = (5 * 1024 * 1024) // 2
    audio_data = bytes(
        int(128 + 64 * math.sin(i / 28.0) + 32 * math.cos(i / 73.0)) & 0xFF
        for i in range(audio_target)
    )
    audio_path.write_bytes(audio_data)
    datasets.append({"name": "large_audio_pcm", "path": audio_path, "is_dir": False})

    # 13. Large multi-chunk mixed binary container (3 MB: media + sparse + text chunks)
    container_path = work_dir / "large_mixed_assets.pak"
    rng_large = random.Random(99)
    chunk_random = rng_large.randbytes(1024 * 1024)
    chunk_sparse = bytes(sparse_buf)
    chunk_text = (text_data * 2)[: 1024 * 1024]
    container_path.write_bytes(chunk_random + chunk_sparse + chunk_text)
    datasets.append({"name": "large_mixed_assets", "path": container_path, "is_dir": False})

    # 14. Large realistic project backup folder (~3.2 MB across nested subfolders)
    proj_dir = work_dir / "large_project_folder"
    for sub in ("docs", "config", "data", "src/services", "assets/media"):
        (proj_dir / sub).mkdir(parents=True, exist_ok=True)
    (proj_dir / "config" / "settings.json").write_text(json.dumps(config_obj, indent=2), encoding="utf-8")
    (proj_dir / "data" / "telemetry.csv").write_bytes(csv_bytes)
    (proj_dir / "docs" / "server.log").write_bytes(logs_data[: 1024 * 1024])
    (proj_dir / "src" / "services" / "worker.py").write_bytes(text_data)
    (proj_dir / "assets" / "audio_sample.pcm").write_bytes(audio_data[: 1024 * 1024])
    (proj_dir / "assets" / "media" / "clip.bin").write_bytes(chunk_random[: 512 * 1024])
    (proj_dir / "assets" / "sparse_index.bin").write_bytes(chunk_sparse[: 256 * 1024])
    datasets.append({"name": "large_project_folder", "path": proj_dir, "is_dir": True})

    # 15. 1 MB chunk with a 4 KB high-entropy header + 1020 KB structured body
    rand_hdr_path = work_dir / "random_header_body.bin"
    rand_header = random.Random(777).randbytes(4096)
    struct_body = bytes((i * 10) % 256 for i in range(1024 * 1024 - 4096))
    rand_hdr_path.write_bytes(rand_header + struct_body)
    datasets.append({"name": "random_header_compressible_body", "path": rand_hdr_path, "is_dir": False})

    fixed_ts = 1735128000  # Fixed deterministic mtime so tar headers don't vary across runs
    for ds in datasets:
        if ds["is_dir"]:
            _freeze_timestamps(ds["path"], fixed_ts)

    return datasets


def _freeze_timestamps(folder: Path, ts: int):
    """Set deterministic atime/mtime on all files and subdirectories for reproducible tar benchmarks."""
    for root, dirs, files in os.walk(folder, topdown=False):
        for fname in files:
            os.utime(os.path.join(root, fname), (ts, ts))
        for dname in dirs:
            os.utime(os.path.join(root, dname), (ts, ts))
    os.utime(folder, (ts, ts))


def _folder_size_and_snapshot(folder: Path) -> tuple[int, dict[str, bytes]]:
    total = 0
    snapshot = {}
    for root, _, files in os.walk(folder):
        for fname in sorted(files):
            fpath = Path(root) / fname
            rel = fpath.relative_to(folder).as_posix()
            data = fpath.read_bytes()
            snapshot[rel] = data
            total += len(data)
    return total, snapshot


def _zip_pack(src: Path, dest_zip: Path, is_dir: bool):
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if is_dir:
            for root, _, files in os.walk(src):
                for fname in sorted(files):
                    fpath = Path(root) / fname
                    zf.write(fpath, arcname=fpath.relative_to(src).as_posix())
        else:
            zf.write(src, arcname=src.name)


def _zip_unpack(src_zip: Path, dest_path: Path, is_dir: bool):
    with zipfile.ZipFile(src_zip, "r") as zf:
        if is_dir:
            dest_path.mkdir(parents=True, exist_ok=True)
            zf.extractall(dest_path)
        else:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            members = zf.namelist()
            dest_path.write_bytes(zf.read(members[0]))


def _inspect_pxc_strategies(pxc_path: Path) -> list[str]:
    strategies = []
    with open(pxc_path, "rb") as fin:
        magic = fin.read(len(PixelCryptStream.MAGIC))
        if magic == PixelCryptStream.MAGIC:
            meta = fin.read(2)
            fin.read(meta[1])
        while True:
            header = fin.read(PixelCryptStream.CHUNK_HEADER_SIZE)
            if not header:
                break
            flag = header[0]
            comp_size = struct.unpack("<I", header[1:5])[0]
            fin.seek(comp_size, os.SEEK_CUR)
            name = STRATEGY_NAMES.get(flag, str(flag))
            if name not in strategies:
                strategies.append(name)
    return strategies


def _silence_call(fn, *args, **kwargs):
    """Run stream operations without cluttering benchmark table output."""
    devnull = open(os.devnull, "w", encoding="utf-8")
    old_stdout = sys.stdout
    try:
        sys.stdout = devnull
        return fn(*args, **kwargs)
    finally:
        sys.stdout = old_stdout
        devnull.close()


def run_benchmark() -> list[dict]:
    """Execute PixelCrypt vs ZIP benchmark across all datasets and verify round-trips."""
    stream = PixelCryptStream()
    results = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        work_dir = tmp_path / "inputs"
        pxc_dir = tmp_path / "pxc_out"
        zip_dir = tmp_path / "zip_out"
        restore_pxc_dir = tmp_path / "restore_pxc"
        restore_zip_dir = tmp_path / "restore_zip"
        for d in (work_dir, pxc_dir, zip_dir, restore_pxc_dir, restore_zip_dir):
            d.mkdir(parents=True, exist_ok=True)

        datasets = build_datasets(work_dir)
        for ds in datasets:
            name = ds["name"]
            src = ds["path"]
            is_dir = ds["is_dir"]

            if is_dir:
                orig_bytes, orig_snapshot = _folder_size_and_snapshot(src)
            else:
                orig_bytes = src.stat().st_size
                orig_bytes_data = src.read_bytes()

            pxc_file = pxc_dir / f"{name}.pxc"
            zip_file = zip_dir / f"{name}.zip"

            # PixelCrypt pack & unpack
            t0 = time.perf_counter()
            _silence_call(stream.pack_smart, str(src), str(pxc_file))
            pxc_pack_sec = time.perf_counter() - t0

            pxc_restore_target = restore_pxc_dir / name
            t0 = time.perf_counter()
            restored_pxc_path = Path(_silence_call(stream.unpack_smart, str(pxc_file), str(pxc_restore_target)))
            pxc_unpack_sec = time.perf_counter() - t0

            # Verify PixelCrypt lossless integrity
            if is_dir:
                _, restored_snapshot = _folder_size_and_snapshot(restored_pxc_path)
                assert restored_snapshot == orig_snapshot, f"PXC folder mismatch for {name}"
            else:
                assert restored_pxc_path.read_bytes() == orig_bytes_data, f"PXC file mismatch for {name}"

            # ZIP pack & unpack
            t0 = time.perf_counter()
            _zip_pack(src, zip_file, is_dir)
            zip_pack_sec = time.perf_counter() - t0

            zip_restore_target = restore_zip_dir / name
            t0 = time.perf_counter()
            _zip_unpack(zip_file, zip_restore_target, is_dir)
            zip_unpack_sec = time.perf_counter() - t0

            if is_dir:
                _, zip_snapshot = _folder_size_and_snapshot(zip_restore_target)
                assert zip_snapshot == orig_snapshot, f"ZIP folder mismatch for {name}"
            else:
                assert zip_restore_target.read_bytes() == orig_bytes_data, f"ZIP file mismatch for {name}"

            pxc_bytes = pxc_file.stat().st_size
            zip_bytes = zip_file.stat().st_size
            pxc_ratio = orig_bytes / pxc_bytes
            zip_ratio = orig_bytes / zip_bytes

            results.append(
                {
                    "name": name,
                    "orig_bytes": orig_bytes,
                    "pxc_bytes": pxc_bytes,
                    "zip_bytes": zip_bytes,
                    "pxc_ratio": round(pxc_ratio, 4),
                    "zip_ratio": round(zip_ratio, 4),
                    "pxc_pack_sec": round(pxc_pack_sec, 4),
                    "pxc_unpack_sec": round(pxc_unpack_sec, 4),
                    "zip_pack_sec": round(zip_pack_sec, 4),
                    "zip_unpack_sec": round(zip_unpack_sec, 4),
                    "strategies": _inspect_pxc_strategies(pxc_file),
                }
            )

    return results


def compare_against_baseline(results: list[dict], baseline: dict) -> tuple[list[dict], list[dict]]:
    """Return (regressions, improvements) comparing current PXC ratio/size against baseline."""
    regressions = []
    improvements = []
    prev_map = baseline.get("datasets", {})

    for row in results:
        name = row["name"]
        if name not in prev_map:
            continue
        prev = prev_map[name]
        prev_bytes = prev["pxc_bytes"]
        curr_bytes = row["pxc_bytes"]
        prev_ratio = prev["pxc_ratio"]
        curr_ratio = row["pxc_ratio"]

        if curr_bytes > prev_bytes:
            regressions.append(
                {
                    "name": name,
                    "prev_bytes": prev_bytes,
                    "curr_bytes": curr_bytes,
                    "prev_ratio": prev_ratio,
                    "curr_ratio": curr_ratio,
                }
            )
        elif curr_bytes < prev_bytes:
            improvements.append(
                {
                    "name": name,
                    "prev_bytes": prev_bytes,
                    "curr_bytes": curr_bytes,
                    "prev_ratio": prev_ratio,
                    "curr_ratio": curr_ratio,
                }
            )
    return regressions, improvements


def print_report(results: list[dict]):
    header = (
        f"{'Dataset':<32} | {'Orig KB':>8} | {'ZIP Ratio':>9} | {'PXC Ratio':>9} | "
        f"{'vs ZIP':>8} | {'Strategies':<20} | {'Time (PXC/ZIP)':>14}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        orig_kb = r["orig_bytes"] / 1024
        diff_pct = ((r["pxc_ratio"] - r["zip_ratio"]) / r["zip_ratio"]) * 100
        pxc_total = r["pxc_pack_sec"] + r["pxc_unpack_sec"]
        zip_total = r["zip_pack_sec"] + r["zip_unpack_sec"]
        strat_str = ",".join(r["strategies"])
        print(
            f"{r['name']:<32} | {orig_kb:>8.1f} | {r['zip_ratio']:>8.2f}x | {r['pxc_ratio']:>8.2f}x | "
            f"{diff_pct:>+7.1f}% | {strat_str:<20} | {pxc_total:>5.2f}s / {zip_total:>4.2f}s"
        )


def save_baseline(results: list[dict], baseline_path: Path):
    payload = {
        "metric": "compression_ratio",
        "datasets": {
            r["name"]: {
                "orig_bytes": r["orig_bytes"],
                "pxc_bytes": r["pxc_bytes"],
                "zip_bytes": r["zip_bytes"],
                "pxc_ratio": r["pxc_ratio"],
                "zip_ratio": r["zip_ratio"],
            }
            for r in results
        },
    }
    baseline_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Benchmark PixelCrypt vs .zip across varied data types")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Path to baseline JSON file",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Save current results as baseline (only if no compression ratio regressed)",
    )
    parser.add_argument(
        "--allow-regression",
        action="store_true",
        help="Allow --update-baseline even when ratio regressed (requires explicit approval)",
    )
    args = parser.parse_args()

    results = run_benchmark()
    print_report(results)

    baseline_exists = args.baseline.is_file()
    if baseline_exists:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        regressions, improvements = compare_against_baseline(results, baseline)

        if regressions:
            print("\nREGRESSION DETECTED vs baseline (compression ratio decreased):")
            for reg in regressions:
                delta_b = reg["curr_bytes"] - reg["prev_bytes"]
                print(
                    f"  - {reg['name']}: {reg['prev_ratio']:.4f}x ({reg['prev_bytes']} B) -> "
                    f"{reg['curr_ratio']:.4f}x ({reg['curr_bytes']} B, +{delta_b} B)"
                )
            if not (args.update_baseline and args.allow_regression):
                sys.exit(1)

        if improvements:
            print("\nIMPROVEMENTS vs baseline:")
            for imp in improvements:
                delta_b = imp["prev_bytes"] - imp["curr_bytes"]
                print(
                    f"  + {imp['name']}: {imp['prev_ratio']:.4f}x ({imp['prev_bytes']} B) -> "
                    f"{imp['curr_ratio']:.4f}x ({imp['curr_bytes']} B, -{delta_b} B)"
                )
        elif not regressions:
            print("\nBaseline check passed: no compression ratio regressions.")

    if args.update_baseline:
        save_baseline(results, args.baseline)
        print(f"Baseline saved to '{args.baseline}'.")
    elif baseline_exists and improvements:
        print("Tip: Run with --update-baseline to lock in the improved baseline.")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT

import importlib.util
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BENCHMARK_SCRIPT = ROOT_DIR / "benchmarks" / "benchmark_vs_zip.py"
BASELINE_PATH = ROOT_DIR / "benchmarks" / "baseline.json"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_vs_zip", BENCHMARK_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_vs_zip_ratios_and_no_regression():
    bench = _load_benchmark_module()
    results = bench.run_benchmark()
    by_name = {r["name"]: r for r in results}

    # PixelCrypt should beat .zip on structured arithmetic jumps and sparse padding
    assert by_name["structured_jumps"]["pxc_ratio"] > by_name["structured_jumps"]["zip_ratio"]
    assert by_name["sparse_zeros"]["pxc_ratio"] > by_name["sparse_zeros"]["zip_ratio"]

    # High-entropy data should not expand significantly (RAW fallback keeps ratio near 1.0x)
    assert by_name["high_entropy"]["pxc_ratio"] >= 0.99

    # Multi-chunk container should adaptively switch between RAW and compressed strategies
    assert "RAW" in by_name["large_mixed_assets"]["strategies"]
    assert len(by_name["large_mixed_assets"]["strategies"]) >= 2

    # Ensure both small and large real-world datasets are benchmarked
    assert by_name["small_config_json"]["orig_bytes"] < 65536
    assert by_name["large_project_folder"]["orig_bytes"] > 2 * 1024 * 1024

    # Full-chunk entropy should compress a 1 MB chunk with a 4 KB random header + compressible body
    assert by_name["random_header_compressible_body"]["pxc_ratio"] > 50.0
    assert "RAW" not in by_name["random_header_compressible_body"]["strategies"]

    # Enforce zero compression-ratio regression against saved baseline
    if BASELINE_PATH.is_file():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        assert set(by_name.keys()).issubset(baseline.get("datasets", {}).keys())
        regressions, _ = bench.compare_against_baseline(results, baseline)
        assert not regressions, f"Compression ratio regressions detected: {regressions}"

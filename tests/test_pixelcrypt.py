# SPDX-License-Identifier: MIT

import os
import struct
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from pixelcrypt.core import PixelCryptStream


def run_cli(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pixelcrypt.cli", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )


def test_pack_and_unpack_file_default_names(tmp_path: Path):
    src = tmp_path / "resume.pdf"
    payload = b"%PDF-1.4\n" + bytes((i * 10) % 256 for i in range(4096))
    src.write_bytes(payload)

    res_pack = run_cli(tmp_path, "pack", "resume.pdf")
    assert res_pack.returncode == 0, res_pack.stderr
    archive = tmp_path / "resume.pxc"
    assert archive.is_file()

    src.unlink()
    res_unpack = run_cli(tmp_path, "unpack", "resume.pxc")
    assert res_unpack.returncode == 0, res_unpack.stderr
    restored = tmp_path / "resume.pdf"
    assert restored.is_file()
    assert restored.read_bytes() == payload


def test_pack_output_without_extension_and_unpack_with_custom_stem(tmp_path: Path):
    src = tmp_path / "report.doc"
    payload = b"Report body " * 200
    src.write_bytes(payload)

    res_pack = run_cli(tmp_path, "pack", "report.doc", "final")
    assert res_pack.returncode == 0, res_pack.stderr
    assert (tmp_path / "final.pxc").is_file()

    res_unpack = run_cli(tmp_path, "unpack", "final.pxc", "neha-resume")
    assert res_unpack.returncode == 0, res_unpack.stderr
    restored = tmp_path / "neha-resume.doc"
    assert restored.is_file()
    assert restored.read_bytes() == payload


def test_pack_explicit_pxc_and_reject_unsupported_extension(tmp_path: Path):
    src = tmp_path / "dom.doc"
    src.write_bytes(b"hello world")

    res_ok = run_cli(tmp_path, "pack", "dom.doc", "dom2.pxc")
    assert res_ok.returncode == 0, res_ok.stderr
    assert (tmp_path / "dom2.pxc").is_file()

    res_bad = run_cli(tmp_path, "pack", "dom.doc", "dom2.pdf")
    assert res_bad.returncode != 0
    assert "unsupported file extension" in res_bad.stderr.lower()
    assert not (tmp_path / "dom2.pdf").exists()


def test_pack_and_unpack_folder_default_and_custom_name(tmp_path: Path):
    folder = tmp_path / "dir1"
    (folder / "nested").mkdir(parents=True)
    (folder / "a.txt").write_text("alpha", encoding="utf-8")
    (folder / "nested" / "b.bin").write_bytes(bytes(range(256)) * 4)

    res_pack = run_cli(tmp_path, "pack", "dir1")
    assert res_pack.returncode == 0, res_pack.stderr
    archive = tmp_path / "dir1.pxc"
    assert archive.is_file()

    # Remove original and unpack with default name -> dir1/a.txt (not dir1/dir1/a.txt)
    (folder / "nested" / "b.bin").unlink()
    (folder / "nested").rmdir()
    (folder / "a.txt").unlink()
    folder.rmdir()

    res_unpack = run_cli(tmp_path, "unpack", "dir1.pxc")
    assert res_unpack.returncode == 0, res_unpack.stderr
    assert (tmp_path / "dir1" / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert (tmp_path / "dir1" / "nested" / "b.bin").read_bytes() == bytes(range(256)) * 4
    assert not (tmp_path / "dir1" / "dir1").exists()

    # Unpack into custom folder name -> custom_dir/a.txt
    res_unpack_custom = run_cli(tmp_path, "unpack", "dir1.pxc", "custom_dir")
    assert res_unpack_custom.returncode == 0, res_unpack_custom.stderr
    assert (tmp_path / "custom_dir" / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert (tmp_path / "custom_dir" / "nested" / "b.bin").read_bytes() == bytes(range(256)) * 4


def test_subdir_paths_extensionless_and_tar_file(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()

    # Subdirectory file saved next to input
    sub_file = docs / "notes.txt"
    sub_file.write_text("sub notes", encoding="utf-8")
    res_pack = run_cli(tmp_path, "pack", "docs/notes.txt")
    assert res_pack.returncode == 0, res_pack.stderr
    assert (docs / "notes.pxc").is_file()
    sub_file.unlink()
    res_unpack = run_cli(tmp_path, "unpack", "docs/notes.pxc")
    assert res_unpack.returncode == 0, res_unpack.stderr
    assert (docs / "notes.txt").read_text(encoding="utf-8") == "sub notes"

    # Extensionless file
    noext = tmp_path / "Makefile"
    noext.write_text("all:\n\techo hi\n", encoding="utf-8")
    assert run_cli(tmp_path, "pack", "Makefile").returncode == 0
    assert (tmp_path / "Makefile.pxc").is_file()
    noext.unlink()
    assert run_cli(tmp_path, "unpack", "Makefile.pxc").returncode == 0
    assert (tmp_path / "Makefile").read_text(encoding="utf-8") == "all:\n\techo hi\n"

    # Single .tar file should restore as a .tar file, not auto-extract
    inner = tmp_path / "inner.txt"
    inner.write_text("tar payload", encoding="utf-8")
    tar_file = tmp_path / "backup.tar"
    with tarfile.open(tar_file, "w") as tar:
        tar.add(inner, arcname="inner.txt")
    orig_tar_bytes = tar_file.read_bytes()

    assert run_cli(tmp_path, "pack", "backup.tar").returncode == 0
    tar_file.unlink()
    assert run_cli(tmp_path, "unpack", "backup.pxc").returncode == 0
    assert (tmp_path / "backup.tar").is_file()
    assert (tmp_path / "backup.tar").read_bytes() == orig_tar_bytes


def test_unpack_explicit_extension_on_file(tmp_path: Path):
    src = tmp_path / "resume.pdf"
    src.write_bytes(b"pdf-bytes")
    assert run_cli(tmp_path, "pack", "resume.pdf").returncode == 0

    res = run_cli(tmp_path, "unpack", "resume.pxc", "custom.txt")
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "custom.txt").read_bytes() == b"pdf-bytes"


def test_backward_compatibility_v1_archive(tmp_path: Path):
    stream = PixelCryptStream()
    v1_archive = tmp_path / "legacy.pxc"
    raw_data = b"Legacy PXC1.0.1 content"

    # Build a valid PXC1.0.1 file with STRAT_RAW
    with open(v1_archive, "wb") as f:
        f.write(PixelCryptStream.MAGIC_V1)
        f.write(struct.pack("B", PixelCryptStream.STRAT_RAW))
        f.write(struct.pack("<I", len(raw_data)))
        f.write(struct.pack("<I", len(raw_data)))
        f.write(raw_data)

    out_path = stream.unpack_smart(str(v1_archive), str(tmp_path / "restored.txt"))
    assert Path(out_path).read_bytes() == raw_data


def test_core_grid_pixel_compression_preserved(tmp_path: Path):
    # Structured arithmetic jumps should still select PXC_LINEAR or PXC_HILBERT
    data = bytes((i * 10) % 256 for i in range(4096))
    src = tmp_path / "pattern.bin"
    src.write_bytes(data)

    stream = PixelCryptStream()
    pxc = tmp_path / "pattern.pxc"
    stream.pack_smart(str(src), str(pxc))

    with open(pxc, "rb") as f:
        magic = f.read(8)
        assert magic == PixelCryptStream.MAGIC
        _, ext_len = struct.unpack("BB", f.read(2))
        f.read(ext_len)
        flag = f.read(1)[0]
        assert flag in (PixelCryptStream.STRAT_PXC_LINEAR, PixelCryptStream.STRAT_PXC_HILBERT)

    restored = tmp_path / "pattern_out"
    out_path = stream.unpack_smart(str(pxc), str(restored))
    assert out_path.endswith(".bin")
    assert Path(out_path).read_bytes() == data


def test_hilbert_mapper_above_64kb_and_exact_length():
    from pixelcrypt.mappings import HilbertMapper

    # Non-square size > 64 KB exercises side=512 without zero-padding output
    data = bytes((i * 17 + (i // 512)) % 256 for i in range(100_000))
    mapped = HilbertMapper.apply(data)
    assert len(mapped) == len(data)
    assert mapped != data  # Must actually reorder instead of falling back to linear
    assert HilbertMapper.undo(mapped, len(data)) == data


def test_data_filters_strides_with_remainder():
    from pixelcrypt.filters import DataFilters

    for stride in (1, 2, 4, 8):
        # Include length not divisible by stride to test trailing remainder handling
        data = bytes((i * 13 + (i % stride) * 31) % 256 for i in range(259))
        encoded = DataFilters.delta_encode(data, stride=stride)
        assert DataFilters.delta_decode(encoded, stride=stride) == data


def test_gray_qoi_long_runs_u16_and_u32():
    from pixelcrypt.qoi import GrayQOI

    # > 64 identical bytes (u16 run) and > 65536 identical bytes (u32 run)
    payload = (b"\x0a" * 500) + (b"\x00" * 70_000) + bytes(range(256))
    encoded = GrayQOI.encode(payload)
    assert len(encoded) < 300
    assert GrayQOI.decode(encoded, len(payload)) == payload


def _read_first_chunk_flag(pxc_path: Path) -> int:
    with open(pxc_path, "rb") as f:
        f.read(len(PixelCryptStream.MAGIC))
        _, ext_len = struct.unpack("BB", f.read(2))
        f.read(ext_len)
        return f.read(1)[0]


def test_full_chunk_entropy_random_header_compressible_body(tmp_path: Path):
    import random

    # First 4 KB random (> 7.85 entropy), remaining 1020 KB structured increments
    payload = random.Random(777).randbytes(4096) + bytes((i * 10) % 256 for i in range(1024 * 1024 - 4096))
    src = tmp_path / "hdr_body.bin"
    pxc = tmp_path / "hdr_body.pxc"
    src.write_bytes(payload)

    stream = PixelCryptStream()
    stream.pack_smart(str(src), str(pxc))

    assert _read_first_chunk_flag(pxc) != PixelCryptStream.STRAT_RAW
    assert pxc.stat().st_size < len(payload) // 50

    src.unlink()
    restored = stream.unpack_smart(str(pxc))
    assert Path(restored).read_bytes() == payload


def test_high_entropy_short_circuits_to_raw(tmp_path: Path):
    import random

    payload = random.Random(123).randbytes(256 * 1024)
    src = tmp_path / "rand.bin"
    pxc = tmp_path / "rand.pxc"
    src.write_bytes(payload)

    stream = PixelCryptStream()
    stream.pack_smart(str(src), str(pxc))
    assert _read_first_chunk_flag(pxc) == PixelCryptStream.STRAT_RAW

    src.unlink()
    assert Path(stream.unpack_smart(str(pxc))).read_bytes() == payload


def test_partial_random_chunk_with_12pct_zeros_still_compresses(tmp_path: Path):
    import random

    rand_part = random.Random(456).randbytes(224 * 1024)
    zero_part = b"\x00" * (32 * 1024)
    payload = rand_part + zero_part  # 87.5% random, 12.5% zeros -> entropy < 7.85
    src = tmp_path / "partial.bin"
    pxc = tmp_path / "partial.pxc"
    src.write_bytes(payload)

    stream = PixelCryptStream()
    stream.pack_smart(str(src), str(pxc))
    assert _read_first_chunk_flag(pxc) != PixelCryptStream.STRAT_RAW
    assert pxc.stat().st_size < len(rand_part) + 2048

    src.unlink()
    assert Path(stream.unpack_smart(str(pxc))).read_bytes() == payload


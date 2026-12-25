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


def test_rejects_unsupported_magic_versions(tmp_path: Path):
    stream = PixelCryptStream()
    for old_magic in (b"PXC1.0.1", b"PXC1.0.2", b"BADMAGIC"):
        bad_archive = tmp_path / f"{old_magic.decode('ascii')}.pxc"
        bad_archive.write_bytes(old_magic + b"\x00\x00")
        with pytest.raises(ValueError, match="Invalid or unsupported File Format"):
            stream.unpack_smart(str(bad_archive), str(tmp_path / "out.txt"))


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


def test_chunk_crc32_detects_corruption(tmp_path: Path):
    import random

    stream = PixelCryptStream()
    # Test both compressible (LINEAR) and high-entropy (RAW) payloads
    for name, payload in (
        ("pattern.bin", bytes((i * 10) % 256 for i in range(4096))),
        ("random.bin", random.Random(99).randbytes(4096)),
    ):
        src = tmp_path / name
        pxc = tmp_path / f"{name}.pxc"
        src.write_bytes(payload)
        stream.pack_smart(str(src), str(pxc))

        # Flip one bit in the last byte of the chunk payload
        corrupted = bytearray(pxc.read_bytes())
        corrupted[-1] ^= 0x01
        bad_pxc = tmp_path / f"bad_{name}.pxc"
        bad_pxc.write_bytes(bytes(corrupted))

        out_target = tmp_path / f"restored_{name}"
        with pytest.raises(ValueError):
            stream.unpack_smart(str(bad_pxc), str(out_target))
        assert not out_target.exists()


def test_chunk_crc32_mismatch_explicit_error(tmp_path: Path):
    import random

    stream = PixelCryptStream()
    payload = random.Random(7).randbytes(4096)
    src = tmp_path / "raw_crc.bin"
    pxc = tmp_path / "raw_crc.pxc"
    src.write_bytes(payload)
    stream.pack_smart(str(src), str(pxc))

    raw_bytes = bytearray(pxc.read_bytes())
    raw_bytes[-1] ^= 0xFF  # Corrupt RAW payload so decode succeeds, triggering CRC32 check
    pxc.write_bytes(bytes(raw_bytes))

    with pytest.raises(ValueError, match="CRC32 mismatch"):
        stream.unpack_smart(str(pxc), str(tmp_path / "out.bin"))
    assert not (tmp_path / "out.bin").exists()


def test_truncated_chunk_and_tampered_orig_size_rejected(tmp_path: Path):
    stream = PixelCryptStream()
    payload = bytes((i * 10) % 256 for i in range(4096))
    src = tmp_path / "trunc.bin"
    pxc = tmp_path / "trunc.pxc"
    src.write_bytes(payload)
    stream.pack_smart(str(src), str(pxc))
    good_bytes = pxc.read_bytes()

    # Truncated payload
    trunc_payload = tmp_path / "trunc_payload.pxc"
    trunc_payload.write_bytes(good_bytes[:-2])
    with pytest.raises(ValueError, match="Truncated chunk payload"):
        stream.unpack_smart(str(trunc_payload), str(tmp_path / "out1.bin"))

    # Truncated chunk header (keep archive header + 5 bytes of 13-byte chunk header)
    header_end = len(PixelCryptStream.MAGIC) + 2 + len(".bin")
    trunc_hdr = tmp_path / "trunc_hdr.pxc"
    trunc_hdr.write_bytes(good_bytes[: header_end + 5])
    with pytest.raises(ValueError, match="Truncated chunk header"):
        stream.unpack_smart(str(trunc_hdr), str(tmp_path / "out2.bin"))

    # Tampered orig_size in chunk header -> exact-size validation error
    tampered = bytearray(good_bytes)
    struct.pack_into("<I", tampered, header_end + 5, len(payload) + 10)
    tampered_pxc = tmp_path / "tampered_size.pxc"
    tampered_pxc.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="size"):
        stream.unpack_smart(str(tampered_pxc), str(tmp_path / "out3.bin"))


def test_gray_qoi_exact_size_and_truncation_validation():
    from pixelcrypt.qoi import GrayQOI

    payload = (b"\x0a" * 100) + bytes(range(128))
    encoded = GrayQOI.encode(payload)

    # Wrong expected_size (too large or too small) must raise ValueError
    with pytest.raises(ValueError, match="size"):
        GrayQOI.decode(encoded, len(payload) + 5)
    with pytest.raises(ValueError, match="size|trailing"):
        GrayQOI.decode(encoded, len(payload) - 5)

    # Truncated literal or u16 run must raise ValueError
    with pytest.raises(ValueError, match="Truncated GrayQOI"):
        GrayQOI.decode(bytes([GrayQOI.TAG_LITERAL]), 1)
    with pytest.raises(ValueError, match="Truncated GrayQOI"):
        GrayQOI.decode(bytes([GrayQOI.TAG_RUN_U16, 0x10]), 16)
    with pytest.raises(ValueError, match="Invalid GrayQOI opcode"):
        GrayQOI.decode(bytes([0xFE]), 1)


def test_multithreaded_matches_single_threaded_bit_for_bit(tmp_path: Path):
    import random

    stream = PixelCryptStream()
    chunk = PixelCryptStream.CHUNK_SIZE
    rng = random.Random(42)

    chunk0 = bytes((i % 256) for i in range(chunk))  # Linear gradient
    chunk1 = bytes(rng.getrandbits(8) for _ in range(chunk))  # High entropy RAW
    chunk2 = (b'{"id": 123, "status": "ok", "msg": "hello world"}\n' * ((chunk // 50) + 1))[:chunk]
    chunk3 = (b"\x7f" * 50000) + bytes((i * 7) % 256 for i in range(150000))
    payload = chunk0 + chunk1 + chunk2 + chunk3

    src = tmp_path / "multi.bin"
    src.write_bytes(payload)

    pxc_1 = tmp_path / "multi_w1.pxc"
    pxc_4 = tmp_path / "multi_w4.pxc"
    stream.compress_file(str(src), str(pxc_1), workers=1)
    stream.compress_file(str(src), str(pxc_4), workers=4)

    assert pxc_1.read_bytes() == pxc_4.read_bytes()

    out_1 = tmp_path / "out_w1.bin"
    out_4 = tmp_path / "out_w4.bin"
    stream.decompress_file(str(pxc_4), str(out_1), workers=1)
    stream.decompress_file(str(pxc_4), str(out_4), workers=4)

    assert out_1.read_bytes() == payload
    assert out_4.read_bytes() == payload

    with pytest.raises(ValueError, match="workers"):
        stream.compress_file(str(src), str(tmp_path / "bad.pxc"), workers=0)


def test_multithreaded_decompress_error_cleans_up_output(tmp_path: Path):
    stream = PixelCryptStream()
    payload = bytes((i * 13) % 256 for i in range(PixelCryptStream.CHUNK_SIZE * 2 + 4096))
    src = tmp_path / "mt_err.bin"
    pxc = tmp_path / "mt_err.pxc"
    out = tmp_path / "mt_err_out.bin"
    src.write_bytes(payload)
    stream.compress_file(str(src), str(pxc), workers=4)

    # Tamper CRC32 in the first chunk header so worker threads catch mismatch cleanly
    raw = bytearray(pxc.read_bytes())
    hdr_start = len(PixelCryptStream.MAGIC) + 2 + len(".bin")
    raw[hdr_start + 9] ^= 0x01  # Flip bit inside first chunk CRC32
    pxc.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="CRC32 mismatch"):
        stream.decompress_file(str(pxc), str(out), workers=4)
    assert not out.exists()


def test_hilbert_mapper_thread_safety():
    from concurrent.futures import ThreadPoolExecutor
    from pixelcrypt.mappings import HilbertMapper

    sizes = [1000, 4000, 20000, 70000]
    inputs = [bytes((i * 17 + s) % 256 for i in range(s)) for s in sizes]

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(
                lambda b: HilbertMapper.undo(HilbertMapper.apply(b), len(b)) == b,
                data,
            )
            for data in inputs * 3
        ]
        assert all(f.result() for f in futures)


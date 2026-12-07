# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import lzma
import os
import struct
import subprocess
import sys
import tarfile
import zlib

import numpy as np
import pytest
import zstandard as zstd

from pixelcrypt.core import PixelCryptStream
from pixelcrypt.filters import DataFilters


class TestDataFilters:
    def test_delta_roundtrip_and_wraparound(self):
        samples = [
            b"",
            b"\x00",
            bytes(range(256)),
            bytes((i * 17) & 0xFF for i in range(4096)),
            bytes([0, 255, 0, 255, 10, 200, 5]),
        ]
        for data in samples:
            encoded = DataFilters.delta_encode(data)
            assert len(encoded) == len(data)
            assert DataFilters.delta_decode(encoded) == data

    def test_delta_matches_boundary_concatenation(self):
        rng = np.random.default_rng(7)
        full = rng.integers(0, 256, size=1024, dtype=np.uint8).tobytes()
        part_a, part_b = full[:400], full[400:]

        da = DataFilters.delta_encode_array(part_a)
        db = DataFilters.delta_encode_array(part_b)
        db[0] = (int(part_b[0]) - int(part_a[-1])) & 0xFF
        assert da.tobytes() + db.tobytes() == DataFilters.delta_encode(full)


class TestPixelCryptStream:
    def test_empty_file_roundtrip(self, tmp_path):
        src = tmp_path / "empty.bin"
        pxc = tmp_path / "empty.pxc"
        dst = tmp_path / "restored.bin"
        src.write_bytes(b"")

        stream = PixelCryptStream()
        stream.compress_file(str(src), str(pxc))
        stream.decompress_file(str(pxc), str(dst))
        assert dst.read_bytes() == b""
        assert PixelCryptStream.inspect_chunks(str(pxc)) == []

    def test_all_active_strategy_flags_decode_roundtrip(self, tmp_path):
        sample = bytes(((i * 7) ^ (i >> 3)) & 0xFF for i in range(70_000))
        delta = DataFilters.delta_encode(sample)
        comp = zstd.ZstdCompressor(level=3)

        payloads = {
            PixelCryptStream.STRAT_LZMA: lzma.compress(sample, preset=1),
            PixelCryptStream.STRAT_RAW: sample,
            PixelCryptStream.STRAT_DELTA_LZMA: lzma.compress(delta, preset=1),
            PixelCryptStream.STRAT_ZSTD: comp.compress(sample),
            PixelCryptStream.STRAT_DELTA_ZSTD: comp.compress(delta),
        }

        stream = PixelCryptStream()
        for flag, payload in payloads.items():
            pxc = tmp_path / f"strat_{flag}.pxc"
            dst = tmp_path / f"strat_{flag}.bin"
            with open(pxc, "wb") as fout:
                PixelCryptStream._write_archive_header(fout, PixelCryptStream.ARCHIVE_FILE, f"strat_{flag}.bin")
                PixelCryptStream._write_chunk(fout, flag, len(sample), payload)

            stream.decompress_file(str(pxc), str(dst))
            assert dst.read_bytes() == sample, f"Failed round-trip for strategy flag {flag}"

    def test_high_entropy_short_circuit_uses_raw(self, tmp_path):
        raw_data = os.urandom(150_000)
        src = tmp_path / "random.bin"
        pxc = tmp_path / "random.pxc"
        dst = tmp_path / "restored.bin"
        src.write_bytes(raw_data)

        stream = PixelCryptStream()
        stream.compress_file(str(src), str(pxc))
        chunks = PixelCryptStream.inspect_chunks(str(pxc))
        assert chunks == [(PixelCryptStream.STRAT_RAW, len(raw_data), len(raw_data))]

        stream.decompress_file(str(pxc), str(dst))
        assert dst.read_bytes() == raw_data

    def test_multichunk_mixed_file_roundtrip(self, tmp_path):
        chunk_random = os.urandom(PixelCryptStream.CHUNK_SIZE)
        chunk_stride = bytes((i * 10) & 0xFF for i in range(PixelCryptStream.CHUNK_SIZE))
        chunk_text = (b'{"id": 123, "msg": "pixelcrypt test payload"}\n' * 3000)[:200_000]
        full_data = chunk_random + chunk_stride + chunk_text

        src = tmp_path / "mixed.bin"
        pxc = tmp_path / "mixed.pxc"
        dst = tmp_path / "mixed_restored.bin"
        src.write_bytes(full_data)

        stream = PixelCryptStream()
        stream.compress_file(str(src), str(pxc))
        chunks = PixelCryptStream.inspect_chunks(str(pxc))
        assert len(chunks) == 3
        assert chunks[0][0] == PixelCryptStream.STRAT_RAW
        assert chunks[1][0] in (PixelCryptStream.STRAT_DELTA_ZSTD, PixelCryptStream.STRAT_DELTA_LZMA)
        assert chunks[2][0] in (PixelCryptStream.STRAT_LZMA, PixelCryptStream.STRAT_ZSTD)

        stream.decompress_file(str(pxc), str(dst))
        assert dst.read_bytes() == full_data

    def test_high_raw_entropy_but_low_delta_entropy_still_compresses(self, tmp_path):
        raw = bytes(i & 0xFF for i in range(100_000))
        src = tmp_path / "ramp256.bin"
        pxc = tmp_path / "ramp256.pxc"
        dst = tmp_path / "ramp256_out.bin"
        src.write_bytes(raw)

        stream = PixelCryptStream()
        stream.compress_file(str(src), str(pxc))
        chunks = PixelCryptStream.inspect_chunks(str(pxc))
        assert chunks[0][0] in (PixelCryptStream.STRAT_DELTA_ZSTD, PixelCryptStream.STRAT_DELTA_LZMA)
        assert chunks[0][1] < 200

        stream.decompress_file(str(pxc), str(dst))
        assert dst.read_bytes() == raw

    def test_custom_chunk_size_decodes_with_default_reader(self, tmp_path):
        raw = (b"chunk size independence test\n" * 5000)[:120_000]
        src = tmp_path / "custom.bin"
        pxc = tmp_path / "custom.pxc"
        dst = tmp_path / "custom_out.bin"
        src.write_bytes(raw)

        writer = PixelCryptStream(chunk_size=32768)
        writer.compress_file(str(src), str(pxc))
        chunks = PixelCryptStream.inspect_chunks(str(pxc))
        assert len(chunks) == 4

        reader = PixelCryptStream()
        reader.decompress_file(str(pxc), str(dst))
        assert dst.read_bytes() == raw

    def test_dynamic_chunker_coalesces_and_splits_by_regime(self, tmp_path):
        slice_sz = 65536
        raw_part = os.urandom(slice_sz * 2)
        delta_part = bytes((i * 10) & 0xFF for i in range(slice_sz * 2))
        dict_part = (b'{"key": "value", "items": [1, 2, 3, 4]}\n' * 1500)[:50_000]
        full = raw_part + delta_part + dict_part

        src = tmp_path / "dyn.bin"
        pxc = tmp_path / "dyn.pxc"
        dst = tmp_path / "dyn_out.bin"
        src.write_bytes(full)

        stream = PixelCryptStream(slice_size=slice_sz, max_chunk_size=slice_sz * 4)
        stream.compress_file(str(src), str(pxc))
        chunks = PixelCryptStream.inspect_chunks(str(pxc))

        assert [(c[0], c[2]) for c in chunks] == [
            (PixelCryptStream.STRAT_RAW, len(raw_part)),
            (chunks[1][0], len(delta_part)),
            (chunks[2][0], len(dict_part)),
        ]
        assert chunks[1][0] in (PixelCryptStream.STRAT_DELTA_ZSTD, PixelCryptStream.STRAT_DELTA_LZMA)
        assert chunks[2][0] in (PixelCryptStream.STRAT_LZMA, PixelCryptStream.STRAT_ZSTD)

        stream.decompress_file(str(pxc), str(dst))
        assert dst.read_bytes() == full

    def test_dynamic_max_chunk_scales_with_file_size(self):
        stream = PixelCryptStream()
        assert stream._resolve_max_chunk_size(1_000_000) == PixelCryptStream.SMALL_FILE_MAX_CHUNK
        assert stream._resolve_max_chunk_size(32_000_000) == PixelCryptStream.LARGE_FILE_MAX_CHUNK

    def test_pack_unpack_smart_file_and_folder(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        monkeypatch.chdir(work_dir)

        folder = tmp_path / "sample_dir"
        folder.mkdir()
        (folder / "a.txt").write_text("hello pixelcrypt\n" * 100, encoding="utf-8")
        (folder / "b.bin").write_bytes(bytes((i * 5) & 0xFF for i in range(5000)))

        stream = PixelCryptStream()
        pxc_path = stream.pack_smart(str(folder))
        assert pxc_path == "sample_dir.pxc"

        restored = stream.unpack_smart(pxc_path)
        assert restored == "."
        assert (work_dir / "sample_dir" / "a.txt").read_text(encoding="utf-8") == "hello pixelcrypt\n" * 100
        assert (work_dir / "sample_dir" / "b.bin").read_bytes() == bytes((i * 5) & 0xFF for i in range(5000))

    def test_pack_folder_excludes_output_inside_same_folder(self, tmp_path):
        folder = tmp_path / "self_pack"
        folder.mkdir()
        (folder / "note.txt").write_text("inside folder\n" * 50, encoding="utf-8")

        out_pxc = folder / "archive.pxc"
        stream = PixelCryptStream()
        stream.pack_smart(str(folder), str(out_pxc))

        extract_dir = tmp_path / "extracted"
        stream.unpack_smart(str(out_pxc), str(extract_dir))
        assert (extract_dir / "self_pack" / "note.txt").exists()
        assert not (extract_dir / "self_pack" / "archive.pxc").exists()
        assert not (extract_dir / "self_pack" / "archive.pxc.temp.tar").exists()

    def test_corrupt_magic_and_unknown_or_legacy_flags_raise(self, tmp_path):
        bad_magic = tmp_path / "bad_magic.pxc"
        bad_magic.write_bytes(b"NOTPXC00")
        stream = PixelCryptStream()
        with pytest.raises(ValueError, match="Invalid File Format"):
            stream.decompress_file(str(bad_magic), str(tmp_path / "out.bin"))

        for bad_flag_val in (0, 1, 99):
            bad_flag = tmp_path / f"bad_flag_{bad_flag_val}.pxc"
            with open(bad_flag, "wb") as fout:
                PixelCryptStream._write_archive_header(fout, PixelCryptStream.ARCHIVE_FILE, "bad.bin")
                PixelCryptStream._write_chunk(fout, bad_flag_val, 3, b"abc")
            with pytest.raises(ValueError, match="Unknown chunk strategy flag"):
                stream.decompress_file(str(bad_flag), str(tmp_path / f"out_{bad_flag_val}.bin"))

        trunc_chunk = tmp_path / "trunc.pxc"
        with open(trunc_chunk, "wb") as fout:
            PixelCryptStream._write_archive_header(fout, PixelCryptStream.ARCHIVE_FILE, "trunc.bin")
            fout.write(struct.pack("<BIII", PixelCryptStream.STRAT_RAW, 10, 10, zlib.crc32(b"abc")) + b"abc")
        with pytest.raises(ValueError, match="Truncated chunk data"):
            stream.decompress_file(str(trunc_chunk), str(tmp_path / "out_trunc.bin"))

    def test_rejects_legacy_v1_archive(self, tmp_path):
        v1_file = tmp_path / "legacy.pxc"
        v1_file.write_bytes(b"PXC1.0.1" + struct.pack("<BII", PixelCryptStream.STRAT_RAW, 3, 3) + b"abc")
        stream = PixelCryptStream()
        with pytest.raises(ValueError, match="Invalid File Format"):
            stream.decompress_file(str(v1_file), str(tmp_path / "out.bin"))
        with pytest.raises(ValueError, match="Invalid File Format"):
            PixelCryptStream.verify_archive(str(v1_file))

    def test_single_tar_file_not_misidentified_as_folder(self, tmp_path, monkeypatch):
        inner = tmp_path / "payload.txt"
        inner.write_text("keep tar intact\n" * 50, encoding="utf-8")
        tar_path = tmp_path / "backup.tar"
        with tarfile.open(tar_path, "w") as tar:
            tar.add(inner, arcname="payload.txt")
        tar_bytes = tar_path.read_bytes()

        out_dir = tmp_path / "out_dir"
        out_dir.mkdir()
        monkeypatch.chdir(out_dir)

        stream = PixelCryptStream()
        pxc_path = stream.pack_smart(str(tar_path))
        assert pxc_path == "backup.pxc"

        info = PixelCryptStream.inspect_archive(pxc_path)
        assert info["archive_type"] == PixelCryptStream.ARCHIVE_FILE
        assert info["orig_name"] == "backup.tar"

        restored_dir = tmp_path / "restore_dir"
        restored_dir.mkdir()
        monkeypatch.chdir(restored_dir)
        restored = stream.unpack_smart(str(out_dir / pxc_path))
        assert restored == "backup.tar"
        assert (restored_dir / "backup.tar").read_bytes() == tar_bytes
        assert not (restored_dir / "payload.txt").exists()

    def test_pack_and_unpack_restores_original_extension(self, tmp_path, monkeypatch):
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        orig_file = src_dir / "notes.md"
        orig_data = b"# PixelCrypt v2 notes\n" * 200
        orig_file.write_bytes(orig_data)

        pack_dir = tmp_path / "pack"
        pack_dir.mkdir()
        monkeypatch.chdir(pack_dir)
        stream = PixelCryptStream()
        pxc_name = stream.pack_smart(str(orig_file))
        assert pxc_name == "notes.pxc"

        unpack_dir = tmp_path / "unpack"
        unpack_dir.mkdir()
        monkeypatch.chdir(unpack_dir)
        restored_name = stream.unpack_smart(str(pack_dir / pxc_name))
        assert restored_name == "notes.md"
        assert (unpack_dir / "notes.md").read_bytes() == orig_data

    def test_path_traversal_orig_name_sanitized(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "safe_cwd"
        work_dir.mkdir()
        monkeypatch.chdir(work_dir)

        malicious = tmp_path / "evil.pxc"
        raw_name = b"../../escaped.txt"
        payload = b"hello"
        with open(malicious, "wb") as fout:
            fout.write(PixelCryptStream.MAGIC)
            fout.write(struct.pack("<BH", PixelCryptStream.ARCHIVE_FILE, len(raw_name)))
            fout.write(raw_name)
            PixelCryptStream._write_chunk(fout, PixelCryptStream.STRAT_RAW, len(payload), payload)

        stream = PixelCryptStream()
        restored = stream.unpack_smart(str(malicious))
        assert restored == "escaped.txt"
        assert (work_dir / "escaped.txt").read_bytes() == payload
        assert not (tmp_path / "escaped.txt").exists()

    def test_crc32_corruption_detected_by_verify_and_decompress(self, tmp_path, monkeypatch):
        src = tmp_path / "data.bin"
        src.write_bytes(b"A" * 5000 + b"B" * 5000)
        pxc = tmp_path / "data.pxc"

        stream = PixelCryptStream()
        stream.compress_file(str(src), str(pxc))
        summary = PixelCryptStream.verify_archive(str(pxc))
        assert summary["chunk_count"] == 1

        corrupted = bytearray(pxc.read_bytes())
        corrupted[-1] ^= 0xFF
        pxc.write_bytes(bytes(corrupted))

        with pytest.raises(ValueError, match="CRC32 mismatch"):
            PixelCryptStream.verify_archive(str(pxc))

        out_dir = tmp_path / "unpack_bad"
        out_dir.mkdir()
        monkeypatch.chdir(out_dir)
        with pytest.raises(ValueError, match="CRC32 mismatch"):
            stream.unpack_smart(str(pxc))
        assert not (out_dir / "data.bin").exists()

    def test_cli_verify_info_and_error_exit_codes(self, tmp_path):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        run_py = os.path.join(repo_root, "run.py")
        src = tmp_path / "sample.txt"
        src.write_text("pixelcrypt v2 cli test\n" * 300, encoding="utf-8")

        subprocess.run([sys.executable, run_py, "pack", str(src)], cwd=tmp_path, check=True)
        pxc = tmp_path / "sample.pxc"
        assert pxc.is_file()

        info_res = subprocess.run(
            [sys.executable, run_py, "info", str(pxc), "--chunks"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "PXC2.0.0" in info_res.stdout
        assert "Original Name: sample.txt" in info_res.stdout
        assert "crc32=0x" in info_res.stdout

        verify_ok = subprocess.run(
            [sys.executable, run_py, "verify", str(pxc)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "CRC32 valid" in verify_ok.stdout

        missing_res = subprocess.run(
            [sys.executable, run_py, "pack", str(tmp_path / "missing.txt")],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert missing_res.returncode == 1
        assert "Pack FAILED" in missing_res.stderr

        corrupted = bytearray(pxc.read_bytes())
        corrupted[-2] ^= 0x01
        pxc.write_bytes(bytes(corrupted))

        verify_fail = subprocess.run(
            [sys.executable, run_py, "verify", str(pxc)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert verify_fail.returncode == 1
        assert "CRC32 mismatch" in verify_fail.stderr

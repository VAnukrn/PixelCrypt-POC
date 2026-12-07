# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

from collections import Counter
import lzma
import os
import struct
import tarfile
import tempfile
import zlib

import numpy as np
import zstandard as zstd

from .filters import DataFilters


class PixelCryptStream:
    MAGIC = b'PXC2.0.0'  # Version 2.0.0 (8 bytes)
    CHUNK_SIZE = 1024 * 1024  # Legacy 1MB reference size
    PROBE_SLICE_SIZE = 512 * 1024  # 512KB probe slices for dynamic coalescing
    SMALL_FILE_MAX_CHUNK = 4 * 1024 * 1024
    LARGE_FILE_MAX_CHUNK = 8 * 1024 * 1024
    LARGE_FILE_THRESHOLD = 16 * 1024 * 1024

    ARCHIVE_FILE = 0
    ARCHIVE_FOLDER = 1
    ARCHIVE_TYPE_NAMES = {
        ARCHIVE_FILE: "File",
        ARCHIVE_FOLDER: "Folder",
    }

    CHUNK_HEADER_FMT = '<BIII'  # Flag(1B), CompSize(4B), OrigSize(4B), CompCRC32(4B)
    CHUNK_HEADER_SIZE = struct.calcsize(CHUNK_HEADER_FMT)

    STRAT_LZMA = 2
    STRAT_RAW = 3
    STRAT_DELTA_LZMA = 4
    STRAT_ZSTD = 5
    STRAT_DELTA_ZSTD = 6

    STRAT_NAMES = {
        STRAT_LZMA: "LZMA",
        STRAT_RAW: "RAW",
        STRAT_DELTA_LZMA: "DELTA_LZMA",
        STRAT_ZSTD: "ZSTD",
        STRAT_DELTA_ZSTD: "DELTA_ZSTD",
    }

    def __init__(
        self,
        zstd_level: int = 3,
        chunk_size: int | None = None,
        slice_size: int = PROBE_SLICE_SIZE,
        max_chunk_size: int | None = None,
    ):
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if slice_size <= 0:
            raise ValueError(f"slice_size must be positive, got {slice_size}")
        if max_chunk_size is not None and max_chunk_size <= 0:
            raise ValueError(f"max_chunk_size must be positive, got {max_chunk_size}")

        self.chunk_size = chunk_size
        self.slice_size = slice_size
        self.max_chunk_size = max_chunk_size
        self._zstd_compressor = zstd.ZstdCompressor(level=zstd_level)
        self._zstd_decompressor = zstd.ZstdDecompressor()

    @staticmethod
    def _entropy_from_counts(counts: np.ndarray, total: int) -> float:
        if total == 0:
            return 0.0
        probs = counts[counts > 0] / total
        return float(-np.sum(probs * np.log2(probs)))

    def _calculate_entropy(self, data: bytes) -> float:
        if not data:
            return 0.0
        arr = np.frombuffer(data, dtype=np.uint8)
        counts = np.bincount(arr, minlength=256)
        return self._entropy_from_counts(counts, len(arr))

    def _resolve_max_chunk_size(self, total_size: int) -> int:
        if self.max_chunk_size is not None:
            return self.max_chunk_size
        return self.LARGE_FILE_MAX_CHUNK if total_size > self.LARGE_FILE_THRESHOLD else self.SMALL_FILE_MAX_CHUNK

    @classmethod
    def _classify_regime(cls, raw_ent: float, delta_ent: float) -> str:
        if raw_ent > 7.5 and delta_ent > 7.5:
            return "raw"
        if delta_ent + 0.15 < raw_ent and delta_ent <= 7.5:
            return "delta"
        return "dict"

    def _select_best_candidate(
        self,
        chunk: bytes,
        delta: bytes | None,
        raw_ent: float,
        delta_ent: float,
        regime: str | None = None,
    ) -> tuple[int, bytes]:
        if regime == "raw" or (raw_ent > 7.5 and delta_ent > 7.5):
            return self.STRAT_RAW, chunk

        candidates = []
        if raw_ent <= 7.5:
            candidates.extend([
                (self.STRAT_ZSTD, self._zstd_compressor.compress(chunk)),
                (self.STRAT_LZMA, lzma.compress(chunk, preset=1)),
            ])
        if delta is not None and delta_ent < raw_ent and delta_ent <= 7.5:
            candidates.extend([
                (self.STRAT_DELTA_ZSTD, self._zstd_compressor.compress(delta)),
                (self.STRAT_DELTA_LZMA, lzma.compress(delta, preset=1)),
            ])

        best_data = chunk
        flag = self.STRAT_RAW
        for cand_flag, cand_data in candidates:
            if len(cand_data) < len(best_data):
                best_data = cand_data
                flag = cand_flag
        return flag, best_data

    def _compress_fixed_chunk(self, chunk: bytes) -> tuple[int, bytes]:
        raw_ent = self._calculate_entropy(chunk)
        delta = DataFilters.delta_encode(chunk)
        delta_ent = self._calculate_entropy(delta)
        return self._select_best_candidate(chunk, delta, raw_ent, delta_ent)

    def _iter_dynamic_chunks(self, fin, max_chunk: int):
        read_size = min(self.slice_size, max_chunk)
        pending_parts: list[bytes] = []
        pending_delta_parts: list[bytes] = []
        pending_bytes = 0
        pending_regime: str | None = None
        pending_raw_counts = np.zeros(256, dtype=np.int64)
        pending_delta_counts = np.zeros(256, dtype=np.int64)
        prev_last_byte = 0

        def _flush():
            raw_ent = self._entropy_from_counts(pending_raw_counts, pending_bytes)
            delta_ent = self._entropy_from_counts(pending_delta_counts, pending_bytes)
            chunk = b"".join(pending_parts)
            delta = b"".join(pending_delta_parts) if pending_regime == "delta" else None
            return chunk, delta, pending_regime, raw_ent, delta_ent

        while True:
            part = fin.read(read_size)
            if not part:
                break

            raw_arr = np.frombuffer(part, dtype=np.uint8)
            raw_counts = np.bincount(raw_arr, minlength=256)
            raw_ent = self._entropy_from_counts(raw_counts, len(part))

            delta_arr = DataFilters.delta_encode_array(part)
            delta_counts = np.bincount(delta_arr, minlength=256)
            delta_ent = self._entropy_from_counts(delta_counts, len(part))

            regime = self._classify_regime(raw_ent, delta_ent)
            if pending_regime is not None and (regime != pending_regime or pending_bytes + len(part) > max_chunk):
                yield _flush()
                pending_parts.clear()
                pending_delta_parts.clear()
                pending_bytes = 0
                pending_raw_counts.fill(0)
                pending_delta_counts.fill(0)

            if regime == "delta":
                if pending_parts:
                    old_d0 = int(delta_arr[0])
                    new_d0 = (int(part[0]) - prev_last_byte) & 0xFF
                    if new_d0 != old_d0:
                        delta_arr[0] = new_d0
                        delta_counts[old_d0] -= 1
                        delta_counts[new_d0] += 1
                pending_delta_parts.append(delta_arr.tobytes())

            pending_parts.append(part)
            pending_bytes += len(part)
            pending_regime = regime
            pending_raw_counts += raw_counts
            pending_delta_counts += delta_counts
            prev_last_byte = int(part[-1])

        if pending_parts:
            yield _flush()

    @staticmethod
    def _sanitize_name(name: str) -> str:
        clean = os.path.basename(name.replace('\\', '/'))
        if clean in ("", ".", ".."):
            return ""
        return clean

    @classmethod
    def _write_archive_header(cls, fout, archive_type: int, orig_name: str):
        if archive_type not in cls.ARCHIVE_TYPE_NAMES:
            raise ValueError(f"Unknown archive type: {archive_type}")
        safe_name = cls._sanitize_name(orig_name)
        name_bytes = safe_name.encode('utf-8')
        if len(name_bytes) > 65535:
            raise ValueError(f"Original filename too long ({len(name_bytes)} bytes, max 65535)")
        fout.write(cls.MAGIC)
        fout.write(struct.pack('<BH', archive_type, len(name_bytes)))
        fout.write(name_bytes)

    @classmethod
    def _read_archive_header(cls, fin) -> tuple[int, str]:
        magic = fin.read(len(cls.MAGIC))
        if magic != cls.MAGIC:
            raise ValueError(f"Invalid File Format. Expected {cls.MAGIC}, got {magic}")

        meta = fin.read(3)
        if len(meta) != 3:
            raise ValueError(f"Truncated archive header: expected 3 bytes, got {len(meta)}")
        archive_type, name_len = struct.unpack('<BH', meta)
        if archive_type not in cls.ARCHIVE_TYPE_NAMES:
            raise ValueError(f"Unknown archive type flag: {archive_type}")

        name_bytes = fin.read(name_len)
        if len(name_bytes) != name_len:
            raise ValueError(f"Truncated archive filename: expected {name_len} bytes, got {len(name_bytes)}")
        try:
            raw_name = name_bytes.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 archive filename") from exc
        return archive_type, cls._sanitize_name(raw_name)

    @classmethod
    def _write_chunk(cls, fout, flag: int, orig_size: int, payload: bytes):
        crc32 = zlib.crc32(payload) & 0xFFFFFFFF
        fout.write(struct.pack(cls.CHUNK_HEADER_FMT, flag, len(payload), orig_size, crc32))
        fout.write(payload)

    @classmethod
    def _iter_chunk_records(cls, fin, read_payload: bool = True):
        file_end = None
        if not read_payload:
            cur = fin.tell()
            fin.seek(0, os.SEEK_END)
            file_end = fin.tell()
            fin.seek(cur, os.SEEK_SET)

        while True:
            header = fin.read(cls.CHUNK_HEADER_SIZE)
            if not header:
                break
            if len(header) != cls.CHUNK_HEADER_SIZE:
                raise ValueError(
                    f"Truncated chunk header: expected {cls.CHUNK_HEADER_SIZE} bytes, got {len(header)}"
                )
            flag, comp_size, orig_size, expected_crc = struct.unpack(cls.CHUNK_HEADER_FMT, header)
            if read_payload:
                chunk_data = fin.read(comp_size)
                if len(chunk_data) != comp_size:
                    raise ValueError(f"Truncated chunk data: expected {comp_size} bytes, got {len(chunk_data)}")
                yield flag, comp_size, orig_size, expected_crc, chunk_data
            else:
                if fin.tell() + comp_size > file_end:
                    raise ValueError(
                        f"Truncated chunk data: expected {comp_size} bytes, got {file_end - fin.tell()}"
                    )
                fin.seek(comp_size, os.SEEK_CUR)
                yield flag, comp_size, orig_size, expected_crc, None

    def compress_file(
        self,
        input_path,
        output_path,
        archive_type: int = ARCHIVE_FILE,
        orig_name: str | None = None,
    ):
        total_size = os.path.getsize(input_path)
        if orig_name is None:
            orig_name = os.path.basename(os.path.abspath(input_path))

        with open(input_path, 'rb') as fin, open(output_path, 'wb') as fout:
            self._write_archive_header(fout, archive_type, orig_name)

            if self.chunk_size is not None:
                while True:
                    chunk = fin.read(self.chunk_size)
                    if not chunk:
                        break
                    flag, best_data = self._compress_fixed_chunk(chunk)
                    self._write_chunk(fout, flag, len(chunk), best_data)
            else:
                max_chunk = self._resolve_max_chunk_size(total_size)
                for chunk, delta, regime, raw_ent, delta_ent in self._iter_dynamic_chunks(fin, max_chunk):
                    flag, best_data = self._select_best_candidate(
                        chunk, delta, raw_ent, delta_ent, regime=regime
                    )
                    self._write_chunk(fout, flag, len(chunk), best_data)

    def decompress_file(self, input_path, output_path) -> tuple[int, str]:
        with open(input_path, 'rb') as fin, open(output_path, 'wb') as fout:
            archive_type, orig_name = self._read_archive_header(fin)

            for idx, (flag, _comp_size, orig_size, expected_crc, chunk_data) in enumerate(
                self._iter_chunk_records(fin, read_payload=True)
            ):
                actual_crc = zlib.crc32(chunk_data) & 0xFFFFFFFF
                if actual_crc != expected_crc:
                    raise ValueError(
                        f"CRC32 mismatch on chunk {idx}: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
                    )

                if flag == self.STRAT_LZMA:
                    output_chunk = lzma.decompress(chunk_data)

                elif flag == self.STRAT_RAW:
                    output_chunk = chunk_data

                elif flag == self.STRAT_DELTA_LZMA:
                    output_chunk = DataFilters.delta_decode(lzma.decompress(chunk_data))

                elif flag == self.STRAT_ZSTD:
                    output_chunk = self._zstd_decompressor.decompress(chunk_data)

                elif flag == self.STRAT_DELTA_ZSTD:
                    output_chunk = DataFilters.delta_decode(self._zstd_decompressor.decompress(chunk_data))

                else:
                    raise ValueError(f"Unknown chunk strategy flag: {flag}")

                if len(output_chunk) != orig_size:
                    raise ValueError(
                        f"Decompressed size mismatch on chunk {idx}: expected {orig_size}, got {len(output_chunk)}"
                    )

                fout.write(output_chunk)

        return archive_type, orig_name

    @classmethod
    def inspect_archive(cls, input_path) -> dict:
        """Read v2 archive header and chunk metadata without decompressing."""
        with open(input_path, 'rb') as fin:
            archive_type, orig_name = cls._read_archive_header(fin)
            chunks = [
                (flag, comp_size, orig_size, expected_crc)
                for flag, comp_size, orig_size, expected_crc, _ in cls._iter_chunk_records(fin, read_payload=False)
            ]
        return {
            "version": cls.MAGIC.decode('ascii'),
            "archive_type": archive_type,
            "orig_name": orig_name,
            "file_size": os.path.getsize(input_path),
            "chunks": chunks,
        }

    @classmethod
    def inspect_chunks(cls, input_path) -> list[tuple[int, int, int]]:
        """Read chunk headers and return [(flag, comp_size, orig_size), ...]."""
        info = cls.inspect_archive(input_path)
        return [(flag, comp_size, orig_size) for flag, comp_size, orig_size, _ in info["chunks"]]

    @classmethod
    def verify_archive(cls, input_path) -> dict:
        """Stream-verify v2 header, strategy flags, and per-chunk CRC32 checksums."""
        total_orig = 0
        total_comp = 0
        strat_counts: Counter[str] = Counter()
        chunk_count = 0

        with open(input_path, 'rb') as fin:
            archive_type, orig_name = cls._read_archive_header(fin)
            for idx, (flag, comp_size, orig_size, expected_crc, chunk_data) in enumerate(
                cls._iter_chunk_records(fin, read_payload=True)
            ):
                if flag not in cls.STRAT_NAMES:
                    raise ValueError(f"Unknown chunk strategy flag on chunk {idx}: {flag}")
                actual_crc = zlib.crc32(chunk_data) & 0xFFFFFFFF
                if actual_crc != expected_crc:
                    raise ValueError(
                        f"CRC32 mismatch on chunk {idx}: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
                    )
                total_orig += orig_size
                total_comp += comp_size
                strat_counts[cls.STRAT_NAMES[flag]] += 1
                chunk_count += 1

        return {
            "version": cls.MAGIC.decode('ascii'),
            "archive_type": archive_type,
            "orig_name": orig_name,
            "chunk_count": chunk_count,
            "total_orig_size": total_orig,
            "total_comp_size": total_comp,
            "strategies": dict(strat_counts),
        }

    # --- PATH RESOLUTION ---
    @staticmethod
    def resolve_pack_output(input_path, output_path=None):
        norm_input = os.path.abspath(input_path)
        input_name = os.path.basename(norm_input)
        if os.path.isdir(input_path):
            default_name = f"{input_name}.pxc"
        else:
            stem, _ = os.path.splitext(input_name)
            default_name = f"{stem or input_name}.pxc"

        if not output_path:
            return default_name

        if output_path.endswith(('/', '\\')):
            return os.path.join(output_path, default_name)

        if not output_path.lower().endswith('.pxc'):
            return f"{output_path}.pxc"

        return output_path

    @classmethod
    def resolve_unpack_file_output(cls, input_pxc, output_path=None, orig_name: str | None = None):
        safe_orig = cls._sanitize_name(orig_name) if orig_name else ""
        if safe_orig:
            default_name = safe_orig
        else:
            base_name = os.path.basename(os.path.abspath(input_pxc))
            if base_name.lower().endswith('.pxc') and len(base_name) > 4:
                default_name = base_name[:-4]
            else:
                default_name = f"{base_name}.unpacked"

        if not output_path:
            target = default_name
        elif output_path.endswith(('/', '\\')) or os.path.isdir(output_path):
            target = os.path.join(output_path, default_name)
        else:
            target = output_path

        if os.path.abspath(target) == os.path.abspath(input_pxc):
            target = f"{target}.unpacked"

        return target

    # --- FOLDER SUPPORT ---
    def pack_smart(self, input_path, output_path=None):
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input path not found: '{input_path}'")

        output_path = self.resolve_pack_output(input_path, output_path)
        norm_input = os.path.abspath(input_path)
        orig_name = os.path.basename(norm_input)

        if os.path.isdir(input_path):
            temp_tar = output_path + ".temp.tar"
            excluded = {os.path.abspath(temp_tar), os.path.abspath(output_path)}
            base_parent = os.path.dirname(norm_input)

            def _exclude_self(tarinfo):
                candidate = os.path.abspath(os.path.join(base_parent, tarinfo.name))
                return None if candidate in excluded else tarinfo

            print(f"Archiving folder '{input_path}'...")
            try:
                with tarfile.open(temp_tar, "w") as tar:
                    tar.add(input_path, arcname=orig_name, filter=_exclude_self)
                print("Compressing archive...")
                self.compress_file(
                    temp_tar,
                    output_path,
                    archive_type=self.ARCHIVE_FOLDER,
                    orig_name=orig_name,
                )
            finally:
                if os.path.exists(temp_tar):
                    os.remove(temp_tar)
        else:
            print(f"Compressing file '{input_path}'...")
            self.compress_file(
                input_path,
                output_path,
                archive_type=self.ARCHIVE_FILE,
                orig_name=orig_name,
            )
        return output_path

    def unpack_smart(self, input_pxc, output_path=None):
        with open(input_pxc, 'rb') as fin:
            archive_type, orig_name = self._read_archive_header(fin)

        print("Decompressing PXC stream...")
        if archive_type == self.ARCHIVE_FOLDER:
            target_dir = output_path or "."
            if target_dir != ".":
                os.makedirs(target_dir, exist_ok=True)
            fd, temp_tar = tempfile.mkstemp(dir=target_dir, prefix=".pxc_unpack_", suffix=".tar")
            os.close(fd)
            try:
                self.decompress_file(input_pxc, temp_tar)
                if not tarfile.is_tarfile(temp_tar):
                    raise ValueError("Corrupted folder archive: expected valid tar stream.")
                print(f"Extracting folder to '{target_dir}'...")
                with tarfile.open(temp_tar, "r") as tar:
                    if hasattr(tarfile, "data_filter"):
                        tar.extractall(path=target_dir, filter="data")
                    else:
                        tar.extractall(path=target_dir)
                return target_dir
            finally:
                if os.path.exists(temp_tar):
                    os.remove(temp_tar)

        target_file = self.resolve_unpack_file_output(input_pxc, output_path, orig_name=orig_name)
        if output_path and output_path.endswith(('/', '\\')):
            os.makedirs(output_path, exist_ok=True)
        if os.path.isdir(target_file):
            raise IsADirectoryError(
                f"Cannot restore file '{target_file}': a directory with that name already exists."
            )

        target_parent = os.path.dirname(os.path.abspath(target_file)) or "."
        fd, temp_part = tempfile.mkstemp(dir=target_parent, prefix=".pxc_part_")
        os.close(fd)
        try:
            self.decompress_file(input_pxc, temp_part)
            os.replace(temp_part, target_file)
            return target_file
        finally:
            if os.path.exists(temp_part):
                os.remove(temp_part)

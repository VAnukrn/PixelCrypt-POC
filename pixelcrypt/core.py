# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import os
import shutil
import struct
import lzma
import math
import tarfile
import tempfile
import zlib
import numpy as np
from .filters import DataFilters
from .qoi import GrayQOI
from .mappings import HilbertMapper


class PixelCryptStream:
    MAGIC_V1 = b'PXC1.0.1'  # Legacy Version 1.0.1 (8 bytes, no metadata header)
    MAGIC = b'PXC1.0.2'     # Version 1.0.2 (8 bytes + [is_dir(1)][ext_len(1)][ext])
    CHUNK_SIZE = 1024 * 1024  # 1MB Chunks

    STRAT_PXC_LINEAR = 0
    STRAT_PXC_HILBERT = 1
    STRAT_LZMA = 2
    STRAT_RAW = 3

    @staticmethod
    def resolve_pack_output(input_path: str, output_path: str = None) -> str:
        """Resolve and validate the .pxc output path for packing a file or folder."""
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input path not found: '{input_path}'")

        norm_in = os.path.normpath(input_path)
        if output_path is None:
            if os.path.isdir(norm_in):
                base = os.path.basename(os.path.abspath(norm_in)) if norm_in in (".", "..") else norm_in
                return f"{base}.pxc"
            stem, _ = os.path.splitext(norm_in)
            return f"{stem}.pxc"

        _, out_ext = os.path.splitext(output_path)
        if out_ext == "":
            return f"{output_path}.pxc"
        if out_ext.lower() == ".pxc":
            return output_path
        raise ValueError(f"Unsupported file extension '{out_ext}' (expected '.pxc')")

    def get_archive_info(self, input_pxc: str):
        """Read archive magic version and metadata (is_dir, orig_ext) from a .pxc file."""
        if not os.path.isfile(input_pxc):
            raise FileNotFoundError(f"Input archive not found: '{input_pxc}'")

        with open(input_pxc, 'rb') as fin:
            magic = fin.read(len(self.MAGIC))
            if magic == self.MAGIC_V1:
                return magic, None, ""
            if magic == self.MAGIC:
                meta = fin.read(2)
                if len(meta) < 2:
                    raise ValueError("Corrupted PXC archive header.")
                is_dir = bool(meta[0])
                ext_len = meta[1]
                ext_bytes = fin.read(ext_len)
                if len(ext_bytes) < ext_len:
                    raise ValueError("Corrupted PXC archive extension metadata.")
                return magic, is_dir, ext_bytes.decode('utf-8')
            raise ValueError(f"Invalid File Format. Expected {self.MAGIC} or {self.MAGIC_V1}, got {magic}")

    def resolve_unpack_output(self, input_pxc: str, output_path: str = None):
        """Resolve the extraction target path using stored archive metadata."""
        magic, is_dir, orig_ext = self.get_archive_info(input_pxc)

        if output_path is None:
            in_stem, in_ext = os.path.splitext(input_pxc)
            base = in_stem if in_ext.lower() == ".pxc" else input_pxc
            resolved = base if is_dir else f"{base}{orig_ext}"
            if os.path.abspath(resolved) == os.path.abspath(input_pxc):
                raise ValueError(
                    "Cannot infer a distinct output name from input; please provide an output path."
                )
        else:
            norm_out = os.path.normpath(output_path)
            if is_dir:
                resolved = norm_out
            else:
                _, out_ext = os.path.splitext(norm_out)
                resolved = f"{norm_out}{orig_ext}" if (out_ext == "" and orig_ext) else norm_out

        return resolved, magic, is_dir, orig_ext

    @staticmethod
    def _calculate_entropy(data: bytes) -> float:
        if not data:
            return 0.0
        arr = np.frombuffer(data, dtype=np.uint8)
        counts = np.bincount(arr, minlength=256)
        nonzero = counts[counts > 0]
        probs = nonzero / arr.size
        return float(-np.sum(probs * np.log2(probs)))

    @staticmethod
    def _encode_pixel_candidate(raw_bytes: bytes, stride: int = 1, delta: bytes = None) -> bytes:
        """Apply stride-delta -> GrayQOI -> optional zlib entropy pass."""
        if delta is None:
            delta = DataFilters.delta_encode(raw_bytes, stride=stride)
        qoi_tokens = GrayQOI.encode(delta)
        compressed_tokens = zlib.compress(qoi_tokens, level=6)
        if len(compressed_tokens) < len(qoi_tokens):
            subflag = (stride & 0x0F) | 0x10
            return bytes((subflag,)) + compressed_tokens
        subflag = stride & 0x0F
        return bytes((subflag,)) + qoi_tokens

    @staticmethod
    def _decode_pixel_candidate(chunk_data: bytes, expected_size: int) -> bytes:
        """Reverse optional zlib entropy pass -> GrayQOI -> stride-delta."""
        subflag = chunk_data[0]
        stride = max(1, subflag & 0x0F)
        is_entropy_coded = bool(subflag & 0x10)
        tokens = zlib.decompress(chunk_data[1:]) if is_entropy_coded else chunk_data[1:]
        decoded = GrayQOI.decode(tokens, expected_size)
        return DataFilters.delta_decode(decoded, stride=stride)

    def compress_file(self, input_path, output_path, is_dir=False, orig_ext=None):
        if orig_ext is None:
            orig_ext = "" if is_dir else os.path.splitext(input_path)[1]
        ext_bytes = orig_ext.encode('utf-8')
        if len(ext_bytes) > 255:
            raise ValueError("Original file extension is too long (max 255 bytes).")

        with open(input_path, 'rb') as fin, open(output_path, 'wb') as fout:
            fout.write(self.MAGIC)
            fout.write(struct.pack('BB', 1 if is_dir else 0, len(ext_bytes)))
            fout.write(ext_bytes)

            while True:
                chunk = fin.read(self.CHUNK_SIZE)
                if not chunk: break

                orig_size = len(chunk)
                entropy = self._calculate_entropy(chunk)
                best_stride = DataFilters.choose_best_stride(chunk)
                linear_delta = DataFilters.delta_encode(chunk, stride=best_stride)

                if entropy > 7.85 and self._calculate_entropy(linear_delta) > 7.85:
                    best_data = chunk
                    flag = self.STRAT_RAW
                else:
                    # Candidate 1: PXC Linear (Stride-Delta + GrayQOI + optional entropy pass)
                    cand_linear = self._encode_pixel_candidate(chunk, stride=best_stride, delta=linear_delta)

                    # Candidate 2: PXC Hilbert (2D Hilbert curve BEFORE Delta + GrayQOI + optional entropy pass)
                    mapped = HilbertMapper.apply(chunk)
                    hilbert_stride = DataFilters.choose_best_stride(mapped)
                    cand_hilbert = self._encode_pixel_candidate(mapped, stride=hilbert_stride)

                    # Candidate 3: LZMA fallback
                    cand_lzma = lzma.compress(chunk, preset=1)

                    # Pick Winner (prefer grid/pixel strategies on ties)
                    best_data = chunk
                    flag = self.STRAT_RAW

                    if len(cand_lzma) < len(best_data):
                        best_data = cand_lzma
                        flag = self.STRAT_LZMA

                    if len(cand_linear) <= len(best_data):
                        best_data = cand_linear
                        flag = self.STRAT_PXC_LINEAR

                    if len(cand_hilbert) <= len(best_data):
                        best_data = cand_hilbert
                        flag = self.STRAT_PXC_HILBERT

                # Write Header: [Flag(1)] + [CompSize(4)] + [OrigSize(4)] + Data
                fout.write(struct.pack('B', flag))
                fout.write(struct.pack('<I', len(best_data)))
                fout.write(struct.pack('<I', orig_size))
                fout.write(best_data)

    def decompress_file(self, input_path, output_path):
        with open(input_path, 'rb') as fin, open(output_path, 'wb') as fout:
            magic = fin.read(len(self.MAGIC))
            if magic == self.MAGIC:
                meta = fin.read(2)
                if len(meta) < 2:
                    raise ValueError("Corrupted PXC archive header.")
                ext_len = meta[1]
                ext_bytes = fin.read(ext_len)
                if len(ext_bytes) < ext_len:
                    raise ValueError("Corrupted PXC archive extension metadata.")
            elif magic != self.MAGIC_V1:
                raise ValueError(f"Invalid File Format. Expected {self.MAGIC} or {self.MAGIC_V1}, got {magic}")

            while True:
                header = fin.read(9)
                if not header: break

                flag = header[0]
                comp_size = struct.unpack('<I', header[1:5])[0]
                orig_size = struct.unpack('<I', header[5:9])[0]
                chunk_data = fin.read(comp_size)

                if flag == self.STRAT_PXC_LINEAR:
                    output_chunk = self._decode_pixel_candidate(chunk_data, orig_size)

                elif flag == self.STRAT_PXC_HILBERT:
                    unfiltered = self._decode_pixel_candidate(chunk_data, orig_size)
                    output_chunk = HilbertMapper.undo(unfiltered, orig_size)

                elif flag == self.STRAT_LZMA:
                    output_chunk = lzma.decompress(chunk_data)

                elif flag == self.STRAT_RAW:
                    output_chunk = chunk_data

                fout.write(output_chunk)

    @staticmethod
    def _safe_extract_tar(tar_path: str, dest_dir: str):
        """Extract tar members safely while preventing path traversal."""
        abs_dest = os.path.abspath(dest_dir)
        with tarfile.open(tar_path, "r") as tar:
            for member in tar.getmembers():
                target_path = os.path.abspath(os.path.join(abs_dest, member.name))
                if os.path.commonpath([abs_dest, target_path]) != abs_dest:
                    raise ValueError(f"Unsafe path in archive: '{member.name}'")
            if hasattr(tarfile, "data_filter"):
                tar.extractall(path=abs_dest, filter="data")
            else:
                tar.extractall(path=abs_dest)

    # --- FOLDER SUPPORT ---
    def pack_smart(self, input_path, output_path=None) -> str:
        resolved_out = self.resolve_pack_output(input_path, output_path)
        parent = os.path.dirname(resolved_out)
        if parent:
            os.makedirs(parent, exist_ok=True)

        norm_in = os.path.normpath(input_path)
        if os.path.isdir(norm_in):
            fd, temp_tar = tempfile.mkstemp(suffix=".pxc.temp.tar")
            os.close(fd)
            try:
                print(f"Archiving folder '{norm_in}'...")
                with tarfile.open(temp_tar, "w") as tar:
                    tar.add(norm_in, arcname=".")
                print("Compressing archive...")
                self.compress_file(temp_tar, resolved_out, is_dir=True, orig_ext="")
            finally:
                if os.path.exists(temp_tar):
                    os.remove(temp_tar)
        else:
            orig_ext = os.path.splitext(norm_in)[1]
            print(f"Compressing file '{norm_in}'...")
            self.compress_file(norm_in, resolved_out, is_dir=False, orig_ext=orig_ext)

        return resolved_out

    def unpack_smart(self, input_pxc, output_path=None) -> str:
        resolved_out, magic, is_dir, _ = self.resolve_unpack_output(input_pxc, output_path)

        fd, temp_tar = tempfile.mkstemp(suffix=".pxc.temp.tar")
        os.close(fd)
        try:
            print("Decompressing PXC stream...")
            self.decompress_file(input_pxc, temp_tar)

            if magic == self.MAGIC_V1:
                is_dir = tarfile.is_tarfile(temp_tar)

            if is_dir:
                if os.path.isfile(resolved_out):
                    raise ValueError(f"Cannot extract folder onto existing file '{resolved_out}'.")
                print(f"Extracting folder to '{resolved_out}'...")
                os.makedirs(resolved_out, exist_ok=True)
                self._safe_extract_tar(temp_tar, resolved_out)
            else:
                if os.path.isdir(resolved_out):
                    raise ValueError(f"Cannot overwrite directory '{resolved_out}' with a file.")
                parent = os.path.dirname(resolved_out)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                shutil.move(temp_tar, resolved_out)
        finally:
            if os.path.exists(temp_tar):
                os.remove(temp_tar)

        return resolved_out
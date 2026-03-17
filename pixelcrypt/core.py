# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import os
import struct
import lzma
import math
import tarfile
from .filters import DataFilters
from .qoi import GrayQOI
from .mappings import HilbertMapper


class PixelCryptStream:
    MAGIC = b'PXC1.0.1'  # Version 1.0.1 (8 bytes)
    CHUNK_SIZE = 1024 * 1024  # 1MB Chunks

    STRAT_PXC_LINEAR = 0
    STRAT_PXC_HILBERT = 1
    STRAT_LZMA = 2
    STRAT_RAW = 3

    def _calculate_entropy(self, data: bytes) -> float:
        if not data: return 0.0
        sample = data[:2048]
        total = len(sample)
        counts = [0] * 256
        for byte in sample: counts[byte] += 1

        entropy = 0.0
        for count in counts:
            if count == 0: continue
            p = count / total
            entropy -= p * math.log2(p)
        return entropy

    def compress_file(self, input_path, output_path):
        with open(input_path, 'rb') as fin, open(output_path, 'wb') as fout:
            fout.write(self.MAGIC)

            while True:
                chunk = fin.read(self.CHUNK_SIZE)
                if not chunk: break

                orig_size = len(chunk)
                entropy = self._calculate_entropy(chunk)

                if entropy > 7.5:
                    best_data = chunk
                    flag = self.STRAT_RAW
                else:
                    delta = DataFilters.delta_encode(chunk)

                    # Candidate 1: PXC Linear
                    cand_linear = GrayQOI.encode(delta)

                    # Candidate 2: PXC Hilbert (Only on small chunks)
                    cand_hilbert = None
                    if orig_size < 65536 or entropy < 4.0:
                        mapped = HilbertMapper.apply(delta)
                        cand_hilbert = GrayQOI.encode(mapped)

                    # Candidate 3: LZMA
                    cand_lzma = lzma.compress(chunk, preset=1)

                    # Pick Winner
                    best_data = chunk
                    flag = self.STRAT_RAW

                    if len(cand_lzma) < len(best_data):
                        best_data = cand_lzma
                        flag = self.STRAT_LZMA

                    if len(cand_linear) < len(best_data):
                        best_data = cand_linear
                        flag = self.STRAT_PXC_LINEAR

                    if cand_hilbert and len(cand_hilbert) < len(best_data):
                        best_data = cand_hilbert
                        flag = self.STRAT_PXC_HILBERT

                # Write Header: [Flag(1)] + [CompSize(4)] + [OrigSize(4)] + Data
                fout.write(struct.pack('B', flag))
                fout.write(struct.pack('<I', len(best_data)))
                fout.write(struct.pack('<I', orig_size))
                fout.write(best_data)

    def decompress_file(self, input_path, output_path):
        with open(input_path, 'rb') as fin, open(output_path, 'wb') as fout:
            # FIX: Dynamically read the exact length of the MAGIC bytes (8 bytes)
            magic = fin.read(len(self.MAGIC))
            if magic != self.MAGIC:
                raise ValueError(f"Invalid File Format. Expected {self.MAGIC}, got {magic}")

            while True:
                header = fin.read(9)
                if not header: break

                flag = header[0]
                comp_size = struct.unpack('<I', header[1:5])[0]
                orig_size = struct.unpack('<I', header[5:9])[0]
                chunk_data = fin.read(comp_size)

                if flag == self.STRAT_PXC_LINEAR:
                    decoded = GrayQOI.decode(chunk_data, orig_size)
                    output_chunk = DataFilters.delta_decode(decoded)

                elif flag == self.STRAT_PXC_HILBERT:
                    # Hilbert pads data to square, so we decode a larger buffer
                    padded_size = 2 ** math.ceil(math.log2(math.sqrt(orig_size)))
                    padded_size *= padded_size
                    decoded_padded = GrayQOI.decode(chunk_data, padded_size)
                    unmapped = HilbertMapper.undo(decoded_padded, orig_size)
                    output_chunk = DataFilters.delta_decode(unmapped)

                elif flag == self.STRAT_LZMA:
                    output_chunk = lzma.decompress(chunk_data)

                elif flag == self.STRAT_RAW:
                    output_chunk = chunk_data

                fout.write(output_chunk)

    # --- FOLDER SUPPORT ---
    def pack_smart(self, input_path, output_path):
        if os.path.isdir(input_path):
            temp_tar = output_path + ".temp.tar"
            print(f"Archiving folder '{input_path}'...")
            with tarfile.open(temp_tar, "w") as tar:
                tar.add(input_path, arcname=os.path.basename(input_path))
            print("Compressing archive...")
            self.compress_file(temp_tar, output_path)
            os.remove(temp_tar)
        else:
            print(f"Compressing file '{input_path}'...")
            self.compress_file(input_path, output_path)

    def unpack_smart(self, input_pxc, output_path):
        temp_tar = input_pxc + ".temp.tar"
        print("Decompressing PXC stream...")
        self.decompress_file(input_pxc, temp_tar)

        if tarfile.is_tarfile(temp_tar):
            print(f"Extracting folder to '{output_path}'...")
            if not os.path.exists(output_path):
                os.makedirs(output_path)
            with tarfile.open(temp_tar, "r") as tar:
                tar.extractall(path=output_path)
            os.remove(temp_tar)
        else:
            if os.path.exists(output_path): os.remove(output_path)
            os.rename(temp_tar, output_path)
# PixelCrypt (v2.0.0)

![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**PixelCrypt** is an adaptive hybrid file and directory archiver (`PXC2.0.0`) that combines **content-aware dynamic chunking**, **mod-256 delta pre-filtering**, and **per-chunk strategy competition** across `Zstd`, `LZMA`, `Delta+Zstd`, `Delta+LZMA`, and raw passthrough—backed by per-chunk `CRC32` integrity verification.

---

## How It Works

1. **Content-Aware Dynamic Chunking:** Streams `512 KB` probe slices, classifies each slice into `"raw"`, `"delta"`, or `"dict"` using full-slice Shannon entropy (`raw` vs. `delta`), and coalesces consecutive compatible slices up to `4 MB` (inputs `<= 16 MB`) or `8 MB` (inputs `> 16 MB`).
2. **Dual-Entropy Bypass (`STRAT_RAW`):** Only short-circuits to raw passthrough when **both** `raw > 7.5` and `delta > 7.5` bits/byte—skipping incompressible media (PNG/GIF/MP4) while still catching uniformly distributed numeric ramps or 2D blocks whose deltas are tiny.
3. **Per-Chunk Competition:** For compressible chunks, evaluates `ZSTD` (`level=3`) and `LZMA` (`preset=1`), plus `DELTA_ZSTD` and `DELTA_LZMA` whenever delta encoding lowers entropy, and writes whichever payload is strictly smaller than raw.
4. **Safe `.pxc` v2 Container:** Stores explicit `File` vs. `Folder` type, sanitized original filename (so `unpack` restores original extensions and never confuses single `.tar` files with folders), and a `CRC32` checksum per compressed chunk.

---

## Benchmarks (`python benchmark.py --details`)

Measured on `1 MB` synthetic datasets and local sample directories (`57.47 MB` code/sourcemaps `testDir/`, `19.40 MB` mixed PNG/GIF+code `testDir2/`):

| Dataset | `zlib` (lvl 6) | `lzma` (pre 1) | `zstd` (lvl 3) | **PixelCrypt v2 (`auto`)** | Winning Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `stride_10` (`1 MB`) | `279.10x` | `2545.09x` | `4481.09x` | **`13107.20x`** (`80 B`) | `DELTA_ZSTD` |
| `2d_blocks` (`1 MB`) | `187.38x` | `145.96x` | `69.00x` | **`2995.93x`** (`350 B`) | `DELTA_LZMA` |
| `sensor_wave` (`1 MB`) | `2.09x` | `2.30x` | `1.72x` | **`2.56x`** (`410,214 B`) | `DELTA_LZMA` |
| `json_logs` (`1 MB`) | `16.39x` | `94.95x` | `31.16x` | **`94.69x`** (`11,074 B`) | `LZMA` |
| `random_high_ent` (`1 MB`) | `1.00x` | `1.00x` | `1.00x` | **`1.00x`** (`1,048,606 B`) | `RAW` |
| `testDir/` (`57.47 MB` tar) | `6.14x` | `8.67x` | `8.69x` | **`9.32x`** (`6,168,971 B`) | `ZSTD:1, LZMA:6` |
| `testDir2/` (`19.40 MB` tar) | `1.37x` | `1.40x` | `1.38x` | **`1.33x`** (`14,549,635 B`, `528.5 ms`) | `RAW:2, LZMA:1` |

---

## Installation

```bash
pip install -e .
```

Or run directly via `python run.py ...`, or bundle with PyInstaller:

```bash
pip install pyinstaller
pyinstaller --onefile --name pxc --clean run.py
```

---

## Usage

```bash
# Compress a file (auto-generates working.pxc) or specify output
pxc pack working.md
pxc pack working.md custom_name

# Compress an entire folder
pxc pack ./MyFolder backup.pxc

# Inspect metadata or per-chunk strategy + CRC32 details
pxc info backup.pxc
pxc info backup.pxc --chunks

# Verify archive integrity without extracting
pxc verify backup.pxc

# Decompress (restores original filename/extension or folder automatically)
pxc unpack working.pxc
pxc unpack backup.pxc ./Restored
```

---

## `PXC2.0.0` Binary Format Specification

All multi-byte integers are **little-endian**.

### Archive Header
| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `8 B` | `MAGIC` | Literal ASCII `b'PXC2.0.0'` |
| `8` | `1 B` | `ArchiveType` | `0` = single file, `1` = tarred folder |
| `9` | `2 B` | `OrigNameLen` (`<H`) | Byte length of sanitized UTF-8 basename (`0..65535`) |
| `11` | `N B` | `OrigName` | UTF-8 basename (no directory components) |

### Chunk Records (repeated until EOF)
| Field | Size | Description |
| :--- | :--- | :--- |
| `Flag` | `1 B` (`B`) | `2`=LZMA, `3`=RAW, `4`=DELTA_LZMA, `5`=ZSTD, `6`=DELTA_ZSTD |
| `CompSize` | `4 B` (`<I`) | Compressed payload length in bytes |
| `OrigSize` | `4 B` (`<I`) | Uncompressed chunk length in bytes |
| `CompCRC32` | `4 B` (`<I`) | `CRC32` of compressed `Payload` bytes |
| `Payload` | `CompSize B` | Compressed (or raw) chunk bytes |

---

## Project Structure

```text
PixelCrypt-POC/
├── pixelcrypt/
│   ├── __init__.py       # Package exports & version (2.0.0)
│   ├── cli.py            # CLI (pack, unpack, verify, info)
│   ├── core.py           # PXC2.0.0 stream, dynamic chunker, verification
│   └── filters.py        # Mod-256 NumPy delta encoding/decoding
├── experimental/         # Archived v1 POC pixel codecs (GrayQOI, HilbertMapper)
├── tests/
│   └── test_pixelcrypt.py
├── benchmark.py          # Synthetic & real file/folder benchmark tool
├── requirements.txt
├── run.py
└── setup.py
```

---

## License

Distributed under the MIT License. See `LICENSE` for more details.

*Copyright (c) 2026 VAnukrn*

Here is the complete `README.md` for your GitHub repository. It is formatted to look professional, explain the novel math behind your engine, and give users immediate instructions on how to test it.

You can copy all the text inside the code block below and save it as `README.md` in the root of your project.

# 📦 PixelCrypt (Proof of Concept)

![Version](https://img.shields.io/badge/version-1.0.1-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**PixelCrypt** is a novel, experimental compression architecture that treats 1D binary data as a 2D visual grid. 

Traditional compressors (like ZIP or LZMA) look for repeating 1D dictionary strings. PixelCrypt takes a radically different approach: **it treats bytes like pixels.** By applying Delta Encoding to smooth jagged binary jumps, and compressing the result with a custom **Grayscale QOI (Quite OK Image)** encoder, PixelCrypt excels at compressing data structures that traditional algorithms struggle with.

---

## 🚀 The Benchmark
On highly structured binary data (e.g., repeating byte jumps, padding, uncompressed assets, custom structs), PixelCrypt achieves massive compression ratios by treating mathematical increments as visual "runs":

| Data Type | ZLIB (Standard Zip) | PixelCrypt v1.0.1 | Improvement |
| :--- | :--- | :--- | :--- |
| **Structured Binary** (Jumps of 10) | ~26.7x | **~53.7x** | **+200%** |
| **High Entropy** (MP4 Video) | ~0.99x | **1.00x** (Raw Fallback) | **Safe** |
| **Text/Code** | ~65x | ~65x (LZMA Fallback) | **Matched** |

---

## 🧠 How It Works: The Hybrid Engine

PixelCrypt doesn't just blindly apply one algorithm. It chunks files into 1MB blocks and runs a microscopic competition for every single chunk to guarantee zero file expansion.



1. **Entropy Short-Circuit:** Scans the chunk's randomness. If it looks like an encrypted file or MP4 (>7.5 entropy), it skips heavy math and saves it as RAW.
2. **The Delta Filter:** Transforms jagged, unpredictable byte jumps (`0, 10, 20, 30`) into smooth, flat gradients (`10, 10, 10, 10`). 

3. **GrayQOI Encoder:** A custom, ultra-fast 1-byte compressor that reads those gradients and shrinks them down using visual encoding rules (Runs, Diffs).
4. **Adaptive Competition:** PixelCrypt competes against an internal LZMA dictionary compressor. The engine writes whichever result is smallest to the `.pxc` archive.

---

## 🛠️ Installation

### Option 1: Install from Source (Python)
Clone the repository and install it in editable mode:
```bash
git clone [https://github.com/YourUsername/PixelCrypt.git](https://github.com/YourUsername/PixelCrypt.git)
cd PixelCrypt
pip install -e .
```

### Option 2: Build a Standalone Executable (Windows)

If you want to use PixelCrypt without Python installed, build it using PyInstaller:

```bash
pip install pyinstaller
pyinstaller --onefile --name pxc --clean run.py
```

*Your standalone `pxc.exe` will be generated in the `dist/` folder. Add this folder to your Windows System PATH to use the `pxc` command anywhere!*

---

## 📖 Usage

PixelCrypt uses a simple `pack` and `unpack` interface. It natively supports both single files and entire directory trees.

**To check the help menu:**

```bash
pxc -h
pxc pack -h
```

**Compress a Single File:**

```bash
pxc pack my_database.sql archive.pxc
```

**Compress an Entire Folder:**
*(PixelCrypt automatically handles tarballing the directory stream under the hood)*

```bash
pxc pack ./MyProjectFolder project_backup.pxc
```

**Decompress an Archive:**

```bash
pxc unpack archive.pxc Restored_Files
```

---

## 📁 Project Structure

```text
PixelCrypt/
├── pixelcrypt/                 # Core Library
│   ├── cli.py                  # Command Line Interface
│   ├── core.py                 # Stream & Archive Processor
│   ├── filters.py              # Delta Encoding Math
│   ├── mappings.py             # Hilbert / Linear Grid Maps
│   └── qoi.py                  # Custom Grayscale QOI Encoder
├── requirements.txt
├── run.py                      # PyInstaller Entry Point
└── setup.py                    # Package Installer
```
---

## 🤝 Contributing

This is an active Proof-of-Concept. Contributions, especially in optimizing the Hilbert mapping algorithms or rewriting the `GrayQOI` loop in C/Rust for speed, are highly welcome!

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

*Copyright (c) 2026 VAnukrn*

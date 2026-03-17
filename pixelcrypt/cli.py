# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import argparse
import time
import os
from .core import PixelCryptStream


def main():
    parser = argparse.ArgumentParser(description="PixelCrypt v1.0.1 - Engine")
    subparsers = parser.add_subparsers(dest='command', required=True)

    c_parser = subparsers.add_parser('pack', help='Compress a file or folder')
    c_parser.add_argument('input', help='Input path (file or folder)')
    c_parser.add_argument('output', help='Output .pxc file path')

    d_parser = subparsers.add_parser('unpack', help='Decompress a file or folder')
    d_parser.add_argument('input', help='Input .pxc file path')
    d_parser.add_argument('output', help='Output extraction path')

    args = parser.parse_args()
    stream = PixelCryptStream()
    start = time.time()

    if args.command == 'pack':
        orig_size = 0
        if os.path.isdir(args.input):
            orig_size = sum(
                os.path.getsize(os.path.join(dirpath, filename)) for dirpath, _, filenames in os.walk(args.input) for
                filename in filenames)
        else:
            orig_size = os.path.getsize(args.input)

        stream.pack_smart(args.input, args.output)
        new_size = os.path.getsize(args.output)

        print(f"Done! Created '{args.output}'")
        if orig_size > 0:
            print(f"Original:   {orig_size / 1024 / 1024:.2f} MB")
            print(f"Compressed: {new_size / 1024 / 1024:.2f} MB")
            print(f"Ratio:      {orig_size / new_size:.2f}x")

    elif args.command == 'unpack':
        stream.unpack_smart(args.input, args.output)
        print("Done! Restored successfully.")

    print(f"Time: {time.time() - start:.3f}s")


if __name__ == "__main__":
    main()
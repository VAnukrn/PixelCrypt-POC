# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import argparse
import os
import sys
import time
from .core import PixelCryptStream


def main():
    parser = argparse.ArgumentParser(description="PixelCrypt v1.0.2 - Engine")
    subparsers = parser.add_subparsers(dest='command', required=True)

    c_parser = subparsers.add_parser('pack', help='Compress a file or folder')
    c_parser.add_argument('input', help='Input path (file or folder)')
    c_parser.add_argument('output', nargs='?', default=None, help='Optional output .pxc file path')

    d_parser = subparsers.add_parser('unpack', help='Decompress a file or folder')
    d_parser.add_argument('input', help='Input .pxc file path')
    d_parser.add_argument('output', nargs='?', default=None, help='Optional output extraction path')

    args = parser.parse_args()
    stream = PixelCryptStream()
    start = time.time()

    try:
        if args.command == 'pack':
            resolved_out = stream.resolve_pack_output(args.input, args.output)
            if os.path.isdir(args.input):
                orig_size = sum(
                    os.path.getsize(os.path.join(dirpath, filename))
                    for dirpath, _, filenames in os.walk(args.input)
                    for filename in filenames
                )
            else:
                orig_size = os.path.getsize(args.input)

            stream.pack_smart(args.input, resolved_out)
            new_size = os.path.getsize(resolved_out)

            print(f"Done! Created '{resolved_out}'")
            if orig_size > 0 and new_size > 0:
                print(f"Original:   {orig_size / 1024 / 1024:.2f} MB")
                print(f"Compressed: {new_size / 1024 / 1024:.2f} MB")
                print(f"Ratio:      {orig_size / new_size:.2f}x")

        elif args.command == 'unpack':
            resolved_out = stream.unpack_smart(args.input, args.output)
            print(f"Done! Restored to '{resolved_out}'.")

    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Time: {time.time() - start:.3f}s")


if __name__ == "__main__":
    main()
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 VAnukrn

import argparse
from collections import Counter
import os
import sys
import time
from .core import PixelCryptStream


def main():
    parser = argparse.ArgumentParser(description="PixelCrypt v2.0.0 - Engine")
    subparsers = parser.add_subparsers(dest='command', required=True)

    c_parser = subparsers.add_parser('pack', help='Compress a file or folder')
    c_parser.add_argument('input', help='Input path (file or folder)')
    c_parser.add_argument('output', nargs='?', default=None, help='Output .pxc file path (optional)')

    d_parser = subparsers.add_parser('unpack', help='Decompress a file or folder')
    d_parser.add_argument('input', help='Input .pxc file path')
    d_parser.add_argument('output', nargs='?', default=None, help='Output extraction path (optional)')

    v_parser = subparsers.add_parser('verify', help='Verify archive headers and chunk CRC32 checksums')
    v_parser.add_argument('input', help='Input .pxc file path')

    i_parser = subparsers.add_parser('info', help='Inspect archive metadata and chunk summary')
    i_parser.add_argument('input', help='Input .pxc file path')
    i_parser.add_argument('--chunks', action='store_true', help='Print per-chunk strategy and CRC32 details')

    args = parser.parse_args()
    stream = PixelCryptStream()
    start = time.time()

    if args.command == 'pack':
        try:
            if not os.path.exists(args.input):
                raise FileNotFoundError(f"Input path not found: '{args.input}'")
            if os.path.isdir(args.input):
                orig_size = sum(
                    os.path.getsize(os.path.join(dirpath, filename))
                    for dirpath, _, filenames in os.walk(args.input)
                    for filename in filenames
                )
            else:
                orig_size = os.path.getsize(args.input)

            output_path = stream.pack_smart(args.input, args.output)
            new_size = os.path.getsize(output_path)
        except (ValueError, OSError) as exc:
            print(f"Pack FAILED for '{args.input}': {exc}", file=sys.stderr)
            sys.exit(1)

        print(f"Done! Created '{output_path}'")
        if orig_size > 0:
            print(f"Original:   {orig_size / 1024 / 1024:.2f} MB")
            print(f"Compressed: {new_size / 1024 / 1024:.2f} MB")
            print(f"Ratio:      {orig_size / new_size:.2f}x")

    elif args.command == 'unpack':
        try:
            restored_path = stream.unpack_smart(args.input, args.output)
        except (ValueError, OSError) as exc:
            print(f"Unpack FAILED for '{args.input}': {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"Done! Restored '{restored_path}' successfully.")

    elif args.command == 'verify':
        try:
            summary = PixelCryptStream.verify_archive(args.input)
        except (ValueError, OSError) as exc:
            print(f"Verification FAILED for '{args.input}': {exc}", file=sys.stderr)
            sys.exit(1)

        type_name = PixelCryptStream.ARCHIVE_TYPE_NAMES.get(summary['archive_type'], 'Unknown')
        print(
            f"OK! Verified '{args.input}' "
            f"[{summary['version']} | {type_name} | {summary['orig_name'] or '(none)'} | "
            f"{summary['chunk_count']} chunk(s), {summary['total_orig_size']:,} B original, CRC32 valid]"
        )

    elif args.command == 'info':
        try:
            info = PixelCryptStream.inspect_archive(args.input)
        except (ValueError, OSError) as exc:
            print(f"Inspect FAILED for '{args.input}': {exc}", file=sys.stderr)
            sys.exit(1)

        chunks = info['chunks']
        total_orig = sum(c[2] for c in chunks)
        total_comp = sum(c[1] for c in chunks)
        counts = Counter(PixelCryptStream.STRAT_NAMES.get(c[0], str(c[0])) for c in chunks)
        strat_str = ", ".join(f"{k}:{v}" for k, v in counts.items()) or "none"
        type_name = PixelCryptStream.ARCHIVE_TYPE_NAMES.get(info['archive_type'], 'Unknown')
        ratio = (total_orig / info['file_size']) if info['file_size'] > 0 and total_orig > 0 else 0.0

        print(f"Archive:       {args.input}")
        print(f"Version:       {info['version']}")
        print(f"Type:          {type_name}")
        print(f"Original Name: {info['orig_name'] or '(none)'}")
        print(f"Chunks:        {len(chunks)}")
        print(f"Original Size: {total_orig:,} B")
        print(f"Payload Size:  {total_comp:,} B (File: {info['file_size']:,} B)")
        print(f"Ratio:         {ratio:.2f}x")
        print(f"Strategies:    {strat_str}")

        if args.chunks and chunks:
            print("Chunk Details:")
            for idx, (flag, comp_sz, orig_sz, crc32) in enumerate(chunks):
                sname = PixelCryptStream.STRAT_NAMES.get(flag, f"UNKNOWN({flag})")
                print(f"  #{idx:<4} {sname:<12} orig={orig_sz:>10,} B  comp={comp_sz:>10,} B  crc32=0x{crc32:08X}")

    print(f"Time: {time.time() - start:.3f}s")


if __name__ == "__main__":
    main()

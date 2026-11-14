#!/usr/bin/env python3
"""
AOT Weight Compiler for Qwen 2.5 32B (FP16 & Quantized)
Supports multi-shard GGUF files and generates a 16 KB page-aligned binary for zero-copy Metal binding.
"""

import os
import glob
import struct
import argparse
from gguf import GGUFReader

PAGE_SIZE_BYTES = 16384

def align_offset(offset: int, alignment: int = PAGE_SIZE_BYTES) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)

def main():
    parser = argparse.ArgumentParser(description="Convert multi-shard GGUF to 16 KB page-aligned AOT binary.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Path(s) or glob pattern to GGUF shard(s)")
    parser.add_argument("--output", required=True, help="Path to output AOT weights binary")
    args = parser.parse_args()

    # Expand glob patterns if shell did not already expand them
    input_files = []
    for pattern in args.inputs:
        matched = glob.glob(pattern)
        if matched:
            input_files.extend(matched)
        else:
            input_files.append(pattern)
    input_files = sorted(list(set(input_files)))

    if not input_files:
        raise FileNotFoundError("No GGUF input files found.")

    print(f"Discovered {len(input_files)} GGUF shard(s). Indexing tensors...")
    
    # Map tensor name -> (shard_filepath, tensor_object)
    shard_tensors = []
    for filepath in input_files:
        print(f"  Reading metadata from: {os.path.basename(filepath)}")
        reader = GGUFReader(filepath)
        for t in reader.tensors:
            shard_tensors.append((filepath, t))

    print(f"Total unique tensors discovered: {len(shard_tensors)}")

    HEADER_SIZE = 32
    TENSOR_ENTRY_SIZE = 64
    
    metadata_size = HEADER_SIZE + (len(shard_tensors) * TENSOR_ENTRY_SIZE)
    current_offset = align_offset(metadata_size, PAGE_SIZE_BYTES)
    
    layout = []
    for filepath, tensor in shard_tensors:
        size_bytes = tensor.n_bytes
        layout.append({
            "name": tensor.name,
            "shape": tensor.shape,
            "ggml_type": tensor.tensor_type,
            "offset": current_offset,
            "size": size_bytes,
            "filepath": filepath,
            "data_offset": tensor.data_offset
        })
        current_offset = align_offset(current_offset + size_bytes, PAGE_SIZE_BYTES)

    total_aligned_size = current_offset
    print(f"Target AOT binary size: {total_aligned_size / (1024**3):.2f} GB")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    
    with open(args.output, "wb") as f_out:
        # 1. Write Header (32 bytes)
        header = struct.pack("<4sIIIQQ", b"AOTW", 1, len(shard_tensors), 0, total_aligned_size, 0)
        f_out.write(header)
        
        # 2. Write Metadata Entries (64 bytes each)
        for t in layout:
            name_bytes = t["name"].encode("utf-8")[:39].ljust(40, b"\0")
            entry = struct.pack("<40sIIQQ", name_bytes, t["ggml_type"], len(t["shape"]), t["offset"], t["size"])
            f_out.write(entry)
            
        # 3. Stream Tensor Payloads with 16 KB Alignment
        print("Streaming tensor payloads into aligned memory layout...")
        current_shard_fp = None
        current_shard_name = None

        for idx, t in enumerate(layout):
            if current_shard_name != t["filepath"]:
                if current_shard_fp:
                    current_shard_fp.close()
                current_shard_name = t["filepath"]
                current_shard_fp = open(current_shard_name, "rb")

            current_shard_fp.seek(t["data_offset"])
            data = current_shard_fp.read(t["size"])
            if len(data) != t["size"]:
                raise IOError(
                    f"Short read for tensor {t['name']} in {t['filepath']}: "
                    f"expected {t['size']} bytes, got {len(data)}."
                )
            
            # Align before writing tensor
            current_pos = f_out.tell()
            pad_len = t["offset"] - current_pos
            if pad_len > 0:
                f_out.write(b"\0" * pad_len)
                
            f_out.write(data)
            
            if (idx + 1) % 50 == 0 or idx == len(layout) - 1:
                print(f"  Processed {idx + 1}/{len(layout)} tensors...")

        if current_shard_fp:
            current_shard_fp.close()

        # Final file alignment padding
        final_pos = f_out.tell()
        trailing_pad = total_aligned_size - final_pos
        if trailing_pad > 0:
            f_out.write(b"\0" * trailing_pad)

    print(f"Export completed: {args.output}")

if __name__ == "__main__":
    main()

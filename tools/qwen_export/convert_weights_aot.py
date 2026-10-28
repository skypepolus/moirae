#!/usr/bin/env python3
"""
AOT Weight Compiler for Qwen 2.5 32B
Converts a GGUF file into a 16 KB page-aligned binary for zero-copy Metal binding.
"""

import os
import struct
import argparse
from gguf import GGUFReader

PAGE_SIZE_BYTES = 16384

def align_offset(offset: int, alignment: int = PAGE_SIZE_BYTES) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)

def main():
    parser = argparse.ArgumentParser(description="Convert GGUF to 16KB AOT aligned binary.")
    parser.add_argument("--input", required=True, help="Path to input GGUF file")
    parser.add_argument("--output", required=True, help="Path to output AOT weights binary")
    args = parser.parse_args()

    print(f"Loading GGUF: {args.input}...")
    reader = GGUFReader(args.input)
    
    tensors = reader.tensors
    print(f"Found {len(tensors)} tensors. Calculating aligned layout...")

    # AOT Weight Header (32 bytes per tensor metadata)
    # Magic(4), Version(4), NumTensors(4), Padding(4), TotalSize(8), Reserved(8) = 32 bytes
    HEADER_SIZE = 32
    TENSOR_ENTRY_SIZE = 64 # Fixed size string + layout info
    
    metadata_size = HEADER_SIZE + (len(tensors) * TENSOR_ENTRY_SIZE)
    current_offset = align_offset(metadata_size, PAGE_SIZE_BYTES)
    
    layout = []
    
    for tensor in tensors:
        size_bytes = tensor.n_bytes
        layout.append({
            "name": tensor.name,
            "shape": tensor.shape,
            "ggml_type": tensor.tensor_type,
            "offset": current_offset,
            "size": size_bytes
        })
        current_offset = align_offset(current_offset + size_bytes, PAGE_SIZE_BYTES)

    total_aligned_size = current_offset
    print(f"Target AOT binary size: {total_aligned_size / (1024**3):.2f} GB")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    with open(args.output, 'wb') as f_out:
        # 1. Write Header
        header = struct.pack("<4sIIIQQ", 
            b"AOTW", 1, len(tensors), 0, total_aligned_size, 0)
        f_out.write(header)
        
        # 2. Write Tensor Metadata
        for t in layout:
            name_bytes = t["name"].encode('utf-8')[:39].ljust(40, b'\0')
            entry = struct.pack("<40sIIQQ", 
                name_bytes,
                t["ggml_type"],
                len(t["shape"]),
                t["offset"],
                t["size"]
            )
            f_out.write(entry)
            
        # 3. Stream Tensor Data with Padding
        print("Streaming tensor data with 16 KB alignment...")
        with open(args.input, 'rb') as f_in:
            for t, orig_tensor in zip(layout, tensors):
                f_in.seek(orig_tensor.data_offset)
                data = f_in.read(t["size"])
                
                # Write padding up to the aligned offset
                current_file_pos = f_out.tell()
                pad_len = t["offset"] - current_file_pos
                if pad_len > 0:
                    f_out.write(b'\0' * pad_len)
                    
                f_out.write(data)

            # Pad trailing bytes to ensure total file size is a multiple of 16 KB
            final_pos = f_out.tell()
            trailing_pad = total_aligned_size - final_pos
            if trailing_pad > 0:
                f_out.write(b'\0' * trailing_pad)

    print(f"Successfully exported memory-mapped weights to {args.output}")

if __name__ == "__main__":
    main()

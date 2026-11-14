#!/usr/bin/env python3
"""
AOT Vocabulary Generator for Qwen 2.5 32B
Converts a Hugging Face tokenizer.json into a 16 KB page-aligned zero-allocation binary.
"""

import os
import json
import struct
import argparse
import sys
from typing import Dict, List, Tuple

PAGE_SIZE_BYTES = 16384

def get_byte_decoder():
    """Reverses the HuggingFace byte-level BPE character mapping."""
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): bytes([b]) for b, c in zip(bs, cs)}

class TrieNode:
    def __init__(self):
        self.children: Dict[int, 'TrieNode'] = {}
        self.token_id: int = -1
        self.offset: int = 0

def align_offset(offset: int, alignment: int = PAGE_SIZE_BYTES) -> int:
    """Align memory offset to the specified boundary."""
    return (offset + alignment - 1) & ~(alignment - 1)

def build_trie(vocab: Dict[bytes, int]) -> TrieNode:
    """Build a standard Radix/Prefix Trie from the vocabulary bytes."""
    root = TrieNode()
    for token_bytes, token_id in vocab.items():
        node = root
        for byte in token_bytes:
            if byte not in node.children:
                node.children[byte] = TrieNode()
            node = node.children[byte]
        node.token_id = token_id
    return root

def flatten_trie(root: TrieNode) -> bytes:
    """
    Flattens the Radix Trie into a contiguous bytearray for zero-copy C execution.
    Uses BFS to maximize spatial locality for sibling nodes.
    """
    # 1. Collect all nodes in BFS order to assign array indices
    nodes = []
    queue = [root]
    for node in queue:
        nodes.append(node)
        # Sort children by byte value to allow binary search in the C backend
        sorted_children = sorted(node.children.items(), key=lambda x: x[0])
        for _, child in sorted_children:
            queue.append(child)

    # 2. Calculate Memory Layout Offsets
    NODE_SIZE = 12
    EDGE_SIZE = 8 
    
    # The edges pool starts immediately after the contiguous nodes array
    current_edge_offset = len(nodes) * NODE_SIZE
    
    # Annotate nodes with their physical byte offsets
    for i, node in enumerate(nodes):
        node.byte_offset = i * NODE_SIZE
        node.num_children = len(node.children)
        
        if node.num_children > 0:
            node.children_offset = current_edge_offset
            current_edge_offset += node.num_children * EDGE_SIZE
        else:
            node.children_offset = 0

    # 3. Serialize Data to Bytes
    trie_bytes = bytearray()

    # Phase A: Write Node Array
    for node in nodes:
        # pack: <i (int32 token_id), <H (uint16 num_children), <H (padding), <I (uint32 children_offset)
        trie_bytes.extend(
            struct.pack("<iHHI", node.token_id, node.num_children, 0, node.children_offset)
        )

    # Phase B: Write Edges Pool
    for node in nodes:
        if node.num_children > 0:
            sorted_edges = sorted(node.children.items(), key=lambda x: x[0])
            for edge_byte, child_node in sorted_edges:
                # pack: <B (uint8 transition byte), 3s (3 bytes alignment padding), <I (uint32 target node offset)
                trie_bytes.extend(
                    struct.pack("<B3sI", edge_byte, b'\0\0\0', child_node.byte_offset)
                )

    return bytes(trie_bytes)

def main():
    parser = argparse.ArgumentParser(description="Convert tokenizer.json to 16KB AOT binary.")
    parser.add_argument("--input", required=True, help="Path to input tokenizer.json")
    parser.add_argument("--output", required=True, help="Path to output qwen_vocab_aot.bin")
    args = parser.parse_args()

    print(f"Loading {args.input}...")
    with open(args.input, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)

    raw_vocab = tokenizer_data.get("model", {}).get("vocab", {})
    if not raw_vocab:
        print("Error: Could not find 'model.vocab' in tokenizer.json")
        sys.exit(1)

    # Ingest special tokens from added_tokens (e.g., <|im_end|>, <|endoftext|>)
    added_tokens = tokenizer_data.get("added_tokens", [])
    for item in added_tokens:
        tok_content = item.get("content")
        tok_id = item.get("id")
        if tok_content is not None and tok_id is not None:
            raw_vocab[tok_content] = tok_id

    print(f"Loaded {len(raw_vocab)} total tokens (including special tokens). Processing byte mappings...")
    
    # Convert string tokens to raw bytes (Qwen uses BPE byte fallback)
    # Note: Proper Qwen decoding requires handling the specific BPE byte mapping.
    decoder = get_byte_decoder()
    vocab_bytes = {}
    for k, v in raw_vocab.items():
        try:
            # Convert HuggingFace mapped characters back to true raw bytes
            decoded_bytes = b''.join(decoder[c] for c in k)
            vocab_bytes[decoded_bytes] = v
        except KeyError:
            # Fallback for standard unicode if present
            vocab_bytes[k.encode('utf-8')] = v
    vocab_size = len(vocab_bytes)
    token_ids = sorted(vocab_bytes.values())
    if token_ids != list(range(vocab_size)):
        raise ValueError("Token IDs must be unique and contiguous from zero.")

    # 1. Generate String Pool & Offset Table
    # Sort by ID to ensure sequential array mapping
    sorted_vocab = sorted(vocab_bytes.items(), key=lambda x: x[1])
    
    string_pool = bytearray()
    offset_table = []
    
    for token_bytes, token_id in sorted_vocab:
        offset_table.append(len(string_pool))
        string_pool.extend(token_bytes)
        string_pool.append(0) # Null terminator for C-strings

    offset_table_bytes = struct.pack(f"<{vocab_size}I", *offset_table)

    # 2. Build and Flatten Radix Trie
    print("Building Array-Backed Radix Trie...")
    root = build_trie(vocab_bytes)
    trie_bytes = flatten_trie(root)

    # 3. Calculate Layout & Alignment
    # Header: Magic(4), Version(4), VocabSize(4), StringPoolSize(8),
    #         OffsetTableOff(8), StringPoolOff(8), TrieOff(8), TotalSize(8) = 52 bytes
    HEADER_SIZE = 64
    
    off_offset_table = HEADER_SIZE
    off_string_pool = align_offset(off_offset_table + len(offset_table_bytes), 256)
    off_trie = align_offset(off_string_pool + len(string_pool), 256)
    
    total_unaligned_size = off_trie + len(trie_bytes)
    total_aligned_size = align_offset(total_unaligned_size, PAGE_SIZE_BYTES)
    
    # 4. Write Header
    header = struct.pack("<4sIIQQQQQ",
        b"AOTV",                  # Magic
        1,                        # Version
        vocab_size,               # Vocab Size
        len(string_pool),         # String Pool Size
        off_offset_table,
        off_string_pool,
        off_trie,
        total_aligned_size
    )
    header = header.ljust(HEADER_SIZE, b'\0')

    # 5. Assemble and Pad Binary
    print(f"Assembling binary (Target size: {total_aligned_size} bytes)...")
    out_binary = bytearray(total_aligned_size)
    
    # Write segments
    out_binary[0:HEADER_SIZE] = header
    out_binary[off_offset_table:off_offset_table+len(offset_table_bytes)] = offset_table_bytes
    out_binary[off_string_pool:off_string_pool+len(string_pool)] = string_pool
    out_binary[off_trie:off_trie+len(trie_bytes)] = trie_bytes

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'wb') as f:
        f.write(out_binary)

    print(f"Successfully exported 16 KB page-aligned binary to {args.output}")
    print(f"File size: {len(out_binary) / (1024*1024):.2f} MB")

if __name__ == "__main__":
    main()

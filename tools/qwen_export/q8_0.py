"""GGML Q8_0 block quantization, shared by the Safetensors converters.

A tensor is split into blocks of 32 consecutive values. Each block is stored
as an FP16 scale d followed by 32 signed bytes q, with value = d * q, where
d = max|x| / 127 and q = round(x / d) (rounding halves away from zero), as in
llama.cpp's reference quantizer.
"""

import numpy as np

BLOCK_VALUES = 32
BLOCK_BYTES = 34
GGML_TYPE_Q8_0 = 8
_BLOCK = np.dtype([("d", "<f2"), ("q", "i1", BLOCK_VALUES)])
assert _BLOCK.itemsize == BLOCK_BYTES


def quantized_bytes(elements):
    if elements % BLOCK_VALUES:
        raise ValueError("Q8_0 needs a multiple of 32 values")
    return elements // BLOCK_VALUES * BLOCK_BYTES


def quantize(values):
    """Float32 values (a multiple of 32) -> Q8_0 block array."""
    x = np.asarray(values, dtype=np.float32).reshape(-1, BLOCK_VALUES)
    d = np.abs(x).max(axis=1) / np.float32(127.0)
    inverse = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=d > 0)
    scaled = x * inverse[:, None]
    blocks = np.zeros(len(x), dtype=_BLOCK)
    blocks["d"] = d
    blocks["q"] = np.trunc(scaled + np.copysign(np.float32(0.5), scaled))
    return blocks


def dequantize(blocks):
    """Q8_0 block array (or its bytes) -> float32 values."""
    blocks = np.frombuffer(blocks, dtype=_BLOCK) if isinstance(blocks, (bytes, bytearray)) else blocks
    return (blocks["d"].astype(np.float32)[:, None] * blocks["q"].astype(np.float32)).reshape(-1)

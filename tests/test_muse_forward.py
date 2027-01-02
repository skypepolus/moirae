"""Muse's Metal forward pass matches a small NumPy Spark/Gemma reference."""

import struct
import subprocess
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "build/muse_tiny/fp16/test_muse_forward"

LAYERS = 4
HIDDEN = 64
MLP = 128
VOCAB = 128
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 32
Q_WIDTH = HEADS * HEAD_DIM
KV_WIDTH = KV_HEADS * HEAD_DIM
WINDOW = 3
RMS_EPS = 1e-5
POST_EPS = 1e-8
ROPE_THETA = 500000.0
OUTPUT_MULTIPLIER = 0.19611613513818404
LOGIT_CAP = 20.0
PAGE = 16384


def half(values):
    return np.asarray(values, dtype="<f2")


def float32(values):
    return np.asarray(values, dtype="<f4").astype("<f4", copy=True)


def align(value):
    return (value + PAGE - 1) & ~(PAGE - 1)


def rms_norm(values, weight, eps):
    source = float32(values)
    scale = np.float32(1.0) / np.sqrt(
        np.mean(source * source, axis=-1, keepdims=True) + np.float32(eps))
    return half(source * scale * float32(weight))


def linear(values, weight):
    return half(
        np.einsum("...k,nk->...n", float32(values), float32(weight)))


def silu(values):
    values = float32(values)
    return half(values / (np.float32(1.0) + np.exp(-values)))


def reference(tokens, weights):
    hidden = half(weights["token_embd.weight"][tokens])
    hidden = half(
        float32(hidden) /
        np.sqrt(np.mean(float32(hidden) ** 2, axis=-1, keepdims=True) +
                np.float32(RMS_EPS)))
    cache = [{"k": [], "v": []} for _ in range(LAYERS)]
    count = len(tokens)
    for layer in range(LAYERS):
        prefix = f"blk.{layer}."
        normalized = rms_norm(
            hidden, weights[prefix + "attn_norm.weight"], RMS_EPS)
        q = linear(normalized, weights[prefix + "attn_q.weight"])
        gate = linear(normalized, weights[prefix + "attn_gate.weight"])
        key = linear(normalized, weights[prefix + "attn_k.weight"])
        value = linear(normalized, weights[prefix + "attn_v.weight"])
        q = q.reshape(count, HEADS, HEAD_DIM)
        gate = gate.reshape(count, HEADS, HEAD_DIM)
        key = key.reshape(count, KV_HEADS, HEAD_DIM)
        value = value.reshape(count, KV_HEADS, HEAD_DIM)

        q_scale = rms_norm(
            q, weights[prefix + "attn_q_norm.weight"], RMS_EPS)
        key_scale = rms_norm(
            key, weights[prefix + "attn_k_norm.weight"], RMS_EPS)
        if layer % 4 != 3:
            for token in range(count):
                angle = np.float32(token) / (
                    np.float32(ROPE_THETA) **
                    (np.arange(0, HEAD_DIM, 2, dtype=np.float32) /
                     np.float32(HEAD_DIM)))
                cosine = np.cos(angle)
                sine = np.sin(angle)
                for head in range(HEADS):
                    left = float32(q_scale[token, head, :HEAD_DIM // 2])
                    right = float32(
                        q_scale[token, head, HEAD_DIM // 2:])
                    q_scale[token, head, :HEAD_DIM // 2] = half(
                        left * cosine - right * sine)
                    q_scale[token, head, HEAD_DIM // 2:] = half(
                        right * cosine + left * sine)
                for head in range(KV_HEADS):
                    left = float32(
                        key_scale[token, head, :HEAD_DIM // 2])
                    right = float32(
                        key_scale[token, head, HEAD_DIM // 2:])
                    key_scale[token, head, :HEAD_DIM // 2] = half(
                        left * cosine - right * sine)
                    key_scale[token, head, HEAD_DIM // 2:] = half(
                        right * cosine + left * sine)
        cache[layer]["k"].extend(key_scale)
        cache[layer]["v"].extend(value)

        attention = np.empty((count, HEADS, HEAD_DIM), dtype="<f2")
        for token in range(count):
            first = max(0, token + 1 - WINDOW) if layer % 4 != 3 else 0
            keys = np.asarray(cache[layer]["k"][first:token + 1])
            values = np.asarray(cache[layer]["v"][first:token + 1])
            for head in range(HEADS):
                kv = head // (HEADS // KV_HEADS)
                # Accelerate raises spurious floating-point flags in matmul on longer inputs.
                with np.errstate(all="ignore"):
                    scores = np.matmul(
                        keys[:, kv, :].astype(np.float32),
                        q_scale[token, head].astype(np.float32))
                scores *= np.float32(HEAD_DIM ** -0.5)
                scores -= np.max(scores)
                probabilities = np.exp(scores)
                probabilities /= np.sum(probabilities)
                with np.errstate(all="ignore"):
                    weighted = np.matmul(
                        probabilities, values[:, kv, :].astype(np.float32))
                gate_value = (
                    np.float32(1.0) /
                    (np.float32(1.0) +
                     np.exp(-float32(gate[token, head]))))
                attention[token, head] = half(
                    weighted * gate_value)
        attended = linear(
            attention.reshape(count, Q_WIDTH),
            weights[prefix + "attn_output.weight"])
        attended = rms_norm(
            attended, weights[prefix + "post_attention_norm.weight"],
            POST_EPS)
        hidden = half(float32(hidden) + float32(attended))
        normalized = rms_norm(
            hidden, weights[prefix + "ffn_norm.weight"], RMS_EPS)
        gated = silu(linear(
            normalized, weights[prefix + "ffn_gate.weight"]))
        up = linear(normalized, weights[prefix + "ffn_up.weight"])
        down = linear(half(float32(gated) * float32(up)),
                      weights[prefix + "ffn_down.weight"])
        down = rms_norm(
            down, weights[prefix + "post_ffw_norm.weight"], POST_EPS)
        hidden = half(float32(hidden) + float32(down))
        next_weight = (
            weights[f"blk.{layer + 1}.attn_norm.weight"]
            if layer + 1 < LAYERS else weights["output_norm.weight"])
        hidden_norm = rms_norm(hidden, next_weight, RMS_EPS)
        if layer + 1 < LAYERS:
            hidden_output = hidden_norm

    logits = linear(hidden_norm, weights["output.weight"])
    logits = half(
        np.tanh(float32(logits) *
                np.float32(OUTPUT_MULTIPLIER / LOGIT_CAP)) *
        np.float32(LOGIT_CAP))
    return hidden_norm, logits


def write_aot(directory, weights, q4=False):
    entries = []
    payload = bytearray()
    offset = align(32 + len(weights) * 64)
    for name in sorted(weights):
        values = weights[name]
        if name.endswith((".attn_q.weight", ".attn_k.weight")):
            # Keep the reference in HF order; only the GGUF-derived AOT interleaves rows.
            values = values.reshape(-1, 2, HEAD_DIM // 2, HIDDEN).transpose(0, 2, 1, 3)
        if q4 and values.dtype.itemsize == 2:
            raw = bytes(values.size // 256 * 144)
            type_id = 12
        else:
            raw = values.tobytes(order="C")
            type_id = (
                0 if values.dtype.kind == "f" and values.dtype.itemsize == 4
                else 1)
        entries.append((name.encode(), type_id, offset, raw))
        offset += len(raw)
        offset = align(offset)
    total = offset
    output = directory / ("tiny-q4.aot" if q4 else "tiny.aot")
    with output.open("wb") as file:
        file.write(struct.pack("<4sIIIQQ", b"AOTW", 1, len(entries), 0,
                                total, 0))
        for name, type_id, tensor_offset, raw in entries:
            file.write(struct.pack(
                "<40sIIQQ", name.ljust(40, b"\0"), type_id, 0,
                tensor_offset, len(raw)))
        cursor = file.tell()
        for _name, _type_id, tensor_offset, raw in entries:
            file.write(b"\0" * (tensor_offset - cursor))
            file.write(raw)
            cursor = file.tell()
        file.write(b"\0" * (total - cursor))
    return output, weights


def checkpoint(directory):
    rng = np.random.default_rng(20261222)
    weights = {}

    def matrix(name, rows, columns, scale=0.04):
        weights[name] = half(
            rng.standard_normal((rows, columns)) * scale)

    def norm(name, low=0.75, high=1.25):
        weights[name] = np.asarray(
            rng.uniform(low, high, HIDDEN), dtype="<f4")

    matrix("token_embd.weight", VOCAB, HIDDEN, 0.10)
    norm("output_norm.weight")
    matrix("output.weight", VOCAB, HIDDEN)
    for layer in range(LAYERS):
        prefix = f"blk.{layer}."
        norm(prefix + "attn_norm.weight")
        norm(prefix + "post_attention_norm.weight")
        matrix(prefix + "attn_q.weight", Q_WIDTH, HIDDEN)
        matrix(prefix + "attn_gate.weight", Q_WIDTH, HIDDEN)
        matrix(prefix + "attn_k.weight", KV_WIDTH, HIDDEN)
        matrix(prefix + "attn_v.weight", KV_WIDTH, HIDDEN)
        matrix(prefix + "attn_output.weight", HIDDEN, Q_WIDTH)
        weights[prefix + "attn_q_norm.weight"] = np.full(
            HEAD_DIM, 3.87, dtype="<f4")
        weights[prefix + "attn_k_norm.weight"] = np.ones(
            HEAD_DIM, dtype="<f4")
        norm(prefix + "ffn_norm.weight")
        norm(prefix + "post_ffw_norm.weight")
        matrix(prefix + "ffn_gate.weight", MLP, HIDDEN)
        matrix(prefix + "ffn_up.weight", MLP, HIDDEN)
        matrix(prefix + "ffn_down.weight", HIDDEN, MLP)
    return write_aot(directory, weights)


class MuseForwardTests(unittest.TestCase):
    def _compare(self, tokens, chunk=None, flash=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, weights = checkpoint(root)
            actual_norm = root / "norm.bin"
            actual_logits = root / "logits.bin"
            environment = dict(
                os.environ, MUSE_TEST_CHUNK=str(chunk or len(tokens)))
            environment.pop("MOIRAE_MUSE_FLASH", None)
            if flash:
                environment["MOIRAE_MUSE_FLASH"] = flash
            run = subprocess.run([
                str(DRIVER), str(source), str(actual_norm),
                str(actual_logits), *map(str, tokens),
            ], check=True, env=environment, capture_output=True, text=True)
            if flash == "simd":
                self.assertIn("SIMD-group matrices", run.stdout)
            elif flash and "Metal 4 tensor products" not in run.stdout:
                self.skipTest("the Metal 4 tensor kernel is not available")
            expected_norm, expected_logits = reference(tokens, weights)
            norm = np.fromfile(
                actual_norm, dtype="<f2").astype(np.float32).reshape(
                    len(tokens), HIDDEN)
            logits = np.fromfile(
                actual_logits, dtype="<f2").astype(np.float32)
            np.testing.assert_allclose(norm, expected_norm, rtol=0.03, atol=0.03)
            np.testing.assert_allclose(
                logits, expected_logits[-1], rtol=0.04, atol=0.05)

    def test_split_attention_path_matches_reference(self):
        self._compare([1, 7, 11, 17])

    def test_flash_attention_path_matches_reference(self):
        self._compare([index % VOCAB for index in range(1, 13)])

    def test_q4_k_weight_map_matches_pinned_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, weights = checkpoint(Path(temporary))
            q4_source, _ = write_aot(Path(temporary), weights, q4=True)
            subprocess.run([
                str(ROOT / "build/muse_tiny/test_muse_weight_map"),
                str(q4_source),
            ], check=True)

    def test_ring_cache_resumes_across_prefill_chunks(self):
        self._compare([index % VOCAB for index in range(1, 13)], chunk=2)

    def test_both_prompt_attention_kernels_match_reference(self):
        # Longer than a tile of 64 keys, whole and in chunks that cut the tiles and the ring.
        tokens = [(index * 7 + 3) % VOCAB for index in range(150)]
        for flash in ("simd", "tensor"):
            for chunk in (None, 45):
                with self.subTest(flash=flash, chunk=chunk):
                    self._compare(tokens, chunk=chunk, flash=flash)


if __name__ == "__main__":
    unittest.main()

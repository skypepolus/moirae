#!/usr/bin/env python3
"""Differential test of the C BPE tokenizer against Hugging Face tokenizers.

For each tokenizer.json this converts a temporary AOT vocabulary, tokenizes a
corpus with the C tokenizer (build/bpe_tokenize_cli) and with the reference
`tokenizers` library, and requires identical token IDs.  The corpus mixes
repository files, hand-written edge cases and seeded random Unicode text.

Strings containing an added token (for example `<think>`) are skipped: the
frontend deliberately treats those as plain text in user input.
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer, models, normalizers

ROOT = Path(__file__).resolve().parent.parent
MOIRAE = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")
CLI = ROOT / "build" / "bpe_tokenize_cli"
MAX_BYTES = 300000

EDGE_CASES = [
    "Hello", " Hello", "Hello ", "  leading and trailing  ", "a\n\nb", "a\r\nb\r\n", "\n", " \n \n",
    "tabs\tand\t\tmore", "trailing spaces   \nnext", "x  y   z    w", " ", "   ", "\t\n\t",
    "I'm you're we've they'll he'd it's don't", "I'M YOU'RE WE'VE THEY'LL HE'D IT'S DON'T",
    "we'Ll they'Re", "rock'n'roll 'tis 's", "it'\u017f fine",
    "1 12 123 1234 12345 1234567890 3.14159 1,000,000 0x1F 1e-6 2026-01-20",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)",
    "for (uint32_t i = 0; i < n; ++i) { sum += a[i] * b[i]; } // done\n",
    "https://example.com/path/to/file.html?query=1&other=two#frag",
    "snake_case camelCase PascalCase SCREAMING_CASE kebab-case",
    "Coastal planning improves resilient power drainage shelters and evacuation routes. " * 3,
    "대한민국의 수도는 어디인가요? 그리고 그 도시의 역사에 대해 세 문장으로 설명해 주세요.",
    "Kakao의 Kanana-2 모델은 30B parameters 중 3B만 활성화됩니다.",
    "请用三句话介绍一下长城的历史，以及它为什么是重要的文化遗产。",
    "日本語のテキストとカタカナ、ひらがな、漢字。", "Привет, мир! Как дела?", "Γειά σου Κόσμε",
    "مرحبا بالعالم", "नमस्ते दुनिया", "café naïve résumé Ångström ﬁnance",
    "emoji 😀 👍🏽 👨‍👩‍👧 🇰🇷 done", "ｆｕｌｌｗｉｄｔｈ　ｔｅｘｔ！", "a\u00a0b\u2003c\u3000d\u2028e\u2029f\u0085g",
    "math: ∑ ∫ √ ≤ ≥ ≠ ± × ÷ → ⇒", "quotes “double” ‘single’ «guillemets» „low“",
    "Ⅳ ½ ² ① ٣ ३ 五", "!!! ??? ... --- *** ///", "a/b/c \\ d", "end with newline\n", "end with spaces  ",
]


def nfd(text):
    return unicodedata.normalize("NFD", text)


def random_strings(count, seed):
    rng = random.Random(seed)
    pools = [
        "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789",
        " " * 6 + "\n\t\r", "!\"#$%&'()*+,-./:;=?@[\\]^_`{|}~", "'’",
        "".join(chr(c) for c in range(0xAC00, 0xAC00 + 400)) + "한국어대한민국의는을를이가",
        "".join(chr(c) for c in range(0x1100, 0x1113)) + "".join(chr(c) for c in range(0x1161, 0x1176))
        + "".join(chr(c) for c in range(0x11A8, 0x11C3)),
        "的一是不了人我在有他这为之大来以个中上们", "ぁあぃいぅうぇえぉおかがきぎくぐアイウエオカキクケコ",
        "абвгдежзийклмнопрстуфхцчшщъыьэюяАБВГДЕЖЗ", "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔ",
        "ابتثجحخدذرزسشصضطظعغفقكلمنهوي", "अआइईउऊएऐओऔकखगघचछजझटठ\u093e\u093f\u0940\u094d\u0902",
        "àáâãäåæçèéêëìíîïñòóôõöùúûüýÿÀÉÎÕÜßŁłŚś", "\u0300\u0301\u0302\u0303\u0308\u0327\u0328\u0323",
        "😀😁😂🤣👍🎉🔥✨🇰🇷\u200d\ufe0f", "ＡＢＣａｂｃ１２３！？　。、「」", "\u00a0\u2002\u2003\u2009\u3000\u2028\u0085",
        "²³¹½¾ⅣⅫ①②٠١٢३४५", "∑∫√≤≥≠±×÷→⇒€£¥©®™§¶•…—–",
    ]
    result = []
    for _ in range(count):
        chosen = rng.sample(pools, rng.randint(1, 4))
        weights = [rng.random() for _ in chosen]
        text = "".join(rng.choice(rng.choices(chosen, weights)[0]) for _ in range(rng.randint(1, 80)))
        result.append(text)
        if rng.random() < 0.3:
            result.append(nfd(text))
    return result


def file_chunks(seed):
    rng = random.Random(seed)
    paths = [ROOT / name for name in ("README.md", "PERFORMANCE.md", "Makefile")]
    for pattern in ("shared/*.c", "../ananke/tools/qwen_export/*.py", "engines/qwen2.5/frontend/*.c",
                    "engines/deepseek-v2-lite-chat/kernels/*.metal"):
        paths += sorted(ROOT.glob(pattern))
    paths += [Path(p) for p in sorted(glob.glob(str(MOIRAE / "models/*/README.md")))]
    chunks = []
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        except (OSError, UnicodeDecodeError):
            continue
        index = 0
        while index < len(lines):
            size = rng.randint(1, 40)
            chunks.append("".join(lines[index:index + size]))
            index += size
    return chunks


LONG_SOURCE = "".join(
    path.read_text(encoding="utf-8", errors="ignore")
    for pattern in ("src/*.c", "moirai/*.py") for path in sorted(ROOT.parent.joinpath("moirai").glob(pattern)))


def corpus():
    texts = EDGE_CASES + [nfd(t) for t in EDGE_CASES] + file_chunks(1) + random_strings(6000, 2)
    return [t for t in texts if t and "\0" not in t and len(t.encode("utf-8")) <= MAX_BYTES]


def check(tokenizer_path, texts, workdir):
    name = tokenizer_path.parent.name
    vocab = workdir / f"{name}.bin"
    subprocess.run(
        [sys.executable, ROOT / "../ananke/tools/qwen_export/convert_vocab_aot.py", "--input", tokenizer_path,
         "--output", vocab, "--control-tokens-output", workdir / f"{name}_tokens.c"],
        check=True, stdout=subprocess.DEVNULL)
    reference = Tokenizer.from_file(str(tokenizer_path))
    added = [item["content"] for item in json.loads(tokenizer_path.read_text())["added_tokens"]]
    texts = [t for t in texts if not any(token in t for token in added)]
    # A large file, as a coding client sends: a whole SentencePiece text is one piece, so a tokenizer
    # that is quadratic in the text takes minutes here.
    source = "".join(line for line in LONG_SOURCE.splitlines(keepends=True)
                      if not any(token in line for token in added))
    texts += [source[:250000]]
    output = subprocess.run([CLI, vocab], input="\0".join(texts).encode("utf-8"),
                            check=True, capture_output=True).stdout.decode().split("\n")
    mismatches = []
    for text, line in zip(texts, output):
        expected = reference.encode(text, add_special_tokens=False).ids
        actual = None if line == "ERROR" else [int(v) for v in line.split()]
        if actual != expected:
            mismatches.append((text, expected, actual))
    tokens = sum(len(line.split()) for line in output)
    print(f"{'FAIL' if mismatches else 'PASS'} {name}: {len(texts)} texts, {tokens} tokens, "
          f"{len(mismatches)} mismatches")
    for text, expected, actual in mismatches[:5]:
        print(f"  text     {text[:80]!r}")
        print(f"  expected {expected[:16]}")
        print(f"  actual   {actual[:16] if actual is not None else 'ERROR'}")
    return not mismatches


def synthetic_sentencepiece(directory):
    """A small SentencePiece-style tokenizer (byte fallback, U+2581 for spaces) that needs no model files.

    Its alphabet is larger than any lookup that skips entries could survive, so a character whose token
    the C code fails to find falls back to bytes and the IDs differ from the reference.
    """
    alphabet = "\u2581abcdefghijklmnopqrstuvwxyz"
    merges = [("\u2581", "t"), ("h", "e"), ("\u2581t", "he"), ("o", "n"), ("i", "n"), ("\u2581", "a"), ("q", "u"),
              ("z", "y"), ("\u2581a", "n"), ("e", "r")]
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for byte in range(256):
        vocab[f"<0x{byte:02X}>"] = len(vocab)
    for token in list(alphabet) + [left + right for left, right in merges]:
        vocab.setdefault(token, len(vocab))
    tokenizer = Tokenizer(models.BPE(vocab, merges, byte_fallback=True, unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    path = Path(directory) / "synthetic-sentencepiece" / "tokenizer.json"
    path.parent.mkdir()
    tokenizer.save(str(path))
    return path


def check_small_buffer(tokenizer_path, workdir):
    """With a working buffer for about 400 bytes, longer text must fail cleanly and the rest must match."""
    name = tokenizer_path.parent.name
    vocab = workdir / f"{name}-small.bin"
    subprocess.run(
        [sys.executable, ROOT / "../ananke/tools/qwen_export/convert_vocab_aot.py", "--input", tokenizer_path,
         "--output", vocab, "--control-tokens-output", workdir / f"{name}_small_tokens.c"],
        check=True, stdout=subprocess.DEVNULL)
    reference = Tokenizer.from_file(str(tokenizer_path))
    texts = ["word " * count for count in (1, 10, 40, 70, 100, 300, 2000)]
    work = 400 * 130 + 4096
    output = subprocess.run([CLI, vocab, str(work)], input="\0".join(texts).encode("utf-8"),
                            capture_output=True)
    good = output.returncode == 0
    lines = output.stdout.decode().split("\n")
    for text, line in zip(texts, lines):
        expected = reference.encode(text, add_special_tokens=False).ids
        if len(text) <= 400:
            good &= line != "ERROR" and [int(v) for v in line.split()] == expected
        elif len(text) > 450:
            good &= line == "ERROR"
    print(f"{'PASS' if good else 'FAIL'} {name}: small working buffer")
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, action="append",
                        help="tokenizer.json to test; default: $MOIRAE_PATH/models/*/tokenizer.json "
                             "(~/.moirae/models/*/tokenizer.json)")
    args = parser.parse_args()
    paths = args.tokenizer or [
        Path(p) for p in sorted(glob.glob(str(MOIRAE / "models/*/tokenizer.json")))]
    if not CLI.exists():
        sys.exit(f"missing {CLI}; run `make test_bpe_tokenizer`")
    texts = corpus()
    with tempfile.TemporaryDirectory() as workdir:
        # Always tested, so the SentencePiece path is covered on a machine without the models.
        synthetic = synthetic_sentencepiece(workdir)
        results = [check(path, texts, Path(workdir)) for path in [synthetic] + paths]
        results.append(check_small_buffer(synthetic, Path(workdir)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

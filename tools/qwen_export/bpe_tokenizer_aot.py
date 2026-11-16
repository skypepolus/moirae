#!/usr/bin/env python3
"""Compile a Hugging Face BPE tokenizer definition into the AOT tokenizer section.

The section lets the C frontend reproduce the reference tokenization: optional
NFC normalization, the pre-tokenizer's regex splits, and rank-ordered BPE
merges.  Layout (little-endian, offsets relative to the section start):

  header   magic "AOTB", flags, stage_count, merge_slots, then section offsets
  stages   stage_count x u32 program counter (one regex Split per stage)
  program  u32 words for a backtracking regex VM
  ranges   u32 (lo, hi) code-point pairs referenced by OP_SET
  merges   merge_slots x (a, b, rank, id), open addressing, empty a = 0xFFFFFFFF
  byte_ids 256 x u32 token ID of each single byte (0xFFFFFFFF when absent)
  nfc_*    canonical decomposition, combining class and composition tables

SentencePiece-style tokenizers (byte fallback, with either a Metaspace
pre-tokenizer that does not split or normalizers that replace spaces) set
FLAG_METASPACE: spaces become U+2581 and the whole text is merged as one piece.
FLAG_PREPEND_FIRST prepends U+2581 unless the text starts with one,
FLAG_PREPEND_ALWAYS prepends it to any text that is not empty.
Its symbols are single characters, so the decomposition table then holds
(code point, token ID) pairs for the one-character tokens, and byte_ids the
"<0xNN>" tokens used for characters that have none.

Unsupported tokenizer features raise ValueError instead of being approximated.
"""

import struct
import unicodedata

OP_CHAR, OP_SET, OP_SPLIT, OP_JMP, OP_NLOOK, OP_EOL, OP_MATCH = 1, 2, 3, 4, 5, 6, 7
FLAG_IGNORE_MERGES, FLAG_NFC, FLAG_BYTE_DIGITS, FLAG_METASPACE = 1, 2, 4, 8
FLAG_PREPEND_FIRST, FLAG_PREPEND_ALWAYS = 16, 32
METASPACE = "\u2581"
EMPTY = 0xFFFFFFFF
MAX_CP = 0x10FFFF
# Oniguruma's Unicode \s is the White_Space property.
SPACE = [(0x09, 0x0D), (0x20, 0x20), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680),
         (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F),
         (0x3000, 0x3000)]
GPT2_REGEX = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

_categories = None
_casefold = None


def normalize(ranges):
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def complement(ranges):
    result, start = [], 0
    for lo, hi in normalize(ranges):
        if lo > start:
            result.append((start, lo - 1))
        start = hi + 1
    if start <= MAX_CP:
        result.append((start, MAX_CP))
    return result


def category_ranges(name):
    global _categories
    if _categories is None:
        _categories = [unicodedata.category(chr(cp)) for cp in range(MAX_CP + 1)]
    if not (1 <= len(name) <= 2 and name.isalpha()):
        raise ValueError(f"unsupported Unicode property \\p{{{name}}}")
    ranges, start = [], None
    for cp, category in enumerate(_categories):
        if category.startswith(name):
            if start is None:
                start = cp
        elif start is not None:
            ranges.append((start, cp - 1))
            start = None
    if start is not None:
        ranges.append((start, MAX_CP))
    if not ranges:
        raise ValueError(f"unknown Unicode property \\p{{{name}}}")
    return ranges


def casefold_ranges(char):
    """Code points whose simple case folding equals that of `char`."""
    global _casefold
    if _casefold is None:
        _casefold = {}
        for cp in range(MAX_CP + 1):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            folded = chr(cp).casefold()
            if len(folded) == 1:
                _casefold.setdefault(folded, []).append(cp)
    return [(cp, cp) for cp in _casefold.get(char.casefold(), [ord(char)])]


class RegexParser:
    """Parses the subset of Oniguruma syntax used by tokenizer Split patterns."""

    def __init__(self, pattern):
        self.pattern, self.pos = pattern, 0

    def fail(self, what):
        raise ValueError(f"unsupported regex construct ({what}) at {self.pos} in {self.pattern!r}")

    def peek(self):
        return self.pattern[self.pos] if self.pos < len(self.pattern) else None

    def take(self):
        char = self.peek()
        self.pos += 1
        return char

    def parse(self):
        node = self.alternation(False)
        if self.peek() is not None:
            self.fail("unbalanced ')'")
        return node

    def alternation(self, icase):
        branches = [self.sequence(icase)]
        while self.peek() == "|":
            self.take()
            branches.append(self.sequence(icase))
        return branches[0] if len(branches) == 1 else ("alt", branches)

    def sequence(self, icase):
        items = []
        while self.peek() not in (None, "|", ")"):
            items.append(self.quantified(icase))
        return ("cat", items)

    def quantified(self, icase):
        node = self.atom(icase)
        while self.peek() in ("?", "*", "+", "{"):
            char = self.take()
            if char == "?":
                low, high = 0, 1
            elif char == "*":
                low, high = 0, None
            elif char == "+":
                low, high = 1, None
            else:
                end = self.pattern.find("}", self.pos)
                if end < 0:
                    self.fail("unterminated '{'")
                body = self.pattern[self.pos:end]
                self.pos = end + 1
                parts = body.split(",")
                if not all(part.isdigit() or (part == "" and index == 1)
                           for index, part in enumerate(parts)) or len(parts) > 2:
                    self.fail("counted repetition")
                low = int(parts[0])
                high = low if len(parts) == 1 else (int(parts[1]) if parts[1] else None)
            if self.peek() in ("?", "+"):
                self.fail("lazy or possessive quantifier")
            node = ("rep", node, low, high)
        return node

    def atom(self, icase):
        char = self.take()
        if char == "(":
            negative = False
            if self.peek() == "?":
                self.take()
                flag = self.take()
                if flag == "i" and self.peek() == ":":
                    self.take()
                    icase = True
                elif flag == "!":
                    negative = True
                elif flag != ":":
                    self.fail("group type")
            node = self.alternation(icase)
            if self.take() != ")":
                self.fail("unterminated group")
            return ("nlook", node) if negative else node
        if char == "[":
            if icase:
                self.fail("class inside case-insensitive group")
            return ("set", self.char_class())
        if char == "\\":
            kind, value = self.escape()
            if kind == "set":
                return ("set", value)
            char = value
        elif char == "$":
            return ("eol",)
        elif char in ("^", "."):
            self.fail(repr(char))
        if icase:
            return ("set", normalize(casefold_ranges(char)))
        return ("char", ord(char))

    def escape(self):
        char = self.take()
        if char is None:
            self.fail("trailing backslash")
        controls = {"r": "\r", "n": "\n", "t": "\t", "f": "\f", "v": "\v"}
        if char in controls:
            return "char", controls[char]
        if char in ("s", "S"):
            return "set", SPACE if char == "s" else complement(SPACE)
        if char in ("p", "P"):
            if self.take() != "{":
                self.fail("property syntax")
            end = self.pattern.find("}", self.pos)
            if end < 0:
                self.fail("property syntax")
            ranges = category_ranges(self.pattern[self.pos:end])
            self.pos = end + 1
            return "set", ranges if char == "p" else complement(ranges)
        if char.isalnum():
            self.fail(f"escape \\{char}")
        return "char", char

    def char_class(self):
        negate = self.peek() == "^"
        if negate:
            self.take()
        ranges = []
        while True:
            char = self.take()
            if char is None:
                self.fail("unterminated class")
            if char == "]":
                break
            if char == "[":
                self.fail("nested class")
            if char == "\\":
                kind, value = self.escape()
                if kind == "set":
                    ranges.extend(value)
                    continue
                char = value
            if self.peek() == "-" and self.pos + 1 < len(self.pattern) and \
                    self.pattern[self.pos + 1] != "]":
                self.take()
                high = self.take()
                if high == "\\":
                    kind, high = self.escape()
                    if kind == "set":
                        self.fail("range bound")
                if ord(high) < ord(char):
                    self.fail("reversed range")
                ranges.append((ord(char), ord(high)))
            else:
                ranges.append((ord(char), ord(char)))
        ranges = normalize(ranges)
        return complement(ranges) if negate else ranges


class Program:
    def __init__(self):
        self.words, self.ranges, self.sets = [], [], {}

    def set_ref(self, ranges):
        key = tuple(ranges)
        if key not in self.sets:
            self.sets[key] = (len(self.ranges), len(ranges))
            self.ranges.extend(ranges)
        return self.sets[key]

    def emit(self, node):
        words, kind = self.words, node[0]
        if kind == "char":
            words += [OP_CHAR, node[1]]
        elif kind == "set":
            words += [OP_SET, *self.set_ref(node[1])]
        elif kind == "eol":
            words.append(OP_EOL)
        elif kind == "cat":
            for item in node[1]:
                self.emit(item)
        elif kind == "alt":
            jumps = []
            for index, branch in enumerate(node[1]):
                last = index == len(node[1]) - 1
                if not last:
                    split = len(words)
                    words += [OP_SPLIT, split + 3, 0]
                self.emit(branch)
                if not last:
                    jumps.append(len(words) + 1)
                    words += [OP_JMP, 0]
                    words[split + 2] = len(words)
            for jump in jumps:
                words[jump] = len(words)
        elif kind == "rep":
            _, item, low, high = node
            for _ in range(low):
                self.emit(item)
            if high is None:
                loop = len(words)
                words += [OP_SPLIT, loop + 3, 0]
                self.emit(item)
                words += [OP_JMP, loop]
                words[loop + 2] = len(words)
            else:
                exits = []
                for _ in range(high - low):
                    exits.append(len(words) + 2)
                    words += [OP_SPLIT, len(words) + 3, 0]
                    self.emit(item)
                for index in exits:
                    words[index] = len(words)
        elif kind == "nlook":
            start = len(words)
            words += [OP_NLOOK, 0]
            self.emit(node[1])
            words.append(OP_MATCH)
            words[start + 1] = len(words)
        else:
            raise ValueError(f"unknown node {kind}")

    def add_stage(self, pattern):
        start = len(self.words)
        self.emit(RegexParser(pattern).parse())
        self.words.append(OP_MATCH)
        return start


def split_patterns(pre_tokenizer):
    """Regex Split patterns equivalent to the pre-tokenizer, in order."""
    if pre_tokenizer is None:
        return []
    kind = pre_tokenizer["type"]
    if kind == "Sequence":
        items = pre_tokenizer["pretokenizers"]
        if byte_level_digits(pre_tokenizer):
            items = items[:-1]  # handled per byte by the tokenizer (FLAG_BYTE_DIGITS)
        return [p for item in items for p in split_patterns(item)]
    if kind == "Split":
        # Inverted + Removed keeps the matches and drops the text between them.
        # That equals Isolated splitting only when the pattern matches every
        # character, which holds for the tiktoken-style patterns that use it
        # (they end in a catch-all); tests/test_bpe_tokenizer.py checks the result.
        mode = (pre_tokenizer.get("behavior"), bool(pre_tokenizer.get("invert")))
        if mode not in (("Isolated", False), ("Removed", True)):
            raise ValueError("only Isolated, or inverted Removed, Split pre-tokenizers are supported")
        pattern = pre_tokenizer["pattern"]
        if "Regex" not in pattern:
            raise ValueError("only regex Split patterns are supported")
        return [pattern["Regex"]]
    if kind == "Punctuation":
        # Rust: char::is_ascii_punctuation() or any Unicode P category. Contiguous
        # behaviour keeps a run of punctuation together as one piece.
        if pre_tokenizer.get("behavior") != "Contiguous":
            raise ValueError("only Contiguous Punctuation pre-tokenizers are supported")
        return [r"[!-/:-@\[-`{-~\p{P}]+"]
    if kind == "Digits":
        # Rust char::is_numeric covers the Nd, Nl and No categories.
        return [r"\p{N}" if pre_tokenizer.get("individual_digits") else r"\p{N}+"]
    if kind == "ByteLevel":
        if pre_tokenizer.get("add_prefix_space"):
            raise ValueError("ByteLevel add_prefix_space is not supported")
        return [GPT2_REGEX] if pre_tokenizer.get("use_regex", True) else []
    raise ValueError(f"unsupported pre-tokenizer {kind}")


def byte_level_digits(pre_tokenizer):
    """True when individual Digits follow ByteLevel, as the last pre-tokenizer.

    ByteLevel turns the text into one character per byte, so that Digits stage
    isolates numeric *bytes*; it cannot be expressed as a split of the text.
    """
    if not pre_tokenizer or pre_tokenizer["type"] != "Sequence":
        return False
    kinds = [item["type"] for item in pre_tokenizer["pretokenizers"]]
    if "ByteLevel" not in kinds or "Digits" not in kinds[kinds.index("ByteLevel"):]:
        return False
    last = pre_tokenizer["pretokenizers"][-1]
    if last["type"] != "Digits" or not last.get("individual_digits") or kinds.count("Digits") != 1:
        raise ValueError("only a final, individual Digits pre-tokenizer is supported after ByteLevel")
    return True


def uses_nfc(normalizer):
    if normalizer is None:
        return False
    if normalizer["type"] == "NFC":
        return True
    if normalizer["type"] == "Sequence" and not normalizer["normalizers"]:
        return False
    raise ValueError(f"unsupported normalizer {normalizer}")


def merge_hash(a, b):
    value = ((a * 0x9E3779B1) ^ (b * 0x85EBCA77)) & 0xFFFFFFFF
    return value ^ (value >> 15)


def merge_table(model):
    vocab, merges = model["vocab"], model["merges"]
    slots = 1
    while slots < 2 * len(merges):
        slots *= 2
    table = [EMPTY] * (4 * slots)
    for rank, merge in enumerate(merges):
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        if left not in vocab or right not in vocab or left + right not in vocab:
            raise ValueError(f"merge {merge!r} refers to tokens outside the vocabulary")
        a, b = vocab[left], vocab[right]
        index = merge_hash(a, b) & (slots - 1)
        while table[4 * index] != EMPTY:
            if table[4 * index] == a and table[4 * index + 1] == b:
                break
            index = (index + 1) & (slots - 1)
        else:
            table[4 * index:4 * index + 4] = [a, b, rank, vocab[left + right]]
    return slots, table


def byte_ids(vocab, byte_decoder):
    encoder = {byte[0]: char for char, byte in byte_decoder.items()}
    ids = [vocab.get(encoder[byte], EMPTY) for byte in range(256)]
    missing = sum(token == EMPTY for token in ids)
    if missing:
        print(f"Warning: {missing} byte values have no token and will be dropped, "
              "as the reference tokenizer does.")
    return ids


def nfc_tables():
    """Canonical decomposition, combining class and composition tables.

    Hangul syllables are handled algorithmically by the C code.
    """
    decomposition, sequence, classes, compose = [], [], [], []
    start = previous = None
    for cp in range(MAX_CP + 1):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        char = chr(cp)
        combining = unicodedata.combining(char)
        if start is not None and (combining != previous or cp != end + 1):
            classes.append((start, end, previous))
            start = None
        if combining:
            if start is None:
                start, previous = cp, combining
            end = cp
        if 0xAC00 <= cp <= 0xD7A3:
            continue
        mapping = unicodedata.decomposition(char)
        if not mapping or mapping.startswith("<"):
            continue
        full = unicodedata.normalize("NFD", char)
        decomposition.append((cp, len(sequence) | (len(full) << 24)))
        sequence.extend(ord(c) for c in full)
        parts = [int(part, 16) for part in mapping.split()]
        if len(parts) == 2 and \
                unicodedata.normalize("NFC", chr(parts[0]) + chr(parts[1])) == char:
            compose.append((parts[0], parts[1], cp))
    if start is not None:
        classes.append((start, end, previous))
    return decomposition, sequence, classes, sorted(compose)


def metaspace_flags(tokenizer):
    """Flags of a SentencePiece-style layout, or 0; raises on variants that are not supported."""
    pre_tokenizer, normalizer, model = tokenizer.get("pre_tokenizer"), tokenizer.get("normalizer"), tokenizer["model"]
    replace = {"type": "Replace", "pattern": {"String": " "}, "content": METASPACE}
    steps = normalizer["normalizers"] if normalizer and normalizer["type"] == "Sequence" else None
    if pre_tokenizer and pre_tokenizer["type"] == "Metaspace":
        if (pre_tokenizer.get("replacement") != METASPACE or pre_tokenizer.get("prepend_scheme") != "first"
                or pre_tokenizer.get("split") is not False or normalizer is not None):
            raise ValueError(f"unsupported Metaspace pre-tokenizer {pre_tokenizer}")
        flags = FLAG_METASPACE | FLAG_PREPEND_FIRST
    elif pre_tokenizer is None and steps == [replace]:
        flags = FLAG_METASPACE
    elif pre_tokenizer is None and steps == [{"type": "Prepend", "prepend": METASPACE}, replace]:
        flags = FLAG_METASPACE | FLAG_PREPEND_ALWAYS
    else:
        return 0
    if not model.get("byte_fallback") or model.get("ignore_merges"):
        raise ValueError("SentencePiece-style tokenizers are supported only with byte fallback "
                         "and without ignore_merges")
    return flags


def is_metaspace(tokenizer):
    return bool(metaspace_flags(tokenizer))


def metaspace_tables(vocab):
    """Token IDs of the 256 byte-fallback tokens, and (code point, ID) of one-character tokens."""
    try:
        fallback = [vocab[f"<0x{byte:02X}>"] for byte in range(256)]
    except KeyError as error:
        # Without it a character would become the unknown token, which is not implemented.
        raise ValueError(f"byte-fallback token {error} is missing") from error
    return fallback, sorted((ord(token), token_id) for token, token_id in vocab.items() if len(token) == 1)


def build_tokenizer_section(tokenizer, byte_decoder):
    model = tokenizer["model"]
    if model.get("type") != "BPE":
        raise ValueError("only BPE tokenizer models are supported")
    metaspace = metaspace_flags(tokenizer)
    # With byte fallback every character has a token, so the unknown token is never produced.
    unsupported = ("dropout", "continuing_subword_prefix", "end_of_word_suffix") + (
        () if metaspace else ("unk_token", "byte_fallback"))
    for key in unsupported:
        if model.get(key):
            raise ValueError(f"unsupported BPE option {key}={model[key]!r}")
    flags = FLAG_IGNORE_MERGES if model.get("ignore_merges") else 0
    flags |= metaspace
    nfc = not metaspace and uses_nfc(tokenizer.get("normalizer"))
    flags |= FLAG_NFC if nfc else 0
    if byte_level_digits(tokenizer.get("pre_tokenizer")):
        # shared/moirae_bpe.c hard-codes the numeric bytes of the standard byte-level alphabet.
        numeric = sorted(b[0] for c, b in byte_decoder.items() if unicodedata.category(c).startswith("N"))
        if numeric != list(range(0x30, 0x3A)) + [0xB2, 0xB3, 0xB9, 0xBC, 0xBD, 0xBE]:
            raise ValueError("unexpected numeric bytes in the byte-level alphabet")
        flags |= FLAG_BYTE_DIGITS

    program = Program()
    stages = [] if metaspace else [program.add_stage(p) for p in split_patterns(tokenizer.get("pre_tokenizer"))]
    slots, merges = merge_table(model)
    decomposition, sequence, classes, compose = nfc_tables() if nfc else ([], [], [], [])
    if metaspace:
        fallback_ids, decomposition = metaspace_tables(model["vocab"])

    def words(values):
        return struct.pack(f"<{len(values)}I", *values)

    parts = [
        words(stages),
        words(program.words),
        words([v for pair in program.ranges for v in pair]),
        words(merges),
        words(fallback_ids if metaspace else byte_ids(model["vocab"], byte_decoder)),
        words([v for entry in decomposition for v in entry]),
        words(sequence),
        words([v for entry in classes for v in entry]),
        words([v for entry in compose for v in entry]),
    ]
    offsets, offset = [], 64
    for part in parts:
        offsets.append(offset)
        offset += len(part)
    header = struct.pack(
        "<4s15I", b"AOTB", flags, len(stages), slots,
        offsets[0], offsets[1], offsets[2], offsets[3], offsets[4],
        offsets[5], len(decomposition), offsets[6],
        offsets[7], len(classes), offsets[8], len(compose))
    return header + b"".join(parts)

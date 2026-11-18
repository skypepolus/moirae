/*
 * Byte-level BPE tokenizer driven by the AOT tokenizer section.
 *
 * Pipeline, matching the Hugging Face reference: decode UTF-8, optionally
 * NFC-normalize, split with each pre-tokenizer stage in turn (regex matches
 * and the gaps between them become separate pieces), then apply BPE merges to
 * each piece in rank order.
 *
 * SentencePiece-style vocabularies (FLAG_METASPACE) instead turn spaces into
 * U+2581, prepend one (always, or unless the text starts with one, or never,
 * depending on the vocabulary's flags), and merge the whole
 * text as a single piece whose symbols are characters; a character without a
 * token becomes the byte tokens of its UTF-8 encoding.
 */
#include <stdio.h>
#include <string.h>

#include "moirae_bpe.h"
#include "shm_ipc_protocol.h"

enum { OP_CHAR = 1, OP_SET, OP_SPLIT, OP_JMP, OP_NLOOK, OP_EOL, OP_MATCH };
enum { FLAG_IGNORE_MERGES = 1, FLAG_NFC = 2, FLAG_BYTE_DIGITS = 4, FLAG_METASPACE = 8,
       FLAG_PREPEND_FIRST = 16, FLAG_PREPEND_ALWAYS = 32 };
#define METASPACE 0x2581u

/* A Digits pre-tokenizer placed after ByteLevel sees one character per byte,
 * so it isolates every byte whose byte-level character is numeric, even inside
 * a multi-byte UTF-8 sequence: '0'-'9', and the Latin-1 superscripts and
 * fractions (0xB2, 0xB3, 0xB9, 0xBC, 0xBD, 0xBE). */
static int numeric_byte(uint8_t b) {
    return (b >= '0' && b <= '9') || b == 0xB2 || b == 0xB3 || b == 0xB9 || (b >= 0xBC && b <= 0xBE);
}
#define EMPTY UINT32_MAX
/* Invalid UTF-8 bytes are carried as pseudo code points above Unicode. */
#define RAW_BYTE 0x110000u
/* Canonical decomposition expands a code point to at most four. */
#define MAX_CP (4 * MOIRAE_BPE_MAX_TEXT)

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t flags, stage_count, merge_slots;
    uint32_t off_stages, off_program, off_ranges, off_merges, off_byte_ids;
    uint32_t off_decomp, decomp_count, off_sequence;
    uint32_t off_classes, class_count, off_compose, compose_count;
} TokenizerHeader;

typedef struct __attribute__((packed)) {
    int32_t token_id;
    uint16_t num_children;
    uint16_t padding;
    uint32_t children_offset;
} TrieNode;

typedef struct __attribute__((packed)) {
    uint8_t byte_val;
    uint8_t padding[3];
    uint32_t child_node_offset;
} TrieEdge;

typedef struct { uint32_t pc; int32_t pos; } Frame;

static struct {
    const TokenizerHeader *header;
    const uint32_t *stages, *program, *ranges, *merges, *byte_ids;
    const uint32_t *decomp, *sequence, *classes, *compose;
    const uint8_t *trie;
    uint32_t *out;
    uint32_t count, max;
    int failed;
} t;

static uint32_t cps[MAX_CP + 1], scratch[MAX_CP];
static Frame stack[MAX_CP + 64];
static uint8_t word[4 * MAX_CP];
static uint32_t symbols[4 * MAX_CP], ranks[4 * MAX_CP], merged[4 * MAX_CP];

static int fail(const char *message) {
    if (!t.failed) fprintf(stderr, "[Tokenizer] %s\n", message);
    t.failed = 1;
    return -1;
}

/* Decodes into cps[first..]; returns the number of code points. */
static int decode_utf8_at(const uint8_t *s, int n, int first) {
    int count = first;
    for (int i = 0; i < n;) {
        uint32_t c = s[i], cp = RAW_BYTE + c;
        int length = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (length == 1) {
            cp = c;
        } else if (length && i + length <= n) {
            uint32_t value = c & (0xFFu >> (length + 1));
            int valid = 1;
            for (int k = 1; k < length; ++k) {
                valid &= (s[i + k] & 0xC0) == 0x80;
                value = (value << 6) | (s[i + k] & 0x3F);
            }
            static const uint32_t minimum[5] = {0, 0, 0x80, 0x800, 0x10000};
            if (valid && value >= minimum[length] && value <= 0x10FFFF &&
                !(value >= 0xD800 && value <= 0xDFFF)) cp = value;
            else length = 1;
        } else {
            length = 1;
        }
        cps[count++] = cp;
        i += length;
    }
    return count - first;
}

static int decode_utf8(const uint8_t *s, int n) { return decode_utf8_at(s, n, 0); }

/* ---- NFC ---------------------------------------------------------------- */

static uint32_t combining_class(uint32_t cp) {
    uint32_t low = 0, high = t.header->class_count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        const uint32_t *entry = t.classes + 3 * mid;
        if (cp < entry[0]) high = mid;
        else if (cp > entry[1]) low = mid + 1;
        else return entry[2];
    }
    return 0;
}

static uint32_t compose_pair(uint32_t a, uint32_t b) {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176)
        return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
    if (a >= 0xAC00 && a < 0xD7A4 && (a - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11C3)
        return a + (b - 0x11A7);
    uint32_t low = 0, high = t.header->compose_count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        const uint32_t *entry = t.compose + 3 * mid;
        if (a < entry[0] || (a == entry[0] && b < entry[1])) high = mid;
        else if (a == entry[0] && b == entry[1]) return entry[2];
        else low = mid + 1;
    }
    return 0;
}

static int nfc(int n) {
    int plain = 1;
    for (int i = 0; i < n && plain; ++i) plain = cps[i] < 0x300 || cps[i] >= RAW_BYTE;
    if (plain) return n;

    int m = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t cp = cps[i];
        if (m + 4 > MAX_CP) return fail("Text is too long to normalize.");
        if (cp >= 0xAC00 && cp < 0xD7A4) {
            uint32_t s = cp - 0xAC00;
            scratch[m++] = 0x1100 + s / 588;
            scratch[m++] = 0x1161 + (s % 588) / 28;
            if (s % 28) scratch[m++] = 0x11A7 + s % 28;
            continue;
        }
        uint32_t low = 0, high = t.header->decomp_count, found = EMPTY;
        while (low < high) {
            uint32_t mid = (low + high) / 2;
            if (cp < t.decomp[2 * mid]) high = mid;
            else if (cp > t.decomp[2 * mid]) low = mid + 1;
            else { found = t.decomp[2 * mid + 1]; break; }
        }
        if (found == EMPTY) {
            scratch[m++] = cp;
        } else {
            for (uint32_t k = 0; k < found >> 24; ++k)
                scratch[m++] = t.sequence[(found & 0xFFFFFF) + k];
        }
    }
    /* Canonical ordering: stable sort of each run of combining marks. */
    for (int i = 1; i < m; ++i) {
        uint32_t cp = scratch[i], cc = combining_class(cp);
        int j = i;
        if (!cc) continue;
        for (; j > 0 && combining_class(scratch[j - 1]) > cc; --j) scratch[j] = scratch[j - 1];
        scratch[j] = cp;
    }
    int starter = -1, count = 0;
    uint32_t last_class = 0;
    for (int i = 0; i < m; ++i) {
        uint32_t cp = scratch[i], cc = combining_class(cp);
        if (starter >= 0) {
            int blocked = count - 1 > starter && (last_class == 0 || last_class >= cc);
            uint32_t composite = blocked ? 0 : compose_pair(cps[starter], cp);
            if (composite) { cps[starter] = composite; continue; }
        }
        if (!cc) starter = count;
        last_class = cc;
        cps[count++] = cp;
    }
    return count;
}

/* ---- Regex VM ----------------------------------------------------------- */

static int in_set(uint32_t cp, uint32_t offset, uint32_t count) {
    const uint32_t *ranges = t.ranges + 2 * offset;
    uint32_t low = 0, high = count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        if (cp < ranges[2 * mid]) high = mid;
        else if (cp > ranges[2 * mid + 1]) low = mid + 1;
        else return 1;
    }
    return 0;
}

/* Returns the end of a match starting at `pos`, -1 for no match. Backtracking
 * frames above `base` belong to this invocation. */
static int32_t run(uint32_t pc, int32_t pos, int32_t end, uint32_t base) {
    const uint32_t *p = t.program;
    uint32_t sp = base;
    for (;;) {
        int ok = 1;
        switch (p[pc]) {
        case OP_CHAR:
            ok = pos < end && cps[pos] == p[pc + 1];
            if (ok) { ++pos; pc += 2; }
            break;
        case OP_SET:
            ok = pos < end && in_set(cps[pos], p[pc + 1], p[pc + 2]);
            if (ok) { ++pos; pc += 3; }
            break;
        case OP_SPLIT:
            if (sp >= sizeof(stack) / sizeof(stack[0])) { fail("Pre-tokenizer stack overflow."); return -1; }
            stack[sp++] = (Frame){p[pc + 2], pos};
            pc = p[pc + 1];
            break;
        case OP_JMP:
            pc = p[pc + 1];
            break;
        case OP_NLOOK:
            ok = run(pc + 2, pos, end, sp) < 0 && !t.failed;
            if (ok) pc = p[pc + 1];
            break;
        case OP_EOL:
            ok = pos == end || cps[pos] == '\n';
            if (ok) ++pc;
            break;
        case OP_MATCH:
            return pos;
        default:
            fail("Corrupt pre-tokenizer program.");
            return -1;
        }
        if (!ok) {
            if (sp == base || t.failed) return -1;
            --sp;
            pc = stack[sp].pc;
            pos = stack[sp].pos;
        }
    }
}

/* ---- BPE ---------------------------------------------------------------- */

static void emit(uint32_t token) {
    if (t.count >= t.max) { fail("Prompt exceeds the token limit."); return; }
    t.out[t.count++] = token;
}

static void pair_rank(uint32_t i, uint32_t n) {
    ranks[i] = EMPTY;
    if (i + 1 >= n) return;
    uint32_t a = symbols[i], b = symbols[i + 1], mask = t.header->merge_slots - 1;
    uint32_t hash = (a * 0x9E3779B1u) ^ (b * 0x85EBCA77u);
    hash ^= hash >> 15;
    for (uint32_t slot = hash & mask;; slot = (slot + 1) & mask) {
        const uint32_t *entry = t.merges + 4 * slot;
        if (entry[0] == EMPTY) return;
        if (entry[0] == a && entry[1] == b) { ranks[i] = entry[2]; merged[i] = entry[3]; return; }
    }
}

static int32_t trie_lookup(const uint8_t *bytes, uint32_t n) {
    const TrieNode *node = (const TrieNode *)t.trie;
    for (uint32_t i = 0; i < n; ++i) {
        const TrieEdge *edges = (const TrieEdge *)(t.trie + node->children_offset);
        int low = 0, high = (int)node->num_children - 1, found = 0;
        while (low <= high) {
            int mid = (low + high) / 2;
            if (edges[mid].byte_val == bytes[i]) {
                node = (const TrieNode *)(t.trie + edges[mid].child_node_offset);
                found = 1;
                break;
            }
            if (edges[mid].byte_val < bytes[i]) low = mid + 1;
            else high = mid - 1;
        }
        if (!found) return -1;
    }
    return node->token_id;
}

static void bpe_bytes(const uint8_t *piece, uint32_t bytes);

static void bpe_word(int32_t start, int32_t end) {
    uint32_t bytes = 0;
    for (int32_t i = start; i < end; ++i) {
        uint32_t cp = cps[i];
        if (cp >= RAW_BYTE) word[bytes++] = (uint8_t)(cp - RAW_BYTE);
        else if (cp < 0x80) word[bytes++] = (uint8_t)cp;
        else if (cp < 0x800) { word[bytes++] = 0xC0 | (cp >> 6); word[bytes++] = 0x80 | (cp & 0x3F); }
        else if (cp < 0x10000) {
            word[bytes++] = 0xE0 | (cp >> 12); word[bytes++] = 0x80 | ((cp >> 6) & 0x3F);
            word[bytes++] = 0x80 | (cp & 0x3F);
        } else {
            word[bytes++] = 0xF0 | (cp >> 18); word[bytes++] = 0x80 | ((cp >> 12) & 0x3F);
            word[bytes++] = 0x80 | ((cp >> 6) & 0x3F); word[bytes++] = 0x80 | (cp & 0x3F);
        }
    }
    if (!(t.header->flags & FLAG_BYTE_DIGITS)) { bpe_bytes(word, bytes); return; }
    for (uint32_t start_byte = 0, i = 0; i <= bytes; ++i) {
        if (i < bytes && !numeric_byte(word[i])) continue;
        if (i > start_byte) bpe_bytes(word + start_byte, i - start_byte);
        if (i < bytes) bpe_bytes(word + i, 1);
        start_byte = i + 1;
    }
}

static void merge_and_emit(uint32_t n);

static void bpe_bytes(const uint8_t *piece, uint32_t bytes) {
    if (t.header->flags & FLAG_IGNORE_MERGES) {
        int32_t whole = trie_lookup(piece, bytes);
        if (whole >= 0) { emit((uint32_t)whole); return; }
    }
    uint32_t n = 0;
    for (uint32_t i = 0; i < bytes; ++i)
        if (t.byte_ids[piece[i]] != EMPTY) symbols[n++] = t.byte_ids[piece[i]];
    merge_and_emit(n);
}

/* With FLAG_METASPACE the decomposition table holds (code point, token ID) pairs. */
static uint32_t character_token(uint32_t cp) {
    uint32_t low = 0, high = t.header->decomp_count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        if (t.decomp[2 * mid] == cp) return t.decomp[2 * mid + 1];
        if (t.decomp[2 * mid] < cp) low = mid + 1; else high = mid;
    }
    return EMPTY;
}

/* The whole text, n code points starting at cps[1], as one piece. */
static void metaspace_text(int n) {
    for (int i = 1; i <= n; ++i) if (cps[i] == ' ') cps[i] = METASPACE;
    int start = 1;
    uint32_t flags = t.header->flags;
    if ((flags & FLAG_PREPEND_ALWAYS) || ((flags & FLAG_PREPEND_FIRST) && cps[1] != METASPACE))
        cps[start = 0] = METASPACE;
    uint32_t count = 0;
    for (int i = start; i <= n; ++i) {
        uint32_t cp = cps[i], token = cp < RAW_BYTE ? character_token(cp) : EMPTY;
        if (token != EMPTY) { symbols[count++] = token; continue; }
        uint8_t utf8[4]; uint32_t bytes = 0;
        if (cp >= RAW_BYTE) utf8[bytes++] = (uint8_t)(cp - RAW_BYTE);
        else if (cp < 0x80) utf8[bytes++] = (uint8_t)cp;
        else if (cp < 0x800) { utf8[bytes++] = 0xC0 | (cp >> 6); utf8[bytes++] = 0x80 | (cp & 0x3F); }
        else if (cp < 0x10000) {
            utf8[bytes++] = 0xE0 | (cp >> 12); utf8[bytes++] = 0x80 | ((cp >> 6) & 0x3F);
            utf8[bytes++] = 0x80 | (cp & 0x3F);
        } else {
            utf8[bytes++] = 0xF0 | (cp >> 18); utf8[bytes++] = 0x80 | ((cp >> 12) & 0x3F);
            utf8[bytes++] = 0x80 | ((cp >> 6) & 0x3F); utf8[bytes++] = 0x80 | (cp & 0x3F);
        }
        for (uint32_t b = 0; b < bytes; ++b) symbols[count++] = t.byte_ids[utf8[b]];
    }
    merge_and_emit(count);
}

/* Applies the merges to symbols[0..n) in rank order, leftmost first, and emits the result. */
static void merge_and_emit(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) pair_rank(i, n);
    for (;;) {
        uint32_t best = EMPTY, at = 0;
        for (uint32_t i = 0; i + 1 < n; ++i)
            if (ranks[i] < best) { best = ranks[i]; at = i; }
        if (best == EMPTY) break;
        symbols[at] = merged[at];
        memmove(symbols + at + 1, symbols + at + 2, (n - at - 2) * sizeof(uint32_t));
        memmove(ranks + at + 1, ranks + at + 2, (n - at - 2) * sizeof(uint32_t));
        memmove(merged + at + 1, merged + at + 2, (n - at - 2) * sizeof(uint32_t));
        --n;
        if (at) pair_rank(at - 1, n);
        pair_rank(at, n);
    }
    for (uint32_t i = 0; i < n && !t.failed; ++i) emit(symbols[i]);
}

static void split(uint32_t stage, int32_t start, int32_t end) {
    if (t.failed) return;
    if (stage == t.header->stage_count) { bpe_word(start, end); return; }
    int32_t gap = start;
    for (int32_t pos = start; pos < end && !t.failed;) {
        int32_t match = run(t.stages[stage], pos, end, 0);
        if (match <= pos) { ++pos; continue; }
        if (gap < pos) split(stage + 1, gap, pos);
        split(stage + 1, pos, match);
        pos = gap = match;
    }
    if (gap < end) split(stage + 1, gap, end);
}

int moirae_bpe_tokenize(const void *vocab_map, size_t vocab_size, const char *text,
                        int text_len, uint32_t *token_out, uint32_t max_tokens) {
    const AOTVocabHeader *vocab = vocab_map;
    memset(&t, 0, sizeof(t));
    if (vocab_size < 64 || memcmp(vocab->magic, "AOTV", 4))
        return fail("Vocabulary file is not an AOT vocabulary.");
    if (vocab->version < 2 || !vocab->off_tokenizer)
        return fail("Vocabulary file predates the BPE tokenizer; regenerate it with "
                    "../ananke/tools/qwen_export/convert_vocab_aot.py.");
    if (vocab->off_tokenizer > vocab_size - sizeof(TokenizerHeader) || vocab->off_trie >= vocab_size)
        return fail("Vocabulary file is truncated.");
    const uint8_t *base = (const uint8_t *)vocab_map + vocab->off_tokenizer;
    const TokenizerHeader *h = (const TokenizerHeader *)base;
    size_t room = vocab_size - vocab->off_tokenizer;
    if (memcmp(h->magic, "AOTB", 4) || (h->merge_slots & (h->merge_slots - 1)) || !h->merge_slots ||
        h->off_merges > room || (size_t)h->merge_slots * 16 > room - h->off_merges ||
        h->off_byte_ids > room - 1024 || h->off_compose > room ||
        (size_t)h->compose_count * 12 > room - h->off_compose)
        return fail("Vocabulary tokenizer section is corrupt.");
    if (text_len < 0 || text_len > MOIRAE_BPE_MAX_TEXT) return fail("Text is too long to tokenize.");

    t.header = h;
    t.stages = (const uint32_t *)(base + h->off_stages);
    t.program = (const uint32_t *)(base + h->off_program);
    t.ranges = (const uint32_t *)(base + h->off_ranges);
    t.merges = (const uint32_t *)(base + h->off_merges);
    t.byte_ids = (const uint32_t *)(base + h->off_byte_ids);
    t.decomp = (const uint32_t *)(base + h->off_decomp);
    t.sequence = (const uint32_t *)(base + h->off_sequence);
    t.classes = (const uint32_t *)(base + h->off_classes);
    t.compose = (const uint32_t *)(base + h->off_compose);
    t.trie = (const uint8_t *)vocab_map + vocab->off_trie;
    t.out = token_out;
    t.max = max_tokens;

    if (h->flags & FLAG_METASPACE) {
        if ((size_t)h->decomp_count * 8 > room - h->off_decomp) return fail("Vocabulary tokenizer section is corrupt.");
        /* Decoded one slot in, leaving room for the prepended U+2581. */
        int count = decode_utf8_at((const uint8_t *)text, text_len, 1);
        if (count) metaspace_text(count);
        return t.failed ? -1 : (int)t.count;
    }
    int n = decode_utf8((const uint8_t *)text, text_len);
    if (h->flags & FLAG_NFC) n = nfc(n);
    if (n < 0) return -1;
    split(0, 0, n);
    return t.failed ? -1 : (int)t.count;
}

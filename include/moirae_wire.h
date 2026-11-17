#ifndef MOIRAE_WIRE_H
#define MOIRAE_WIRE_H

/*
 * Text rules shared by the input and output sides of the transport (see
 * PROTOCOL.md). A segment of text is valid UTF-8 whose bytes are all
 * "text bytes": TAB, LF, VT, FF, CR, BEL and printable ASCII, or part of a
 * multi-byte sequence. NUL, SOH..ACK, SO..US and DEL are not text; they are
 * written US \xXX SUB.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define MOIRAE_WIRE_RS 0x1E
#define MOIRAE_WIRE_SUB 0x1A
#define MOIRAE_WIRE_US 0x1F

static inline int moirae_wire_ascii_text(uint8_t c) {
    return (c >= 0x07 && c <= 0x0D) || (c >= 0x20 && c <= 0x7E);
}

/* Looks at the UTF-8 sequence that starts at s[0] (n >= 1 bytes available).
 * Returns its length if it is complete, valid and made of text bytes; 0 if it
 * is a valid prefix that needs more bytes; -1 if s[0] cannot start text. */
static inline int moirae_wire_utf8(const uint8_t* s, size_t n) {
    uint8_t c = s[0];
    if (c < 0x80) return moirae_wire_ascii_text(c) ? 1 : -1;
    int len;
    uint8_t lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
        len = 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
        len = 3;
        if (c == 0xE0) lo = 0xA0;
        if (c == 0xED) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
        len = 4;
        if (c == 0xF0) lo = 0x90;
        if (c == 0xF4) hi = 0x8F;
    } else {
        return -1;
    }
    for (int i = 1; i < len; i++) {
        if ((size_t)i >= n) return 0;
        uint8_t d = s[i];
        if (d < (i == 1 ? lo : 0x80) || d > (i == 1 ? hi : 0xBF)) return -1;
    }
    return len;
}

/* Whether all n bytes are complete, valid text. */
static inline int moirae_wire_valid_text(const uint8_t* s, size_t n) {
    for (size_t i = 0; i < n;) {
        int len = moirae_wire_utf8(s + i, n - i);
        if (len <= 0) return 0;
        i += (size_t)len;
    }
    return 1;
}

/* Output side: token text arrives in pieces that can split a multi-byte
 * character, so an incomplete tail is held until the next piece. */
static uint8_t moirae_wire_pending[4];
static size_t moirae_wire_pending_length;

static inline void moirae_wire_escape(uint8_t c) {
    printf("%c\\x%02X%c", MOIRAE_WIRE_US, c, MOIRAE_WIRE_SUB);
}

/* Writes the bytes of one token. Text is written RS text SUB, or bare when
 * `bare` is set (the colour mode for a person); every other byte is
 * written US \xXX SUB. */
static inline void moirae_wire_text(const uint8_t* s, size_t n, int bare) {
    int open = 0;
    for (size_t i = 0; i < n; i++) {
        moirae_wire_pending[moirae_wire_pending_length++] = s[i];
        while (moirae_wire_pending_length > 0) {
            int len = moirae_wire_utf8(moirae_wire_pending, moirae_wire_pending_length);
            if (len == 0) break;
            size_t used = len > 0 ? (size_t)len : 1;
            if (len > 0) {
                if (!open && !bare) putchar(MOIRAE_WIRE_RS);
                open = 1;
                fwrite(moirae_wire_pending, 1, used, stdout);
            } else {
                if (open && !bare) putchar(MOIRAE_WIRE_SUB);
                open = 0;
                moirae_wire_escape(moirae_wire_pending[0]);
            }
            moirae_wire_pending_length -= used;
            for (size_t k = 0; k < moirae_wire_pending_length; k++)
                moirae_wire_pending[k] = moirae_wire_pending[k + used];
        }
    }
    if (open && !bare) putchar(MOIRAE_WIRE_SUB);
}

/* Writes a held incomplete character as bytes. Call before anything else is
 * written to the reply. */
static inline void moirae_wire_flush(void) {
    for (size_t i = 0; i < moirae_wire_pending_length; i++) moirae_wire_escape(moirae_wire_pending[i]);
    moirae_wire_pending_length = 0;
}

#endif

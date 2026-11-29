#ifndef QWEN3_5_POSITIONS_H
#define QWEN3_5_POSITIONS_H

#include <stddef.h>
#include <stdint.h>

/*
 * The rotary positions of Qwen3.8's tokens when a conversation holds images (get_rope_index of Hugging Face).
 *
 * A text token's position is its rank among the positions in use, one more than the last's: (p, p, p). An
 * image is a run of image tokens in the history, the merged patch grid in raster order; the token at row r and
 * column c of an image that starts at position s is at (s, s + r, s + c), and the text after the image starts
 * at s + max(rows, columns). So the position of a token is not its place in the history, and it is found by
 * walking the history from the start (or from a Q35Cursor that was left at a known place).
 */

/* One image: where its tokens start in the history and the merged grid they make (one frame). */
typedef struct {
    uint64_t first;
    uint32_t rows, columns;
} Q35Image;

#define Q35_IMAGE_TOKENS(image) ((uint64_t)(image)->rows * (image)->columns)

typedef struct {
    const Q35Image *images;   /* in history order */
    uint32_t count;
    uint64_t index;           /* history index of the next token */
    uint32_t image;           /* the image the next token is in, or the next one after it */
    int32_t next;             /* the position of the next text token */
    int32_t start;            /* where the image the cursor is in started */
} Q35Cursor;

void q35_cursor_init(Q35Cursor *cursor, const Q35Image *images, uint32_t count);

/* Writes the (time, row, column) positions of the next `count` tokens to out[count][3] and moves on. */
void q35_cursor_next(Q35Cursor *cursor, uint32_t count, int32_t *out);

/*
 * Finds the runs of `token_id` among tokens[first, end): their first history indexes in starts[] and their
 * lengths in lengths[], at most `capacity` of them. Returns how many runs there are (more than capacity
 * means some were left out).
 */
uint32_t q35_find_runs(const uint32_t *tokens, uint64_t first, uint64_t end, uint32_t token_id, uint64_t *starts,
                       uint64_t *lengths, uint32_t capacity);

#endif

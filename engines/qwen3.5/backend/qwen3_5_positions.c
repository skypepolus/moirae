#include "qwen3_5_positions.h"

void q35_cursor_init(Q35Cursor *cursor, const Q35Image *images, uint32_t count) {
    cursor->images = images;
    cursor->count = count;
    cursor->index = 0;
    cursor->image = 0;
    cursor->next = 0;
    cursor->start = 0;
}

void q35_cursor_next(Q35Cursor *cursor, uint32_t count, int32_t *out) {
    for (uint32_t i = 0; i < count; i++, out += 3) {
        const Q35Image *image = cursor->image < cursor->count ? &cursor->images[cursor->image] : NULL;
        if (!image || cursor->index < image->first) {
            out[0] = out[1] = out[2] = cursor->next++;
        } else {
            const uint64_t k = cursor->index - image->first;
            if (k == 0) cursor->start = cursor->next;
            out[0] = cursor->start;
            out[1] = cursor->start + (int32_t)(k / image->columns);
            out[2] = cursor->start + (int32_t)(k % image->columns);
            if (k + 1 == Q35_IMAGE_TOKENS(image)) {
                cursor->next = cursor->start + (int32_t)(image->rows > image->columns ? image->rows : image->columns);
                cursor->image++;
            }
        }
        cursor->index++;
    }
}

uint32_t q35_find_runs(const uint32_t *tokens, uint64_t first, uint64_t end, uint32_t token_id, uint64_t *starts,
                       uint64_t *lengths, uint32_t capacity) {
    uint32_t runs = 0;
    for (uint64_t i = first; i < end;) {
        if (tokens[i] != token_id) {
            i++;
            continue;
        }
        uint64_t run_end = i;
        while (run_end < end && tokens[run_end] == token_id) run_end++;
        if (runs < capacity) {
            starts[runs] = i;
            lengths[runs] = run_end - i;
        }
        runs++;
        i = run_end;
    }
    return runs;
}

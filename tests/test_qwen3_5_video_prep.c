/*
 * The video preprocessing of the Qwen3.8 input frontend, for tests/test_qwen3_5_video_prep.py.
 *
 *   test_qwen3_5_video_prep sample TOTAL_FRAMES VIDEO_FPS     (prints the indices)
 *   test_qwen3_5_video_prep size FRAMES HEIGHT WIDTH          (prints "height width")
 *   test_qwen3_5_video_prep times TOTAL_FRAMES VIDEO_FPS      (prints the time text of every group)
 *   test_qwen3_5_video_prep pair A.rgb B.rgb HEIGHT WIDTH OUT.f16
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_5_video_prep.h"

static uint8_t *read_file(const char *path, size_t bytes) {
    uint8_t *data = malloc(bytes);
    FILE *file = fopen(path, "rb");
    if (!data || !file || fread(data, 1, bytes, file) != bytes) exit(1);
    fclose(file);
    return data;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if ((!strcmp(argv[1], "sample") || !strcmp(argv[1], "times")) && argc == 4) {
        uint32_t indices[Q35_VIDEO_MAX_FRAMES];
        const double fps = atof(argv[3]);
        const uint32_t n = q35_video_sample(strtoull(argv[2], NULL, 10), fps, Q35_VIDEO_FPS, Q35_VIDEO_MAX_FRAMES, indices);
        if (!n) return 1;
        if (argv[1][0] == 's') {
            for (uint32_t i = 0; i < n; i++) printf("%u\n", indices[i]);
        } else {
            char text[64];
            for (uint32_t g = 0; g < (n + 1) / 2; g++) {
                if (q35_video_time_text(indices, n, g, fps, text, sizeof text) < 0) return 1;
                printf("%s\n", text);
            }
        }
        return 0;
    }
    if (!strcmp(argv[1], "size") && argc == 5) {
        uint32_t h, w;
        if (q35_video_frame_size((uint32_t)atoi(argv[2]), (uint32_t)atoi(argv[3]), (uint32_t)atoi(argv[4]),
                                 Q35_VIDEO_MAX_TOKENS, &h, &w) != 0) return 1;
        printf("%u %u\n", h, w);
        return 0;
    }
    if (!strcmp(argv[1], "pair") && argc == 7) {
        const uint32_t h = (uint32_t)atoi(argv[4]), w = (uint32_t)atoi(argv[5]);
        uint16_t *patches = q35_patchify_pair(read_file(argv[2], (size_t)h * w * 3), read_file(argv[3], (size_t)h * w * 3),
                                              h, w);
        if (!patches) return 1;
        FILE *file = fopen(argv[6], "wb");
        const size_t bytes = (size_t)(h / 16) * (w / 16) * 1536 * sizeof(uint16_t);
        if (!file || fwrite(patches, 1, bytes, file) != bytes) return 1;
        fclose(file);
        return 0;
    }
    return 2;
}

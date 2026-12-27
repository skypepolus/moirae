/*
 * The video decoder of the Qwen3.8 input frontend, for tests/test_qwen3_5_video_decode.py.
 *
 *   test_qwen3_5_video_decode info VIDEO                              (prints "width height frames fps")
 *   test_qwen3_5_video_decode frames VIDEO HEIGHT WIDTH OUT.rgb I...   (the frames at indices I, resized)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_5_image_prep.h"
#include "qwen3_5_video_decode.h"

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    Q35VideoInfo info;
    const char *why = "";
    if (q35_video_info(argv[2], &info, &why) != 0) {
        fprintf(stderr, "%s\n", why);
        return 1;
    }
    if (!strcmp(argv[1], "info") && argc == 3) {
        printf("%u %u %llu %.6f\n", info.width, info.height, (unsigned long long)info.frames, info.fps);
        return 0;
    }
    if (!strcmp(argv[1], "frames") && argc >= 7) {
        const uint32_t height = (uint32_t)atoi(argv[3]), width = (uint32_t)atoi(argv[4]), count = (uint32_t)(argc - 6);
        uint32_t *indices = malloc(count * sizeof *indices);
        for (uint32_t i = 0; i < count; i++) indices[i] = (uint32_t)atoi(argv[6 + i]);
        uint8_t *frames = q35_video_frames(
            argv[2], &info, indices, count, height, width,
            q35_resize_bicubic, &why);
        if (!frames) {
            fprintf(stderr, "%s\n", why);
            return 1;
        }
        FILE *file = fopen(argv[5], "wb");
        const size_t bytes = (size_t)count * height * width * 3;
        if (!file || fwrite(frames, 1, bytes, file) != bytes) return 1;
        fclose(file);
        return 0;
    }
    return 2;
}

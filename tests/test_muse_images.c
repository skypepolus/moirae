#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "muse_image.h"
#include "muse_images.h"
#include "muse_vision.h"

#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            fprintf( \
                stderr, "test_muse_images: check failed at line %d: %s\n", \
                __LINE__, #condition); \
            return 1; \
        } \
    } while (0)

struct MuseVision {
    int unused;
};

static struct MuseVision vision;
static uint32_t allocated_buffers;
static uint32_t released_buffers;
static uint32_t committed;
static uint32_t encoded;

MuseVision *musev_create(
    const char *path, uint32_t max_patches) {
    if (!path || max_patches != MUSE_MAX_IMAGE_PATCHES)
        return NULL;
    return &vision;
}

uint32_t musev_patch_values(const MuseVision *value) {
    (void)value;
    return MUSE_IMAGE_PATCH_VALUES;
}

uint32_t musev_output_width(const MuseVision *value) {
    (void)value;
    return 6656;
}

size_t musev_weight_bytes(const MuseVision *value) {
    (void)value;
    return 0;
}

int musev_encode(
    MuseVision *value, const uint16_t *patches,
    uint32_t grid_h, uint32_t grid_w, uint16_t *features) {
    (void)value;
    (void)patches;
    const size_t count =
        (size_t)grid_h * grid_w / 4;
    memset(
        features, 0,
        count * musev_output_width(&vision) * sizeof(*features));
    encoded++;
    return 0;
}

void *metal_allocate_buffer(size_t length) {
    void *buffer = calloc(1, length);
    if (buffer) allocated_buffers++;
    return buffer;
}

void *metal_buffer_contents(void *buffer) {
    return buffer;
}

void metal_release_buffer(void *buffer) {
    if (!buffer) return;
    free(buffer);
    released_buffers++;
}

void metal_commit_and_wait(void) {
    committed++;
}

static int remove_test_tree(
    const char *root, uint64_t session_id) {
    char images[4096], session[4096], sessions[4096], file[4200];
    int length = snprintf(
        images, sizeof images,
        "%s/session/%016llX/images",
        root, (unsigned long long)session_id);
    if (length < 0 || (size_t)length >= sizeof images)
        return -1;
    DIR *directory = opendir(images);
    if (!directory) return -1;
    struct dirent *entry;
    while ((entry = readdir(directory))) {
        if (!strcmp(entry->d_name, ".") ||
            !strcmp(entry->d_name, ".."))
            continue;
        length = snprintf(
            file, sizeof file, "%s/%s", images, entry->d_name);
        if (length < 0 || (size_t)length >= sizeof file ||
            unlink(file))
            return -1;
    }
    if (closedir(directory)) return -1;
    length = snprintf(
        session, sizeof session,
        "%s/session/%016llX",
        root, (unsigned long long)session_id);
    if (length < 0 || (size_t)length >= sizeof session)
        return -1;
    length = snprintf(
        sessions, sizeof sessions, "%s/session", root);
    if (length < 0 || (size_t)length >= sizeof sessions)
        return -1;
    return rmdir(images) || rmdir(session) ||
        rmdir(sessions) || rmdir(root);
}

static int write_media(
    uint64_t session_id, uint64_t first, uint32_t groups) {
    char directory[3072], path[4096];
    if (muse_image_path(
            session_id, 0, directory, sizeof directory, 1) ||
        moirae_make_tree(directory) ||
        muse_image_path(
            session_id, first, path, sizeof path, 0))
        return -1;
    FILE *file = fopen(path, "wb");
    MuseImageHeader header = {
        .grid_t = groups,
        .grid_h = 2,
        .grid_w = 2,
        .patch_values = MUSE_IMAGE_PATCH_VALUES,
    };
    memcpy(header.magic, MUSE_IMAGE_MAGIC, 8);
    const size_t values =
        (size_t)header.grid_t * header.grid_h * header.grid_w *
        header.patch_values;
    uint16_t *patches = calloc(values, sizeof(*patches));
    int complete =
        file && patches &&
        fwrite(&header, sizeof header, 1, file) == 1 &&
        fwrite(patches, sizeof(*patches), values, file) == values;
    if (file && fclose(file)) complete = 0;
    free(patches);
    return complete ? 0 : -1;
}

static int write_image(uint64_t session_id, uint64_t first) {
    return write_media(session_id, first, 1);
}

static int expect_count(
    MuseImages *images, uint32_t expected) {
    uint32_t count = UINT32_MAX;
    const MuseImage *list = muse_images_list(images, &count);
    CHECK(count == expected);
    CHECK(list);
    return 0;
}

static int sequential_prompts(
    MuseImages *images, uint64_t session_id) {
    uint32_t tokens[34] = {0};
    for (uint64_t turn = 0; turn < 17; turn++) {
        const uint64_t at = turn * 2;
        tokens[at] = MUSE_IMAGE_PATCH_TOKEN;
        CHECK(!write_image(session_id, at));
        CHECK(!muse_images_scan(
            images, tokens, at, at + 1));
        CHECK(!expect_count(images, 1));
        muse_images_reset(images);
        CHECK(!expect_count(images, 0));
    }
    return 0;
}

static int adjacent_images(
    MuseImages *images, uint64_t session_id) {
    uint32_t tokens[104] = {0};
    tokens[100] = MUSE_IMAGE_PATCH_TOKEN;
    tokens[101] = MUSE_IMAGE_END_TOKEN;
    tokens[102] = MUSE_IMAGE_START_TOKEN;
    tokens[103] = MUSE_IMAGE_PATCH_TOKEN;
    CHECK(!write_image(session_id, 100));
    CHECK(!write_image(session_id, 103));
    CHECK(!muse_images_scan(images, tokens, 100, 104));
    CHECK(!expect_count(images, 2));
    muse_images_reset(images);
    return 0;
}

static int prompt_limits(
    MuseImages *images, uint64_t session_id) {
    uint32_t tokens[234] = {0};
    for (uint32_t index = 0; index < 17; index++)
        tokens[200 + index * 2] = MUSE_IMAGE_PATCH_TOKEN;
    for (uint32_t index = 0; index < 17; index++)
        CHECK(!write_image(
            session_id, 200 + (uint64_t)index * 2));
    CHECK(!muse_images_scan(images, tokens, 200, 232));
    CHECK(!expect_count(images, 16));
    muse_images_reset(images);

    CHECK(muse_images_scan(images, tokens, 200, 234) == -1);
    CHECK(!expect_count(images, 0));
    return 0;
}

static int temporal_video(
    MuseImages *images, uint64_t session_id) {
    uint32_t tokens[307] = {0};
    tokens[300] = MUSE_VIDEO_START_TOKEN;
    tokens[301] = 328;
    tokens[302] = MUSE_VIDEO_PATCH_TOKEN;
    tokens[303] = MUSE_VIDEO_SEPARATOR_TOKEN;
    tokens[304] = 329;
    tokens[305] = MUSE_VIDEO_PATCH_TOKEN;
    tokens[306] = MUSE_VIDEO_END_TOKEN;
    CHECK(!write_media(session_id, 302, 2));
    CHECK(!muse_images_scan(images, tokens, 300, 307));
    uint32_t count = 0;
    const MuseImage *media = muse_images_list(images, &count);
    CHECK(count == 2);
    CHECK(media[0].first == 302);
    CHECK(media[1].first == 305);
    CHECK(media[0].length == 1 && media[1].length == 1);
    muse_images_reset(images);
    return 0;
}

int main(void) {
    char root[] = "/tmp/muse-images-XXXXXX";
    CHECK(mkdtemp(root));
    CHECK(!setenv("MOIRAE_PATH", root, 1));
    CHECK(!setenv(
        "MOIRAE_MUSE_VISION_WEIGHTS",
        "/tmp/muse-vision-stub.aot", 1));

    const uint64_t session_id = 0x0123456789ABCDEF;
    MuseImages *images = muse_images_create(session_id);
    CHECK(images);
    CHECK(!sequential_prompts(images, session_id));
    CHECK(!adjacent_images(images, session_id));
    CHECK(!prompt_limits(images, session_id));
    CHECK(!temporal_video(images, session_id));
    CHECK(allocated_buffers == released_buffers);
    CHECK(committed == 21);
    CHECK(encoded == 53);
    free(images);

    CHECK(!remove_test_tree(root, session_id));
    unsetenv("MOIRAE_MUSE_VISION_WEIGHTS");
    unsetenv("MOIRAE_PATH");
    puts("test_muse_images: passed");
    return 0;
}

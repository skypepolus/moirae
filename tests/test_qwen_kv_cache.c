#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int prepare_temp_kv_cache_path(uint64_t session_id, char* path, size_t path_size);
void* create_temp_kv_cache(const char* path, size_t size, int* created);
void* map_unnamed_kv_cache(uint64_t session_id, size_t size);

/* MOIRAE_TMP moves the cache files, creating the directory; /tmp is the default; a relative path is refused. */
static int check_moirae_tmp(void) {
    char root[] = "/tmp/moirae-kv-test.XXXXXX", wanted[512], path[512], again[512];
    if (!mkdtemp(root)) return 1;
    unsetenv("MOIRAE_TMP");
    if (prepare_temp_kv_cache_path(7, path, sizeof path) != 0 || strncmp(path, "/tmp/moirae-kv-", 15) != 0) {
        fprintf(stderr, "test_qwen_kv_cache: the default is not /tmp\n");
        return 1;
    }
    snprintf(wanted, sizeof wanted, "%s/nested/cache//", root);
    setenv("MOIRAE_TMP", wanted, 1);
    snprintf(wanted, sizeof wanted, "%s/nested/cache/moirae-kv-", root);
    int created = 0;
    void* map = NULL;
    if (prepare_temp_kv_cache_path(7, path, sizeof path) != 0 || strncmp(path, wanted, strlen(wanted)) != 0 ||
        !(map = create_temp_kv_cache(path, 4096, &created))) {
        fprintf(stderr, "test_qwen_kv_cache: MOIRAE_TMP was not used\n");
        return 1;
    }
    munmap(map, 4096);
    unlink(path);
    setenv("MOIRAE_TMP", "relative/cache", 1);
    if (prepare_temp_kv_cache_path(7, again, sizeof again) == 0) {
        fprintf(stderr, "test_qwen_kv_cache: a relative MOIRAE_TMP was accepted\n");
        return 1;
    }
    unsetenv("MOIRAE_TMP");
    char command[600];
    snprintf(command, sizeof command, "rm -rf '%s'", root);
    return system(command) != 0;
}

/* A cache without a name is zero-filled and writable, and its directory holds no file for it. */
static int check_unnamed(void) {
    char root[] = "/tmp/moirae-kv-test.XXXXXX";
    if (!mkdtemp(root)) return 1;
    setenv("MOIRAE_TMP", root, 1);
    const size_t size = 1 << 20;
    uint8_t* map = map_unnamed_kv_cache(9, size);
    unsetenv("MOIRAE_TMP");
    int failed = !map;
    if (map) {
        for (size_t i = 0; i < size; i++) failed |= map[i] != 0;
        map[0] = 1;
        map[size - 1] = 2;
        failed |= map[0] != 1 || map[size - 1] != 2;
        failed |= rmdir(root) != 0;  /* refused while a file is left in it */
        munmap(map, size);
    } else {
        rmdir(root);
    }
    if (failed) fprintf(stderr, "test_qwen_kv_cache: the unnamed cache is not zero-filled scratch without a file\n");
    return failed;
}

int main(void) {
    if (check_moirae_tmp() != 0 || check_unnamed() != 0) return 1;
    unsetenv("MOIRAE_TMP");
    char first_path[256], second_path[256];
    size_t size = 16384;
    if (prepare_temp_kv_cache_path(1, first_path, sizeof(first_path)) != 0 ||
        prepare_temp_kv_cache_path(2, second_path, sizeof(second_path)) != 0) return 1;
    int created = 0;
    uint32_t* first = create_temp_kv_cache(first_path, size, &created);
    if (!first) return 1;
    int collision_created = 1;
    if (create_temp_kv_cache(first_path, size, &collision_created) != NULL ||
        collision_created != 0) {
        fprintf(stderr, "test_qwen_kv_cache: existing cache was not protected\n");
        munmap(first, size);
        unlink(first_path);
        return 1;
    }
    uint32_t* second = create_temp_kv_cache(second_path, size, &created);
    if (!second) {
        munmap(first, size);
        unlink(first_path);
        return 1;
    }

    struct stat st;
    first[0] = 123;
    second[0] = 456;
    int failed = strcmp(first_path, second_path) == 0 ||
                 first[0] != 123 || second[0] != 456 ||
                 stat(first_path, &st) != 0 || st.st_size != (off_t)size ||
                 (st.st_mode & 0777) != 0600;
    if (munmap(first, size) != 0 || munmap(second, size) != 0 ||
        unlink(first_path) != 0 || unlink(second_path) != 0) {
        perror("test_qwen_kv_cache: cleanup failed");
        return 1;
    }
    if (failed || access(first_path, F_OK) == 0 || access(second_path, F_OK) == 0) {
        fprintf(stderr, "test_qwen_kv_cache: temporary caches are not isolated\n");
        return 1;
    }
    puts("test_qwen_kv_cache: passed");
    return 0;
}

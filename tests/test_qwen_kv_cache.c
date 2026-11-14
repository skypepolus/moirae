#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int prepare_temp_kv_cache_path(uint64_t session_id, char* path, size_t path_size);
void* create_temp_kv_cache(const char* path, size_t size, int* created);

int main(void) {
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

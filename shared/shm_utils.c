#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdint.h>
#include "moirae_paths.h"
#include "shm_ipc_protocol.h"

int prepare_temp_kv_cache_path(uint64_t session_id, char* path, size_t path_size) {
    uint64_t random_value;
    arc4random_buf(&random_value, sizeof(random_value));
    char directory[4096];
    if (moirae_tmp_path(directory, sizeof directory) != 0 || moirae_make_tree(directory) != 0) {
        fprintf(stderr, "[KV] Cannot use the temporary directory %s.\n", directory);
        return -1;
    }
    int n = snprintf(path, path_size, "%s/moirae-kv-%016llX-%016llX", directory,
                     (unsigned long long)session_id, (unsigned long long)random_value);
    if (n < 0 || (size_t)n >= path_size) {
        fprintf(stderr, "[KV] Temporary cache path is too long.\n");
        return -1;
    }
    return 0;
}

void* create_temp_kv_cache(const char* path, size_t size, int* created) {
    if (!path || !created || size == 0) {
        fprintf(stderr, "[KV] Invalid temporary cache path or size.\n");
        return NULL;
    }
    *created = 0;
    int fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        perror("[KV] Failed to create temporary cache");
        return NULL;
    }
    *created = 1;
    void* ptr = MAP_FAILED;
    struct statfs filesystem;
    if (fstatfs(fd, &filesystem) != 0) {
        perror("[KV] Failed to inspect temporary cache filesystem");
        close(fd);
        unlink(path);
        *created = 0;
        return NULL;
    }
    const uint64_t free_bytes = filesystem.f_bavail > 0
        ? (uint64_t)filesystem.f_bavail * (uint64_t)filesystem.f_bsize
        : 0;
    const uint64_t disk_margin = (uint64_t)1024 * 1024 * 1024;
    if (size > UINT64_MAX - disk_margin || free_bytes < (uint64_t)size + disk_margin) {
        fprintf(stderr,
                "[KV] Temporary cache needs %.1f GiB plus 1 GiB margin, but its filesystem has %.1f GiB free.\n",
                (double)size / (1024.0 * 1024.0 * 1024.0),
                (double)free_bytes / (1024.0 * 1024.0 * 1024.0));
        close(fd);
        unlink(path);
        *created = 0;
        return NULL;
    }
    if (ftruncate(fd, (off_t)size) != 0) {
        perror("[KV] Failed to size temporary cache");
    } else {
        ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) perror("[KV] Failed to map temporary cache");
    }
    close(fd);
    if (ptr == MAP_FAILED) {
        if (*created) {
            unlink(path);
            *created = 0;
        }
        return NULL;
    }
    return ptr;
}

/*
 * Maps `size` zero-filled bytes of a temporary cache whose file has no name once it is mapped, so that
 * nothing is left behind however the process ends. For a live cache whose durable form is kept elsewhere,
 * and for scratch.
 */
void* map_unnamed_kv_cache(uint64_t session_id, size_t size) {
    char path[4096];
    int created = 0;
    if (prepare_temp_kv_cache_path(session_id, path, sizeof(path)) != 0) return NULL;
    void* ptr = create_temp_kv_cache(path, size, &created);
    if (created && unlink(path) != 0) perror("[KV] Failed to unlink temporary cache");
    return ptr;
}

/*
 * Maps a key/value cache that outlives the backend. An existing file of exactly
 * `size` bytes is kept and *reused is set; anything else is replaced by a fresh
 * zero-filled one. Only the pages a session writes take disk space.
 */
void* map_persistent_kv_cache(const char* path, size_t size, int* reused) {
    if (!path || !reused || size == 0) {
        fprintf(stderr, "[KV] Invalid persistent cache path or size.\n");
        return NULL;
    }
    *reused = 0;
    int fd = open(path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        perror("[KV] Failed to open persistent cache");
        return NULL;
    }
    struct stat info;
    if (fstat(fd, &info) != 0) {
        perror("[KV] Failed to inspect persistent cache");
        close(fd);
        return NULL;
    }
    if ((size_t)info.st_size == size) {
        *reused = 1;
    } else if (ftruncate(fd, 0) != 0 || ftruncate(fd, (off_t)size) != 0) {
        perror("[KV] Failed to size persistent cache");
        close(fd);
        return NULL;
    }
    void* ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        perror("[KV] Failed to map persistent cache");
        return NULL;
    }
    return ptr;
}

void* create_shared_memory(const char* name, size_t size, int* fd_out) {
    int fd = shm_open(name, O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        perror("shm_open failed");
        return NULL;
    }
    if (fchmod(fd, 0600) == -1) {
        fprintf(stderr, "[KV] fchmod failed; shared memory may keep a wider mode\n");
    }
    
    size_t aligned_size = (size + PAGE_SIZE_BYTES - 1) & ~(PAGE_SIZE_BYTES - 1);
    
    // Check if the memory region is newly created (size == 0)
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size == 0) {
        if (ftruncate(fd, aligned_size) == -1) {
            perror("ftruncate failed");
            close(fd);
            return NULL;
        }
    }
    
    void* ptr = mmap(0, aligned_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap failed");
        close(fd);
        return NULL;
    }
    
    if (fd_out) *fd_out = fd;
    return ptr;
}

void* map_readonly_aot_file(const char* filepath, size_t* out_size) {
    int fd = open(filepath, O_RDONLY);
    if (fd < 0) {
        perror("open aot file failed");
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) < 0) {
        perror("fstat failed");
        close(fd);
        return NULL;
    }

    void* ptr = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    
    if (ptr == MAP_FAILED) {
        perror("mmap aot file failed");
        return NULL;
    }

    if (out_size) *out_size = st.st_size;
    return ptr;
}

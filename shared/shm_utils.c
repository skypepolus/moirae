#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "shm_ipc_protocol.h"

void* create_shared_memory(const char* name, size_t size, int* fd_out) {
    int fd = shm_open(name, O_CREAT | O_RDWR, 0666);
    if (fd < 0) {
        perror("shm_open failed");
        return NULL;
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

#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "kanana_config.h"
#include "kanana_weights.h"

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <deepseek-v2-fp16-aot>\n", argv[0]);
        return 2;
    }
    int fd = open(argv[1], O_RDONLY);
    struct stat status;
    if (fd < 0 || fstat(fd, &status) || status.st_size <= 0) return 1;
    void *map = mmap(NULL, (size_t)status.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    KananaWeights weights;
    int result = map == MAP_FAILED || kanana_map_weights(map, (size_t)status.st_size, &weights);
    if (map != MAP_FAILED) munmap(map, (size_t)status.st_size);
    if (result) {
        fprintf(stderr, "Kanana-2 AOT contract validation failed\n");
        return 1;
    }
    printf("Kanana-2 AOT contract valid: %d tensors; MLA KV cache at %d tokens: %llu bytes\n",
           KANANA_TENSORS, KANANA_CONTEXT, (unsigned long long)kanana_kv_bytes(KANANA_CONTEXT));
    return 0;
}

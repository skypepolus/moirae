#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "deepseek_v2_config.h"
#include "deepseek_v2_weights.h"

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
    DeepseekV2Weights weights;
    int result = map == MAP_FAILED || deepseek_v2_map_weights(map, (size_t)status.st_size, &weights);
    if (map != MAP_FAILED) munmap(map, (size_t)status.st_size);
    if (result) {
        fprintf(stderr, "DeepSeek-V2 AOT contract validation failed\n");
        return 1;
    }
    printf("DeepSeek-V2 AOT contract valid: 5291 tensors; MLA KV cache at 131072 tokens: %llu bytes\n",
           (unsigned long long)deepseek_v2_kv_bytes(DEEPSEEK_V2_CONTEXT));
    return 0;
}

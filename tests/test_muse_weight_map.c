#include <stdio.h>

#include "muse_weights.h"

void *map_readonly_aot_file(
    const char *filepath, size_t *out_size);

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    size_t size = 0;
    void *map = map_readonly_aot_file(argv[1], &size);
    if (!map) return 1;
    MuseWeights weights;
    return muse_map_weights(map, size, &weights) ? 1 : 0;
}

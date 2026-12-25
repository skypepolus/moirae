#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "moirae_generation_limit.h"

static void test_parse(void) {
    uint32_t limit = 0;
    assert(moirae_parse_generation_limit(NULL, &limit) == 0);
    assert(limit == 8192);
    assert(moirae_parse_generation_limit("", &limit) == 0);
    assert(limit == 8192);

    assert(moirae_parse_generation_limit("1", &limit) == 0 && limit == 1);
    assert(moirae_parse_generation_limit("512", &limit) == 0 && limit == 512);
    assert(moirae_parse_generation_limit("8192", &limit) == 0 && limit == 8192);
    assert(moirae_parse_generation_limit("4294967295", &limit) == 0 &&
           limit == UINT32_MAX);

    assert(moirae_parse_generation_limit("0", &limit) == -1);
    assert(limit == MOIRAE_DEFAULT_GENERATION_LIMIT);
    assert(moirae_parse_generation_limit("-1", &limit) == -1);
    assert(moirae_parse_generation_limit("512x", &limit) == -1);
    assert(moirae_parse_generation_limit("4294967296", &limit) == -1);
    assert(moirae_parse_generation_limit("18446744073709551616", &limit) == -1);
}

static void test_parse_with_default(void) {
    uint32_t limit = 0;
    /* Muse's default: a quarter of its 1M-position context limit. */
    assert(moirae_parse_generation_limit_with_default(NULL, 1048576u / 4u, &limit) == 0);
    assert(limit == 262144);
    assert(moirae_parse_generation_limit_with_default("", 1048576u / 4u, &limit) == 0);
    assert(limit == 262144);
    /* An explicit value still wins over the supplied default. */
    assert(moirae_parse_generation_limit_with_default("512", 262144, &limit) == 0 &&
           limit == 512);
    /* Invalid values report an error and leave the default in place. */
    assert(moirae_parse_generation_limit_with_default("0", 262144, &limit) == -1);
    assert(limit == 262144);
    assert(moirae_parse_generation_limit_with_default("512x", 1, &limit) == -1);
    assert(limit == 1);
}

static void test_effective_limit(void) {
    assert(moirae_effective_generation_limit(8192, 65536, 65536) == 8192);
    assert(moirae_effective_generation_limit(8192, 65536, 65536) == 8192);
    assert(moirae_effective_generation_limit(4096, 4096, 65536) == 3072);
    assert(moirae_effective_generation_limit(4096, 65536, 4096) == 3072);
    assert(moirae_effective_generation_limit(512, 65536, 65536) == 512);

    assert(moirae_effective_generation_limit(4096, 0, 65536) == 0);
    assert(moirae_effective_generation_limit(4096, 1, 1) == 0);
    assert(moirae_effective_generation_limit(4096, 2, 2) == 1);
    assert(moirae_effective_generation_limit(4096, 3, 3) == 2);
    assert(moirae_effective_generation_limit(4096, 4, 4) == 3);
    assert(moirae_effective_generation_limit(UINT32_MAX, UINT64_MAX, UINT64_MAX) ==
           UINT32_MAX);
}

int main(void) {
    test_parse();
    test_parse_with_default();
    test_effective_limit();
    puts("test_generation_limit: ok");
    return 0;
}

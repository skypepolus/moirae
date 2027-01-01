#ifndef MOIRAE_MEMORY_H
#define MOIRAE_MEMORY_H

/*
 * Fixed-memory helpers. A backend works out its worst case from the model
 * configuration, reserves it once at start-up and never allocates again.
 * Reserved pages cost nothing until they are written.
 */

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

static inline size_t moirae_page_round(size_t bytes) {
    const size_t page = (size_t)getpagesize();
    return (bytes + page - 1) & ~(page - 1);
}

/* Zero-filled and page-aligned, so a Metal buffer can wrap it. */
static inline void *moirae_reserve(size_t bytes) {
    if (bytes == 0 || bytes > SIZE_MAX - (size_t)getpagesize()) return NULL;
    void *memory = mmap(NULL, moirae_page_round(bytes),
                        PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    return memory == MAP_FAILED ? NULL : memory;
}

static inline void moirae_unreserve(void *memory, size_t bytes) {
    if (memory) munmap(memory, moirae_page_round(bytes));
}

/* Whether `bytes` fit in physical memory; 1 where that is unknown. */
static inline int moirae_fits_in_memory(uint64_t bytes) {
    uint64_t physical = 0;
    size_t length = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &length, NULL, 0) != 0)
        return 1;
    return physical == 0 || bytes <= physical;
}

/*
 * A reservation always succeeds, even beyond physical memory, so the
 * worst case must be compared with the machine explicitly.
 */
static inline int moirae_budget_check(
    const char *engine, uint64_t mapped_bytes, uint64_t reserved_bytes
) {
    uint64_t physical = 0;
    size_t length = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &length, NULL, 0) != 0)
        physical = 0;
    const double mib = 1048576.0;
    const uint64_t total = mapped_bytes + reserved_bytes;
    fprintf(stderr,
            "[%s] Memory budget: %.1f MiB mapped weights + %.1f MiB reserved"
            " = %.1f MiB of %.0f MiB physical.\n",
            engine, (double)mapped_bytes / mib, (double)reserved_bytes / mib,
            (double)total / mib, (double)physical / mib);
    if (physical != 0 && total > physical) {
        fprintf(stderr, "[%s] The worst case does not fit in memory.\n",
                engine);
        return -1;
    }
    return 0;
}

#endif

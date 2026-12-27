#ifndef MOIRAE_GENERATION_LIMIT_H
#define MOIRAE_GENERATION_LIMIT_H

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>

#define MOIRAE_DEFAULT_GENERATION_LIMIT 8192u

/* Like moirae_parse_generation_limit, but the unset/empty default is the
 * caller-supplied one, so an engine whose context limit differs from the
 * shared default (e.g. Muse's 1M-position window) can derive its ceiling
 * from that limit instead of inheriting 8192. */
static inline int moirae_parse_generation_limit_with_default(
        const char* configured, uint32_t default_limit, uint32_t* limit) {
    *limit = default_limit;
    if (!configured || !*configured) return 0;

    errno = 0;
    char* end = NULL;
    unsigned long long parsed = strtoull(configured, &end, 10);
    if (errno == ERANGE || end == configured || *end || parsed == 0 || parsed > UINT32_MAX) {
        return -1;
    }

    *limit = (uint32_t)parsed;
    return 0;
}

static inline int moirae_parse_generation_limit(const char* configured, uint32_t* limit) {
    return moirae_parse_generation_limit_with_default(
        configured, MOIRAE_DEFAULT_GENERATION_LIMIT, limit);
}

/*
 * A reply may use at most three quarters of the smaller available context and
 * history headroom. The ceiling bounds normal replies; the environment
 * override may raise it without allowing generation to consume the whole
 * remaining context.
 */
static inline uint32_t moirae_effective_generation_limit(
        uint32_t ceiling, uint64_t context_remaining, uint64_t history_remaining) {
    uint64_t remaining = context_remaining < history_remaining
        ? context_remaining : history_remaining;
    uint64_t dynamic = (remaining / 4) * 3 + ((remaining % 4) * 3) / 4;
    return (uint32_t)(dynamic < ceiling ? dynamic : ceiling);
}

#endif

#include <assert.h>
#include <stdint.h>

#define MOIRAE_ACTIVE_CONTEXT_LIMIT 131072u
#include "granite_config.h"

int main(void) {
    assert(GRANITE_TRANSMLA);
    uint64_t ordinary = (uint64_t)GRANITE_LAYERS * 2 * GRANITE_KV_WIDTH * sizeof(uint16_t);
    assert(granite_mla_kv_bytes(1) * 2 == ordinary);
    assert(granite_mla_kv_bytes(131072) ==
           10ull * 1024 * 1024 * 1024);
    assert(!granite_mla_ranks_fit(0, 896));
    assert(!granite_mla_ranks_fit(897, 895));
    assert(!granite_mla_ranks_fit(767, 1025));
#if GRANITE_MLA_QUANTIZED
    assert(granite_mla_ranks_fit(768, 1024));
    assert(granite_mla_ranks_fit(785, 1007));
    assert(!granite_mla_ranks_fit(785, 1008));
    assert(!granite_mla_ranks_fit(448, 448));
#if GRANITE_MLA_LATENT_BITS == 4
    assert(GRANITE_MLA_KV_RANK % 4 == 0);
    assert(GRANITE_MLA_KV_CACHE_BYTES ==
           GRANITE_MLA_KV_RANK / 4 * sizeof(uint32_t) + 128 * sizeof(uint16_t));
#endif
#else
    assert(granite_mla_ranks_fit(305, 591));
    assert(!granite_mla_ranks_fit(305, 592));
    assert(!granite_mla_ranks_fit(785, 1007));
#endif
    return 0;
}

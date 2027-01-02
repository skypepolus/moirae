/*
 * muse_attention_flash on the Metal 4 tensor products, for FP16 keys and values: the prompt attention of a
 * layer whose cache is not packed. The bindings and parameters are those of muse_attention_flash_128: a
 * key before the chunk comes from the cache, a flat [position] or a ring of `window` slots, and a key of
 * the chunk from its own rows.
 *
 * MUSE_FLASH_TENSOR_SIMDS SIMD groups take MUSE_FLASH_TENSOR_QUERIES queries of a head and all of its
 * output dimensions. S = Q K^T is taken 64 keys at a time; the online softmax keeps the 16-key steps of
 * muse_attention_flash, so a weight is rounded to half against the same kind of running maximum. The
 * accumulator is the P V product's cooperative tensor: a thread rescales the elements it owns when a
 * query's maximum grew and divides them by the query's sum at the end.
 *
 * Tiles whose keys every query of a full block sees take static shapes and no mask. Where no maximum of
 * the block grew after such a tile's first step, its 64 weights are on one scale and P V is one product
 * instead of four; the product adds its terms 16 at a time, so the result is the same to the bit
 * (MUSE_FLASH_TENSOR_STEPWISE builds the kernel without that path, for tests/test_muse_flash_tensor.py).
 *
 * Tiles start at multiples of 64 positions and steps at multiples of 16, whatever the chunk, the block
 * and the window, so a query's keys fall into the same steps however a prompt is cut into chunks, and its
 * output is the same to the bit. (A product taken in two runs adds up differently unless the runs end at
 * multiples of 16 keys.) Keys stop being next to each other in memory at the first row of the chunk and
 * where a ring wraps. S is taken piece by piece. A step that such a boundary cuts, or that the block's
 * last key ends early, has its values gathered into threadgroup memory, zeros standing for the keys it
 * lacks; the other steps read theirs in place. A step can hold keys that no query of the block sees;
 * their weights are zero, and in a ring they are the keys of later positions, which is why a cache must
 * hold finite values.
 *
 * The products add in blocks of 16 where the SIMD-group matrices add one term at a time, so the results
 * are not those of muse_attention_flash bit for bit; the error against a double-precision reference is
 * the same.
 *
 * The layout of a cooperative tensor is the implementation's. muse_attention_flash_tensor_layout reports
 * it, and the host uses this kernel only where a thread owns its elements in runs of four that share a
 * query.
 */
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "muse_config.h"

struct MuseFlashTensorParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint first_position;
    uint tokens;
    uint window;
};

#define MUSE_TF_DIM MUSE_HEAD_DIM
#define MUSE_TF_QUERIES MUSE_FLASH_TENSOR_QUERIES
#define MUSE_TF_SIMDS MUSE_FLASH_TENSOR_SIMDS
#define MUSE_TF_KEYS 64u   /* keys to a tile of S */
#define MUSE_TF_STEP 16u   /* keys to a softmax and P V step */
#define MUSE_TF_OWNED MUSE_FLASH_TENSOR_OWNED
#define MUSE_TF_SIMD_ROWS (MUSE_TF_QUERIES / MUSE_TF_SIMDS)  /* queries a SIMD group normalizes */
#define MUSE_TF_LANES (32u / MUSE_TF_SIMD_ROWS)              /* lanes to a query */
#define MUSE_TF_LANE_KEYS (MUSE_TF_STEP / MUSE_TF_LANES)     /* keys of a step to a lane */

static_assert(MUSE_TF_QUERIES % MUSE_TF_SIMDS == 0 && 32u % MUSE_TF_SIMD_ROWS == 0 &&
              MUSE_TF_STEP % MUSE_TF_LANES == 0 && MUSE_TF_OWNED % 4 == 0 &&
              MUSE_TF_OWNED * 32u * MUSE_TF_SIMDS == MUSE_TF_QUERIES * MUSE_TF_DIM,
              "the lanes of a SIMD group must share its queries and the keys of a step evenly");

typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> MuseFlashEdgeTile;
typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> MuseFlashEdgeWeights;
typedef tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> MuseFlashEdgeScores;
typedef execution_simdgroups<MUSE_TF_SIMDS> MuseFlashScope;
/* One descriptor for every P V product: they all accumulate into the same cooperative tensor. */
typedef mpp::tensor_ops::matmul2d<
    mpp::tensor_ops::matmul2d_descriptor(MUSE_TF_QUERIES, MUSE_TF_DIM, static_cast<int>(dynamic_extent),
                                         false, false, true,
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
    MuseFlashScope> MuseFlashValueProduct;

/* For each thread, the query << 16 | channel of every P V element it owns, or UINT_MAX. One threadgroup. */
kernel void muse_attention_flash_tensor_layout(device uint *layout [[buffer(0)]],
                                               ushort tid [[thread_index_in_threadgroup]]) {
    MuseFlashValueProduct product;
    auto owned = product.get_destination_cooperative_tensor<MuseFlashEdgeWeights, MuseFlashEdgeTile, float>();
    for (uint16_t i = 0; i < MUSE_TF_OWNED; i++) {
        uint at = UINT_MAX;
        if (owned.get_capacity() == MUSE_TF_OWNED && owned.is_valid_element(i)) {
            auto index = owned.get_multidimensional_index(i);
            at = uint(index[1]) << 16 | uint(index[0]);
        }
        layout[tid * MUSE_TF_OWNED + i] = at;
    }
}

struct MuseFlashTensorState {
    float running_max, running_sum;
};

/* What a lane needs to tell which keys of a tile its query sees. */
struct MuseFlashTensorView {
    uint position;  /* of the query */
    uint window;    /* 0: every key up to the query */
    uint first;     /* position of the tile's first key */
    uint count;     /* keys in the tile */
    bool active;    /* the query exists */
};

/* The softmax of a step's 16 keys for a lane, which takes MUSE_TF_LANE_KEYS of them for its query. The
 * weights, [query][64] over the tile, are relative to the running maximum as it stands after these keys;
 * the factor returned brings what was accumulated before them to that scale. `offset` is the step's first
 * key within the tile. */
template <bool Masked>
static inline float muse_flash_tensor_softmax(thread MuseFlashTensorState &state, threadgroup const float *scores,
                                              threadgroup half *weights, uint row, uint part, float scale,
                                              uint offset, MuseFlashTensorView view) {
    const uint base = part * MUSE_TF_LANE_KEYS;
    float x[MUSE_TF_LANE_KEYS], tile_max = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint e = 0; e < MUSE_TF_LANE_KEYS; e++) {
        const uint index = offset + base + e, at = view.first + index;
        const bool visible = !Masked || (view.active && index < view.count && at <= view.position &&
                                         (view.window == 0 || at + view.window > view.position));
        x[e] = visible ? scores[row * MUSE_TF_KEYS + index] * scale : -INFINITY;
        tile_max = max(tile_max, x[e]);
    }
    #pragma clang loop unroll(full)
    for (ushort peer = 1; peer < MUSE_TF_LANES; peer <<= 1) tile_max = max(tile_max, simd_shuffle_xor(tile_max, peer));
    const float new_max = max(state.running_max, tile_max);
    const float reference = new_max == -INFINITY ? 0.0f : new_max;  /* a row with nothing to see yet */
    const float correction = exp2(state.running_max - reference);
    state.running_max = new_max;
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint e = 0; e < MUSE_TF_LANE_KEYS; e++) {
        const float weight = exp2(x[e] - reference);
        sum += weight;
        weights[row * MUSE_TF_KEYS + offset + base + e] = half(weight);
    }
    state.running_sum = state.running_sum * correction + sum;  /* this lane's share of the query's sum */
    return correction;
}

/* Brings what a thread has accumulated to the scale of the next weights: `factors` holds, for each query,
 * what its maximum's growth calls for, 1 where it did not grow. */
template <typename Accumulator>
static inline void muse_flash_tensor_rescale(thread Accumulator &accumulator, thread const uint *owners,
                                             threadgroup const float *factors) {
    #pragma clang loop unroll(full)
    for (uint16_t run = 0; run < MUSE_TF_OWNED / 4; run++) {
        const float factor = factors[owners[run]];
        if (factor != 1.0f) {
            #pragma clang loop unroll(full)
            for (uint16_t i = run * 4; i < run * 4 + 4; i++) accumulator[i] = accumulator[i] * factor;
        }
    }
}

/* Where a tile lies: its first key and that key's row in the cache, a ring of `window` rows or all of them. */
struct MuseFlashTensorPlace {
    uint tile, slot, first_position, window;
};

/* The cache row of position `at` of the tile, without a division: a tile spans few laps of a ring. */
static inline uint muse_flash_tensor_slot(MuseFlashTensorPlace place, uint at) {
    uint slot = place.slot + (at - place.tile);
    if (place.window) while (slot >= place.window) slot -= place.window;
    return slot;
}

/* Where the keys from `from` stop being next to each other in memory, at most `limit`. */
static inline uint muse_flash_tensor_run(MuseFlashTensorPlace place, uint from, uint limit) {
    if (from >= place.first_position) return limit;
    uint stop = min(limit, place.first_position);
    if (place.window) stop = min(stop, from + (place.window - muse_flash_tensor_slot(place, from)));
    return stop;
}

/* The row of position `at` of the tile: in the chunk, or in the cache. */
static inline device half *muse_flash_tensor_row(MuseFlashTensorPlace place, device half *cache, device half *fresh,
                                                 uint at, ulong stride, uint offset) {
    if (at >= place.first_position) return fresh + (at - place.first_position) * stride + offset;
    return cache + muse_flash_tensor_slot(place, at) * stride + offset;
}

kernel void muse_attention_flash_tensor(
    device half *out [[buffer(0)]], device half *q [[buffer(1)]],
    device half *k_cache [[buffer(2)]], device half *v_cache [[buffer(3)]],
    device const half *gate [[buffer(4)]],
    device half *new_keys [[buffer(5)]], device half *new_values [[buffer(6)]],
    constant MuseFlashTensorParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint HD = MUSE_TF_DIM, QUERIES = MUSE_TF_QUERIES, KEYS = MUSE_TF_KEYS;
    constexpr uint STEP = MUSE_TF_STEP, OWNED = MUSE_TF_OWNED;
    typedef tensor<device half, extents<int32_t, HD, QUERIES>, tensor_inline> QueryTile;
    typedef tensor<device half, extents<int32_t, HD, KEYS>, tensor_inline> KeyTile;
    typedef tensor<device half, extents<int32_t, HD, STEP>, tensor_inline> ValueTile;
    typedef tensor<threadgroup float, extents<int32_t, KEYS, QUERIES>, tensor_inline> ScoreTile;
    typedef tensor<threadgroup half, extents<int32_t, STEP, QUERIES>, tensor_inline> WeightTile;
    typedef tensor<device half, extents<int32_t, HD, KEYS>, tensor_inline> WholeValueTile;
    typedef tensor<threadgroup half, extents<int32_t, KEYS, QUERIES>, tensor_inline> WholeWeightTile;
    typedef mpp::tensor_ops::matmul2d_descriptor::mode mode;
    threadgroup float scores[QUERIES * KEYS];
    threadgroup half weights[QUERIES * KEYS];
    threadgroup float factors[KEYS / STEP * QUERIES];  /* of each step, to each query */
    threadgroup uint changes[MUSE_TF_SIMDS];
    threadgroup half staged[STEP * HD] __attribute__((aligned(16)));  /* the values of a step cut in memory */

    const uint head = group.y, kv_head = head / (p.heads / p.kv_heads);
    const uint block_first = group.x * QUERIES;
    if (block_first >= p.tokens) return;
    const uint query_count = min(QUERIES, p.tokens - block_first);
    const uint simd = tid / 32, lane = tid % 32;
    const uint row = simd * MUSE_TF_SIMD_ROWS + lane / MUSE_TF_LANES, part = lane % MUSE_TF_LANES;
    const uint block_position = p.first_position + block_first;  /* of the block's first query */
    const uint block_last = block_position + query_count - 1;
    const ulong stride = (ulong)p.kv_heads * HD;
    const float scale = 1.4426950408889634f / sqrt(float(HD));  /* softmax runs in base 2 */
    MuseFlashTensorView view = {block_position + row, p.window, 0, 0, block_first + row < p.tokens};
    /* The first key that any query of the block sees, and the first that all of a full block see. */
    const uint any_from = p.window && block_position >= p.window ? block_position + 1 - p.window : 0;
    const uint all_from = p.window && block_position + QUERIES > p.window ? block_position + QUERIES - p.window : 0;

    MuseFlashValueProduct value_product;
    auto accumulator = value_product.get_destination_cooperative_tensor<MuseFlashEdgeWeights, MuseFlashEdgeTile, float>();
    uint owners[OWNED / 4];  /* the query of each run of four elements this thread owns */
    #pragma clang loop unroll(full)
    for (uint16_t run = 0; run < OWNED / 4; run++)
        owners[run] = uint(accumulator.get_multidimensional_index(run * 4)[1]);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < OWNED; i++) accumulator[i] = 0.0f;

    device half *q_ptr = q + ((ulong)block_first * p.heads + head) * HD;
    MuseFlashTensorState state = {-INFINITY, 0.0f};

    const uint offset = kv_head * HD;
    uint tile = any_from / KEYS * KEYS;
    while (tile <= block_last) {
        const uint tile_stop = min(tile + KEYS, block_last + 1), key_count = tile_stop - tile;
        view.first = tile;
        view.count = key_count;
        /* Where the tile's first key is, and whether its keys follow it in memory. */
        const bool fresh = tile >= p.first_position;
        const uint slot = fresh ? tile - p.first_position : p.window ? tile % p.window : tile;
        const bool whole = fresh || (tile_stop <= p.first_position && (p.window == 0 || slot + key_count <= p.window));
        const MuseFlashTensorPlace place = {tile, slot, p.first_position, p.window};

        if (key_count == KEYS && query_count == QUERIES && tile_stop <= block_position + 1 && tile >= all_from && whole) {
            /* Every query of a full block sees every key of the tile, and the tile is whole in memory. */
            const ulong at = slot * stride + offset;
            device half *keys = (fresh ? new_keys : k_cache) + at, *values = (fresh ? new_values : v_cache) + at;
            QueryTile query_tile(q_ptr, extents<int32_t, HD, QUERIES>(), array<int, 2>({1, int(p.heads * HD)}));
            KeyTile key_tile(keys, extents<int32_t, HD, KEYS>(), array<int, 2>({1, int(stride)}));
            mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(QUERIES, KEYS, HD, false, true, true,
                                                                           mode::multiply_accumulate),
                                      MuseFlashScope> score_product;
            auto qk = score_product.get_destination_cooperative_tensor<QueryTile, KeyTile, float>();
            score_product.run(query_tile, key_tile, qk);
            ScoreTile score_tile(scores, extents<int32_t, KEYS, QUERIES>(), array<int, 2>({1, int(KEYS)}));
            qk.store(score_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* The four steps of the softmax, then the products: nothing of the second waits on the first
             * across threads but the weights and factors. */
            bool changed = false;
            #pragma clang loop unroll(full)
            for (uint step = 0; step < KEYS / STEP; step++) {
                const float correction = muse_flash_tensor_softmax<false>(
                    state, scores, weights, row, part, scale, step * STEP, view);
                if (part == 0) factors[step * QUERIES + row] = correction;
                if (step) changed = changed || correction != 1.0f;
            }
            changed = simd_any(changed);
            if (lane == 0) changes[simd] = changed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint s = 0; s < MUSE_TF_SIMDS; s++) changed = changed || changes[s] != 0;
#ifdef MUSE_FLASH_TENSOR_STEPWISE
            changed = true;
#endif
            if (!changed) {
                /* No maximum grew after the first step: the 64 weights are on one scale. */
                muse_flash_tensor_rescale(accumulator, owners, factors);
                WholeValueTile value_tile(values, extents<int32_t, HD, KEYS>(), array<int, 2>({1, int(stride)}));
                WholeWeightTile weight_tile(weights, extents<int32_t, KEYS, QUERIES>(), array<int, 2>({1, int(KEYS)}));
                value_product.run(weight_tile, value_tile, accumulator);
            } else {
                #pragma clang loop unroll(full)
                for (uint step = 0; step < KEYS / STEP; step++) {
                    muse_flash_tensor_rescale(accumulator, owners, factors + step * QUERIES);
                    ValueTile value_tile(values + step * STEP * stride, extents<int32_t, HD, STEP>(),
                                         array<int, 2>({1, int(stride)}));
                    WeightTile weight_tile(weights + step * STEP, extents<int32_t, STEP, QUERIES>(),
                                           array<int, 2>({1, int(KEYS)}));
                    value_product.run(weight_tile, value_tile, accumulator);
                }
            }
        } else {
            /* A tile that ends early, is cut in memory, or holds keys that some of the queries do not see. */
            MuseFlashEdgeTile query_shape(q_ptr, dextents<int32_t, 2>(HD, query_count),
                                          array<int, 2>({1, int(p.heads * HD)}));
            mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(QUERIES, KEYS,
                                                                           static_cast<int>(dynamic_extent), false,
                                                                           true, true, mode::multiply_accumulate),
                                      MuseFlashScope> score_product;
            /* The tile's first value, where the tile is whole in memory: most are, and need no search. */
            device half *values = (fresh ? new_values : v_cache) + slot * stride + offset;
            for (uint from = tile; from < tile_stop;) {
                const uint to = whole ? tile_stop : muse_flash_tensor_run(place, from, tile_stop);
                if (to > any_from) {  /* a piece that some query sees into */
                    MuseFlashEdgeTile key_shape(whole ? (fresh ? new_keys : k_cache) + slot * stride + offset
                                                      : muse_flash_tensor_row(place, k_cache, new_keys, from, stride, offset),
                                                dextents<int32_t, 2>(HD, to - from), array<int, 2>({1, int(stride)}));
                    auto qk = score_product.get_destination_cooperative_tensor<MuseFlashEdgeTile, MuseFlashEdgeTile,
                                                                               float>();
                    score_product.run(query_shape, key_shape, qk);
                    MuseFlashEdgeScores score_tile(scores + (from - tile), dextents<int32_t, 2>(to - from, query_count),
                                                   array<int, 2>({1, int(KEYS)}));
                    qk.store(score_tile);
                }
                from = to;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint step_first = 0; step_first < key_count; step_first += STEP) {
                const float correction = muse_flash_tensor_softmax<true>(
                    state, scores, weights, row, part, scale, step_first, view);
                if (part == 0) factors[step_first / STEP * QUERIES + row] = correction;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint step_first = 0; step_first < key_count; step_first += STEP) {
                const uint from = tile + step_first, to = from + STEP;
                if (to <= any_from) continue;  /* no query has seen a key yet: nothing to scale or to add */
                muse_flash_tensor_rescale(accumulator, owners, factors + step_first / STEP * QUERIES);
                MuseFlashEdgeWeights weight_shape(weights + step_first, dextents<int32_t, 2>(STEP, query_count),
                                                  array<int, 2>({1, int(KEYS)}));
                if (to <= tile_stop && (whole || muse_flash_tensor_run(place, from, to) == to)) {
                    MuseFlashEdgeTile value_shape(whole ? values + step_first * stride
                                                        : muse_flash_tensor_row(place, v_cache, new_values, from, stride, offset),
                                                  dextents<int32_t, 2>(HD, STEP), array<int, 2>({1, int(stride)}));
                    value_product.run(weight_shape, value_shape, accumulator);
                } else {
                    /* The step's 16 values, side by side: what a prompt cut elsewhere would have read in place. */
                    threadgroup_barrier(mem_flags::mem_threadgroup);  /* the last product may still read `staged` */
                    for (uint i = tid; i < STEP * HD / 8; i += 32 * MUSE_TF_SIMDS) {
                        const uint key = i / (HD / 8), chunk = i % (HD / 8), at = from + key;
                        uint4 eight = uint4(0);
                        if (at >= any_from && at < tile_stop)
                            eight = *(device const uint4 *)(
                                (whole ? values + (at - tile) * stride
                                       : muse_flash_tensor_row(place, v_cache, new_values, at, stride, offset)) + chunk * 8);
                        *(threadgroup uint4 *)(staged + key * HD + chunk * 8) = eight;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    MuseFlashEdgeWeights value_shape(staged, dextents<int32_t, 2>(HD, STEP), array<int, 2>({1, int(HD)}));
                    value_product.run(weight_shape, value_shape, accumulator);
                }
            }
        }
        tile = tile_stop;
    }

    /* The lanes of a query add their shares of its sum; its reciprocal scales the output. */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = state.running_sum;
    #pragma clang loop unroll(full)
    for (ushort peer = 1; peer < MUSE_TF_LANES; peer <<= 1) total += simd_shuffle_xor(total, peer);
    if (part == 0) factors[row] = view.active ? 1.0f / total : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < OWNED; i++) {
        auto index = accumulator.get_multidimensional_index(i);
        const uint owner = uint(index[1]);
        if (owner < query_count) {
            const ulong at = ((ulong)(block_first + owner) * p.heads + head) * HD + uint(index[0]);
            out[at] = half(accumulator[i] * factors[owner] * (1.0f / (1.0f + exp(-float(gate[at])))));
        }
    }
}

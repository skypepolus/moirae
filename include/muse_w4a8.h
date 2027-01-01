#ifndef MUSE_W4A8_H
#define MUSE_W4A8_H

/*
 * Muse W4A8: 4-bit weights times 8-bit activations. The input of every linear layer of the text model is
 * quantized to INT8 with one scale a token, and a prompt multiplies those codes by the 4-bit codes of the
 * Q4_K weights in integers. See engines/muse-glimmer/kernels/muse_w4a8.metal.
 *
 * A threadgroup of the product takes TOKEN_TILE tokens by OUTPUT_TILE outputs on SIMDS SIMD groups, and
 * each of its threads folds the OWNED sums it owns.
 */
#define MUSE_W4A8_TOKEN_TILE 128u
#define MUSE_W4A8_OUTPUT_TILE 32u
#define MUSE_W4A8_SIMDS 4u
#define MUSE_W4A8_THREADS (32u * MUSE_W4A8_SIMDS)
#define MUSE_W4A8_OWNED (MUSE_W4A8_TOKEN_TILE * MUSE_W4A8_OUTPUT_TILE / MUSE_W4A8_THREADS)

/* Weights to a Q4_K block and its bytes: two FP16 scales, twelve bytes of 6-bit fields, 128 of codes. */
#define MUSE_W4A8_BLOCK 256u
#define MUSE_W4A8_BLOCK_BYTES 144u

#endif

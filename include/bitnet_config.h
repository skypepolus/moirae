#ifndef BITNET_CONFIG_H
#define BITNET_CONFIG_H

/*
 * Llama-shaped models whose linear layers have ternary weights {-1, 0, +1}
 * times one scale per matrix and whose inputs are quantized to 8 bits per
 * token. Build with -DBN_MODEL_BITNET_2B (microsoft/bitnet-b1.58-2B-4T) or
 * -DBN_MODEL_FALCON3_10B (tiiuae/Falcon3-10B-Instruct-1.58bit). Shared by the
 * C backend and the Metal kernels, so no includes.
 */
#if defined(BN_MODEL_BITNET_2B)
enum {
    BN_LAYERS = 30, BN_HIDDEN = 2560, BN_HEADS = 20, BN_KV_HEADS = 5, BN_HEAD_DIM = 128, BN_MLP = 6912,
    BN_VOCAB = 128256, BN_CONTEXT = 4096, BN_TENSORS = 542,
    BN_EOS = 128009,      /* <|eot_id|> */
    BN_EOS_ALT = 128001,  /* <|end_of_text|> */
};
#define BN_RMS_EPS 1e-5f
#define BN_ROPE_THETA 500000.0f
#define BN_ATTENTION_SCALE 0.08838834764831845f  /* 1 / sqrt(head width) */
/* BitNet b1.58: an extra RMSNorm before the attention output and MLP down
 * projections, relu(gate)^2 * up in the MLP, output projection tied to the embedding. */
#define BN_SUB_NORMS 1
#define BN_RELU2 1
#define BN_TIED_OUTPUT 1
#elif defined(BN_MODEL_FALCON3_10B)
enum {
    BN_LAYERS = 40, BN_HIDDEN = 3072, BN_HEADS = 12, BN_KV_HEADS = 4, BN_HEAD_DIM = 256, BN_MLP = 23040,
    BN_VOCAB = 131072, BN_CONTEXT = 32768, BN_TENSORS = 643,
    BN_EOS = 11,          /* <|endoftext|> */
    BN_EOS_ALT = 11,
};
#define BN_RMS_EPS 1e-6f
#define BN_ROPE_THETA 1000042.0f
#define BN_ATTENTION_SCALE 0.0625f
/* A plain Llama block (silu(gate) * up, no extra norms) with its own FP16 output projection. */
#define BN_SUB_NORMS 0
#define BN_RELU2 0
#define BN_TIED_OUTPUT 0
#else
#error "Define BN_MODEL_BITNET_2B or BN_MODEL_FALCON3_10B"
#endif

enum {
    BN_KV_WIDTH = BN_KV_HEADS * BN_HEAD_DIM,
    BN_KV_CACHE_VALUES = 2 * BN_KV_WIDTH,  /* key then value, per layer and token */
    /* Ternary matrices store, for every 32 columns of a row, two 32-bit masks:
     * the columns whose weight is +1, then those whose weight is -1 (bit j is
     * column j of the group). Quantized inputs are stored as 8 bit planes. */
    BN_MASK_BITS = 32,
    BN_PLANES = 8,
};

#endif

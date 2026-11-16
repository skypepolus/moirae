#ifndef BITNET_CONFIG_H
#define BITNET_CONFIG_H

/*
 * microsoft/bitnet-b1.58-2B-4T (BitNetForCausalLM). A Llama-shaped model whose
 * linear layers have ternary weights {-1, 0, +1} times one scale per matrix
 * and whose inputs are quantized to 8 bits per token. Shared by the C backend
 * and the Metal kernels, so no includes.
 */
enum {
    BN_LAYERS = 30,
    BN_HIDDEN = 2560,
    BN_HEADS = 20,
    BN_KV_HEADS = 5,
    BN_HEAD_DIM = 128,
    BN_KV_WIDTH = 640,            /* KV heads x head width */
    BN_KV_CACHE_VALUES = 1280,    /* key then value, per layer and token */
    BN_MLP = 6912,
    BN_VOCAB = 128256,
    BN_CONTEXT = 4096,
    BN_TENSORS = 542,
    BN_BOS = 128000,
    BN_EOS = 128009,              /* <|eot_id|> */
    BN_EOS_ALT = 128001,          /* <|end_of_text|> */
    /* Ternary matrices store, for every 32 columns of a row, two 32-bit masks:
     * the columns whose weight is +1, then those whose weight is -1 (bit j is
     * column j of the group). Quantized inputs are stored as 8 bit planes. */
    BN_MASK_BITS = 32,
    BN_PLANES = 8,
};

#define BN_RMS_EPS 1e-5f
#define BN_ROPE_THETA 500000.0f
#define BN_ATTENTION_SCALE 0.08838834764831845f  /* 1 / sqrt(head width) */

#endif

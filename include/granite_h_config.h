#ifndef GRANITE_H_CONFIG_H
#define GRANITE_H_CONFIG_H

/*
 * ibm-granite/granite-4.0-h-small (GraniteMoeHybridForCausalLM): 36 Mamba2
 * layers and 4 attention layers, each followed by a mixture of experts plus a
 * shared MLP. Shared by the C backend and the Metal kernels, so no includes.
 */
enum {
    GH_LAYERS = 40,
    GH_HIDDEN = 4096,
    /* Attention layers (5, 15, 25, 35): grouped-query, no positional encoding. */
    GH_ATTENTION_LAYERS = 4,
    GH_HEADS = 32,
    GH_KV_HEADS = 8,
    GH_HEAD_DIM = 128,
    GH_KV_WIDTH = 1024,           /* KV heads x head width */
    GH_KV_CACHE_VALUES = 2048,    /* key then value, per layer and token */
    /* Mamba2 layers (all others). */
    GH_MAMBA_LAYERS = 36,
    GH_MAMBA_INNER = 8192,        /* expand (2) x hidden = heads x head width */
    GH_MAMBA_HEADS = 128,
    GH_MAMBA_HEAD_DIM = 64,
    GH_MAMBA_STATE = 128,
    GH_MAMBA_TAPS = 4,         /* convolution width */
    GH_MAMBA_CONV_DIM = 8448,     /* inner + B (128) + C (128) */
    GH_MAMBA_PROJ = 16768,        /* gate (inner), conv input, dt (heads) */
    GH_MAMBA_DT_OFFSET = 16640,         /* offset of dt within the projection */
    /* Feed-forward: routed experts plus one shared MLP in every layer. */
    GH_EXPERTS = 72,
    GH_TOPK = 10,
    GH_EXPERT_WIDTH = 768,
    GH_SHARED_WIDTH = 1536,
    GH_VOCAB = 100352,
    GH_CONTEXT = 131072,
    GH_TENSORS = 586,
    GH_EOS = 100257,              /* <|end_of_text|> */
};

#define GH_RMS_EPS 1e-5f
#define GH_EMBEDDING_MULTIPLIER 12.0f
#define GH_RESIDUAL_MULTIPLIER 0.22f
#define GH_LOGITS_SCALING 16.0f
#define GH_ATTENTION_SCALE 0.0078125f

/* Every tenth layer, starting at 5, is attention. */
#define GH_IS_ATTENTION(layer) ((layer) % 10 == 5)
#define GH_ATTENTION_SLOT(layer) ((layer) / 10)
#define GH_MAMBA_SLOT(layer) ((layer) - ((layer) + 4) / 10)

#endif

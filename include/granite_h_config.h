#ifndef GRANITE_H_CONFIG_H
#define GRANITE_H_CONFIG_H

/*
 * Models built from Mamba2 layers, shared by the C backend and the Metal
 * kernels, so no includes. The engine in engines/granite-4.0-h-small keeps
 * the name of its first model:
 *
 *   default                      ibm-granite/granite-4.0-h-small
 *       (GraniteMoeHybridForCausalLM) 36 Mamba2 layers and 4 attention
 *       layers, each followed by a mixture of experts plus a shared MLP.
 *   -DGH_MODEL_CODESTRAL_MAMBA   mistralai/Mamba-Codestral-7B-v0.1
 *       64 Mamba2 layers and nothing else: no attention and no feed-forward
 *       block. Its B and C projections and its gated norm use 8 groups.
 */
enum {
    GH_HIDDEN = 4096,
    /* Attention layers: grouped-query, no positional encoding. */
    GH_HEADS = 32,
    GH_KV_HEADS = 8,
    GH_HEAD_DIM = 128,
    GH_KV_WIDTH = 1024,           /* KV heads x head width */
    GH_KV_CACHE_VALUES = 2048,    /* key then value, per layer and token */
    /* Mamba2 layers. */
    GH_MAMBA_INNER = 8192,        /* expand (2) x hidden = heads x head width */
    GH_MAMBA_HEADS = 128,
    GH_MAMBA_HEAD_DIM = 64,
    GH_MAMBA_STATE = 128,
    GH_MAMBA_TAPS = 4,            /* convolution width */
    /* Feed-forward: routed experts plus one shared MLP in every layer. */
    GH_EXPERTS = 72,
    GH_TOPK = 10,
    GH_EXPERT_WIDTH = 768,
    GH_SHARED_WIDTH = 1536,
    GH_CONTEXT = 131072,
#if defined(GH_MODEL_CODESTRAL_MAMBA)
    GH_LAYERS = 64,
    GH_ATTENTION_LAYERS = 0,
    GH_MAMBA_LAYERS = 64,
    GH_MAMBA_GROUPS = 8,          /* heads sharing one B and C, and one norm group */
    GH_VOCAB = 32768,
    GH_TENSORS = 579,
    GH_EOS = 2,                   /* </s> */
#else
    GH_LAYERS = 40,
    GH_ATTENTION_LAYERS = 4,      /* layers 5, 15, 25, 35 */
    GH_MAMBA_LAYERS = 36,
    GH_MAMBA_GROUPS = 1,
    GH_VOCAB = 100352,
    GH_TENSORS = 586,
    GH_EOS = 100257,              /* <|end_of_text|> */
#endif
    GH_MAMBA_GROUP_WIDTH = GH_MAMBA_INNER / GH_MAMBA_GROUPS,
    GH_MAMBA_CONV_DIM = GH_MAMBA_INNER + 2 * GH_MAMBA_GROUPS * GH_MAMBA_STATE,  /* x, then B and C per group */
    GH_MAMBA_PROJ = GH_MAMBA_INNER + GH_MAMBA_CONV_DIM + GH_MAMBA_HEADS,        /* gate, conv input, dt */
    GH_MAMBA_DT_OFFSET = GH_MAMBA_PROJ - GH_MAMBA_HEADS,                        /* offset of dt within the projection */
};

#define GH_RMS_EPS 1e-5f
#define GH_ATTENTION_SCALE 0.0078125f

#if defined(GH_MODEL_CODESTRAL_MAMBA)
#define GH_TAG "[Codestral-Mamba]"
#define GH_EMBEDDING_MULTIPLIER 1.0f
#define GH_RESIDUAL_MULTIPLIER 1.0f
#define GH_LOGITS_SCALING 1.0f
#define GH_HAS_FFN 0          /* a layer is the mixer alone */
#define GH_TIED_OUTPUT 0      /* separate output projection */
#define GH_IS_ATTENTION(layer) 0
#define GH_ATTENTION_SLOT(layer) 0
#define GH_MAMBA_SLOT(layer) (layer)
#else
#define GH_TAG "[Granite-H]"
#define GH_EMBEDDING_MULTIPLIER 12.0f
#define GH_RESIDUAL_MULTIPLIER 0.22f
#define GH_LOGITS_SCALING 16.0f
#define GH_HAS_FFN 1
#define GH_TIED_OUTPUT 1
/* Every tenth layer, starting at 5, is attention. */
#define GH_IS_ATTENTION(layer) ((layer) % 10 == 5)
#define GH_ATTENTION_SLOT(layer) ((layer) / 10)
#define GH_MAMBA_SLOT(layer) ((layer) - ((layer) + 4) / 10)
#endif

#endif

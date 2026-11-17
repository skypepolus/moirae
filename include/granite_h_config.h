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
 *   -DGH_MODEL_ZAMBA2            Zyphra/Zamba2-7B-Instruct
 *       81 Mamba2 layers. Before 13 of them a transformer block (attention
 *       over the hidden state joined with the token's embedding, then a GELU
 *       MLP) computes a correction that is added to that layer's input. The
 *       13 uses share two sets of block weights, alternately, and differ by a
 *       low-rank adapter on the MLP and a final linear map.
 *   -DGH_MODEL_JAMBA             ai21labs/Jamba-v0.1
 *       32 layers: 28 Mamba (version 1: a state per channel, no heads or
 *       gated norm) and 4 attention layers, each followed by a feed-forward
 *       block, sixteen routed experts in odd layers and one MLP in even ones.
 */
enum {
#if defined(GH_MODEL_ZAMBA2)
    GH_HIDDEN = 3584,
    GH_HEADS = 32,
    GH_KV_HEADS = 32,
    GH_HEAD_DIM = 224,
    GH_ATTENTION_INPUT = 7168,    /* hidden state, then the token's embedding */
    GH_MAMBA_INNER = 7168,
    GH_MAMBA_HEADS = 112,
    GH_MAMBA_STATE = 64,
    GH_SHARED_WIDTH = 14336,      /* the shared blocks' MLP */
    GH_CONTEXT = 4096,
#elif defined(GH_MODEL_JAMBA)
    GH_HIDDEN = 4096,
    GH_HEADS = 32,
    GH_KV_HEADS = 8,
    GH_HEAD_DIM = 128,
    GH_ATTENTION_INPUT = 4096,
    GH_MAMBA_INNER = 8192,
    GH_MAMBA_HEADS = 128,         /* unused: Mamba 1 has no heads */
    GH_MAMBA_STATE = 16,
    GH_SHARED_WIDTH = 14336,      /* the even layers' MLP */
    GH_CONTEXT = 262144,
#else
    GH_HIDDEN = 4096,
    /* Attention layers: grouped-query, no positional encoding. */
    GH_HEADS = 32,
    GH_KV_HEADS = 8,
    GH_HEAD_DIM = 128,
    GH_ATTENTION_INPUT = 4096,
    GH_MAMBA_INNER = 8192,        /* expand (2) x hidden = heads x head width */
    GH_MAMBA_HEADS = 128,
    GH_MAMBA_STATE = 128,
    GH_SHARED_WIDTH = 1536,
    GH_CONTEXT = 131072,
#endif
    GH_MAMBA_HEAD_DIM = 64,
    GH_MAMBA_TAPS = 4,            /* convolution width */
    GH_ADAPTER_RANK = 128,        /* Zamba2's MLP adapters */
    GH_MAMBA_DT_RANK = 256,       /* Mamba 1: width of the step-size projection */
#if defined(GH_MODEL_JAMBA)
    GH_EXPERTS = 16,
    GH_TOPK = 2,
    GH_EXPERT_WIDTH = 14336,
    GH_LAYERS = 32,
    GH_ATTENTION_LAYERS = 4,      /* layers 4, 12, 20, 28 */
    GH_MAMBA_LAYERS = 28,
    GH_MAMBA_GROUPS = 1,
    GH_VOCAB = 65536,
    GH_TENSORS = 499,
    GH_EOS = 2,                   /* <|endoftext|> */
#else
    /* Granite's feed-forward: routed experts plus one shared MLP in every layer. */
    GH_EXPERTS = 72,
    GH_TOPK = 10,
    GH_EXPERT_WIDTH = 768,
#endif
#if defined(GH_MODEL_JAMBA)
#elif defined(GH_MODEL_ZAMBA2)
    GH_LAYERS = 81,
    GH_ATTENTION_LAYERS = 13,     /* uses of a shared block, each with its own key/value cache */
    GH_MAMBA_LAYERS = 81,
    GH_MAMBA_GROUPS = 2,
    GH_VOCAB = 32000,
    GH_TENSORS = 786,
    GH_EOS = 2,                   /* <|im_end|> */
#elif defined(GH_MODEL_CODESTRAL_MAMBA)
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
    GH_ATTENTION_WIDTH = GH_HEADS * GH_HEAD_DIM,
    GH_KV_WIDTH = GH_KV_HEADS * GH_HEAD_DIM,
    GH_KV_CACHE_VALUES = 2 * GH_KV_WIDTH,     /* key then value, per layer and token */
    GH_MAMBA_GROUP_WIDTH = GH_MAMBA_INNER / GH_MAMBA_GROUPS,
#if defined(GH_MODEL_JAMBA)
    /* Mamba 1: the input projection is [conv input (inner), gate (inner)]; B, C and
     * the step size come from a second projection of the convolution's output. */
    GH_MAMBA_CONV_DIM = GH_MAMBA_INNER,
    GH_MAMBA_PROJ = 2 * GH_MAMBA_INNER,
    GH_MAMBA_CONV_OFFSET = 0,
    GH_MAMBA_GATE_OFFSET = GH_MAMBA_INNER,
    GH_MAMBA_X_PROJ = GH_MAMBA_DT_RANK + 2 * GH_MAMBA_STATE,                    /* dt, B, C */
    GH_MAMBA_A_VALUES = GH_MAMBA_INNER * GH_MAMBA_STATE,                        /* A per channel and state */
    GH_MAMBA_D_VALUES = GH_MAMBA_INNER,
#else
    /* Mamba 2: the input projection is [gate (inner), conv input, dt (heads)]. */
    GH_MAMBA_CONV_DIM = GH_MAMBA_INNER + 2 * GH_MAMBA_GROUPS * GH_MAMBA_STATE,  /* x, then B and C per group */
    GH_MAMBA_PROJ = GH_MAMBA_INNER + GH_MAMBA_CONV_DIM + GH_MAMBA_HEADS,        /* gate, conv input, dt */
    GH_MAMBA_CONV_OFFSET = GH_MAMBA_INNER,
    GH_MAMBA_GATE_OFFSET = 0,
    GH_MAMBA_X_PROJ = 2 * GH_MAMBA_STATE,                                       /* unused */
    GH_MAMBA_A_VALUES = GH_MAMBA_HEADS,                                         /* A and D per head */
    GH_MAMBA_D_VALUES = GH_MAMBA_HEADS,
#endif
    GH_MAMBA_DT_OFFSET = GH_MAMBA_PROJ - GH_MAMBA_HEADS,                        /* Mamba 2: offset of dt within the projection */
};

#if defined(GH_MODEL_JAMBA)
#define GH_RMS_EPS 1e-6f
#define GH_MAMBA1 1
#else
#define GH_RMS_EPS 1e-5f
#define GH_MAMBA1 0
#endif

#if defined(GH_MODEL_ZAMBA2)
#define GH_TAG "[Zamba2]"
#define GH_EMBEDDING_MULTIPLIER 1.0f
#define GH_RESIDUAL_MULTIPLIER 1.0f
#define GH_LOGITS_SCALING 1.0f
#define GH_HAS_FFN 0
#define GH_TIED_OUTPUT 1
#define GH_SHARED_BLOCKS 2
#define GH_ATTENTION_SCALE 0.09449111825230679f   /* 1 / sqrt(head width / 2) */
#define GH_ROPE_THETA 10000.0f
#define GH_MLP_GELU 1
#define GH_MAMBA_DT_MIN 0.001f                    /* time_step_min: the step size is clamped from below */
#define GH_MAMBA_STATE_PER_LANE 2
#define GH_IS_ATTENTION(layer) 0
#define GH_ATTENTION_SLOT(layer) 0
#define GH_MAMBA_SLOT(layer) (layer)
/* Layers 6, 11, 17, 23, ... 77 are preceded by a shared block. */
#define GH_IS_HYBRID(layer) ((layer) == 6 || ((layer) >= 11 && ((layer) - 11) % 6 == 0))
#define GH_HYBRID_SLOT(layer) ((layer) == 6 ? 0 : ((layer) - 11) / 6 + 1)
/* The layer whose tensors hold the weights of the block used by a slot. */
#define GH_BLOCK_LAYER(slot) ((slot) % GH_SHARED_BLOCKS ? 11 : 6)
#else
#define GH_SHARED_BLOCKS 0
#define GH_MLP_GELU 0
#define GH_MAMBA_DT_MIN 0.0f
#define GH_MAMBA_STATE_PER_LANE 4
#define GH_IS_HYBRID(layer) 0
#define GH_HYBRID_SLOT(layer) 0
#define GH_BLOCK_LAYER(slot) 0
#if defined(GH_MODEL_JAMBA)
#define GH_TAG "[Jamba]"
#define GH_EMBEDDING_MULTIPLIER 1.0f
#define GH_RESIDUAL_MULTIPLIER 1.0f
#define GH_LOGITS_SCALING 1.0f
#define GH_HAS_FFN 1
#define GH_TIED_OUTPUT 0
#define GH_ATTENTION_SCALE 0.08838834764831845f   /* 1 / sqrt(head width) */
/* Every eighth layer, starting at 4, is attention. */
#define GH_IS_ATTENTION(layer) ((layer) % 8 == 4)
#define GH_ATTENTION_SLOT(layer) ((layer) / 8)
#define GH_MAMBA_SLOT(layer) ((layer) - ((layer) + 3) / 8)
/* The routing weights are the chosen experts' shares of a softmax over all of them. */
#define GH_ROUTE_OVER_ALL 1
/* Odd layers route to experts; even layers have one MLP. */
#define GH_LAYER_HAS_MOE(layer) ((layer) % 2 == 1)
#define GH_LAYER_HAS_MLP(layer) ((layer) % 2 == 0)
#elif defined(GH_MODEL_CODESTRAL_MAMBA)
#define GH_ATTENTION_SCALE 0.0078125f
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
#define GH_ATTENTION_SCALE 0.0078125f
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

#ifndef GH_ROUTE_OVER_ALL
#define GH_ROUTE_OVER_ALL 0
#endif

/* Which feed-forward parts a layer has; Granite has both in every layer. */
#ifndef GH_LAYER_HAS_MOE
#define GH_LAYER_HAS_MOE(layer) GH_HAS_FFN
#define GH_LAYER_HAS_MLP(layer) GH_HAS_FFN
#endif

#endif

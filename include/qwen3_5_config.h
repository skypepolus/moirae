#ifndef QWEN3_5_CONFIG_H
#define QWEN3_5_CONFIG_H

/*
 * Dimensions of the Qwen3.5 hybrid engine in engines/qwen3.5, shared by the C backend and tests. Every
 * fourth layer (3, 7, 11, ...) is full attention and the others are Gated DeltaNet. Build with
 *   -DQWEN35_27B    Qwen/Qwen3.8-27B
 *   -DQWEN35_TINY   the small random model of ananke/tests/test_convert_qwen35_safetensors_aot.py
 * The Metal kernels take the same sizes at run time (engines/qwen3.5/kernels/qwen3_5.metal).
 */
#if defined(QWEN35_27B)
#define Q35_LAYERS 64
#define Q35_HIDDEN 5120
#define Q35_MLP 17408
#define Q35_VOCAB 248320
#define Q35_HEADS 24
#define Q35_KV_HEADS 4
#define Q35_HEAD_DIM 256
#define Q35_ROTARY 64
#define Q35_ROPE_THETA 10000000.0f
#ifndef Q35_ROPE_YARN
#define Q35_ROPE_YARN 0
#endif
#ifndef Q35_YARN_FACTOR
#define Q35_YARN_FACTOR 1.0f
#endif
#ifndef Q35_YARN_LOW
#define Q35_YARN_LOW 0.0f
#endif
#ifndef Q35_YARN_HIGH
#define Q35_YARN_HIGH 1.0f
#endif
#ifndef Q35_YARN_MSCALE
#define Q35_YARN_MSCALE 1.0f
#endif
#define Q35_K_HEADS 16
#define Q35_V_HEADS 48
#define Q35_K_DIM 128
#define Q35_V_DIM 128
#elif defined(QWEN35_TINY)
#define Q35_LAYERS 4
#define Q35_HIDDEN 64
#define Q35_MLP 128
#define Q35_VOCAB 320
#define Q35_HEADS 4
#define Q35_KV_HEADS 2
#define Q35_HEAD_DIM 32
#define Q35_ROTARY 8
#define Q35_ROPE_THETA 10000.0f
#ifndef Q35_ROPE_YARN
#define Q35_ROPE_YARN 0
#endif
#ifndef Q35_YARN_FACTOR
#define Q35_YARN_FACTOR 1.0f
#endif
#ifndef Q35_YARN_LOW
#define Q35_YARN_LOW 0.0f
#endif
#ifndef Q35_YARN_HIGH
#define Q35_YARN_HIGH 1.0f
#endif
#ifndef Q35_YARN_MSCALE
#define Q35_YARN_MSCALE 1.0f
#endif
#define Q35_K_HEADS 2
#define Q35_V_HEADS 4
#define Q35_K_DIM 16
#define Q35_V_DIM 16
#else
#error "Define QWEN35_27B or QWEN35_TINY"
#endif

/* The multimodal rotary embedding's interleaved sections (time, row, column) of config.json: 3 * the row and
 * column sections bound the pairs that turn with the row and the column. */
#if defined(QWEN35_27B)
#define Q35_MROPE_H_LIMIT 33u /* sections 11, 11, 10 */
#define Q35_MROPE_W_LIMIT 30u
#define Q35_IMAGE_PAD_TOKEN 248056u /* <|image_pad|>: the token of each image feature */
#define Q35_VIDEO_PAD_TOKEN 248057u /* <|video_pad|>: the token of each feature of a group of video frames */
#else
#define Q35_MROPE_H_LIMIT 3u /* sections 1, 1, 2 */
#define Q35_MROPE_W_LIMIT 6u
#define Q35_IMAGE_PAD_TOKEN 300u
#define Q35_VIDEO_PAD_TOKEN 301u
#endif

#define Q35_CONV_TAPS 4
/* Layer l is full attention when l % 4 == 3 (config.json layer_types). */
#define Q35_IS_ATTENTION(l) (((l) % 4) == 3)
#define Q35_ATTENTION_LAYERS (Q35_LAYERS / 4)
#define Q35_DELTA_LAYERS (Q35_LAYERS - Q35_ATTENTION_LAYERS)
#define Q35_Q_WIDTH (Q35_HEADS * Q35_HEAD_DIM)
#define Q35_KV_WIDTH (Q35_KV_HEADS * Q35_HEAD_DIM)
#define Q35_KEY_TOTAL (Q35_K_HEADS * Q35_K_DIM)
#define Q35_VALUE_TOTAL (Q35_V_HEADS * Q35_V_DIM)
#define Q35_CONV_CHANNELS (2 * Q35_KEY_TOTAL + Q35_VALUE_TOTAL)
/* The index of attention layer l among the attention layers, and of delta layer l among the delta layers. */
#define Q35_ATTENTION_SLOT(l) ((l) / 4)
#define Q35_DELTA_SLOT(l) ((l) - (l) / 4)

#endif

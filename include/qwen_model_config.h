#ifndef QWEN_MODEL_CONFIG_H
#define QWEN_MODEL_CONFIG_H

#include <stdint.h>

#ifndef MOIRAE_MODEL_ID
#define MOIRAE_MODEL_ID "qwen2.5-32b"
#endif

#ifndef MOIRAE_MODEL_AOT_ROOT
#define MOIRAE_MODEL_AOT_ROOT "qwen2.5/32b"
#endif

#ifndef MOIRAE_CONTEXT_LIMIT
#define MOIRAE_CONTEXT_LIMIT 32768u
#endif

#ifndef MOIRAE_RMS_NORM_EPS
#define MOIRAE_RMS_NORM_EPS 1e-6f
#endif

#ifndef MOIRAE_EOS_TOKEN
#define MOIRAE_EOS_TOKEN 151643u
#endif

#ifndef MOIRAE_ALT_EOS_TOKEN
#define MOIRAE_ALT_EOS_TOKEN 151645u
#endif

#ifndef MOIRAE_DEEPSEEK_CHAT_TEMPLATE
#define MOIRAE_DEEPSEEK_CHAT_TEMPLATE 0
#endif

#ifndef MOIRAE_DEEPSEEK_V2_CHAT_TEMPLATE
#define MOIRAE_DEEPSEEK_V2_CHAT_TEMPLATE 0
#endif

#ifndef MOIRAE_KANANA_CHAT_TEMPLATE
#define MOIRAE_KANANA_CHAT_TEMPLATE 0
#endif

#ifndef MOIRAE_GRANITE_H_CHAT_TEMPLATE
#define MOIRAE_GRANITE_H_CHAT_TEMPLATE 0
#endif

#ifndef MOIRAE_GRANITE_CHAT_TEMPLATE
#define MOIRAE_GRANITE_CHAT_TEMPLATE 0
#endif

/* Granite only: 1 opens a <think> block (the model's default), 0 answers directly. */
#ifndef MOIRAE_GRANITE_THINKING
#define MOIRAE_GRANITE_THINKING 1
#endif

#ifndef MOIRAE_METALLIB_PATH
#define MOIRAE_METALLIB_PATH "build/qwen2.5/32b/fp16/qwen_kernels.metallib"
#endif

#ifndef MOIRAE_METALLIB_METAL4_PATH
#define MOIRAE_METALLIB_METAL4_PATH "build/qwen2.5/32b/fp16/qwen_kernels_metal4.metallib"
#endif

#ifndef MOIRAE_WEIGHTS_ENV
#define MOIRAE_WEIGHTS_ENV "MOIRAE_QWEN_WEIGHTS"
#endif

#ifndef MOIRAE_SESSION_LINK_FAMILY
#define MOIRAE_SESSION_LINK_FAMILY "qwen"
#endif

#ifndef MOIRAE_SESSION_LINK_SIZE
#define MOIRAE_SESSION_LINK_SIZE "32b"
#endif

#ifndef MOIRAE_PREFILL_CHUNK_LIMIT
#define MOIRAE_PREFILL_CHUNK_LIMIT 2048u
#endif

#endif

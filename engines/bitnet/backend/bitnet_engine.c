#include <stdatomic.h>
#include "moirae_memory.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "bitnet_config.h"
#include "bitnet_metal.h"
#include "bitnet_weights.h"
#include "moirae_generation_limit.h"
/* Sampling defaults: BitNet's come from its generation_config.json; Falcon3
 * publishes none, so it decodes greedily. Override with -D; temperature 0 is greedy. */
#if defined(BN_MODEL_BITNET_2B)
#ifndef MOIRAE_TEMPERATURE
#define MOIRAE_TEMPERATURE 0.6
#endif
#ifndef MOIRAE_TOP_P
#define MOIRAE_TOP_P 0.9
#endif
#elif !defined(MOIRAE_TEMPERATURE)
#define MOIRAE_TEMPERATURE 0
#endif
#include "moirae_sampler.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"
#include "prefill_progress.h"

int prepare_temp_kv_cache_path(uint64_t, char *, size_t);
void *create_temp_kv_cache(const char *, size_t, int *);
int setup_uds_server(const char *);
int server_receive_frame(int, UDSControlFrame *);
int connect_uds(const char *);
int send_control_frame(int, const UDSControlFrame *);
void *map_readonly_aot_file(const char *, size_t *);

#define TAG "[BitNet]"

/* Prompt tokens processed per pass. Scratch buffers hold this many tokens. */
#ifndef BN_PREFILL_CHUNK
#define BN_PREFILL_CHUNK 128
#endif

/* Scratch buffers hold one vector per token of the current chunk. */
typedef struct {
    void *weights, *cache;
    void *hidden, *norm, *mix;          /* FP32, hidden width */
    void *planes, *step;                /* bit planes of the current linears' 8-bit input, and its step size */
    void *q, *k, *v, *attention, *scores;
    void *gate, *up, *mlp, *mlp_norm;   /* FP32, MLP width */
    void *logits, *token, *ids;
    uint32_t tokens;                    /* tokens in the chunk being processed */
    const BnWeights *model;
} State;

#define BIND(...) (BnBinding[]){__VA_ARGS__}, (uint32_t)(sizeof((BnBinding[]){__VA_ARGS__}) / sizeof(BnBinding))

static void rmsnorm(State *s, void *out, void *in, uint64_t weight_offset, uint32_t n) {
    BnParams p = {.n = n, .eps = BN_RMS_EPS, .tokens = s->tokens};
    bn_run(BN_K_RMSNORM, BIND({out, 0}, {in, 0}, {s->weights, weight_offset}), &p, 1, s->tokens);
}

/* Quantizes `in` to 8 bits for the ternary products that follow. */
static void quantize(State *s, void *in, uint32_t n) {
    BnParams p = {.n = n, .tokens = s->tokens};
    bn_run(BN_K_QUANTIZE, BIND({s->planes, 0}, {s->step, 0}, {in, 0}), &p, 1, s->tokens);
}

/* out[rows] = ternary matrix x the most recently quantized vector of width cols. */
static void linear(State *s, void *out, const BnTernary *matrix, uint32_t rows, uint32_t cols) {
    BnParams p = {.rows = rows, .cols = cols / BN_MASK_BITS, .scale = matrix->scale, .tokens = s->tokens};
    bn_run(BN_K_GEMV_TERNARY, BIND({out, 0}, {s->planes, 0}, {s->step, 0}, {s->weights, matrix->weights.offset}),
           &p, s->tokens, rows);
}

static void add(State *s, void *a, void *b) {
    BnParams p = {.n = BN_HIDDEN * s->tokens};
    bn_run(BN_K_ADD, BIND({a, 0}, {b, 0}), &p, p.n, 1);
}

/* Runs the chunk in s->hidden, whose first token is at `position`, through every layer. */
static void forward(State *s, uint64_t position) {
    const BnWeights *w = s->model;
    const uint32_t tokens = s->tokens;
    for (uint32_t layer = 0; layer < BN_LAYERS; ++layer) {
        BnParams p = {.position = position, .layer = layer, .n = BN_MLP * tokens, .tokens = tokens};
        rmsnorm(s, s->norm, s->hidden, w->attention_norm[layer].offset, BN_HIDDEN);
        quantize(s, s->norm, BN_HIDDEN);
        linear(s, s->q, &w->q[layer], BN_HIDDEN, BN_HIDDEN);
        linear(s, s->k, &w->k[layer], BN_KV_WIDTH, BN_HIDDEN);
        linear(s, s->v, &w->v[layer], BN_KV_WIDTH, BN_HIDDEN);
        bn_run(BN_K_ROPE, BIND({s->q, 0}, {s->k, 0}), &p, (BN_HEADS + BN_KV_HEADS) * (BN_HEAD_DIM / 2), tokens);
        bn_run(BN_K_KV_APPEND, BIND({s->cache, 0}, {s->k, 0}, {s->v, 0}), &p, BN_KV_CACHE_VALUES, tokens);
        bn_run(BN_K_ATTENTION_SCORES, BIND({s->scores, 0}, {s->q, 0}, {s->cache, 0}), &p,
               BN_HEADS * (position + tokens), tokens);
        bn_run(BN_K_ATTENTION_SOFTMAX, BIND({s->scores, 0}), &p, BN_HEADS, tokens);
        bn_run(BN_K_ATTENTION_VALUES, BIND({s->attention, 0}, {s->scores, 0}, {s->cache, 0}), &p,
               BN_HEADS * (BN_HEAD_DIM / 4), tokens);
#if BN_SUB_NORMS
        /* BitNet b1.58 normalizes again before the output projection. */
        rmsnorm(s, s->norm, s->attention, w->attention_sub_norm[layer].offset, BN_HIDDEN);
        quantize(s, s->norm, BN_HIDDEN);
#else
        quantize(s, s->attention, BN_HIDDEN);
#endif
        linear(s, s->mix, &w->o[layer], BN_HIDDEN, BN_HIDDEN);
        add(s, s->hidden, s->mix);

        rmsnorm(s, s->norm, s->hidden, w->ffn_norm[layer].offset, BN_HIDDEN);
        quantize(s, s->norm, BN_HIDDEN);
        linear(s, s->gate, &w->gate[layer], BN_MLP, BN_HIDDEN);
        linear(s, s->up, &w->up[layer], BN_MLP, BN_HIDDEN);
        bn_run(BN_K_ACTIVATION, BIND({s->mlp, 0}, {s->gate, 0}, {s->up, 0}), &p, p.n, 1);
#if BN_SUB_NORMS
        rmsnorm(s, s->mlp_norm, s->mlp, w->ffn_sub_norm[layer].offset, BN_MLP);
        quantize(s, s->mlp_norm, BN_MLP);
#else
        quantize(s, s->mlp, BN_MLP);
#endif
        linear(s, s->mix, &w->down[layer], BN_HIDDEN, BN_MLP);
        add(s, s->hidden, s->mix);
    }
}

/* Starts a chunk of `count` tokens. The IDs are read when the GPU runs, so
 * the previous chunk must have completed. */
static void embed(State *s, const uint32_t *ids, uint32_t count) {
    memcpy(bn_metal_contents(s->ids), ids, count * sizeof(uint32_t));
    s->tokens = count;
    BnParams p = {.tokens = count};
    bn_run(BN_K_EMBED, BIND({s->hidden, 0}, {s->weights, s->model->token_embedding.offset}, {s->ids, 0}),
           &p, BN_HIDDEN, count);
}

static MoiraeSampler sampler;

/* Predicts the token after the last one of the current chunk. */
static uint32_t next_token(State *s) {
    BnParams n = {.n = BN_HIDDEN, .eps = BN_RMS_EPS, .tokens = 1};
    bn_run(BN_K_RMSNORM, BIND({s->norm, 0}, {s->hidden, (uint64_t)(s->tokens - 1) * BN_HIDDEN * sizeof(float)},
                              {s->weights, s->model->output_norm.offset}), &n, 1, 1);
    /* The output projection is full precision (the embedding matrix when tied). */
    BnParams p = {.rows = BN_VOCAB, .cols = BN_HIDDEN, .n = BN_VOCAB};
    bn_run(BN_K_GEMV_F16, BIND({s->logits, 0}, {s->norm, 0}, {s->weights, s->model->output.offset}), &p, BN_VOCAB, 1);
    /* The sampler reads the logits itself. */
    if (!MOIRAE_SAMPLING) bn_run(BN_K_ARGMAX, BIND({s->token, 0}, {s->logits, 0}), &p, 1, 1);
    bn_metal_wait();
    if (MOIRAE_SAMPLING) return moirae_sampler_pick(&sampler, bn_metal_contents(s->logits), BN_VOCAB);
    return *(uint32_t *)bn_metal_contents(s->token);
}

int main(int argc, char **argv) {
    uint64_t id = 0; int have_id = 0, shutdown_on_eos = 0, shutdown_on_complete = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--session-id") && i + 1 < argc && !have_id &&
            !qwen_session_parse_id(argv[++i], &id)) have_id = 1;
        else if (!strcmp(argv[i], "--shutdown-on-eos")) shutdown_on_eos = 1;
        else if (!strcmp(argv[i], "--shutdown-on-complete")) shutdown_on_complete = 1;
        else { have_id = 0; break; }
    }
    if (!have_id) {
        fprintf(stderr, "Usage: %s --session-id <16-hex-digits> [--shutdown-on-eos] [--shutdown-on-complete]\n", argv[0]);
        return 2;
    }
    if (MOIRAE_SAMPLING) moirae_sampler_start(&sampler, TAG);
    QwenSession session;
    if (qwen_session_open(id, 0, &session) != 0) {
        fprintf(stderr, TAG " Session %016llX is not initialized; create it with the session_create tool.\n",
                (unsigned long long)id);
        return 1;
    }
    if (strcmp(session.metadata->model, MOIRAE_MODEL_ID)) {
        fprintf(stderr, TAG " Session model is '%s', expected '%s'.\n", session.metadata->model, MOIRAE_MODEL_ID);
        qwen_session_close(&session); return 1;
    }
    int lock = qwen_session_claim_backend(id, &session, (uint32_t)getpid(), MOIRAE_MODEL_ID);
    if (lock < 0) { qwen_session_close(&session); return 1; }
    char backend_path[4096], output_path[4096], cache_path[QWEN_SESSION_KV_PATH_SIZE];
    if (qwen_session_backend_socket_path(id, backend_path, sizeof(backend_path)) ||
        qwen_session_output_socket_path(id, output_path, sizeof(output_path))) return 1;
    const char *override = getenv("MOIRAE_BITNET_WEIGHTS");
    char default_path[4096], moirae_root[4096];
    if (moirae_path(moirae_root, sizeof(moirae_root)) != 0 || snprintf(default_path, sizeof(default_path),
                          "%s/bin/" MOIRAE_MODEL_AOT_ROOT "/fp16/bitnet_weights_aot.bin", moirae_root) >=
                     (int)sizeof(default_path)) return 1;
    const char *path = override && *override ? override : default_path;
    size_t weight_size; void *weight_map = map_readonly_aot_file(path, &weight_size);
    if (!weight_map) { fprintf(stderr, TAG " Cannot mmap AOT weights: %s\n", path); return 1; }
    BnWeights model;
    if (bn_map_weights(weight_map, weight_size, &model)) { fprintf(stderr, TAG " Invalid AOT weight contract.\n"); return 1; }
    if (bn_metal_init(MOIRAE_METALLIB_PATH)) return 1;
    int created = 0;
    const size_t f = sizeof(float), c = BN_PREFILL_CHUNK * sizeof(float);
    uint32_t chunk = BN_PREFILL_CHUNK;
    const char *chunk_env = getenv("MOIRAE_BITNET_PREFILL_CHUNK");
    if (chunk_env && *chunk_env) {
        char *tail; unsigned long parsed = strtoul(chunk_env, &tail, 10);
        if (*tail || !parsed || parsed > BN_PREFILL_CHUNK) {
            fprintf(stderr, TAG " Invalid MOIRAE_BITNET_PREFILL_CHUNK; expected 1-%d.\n", BN_PREFILL_CHUNK);
            return 1;
        }
        chunk = (uint32_t)parsed;
    }
    size_t cache_bytes = (size_t)BN_LAYERS * BN_CONTEXT * BN_KV_CACHE_VALUES * f;
    if (prepare_temp_kv_cache_path(id, cache_path, sizeof(cache_path)) ||
        qwen_session_set_backend_info(&session, (uint32_t)getpid(), cache_path)) return 1;
    void *cache_map = create_temp_kv_cache(cache_path, cache_bytes, &created);
    if (!cache_map) return 1;
    State s = {.weights = bn_metal_bind(weight_map, weight_size), .cache = bn_metal_bind(cache_map, cache_bytes),
               .model = &model};
    struct { void **buffer; size_t bytes; } buffers[] = {
        {&s.hidden, BN_HIDDEN * c}, {&s.norm, BN_HIDDEN * c}, {&s.mix, BN_HIDDEN * c},
        {&s.planes, BN_PLANES * (BN_MLP / BN_MASK_BITS) * BN_PREFILL_CHUNK * sizeof(uint32_t)}, {&s.step, c},
        {&s.q, BN_HIDDEN * c}, {&s.k, BN_KV_WIDTH * c}, {&s.v, BN_KV_WIDTH * c}, {&s.attention, BN_HIDDEN * c},
        {&s.scores, (size_t)BN_HEADS * BN_CONTEXT * c},
        {&s.gate, BN_MLP * c}, {&s.up, BN_MLP * c}, {&s.mlp, BN_MLP * c}, {&s.mlp_norm, BN_MLP * c},
        {&s.logits, BN_VOCAB * sizeof(uint16_t)}, {&s.token, sizeof(uint32_t)},
        {&s.ids, BN_PREFILL_CHUNK * sizeof(uint32_t)},
    };
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i)
        if (!(*buffers[i].buffer = bn_metal_allocate(buffers[i].bytes))) return 1;
    if (!s.weights || !s.cache) return 1;
    if (moirae_budget_check(MOIRAE_MODEL_ID, weight_size, cache_bytes + bn_metal_reserved_bytes()) != 0) return 1;
    int server = setup_uds_server(backend_path);
    if (server < 0) return 1;
    qwen_session_record_precision(&session, MOIRAE_MODEL_ID, "ternary");
    printf(TAG " Ready: session %016llX, %d layers, ternary weights with 8-bit activations.\n",
           (unsigned long long)id, BN_LAYERS);
    fflush(stdout);
    uint64_t processed = atomic_load(&session.metadata->start_offset), start = processed;
    uint32_t sequence = 0; int result = 0;
    uint64_t backend_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    for (;;) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) != sizeof(frame) || frame.session_id != id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) break;
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;
        uint64_t owner = atomic_load_explicit(&session.metadata->owner, memory_order_acquire);
        uint64_t expected_owner = owner;
        if (qwen_session_owner_role(owner) != QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(&session.metadata->owner, &expected_owner, backend_owner,
                                                     memory_order_acq_rel, memory_order_acquire)) {
            fprintf(stderr, TAG " Cannot claim prompt history (owner role %u).\n",
                    (unsigned)qwen_session_owner_role(expected_owner));
            continue;
        }
        uint32_t expected = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong(&session.metadata->status, &expected, QWEN_SESSION_PROCESSING)) {
            fprintf(stderr, TAG " Session is not prompt-ready (status %u).\n", expected);
            atomic_store(&session.metadata->owner, no_owner);
            continue;
        }
        uint64_t end = atomic_load(&session.metadata->end_offset);
        if (!frame.token_count || frame.history_offset < processed ||
            frame.history_offset + frame.token_count != end || end - start > BN_CONTEXT) {
            fprintf(stderr, TAG " Invalid session history state.\n");
            atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
            atomic_store(&session.metadata->owner, no_owner);
            result = 1;
            continue;
        }
        struct timespec generation_start, first_token_time, generation_end;
        uint64_t prompt_tokens = end - processed;
        clock_gettime(CLOCK_MONOTONIC, &generation_start);
        PrefillProgress progress = prefill_begin(output_path, &frame, prompt_tokens, 1);
        while (processed < end) {
            uint32_t count = end - processed < chunk ? (uint32_t)(end - processed) : chunk;
            embed(&s, &session.tokens[processed], count);
            forward(&s, sequence);
            processed += count; sequence += count;
            /* The last chunk's command buffer is completed by next_token. */
            if (processed < end) {
                bn_metal_wait();
                if (prefill_report(&progress, prompt_tokens - (end - processed))) break;
            }
        }
        uint32_t generated = 0, limit = 0, token = processed == end ? next_token(&s) : 0;
        if (processed != end || prefill_report(&progress, prompt_tokens)) {
            atomic_store(&session.metadata->status, QWEN_SESSION_ERROR);
            atomic_store(&session.metadata->owner, no_owner);
            result = 1;
            continue;
        }
        clock_gettime(CLOCK_MONOTONIC, &first_token_time);
        const char *limit_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (moirae_parse_generation_limit(limit_env, &limit) != 0) {
            fprintf(stderr, TAG " Invalid MOIRAE_QWEN_MAX_GEN_TOKENS; using default %u.\n",
                    MOIRAE_DEFAULT_GENERATION_LIMIT);
        }
        uint64_t capacity = atomic_load(&session.metadata->history_capacity);
        uint64_t context_remaining = BN_CONTEXT > sequence ? BN_CONTEXT - sequence : 0;
        uint64_t history_remaining = capacity > end ? capacity - end : 0;
        limit = moirae_effective_generation_limit(limit, context_remaining, history_remaining);
        int out = connect_uds(output_path), eos = 0, failed = 0;
        if (out >= 0) {
            UDSControlFrame begin = {.cmd = UDS_CMD_ECHO_BEGIN, .session_id = id};
            if (send_control_frame(out, &begin) != sizeof(begin)) { result = failed = 1; }
        }
        while (out >= 0 && !failed && generated < limit && token != BN_EOS && token != BN_EOS_ALT && sequence < BN_CONTEXT) {
            uint64_t at = atomic_load(&session.metadata->end_offset);
            session.tokens[at] = token; atomic_store(&session.metadata->end_offset, at + 1);
            UDSControlFrame echo = {.cmd = UDS_CMD_ECHO_TOKEN, .session_id = id, .token_count = 1, .history_offset = at};
            if (send_control_frame(out, &echo) != sizeof(echo)) { result = failed = 1; break; }
            embed(&s, &token, 1);
            forward(&s, sequence++); token = next_token(&s); ++generated; processed = at + 1;
        }
        eos = token == BN_EOS || token == BN_EOS_ALT;
        if (out >= 0) {
            /* Tell the output frontend how the reply ended. */
            UDSControlFrame done = {.cmd = failed ? UDS_CMD_ECHO_ERROR : eos ? UDS_CMD_ECHO_EOS : UDS_CMD_ECHO_TRUNCATED,
                                    .session_id = id, .token_id = eos ? token : 0};
            send_control_frame(out, &done);
        }
        if (out >= 0) close(out);
        clock_gettime(CLOCK_MONOTONIC, &generation_end);
        atomic_store(&session.metadata->status, sequence >= BN_CONTEXT ? QWEN_SESSION_CONTEXT_FULL : QWEN_SESSION_READY);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        double elapsed = (double)(generation_end.tv_sec - generation_start.tv_sec) +
            (double)(generation_end.tv_nsec - generation_start.tv_nsec) / 1e9;
        printf(TAG " Generation complete: %u tokens%s in %.3f seconds.\n", generated, eos ? " (EOS)" : "", elapsed);
        /* Prefill ends when the first token is available; decode covers the rest. */
        double prefill = (double)(first_token_time.tv_sec - generation_start.tv_sec) +
            (double)(first_token_time.tv_nsec - generation_start.tv_nsec) / 1e9;
        double decode = elapsed - prefill;
        printf(TAG " Prefill: %llu tokens in %.3f s (%.2f tok/s); decode: %u tokens in %.3f s (%.2f tok/s).\n",
               (unsigned long long)prompt_tokens, prefill, prefill > 0 ? prompt_tokens / prefill : 0.0,
               generated, decode, decode > 0 ? generated / decode : 0.0);
        fflush(stdout);
        if (shutdown_on_complete || (shutdown_on_eos && eos)) break;
    }
    /* Stop the session's output frontend as well; the shutdown tool waits for both. */
    if (access(output_path, F_OK) == 0) {
        int output = connect_uds(output_path);
        if (output >= 0) {
            UDSControlFrame stop = {.cmd = UDS_CMD_SHUTDOWN, .session_id = id};
            send_control_frame(output, &stop);
            close(output);
        }
    }
    close(server); unlink(backend_path); qwen_session_set_backend_info(&session, 0, ""); qwen_session_close(&session); close(lock);
    if (created) unlink(cache_path);
    munmap(weight_map, weight_size);
    return result;
}

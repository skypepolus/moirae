#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "deepseek_v2_config.h"
#include "deepseek_v2_metal.h"
#include "deepseek_v2_weights.h"
#include "qwen_session.h"
#include "shm_ipc_protocol.h"

int prepare_temp_kv_cache_path(uint64_t, char *, size_t);
void *create_temp_kv_cache(const char *, size_t, int *);
int setup_uds_server(const char *);
int server_receive_frame(int, UDSControlFrame *);
int connect_uds(const char *);
int send_control_frame(int, const UDSControlFrame *);
void *map_readonly_aot_file(const char *, size_t *);

typedef struct {
    void *weights, *cache, *hidden, *norm, *q, *rope_q, *kv_a, *rope_key, *latent, *attn, *latent_attn, *projection;
    void *gate, *up, *intermediate, *expert_intermediate, *down, *router, *expert_ids, *expert_weights, *expert_offsets;
    void *q_abs, *attention_scores;
    void *logits, *token;
    const DeepseekV2Weights *model;
    FILE *dump;
    int dump_layer;
} State;

/*
 * MOIRAE_DEEPSEEK_V2_DUMP is an opt-in stream of 48-byte records:
 * stage[32], layer (u32), element_size (u32), element_count (u64), payload.
 * Each record is synchronized before copying shared Metal memory, making it
 * suitable for comparison with a deterministic reference implementation.
 */
static void dump_tensor(State *s, const char *stage, uint32_t layer,
                        void *buffer, uint64_t count, uint32_t element_size) {
    if (!s->dump || (s->dump_layer >= 0 && layer != (uint32_t)s->dump_layer &&
                     strcmp(stage, "token") && strcmp(stage, "embedding"))) return;
    struct {
        char stage[32];
        uint32_t layer, element_size;
        uint64_t count;
    } header = {{0}, layer, element_size, count};
    strncpy(header.stage, stage, sizeof(header.stage) - 1);
    deepseek_v2_metal_wait();
    fwrite(&header, sizeof(header), 1, s->dump);
    fwrite(deepseek_v2_metal_contents(buffer), element_size, (size_t)count, s->dump);
    fflush(s->dump);
}

static void forward(State *s, uint64_t position) {
    const DeepseekV2Weights *w = s->model;
    for (uint32_t layer = 0; layer < DEEPSEEK_V2_LAYERS; ++layer) {
        deepseek_v2_rmsnorm(s->norm, s->hidden, s->weights, w->attention_norm[layer].offset,
                            DEEPSEEK_V2_HIDDEN);
        dump_tensor(s, "attention_norm", layer, s->norm, 2048, sizeof(uint16_t));
        deepseek_v2_gemv(s->q, s->norm, s->weights, w->q[layer].offset, 3072, DEEPSEEK_V2_HIDDEN);
        dump_tensor(s, "q", layer, s->q, 3072, sizeof(uint16_t));
        deepseek_v2_gemv(s->kv_a, s->norm, s->weights, w->kv_a[layer].offset, 576, DEEPSEEK_V2_HIDDEN);
        dump_tensor(s, "kv_a", layer, s->kv_a, 576, sizeof(uint16_t));
        deepseek_v2_rmsnorm(s->latent, s->kv_a, s->weights, w->kv_norm[layer].offset,
                            DEEPSEEK_V2_KV_LORA_RANK);
        dump_tensor(s, "kv_latent_norm", layer, s->latent, 512, sizeof(uint16_t));
        /* kv_a's final 64 values are the MQA RoPE key. */
        deepseek_v2_rope(s->rope_q, s->q, s->rope_key, s->kv_a, position);
        dump_tensor(s, "yarn_q", layer, s->rope_q, 3072, sizeof(uint16_t));
        dump_tensor(s, "yarn_key", layer, s->rope_key, 64, sizeof(uint16_t));
        deepseek_v2_cache_append(s->cache, s->latent, s->rope_key, layer, position);
        deepseek_v2_attention(s->attn, s->latent_attn, s->rope_q, s->cache, s->weights, s->q_abs, s->attention_scores,
                              w->kv_b[layer].offset, layer, position + 1);
        dump_tensor(s, "mla_absorbed_q", layer, s->q_abs, 8192, sizeof(uint16_t));
        dump_tensor(s, "mla_scores", layer, s->attention_scores,
                    (uint64_t)DEEPSEEK_V2_Q_HEADS * DEEPSEEK_V2_CONTEXT, sizeof(float));
        dump_tensor(s, "mla_latent_output", layer, s->latent_attn, 8192, sizeof(uint16_t));
        dump_tensor(s, "mla_attention", layer, s->attn, 2048, sizeof(uint16_t));
        deepseek_v2_gemv(s->projection, s->attn, s->weights, w->o[layer].offset,
                          DEEPSEEK_V2_HIDDEN, DEEPSEEK_V2_HIDDEN);
        dump_tensor(s, "attention_projection", layer, s->projection, 2048, sizeof(uint16_t));
        deepseek_v2_residual(s->hidden, s->projection, DEEPSEEK_V2_HIDDEN);
        dump_tensor(s, "post_attention_residual", layer, s->hidden, 2048, sizeof(uint16_t));
        deepseek_v2_rmsnorm(s->norm, s->hidden, s->weights, w->ffn_norm[layer].offset,
                            DEEPSEEK_V2_HIDDEN);
        if (layer == 0) {
            deepseek_v2_gemv(s->gate, s->norm, s->weights, w->dense_gate.offset, 10944, 2048);
            deepseek_v2_gemv(s->up, s->norm, s->weights, w->dense_up.offset, 10944, 2048);
            deepseek_v2_swiglu(s->intermediate, s->gate, s->up, 10944);
            deepseek_v2_gemv(s->down, s->intermediate, s->weights, w->dense_down.offset, 2048, 10944);
            dump_tensor(s, "dense_mlp", layer, s->down, 2048, sizeof(uint16_t));
            deepseek_v2_residual(s->hidden, s->down, DEEPSEEK_V2_HIDDEN);
            dump_tensor(s, "layer_output", layer, s->hidden, 2048, sizeof(uint16_t));
            continue;
        }
        deepseek_v2_gemv(s->router, s->norm, s->weights, w->router[layer].offset, 64, 2048);
        deepseek_v2_route(s->router, s->expert_ids, s->expert_weights);
        dump_tensor(s, "router_logits", layer, s->router, 64, sizeof(uint16_t));
        dump_tensor(s, "router_topk", layer, s->expert_ids, 6, sizeof(uint16_t));
        dump_tensor(s, "router_probs", layer, s->expert_weights, 6, sizeof(uint16_t));
        deepseek_v2_moe(s->down, s->expert_intermediate, s->norm, s->weights,
                        s->expert_ids, s->expert_weights, s->expert_offsets, layer);
        /* The two shared experts are stored as a single 2816-wide SwiGLU MLP. */
        deepseek_v2_gemv(s->gate, s->norm, s->weights, w->shared_gate[layer].offset, 2816, 2048);
        deepseek_v2_gemv(s->up, s->norm, s->weights, w->shared_up[layer].offset, 2816, 2048);
        deepseek_v2_swiglu(s->intermediate, s->gate, s->up, 2816);
        deepseek_v2_gemv(s->projection, s->intermediate, s->weights, w->shared_down[layer].offset, 2048, 2816);
        deepseek_v2_residual(s->down, s->projection, 2048);
        dump_tensor(s, "moe_expert_sum", layer, s->down, 2048, sizeof(uint16_t));
        deepseek_v2_residual(s->hidden, s->down, 2048);
        dump_tensor(s, "layer_output", layer, s->hidden, 2048, sizeof(uint16_t));
    }
}

static uint32_t next_token(State *s) {
    deepseek_v2_rmsnorm(s->norm, s->hidden, s->weights, s->model->output_norm.offset, 2048);
    dump_tensor(s, "final_norm", DEEPSEEK_V2_LAYERS, s->norm, 2048, sizeof(uint16_t));
    deepseek_v2_gemv(s->logits, s->norm, s->weights, s->model->output.offset, DEEPSEEK_V2_VOCAB, 2048);
    dump_tensor(s, "logits", DEEPSEEK_V2_LAYERS, s->logits, DEEPSEEK_V2_VOCAB, sizeof(uint16_t));
    deepseek_v2_argmax(s->token, s->logits, DEEPSEEK_V2_VOCAB);
    deepseek_v2_metal_wait();
    return *(uint32_t *)deepseek_v2_metal_contents(s->token);
}

static void *buffer(size_t values) {
    return deepseek_v2_metal_allocate(values * sizeof(uint16_t));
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
    QwenSession session;
    if (qwen_session_open(id, 0, &session) != 0) {
        fprintf(stderr, "[DeepSeek-V2] Session %016llX is not initialized; create it with deepseek_v2_session_create.\n",
                (unsigned long long)id);
        return 1;
    }
    if (strcmp(session.metadata->model, MOIRAE_MODEL_ID)) {
        fprintf(stderr, "[DeepSeek-V2] Session model is '%s', expected '%s'.\n", session.metadata->model, MOIRAE_MODEL_ID);
        qwen_session_close(&session); return 1;
    }
    int lock = qwen_session_claim_backend(id, &session, (uint32_t)getpid(), MOIRAE_MODEL_ID);
    if (lock < 0) { qwen_session_close(&session); return 1; }
    char backend_path[4096], output_path[4096], cache_path[QWEN_SESSION_KV_PATH_SIZE];
    if (qwen_session_backend_socket_path(id, backend_path, sizeof(backend_path)) ||
        qwen_session_output_socket_path(id, output_path, sizeof(output_path))) return 1;
    const char *home = getenv("HOME"), *override = getenv("MOIRAE_DEEPSEEK_V2_WEIGHTS");
    char default_path[4096];
    if (!home || snprintf(default_path, sizeof(default_path), "%s/.moirae/bin/deepseek-v2-lite-chat/fp16/deepseek_v2_weights_aot.bin", home) >= (int)sizeof(default_path)) return 1;
    const char *path = override && *override ? override : default_path;
    size_t weight_size; void *weight_map = map_readonly_aot_file(path, &weight_size);
    if (!weight_map) { fprintf(stderr, "[DeepSeek-V2] Cannot mmap FP16 AOT weights: %s\n", path); return 1; }
    DeepseekV2Weights model;
    if (deepseek_v2_map_weights(weight_map, weight_size, &model)) { fprintf(stderr, "[DeepSeek-V2] Invalid V2 AOT weight contract.\n"); return 1; }
    if (deepseek_v2_metal_init("build/deepseek-v2-lite-chat/fp16/deepseek_v2_kernels.metallib")) return 1;
    int created = 0;
    size_t cache_bytes = (size_t)deepseek_v2_kv_bytes(DEEPSEEK_V2_CONTEXT);
    if (prepare_temp_kv_cache_path(id, cache_path, sizeof(cache_path)) ||
        qwen_session_set_backend_info(&session, (uint32_t)getpid(), cache_path)) return 1;
    void *cache_map = create_temp_kv_cache(cache_path, cache_bytes, &created);
    if (!cache_map) return 1;
    State s = {.weights=deepseek_v2_metal_bind(weight_map, weight_size), .cache=deepseek_v2_metal_bind(cache_map, cache_bytes), .model=&model};
    const char *dump_path = getenv("MOIRAE_DEEPSEEK_V2_DUMP");
    if (dump_path && *dump_path && !(s.dump = fopen(dump_path, "wb"))) {
        fprintf(stderr, "[DeepSeek-V2] Cannot open tensor dump: %s\n", dump_path);
        return 1;
    }
    s.dump_layer = -1;
    const char *dump_layer = getenv("MOIRAE_DEEPSEEK_V2_DUMP_LAYER");
    if (dump_layer && *dump_layer) {
        char *end;
        long parsed = strtol(dump_layer, &end, 10);
        /* Layer 27 selects the final norm and logits only. */
        if (*end || parsed < 0 || parsed > DEEPSEEK_V2_LAYERS) {
            fprintf(stderr, "[DeepSeek-V2] Invalid dump layer: %s\n", dump_layer);
            return 1;
        }
        s.dump_layer = (int)parsed;
    }
    s.hidden=buffer(2048); s.norm=buffer(2048); s.q=buffer(3072); s.rope_q=buffer(3072);
    s.kv_a=buffer(576); s.rope_key=buffer(64); s.latent=buffer(512);
    s.attn=buffer(2048); s.latent_attn=buffer(DEEPSEEK_V2_Q_HEADS * DEEPSEEK_V2_KV_LORA_RANK);
    s.projection=buffer(2048); s.gate=buffer(10944); s.up=buffer(10944); s.intermediate=buffer(10944);
    s.q_abs=buffer(DEEPSEEK_V2_Q_HEADS * DEEPSEEK_V2_KV_LORA_RANK);
    s.attention_scores=deepseek_v2_metal_allocate((size_t)DEEPSEEK_V2_Q_HEADS * DEEPSEEK_V2_CONTEXT * sizeof(float));
    s.expert_intermediate=buffer(DEEPSEEK_V2_ACTIVE_EXPERTS * DEEPSEEK_V2_MOE_INTERMEDIATE);
    s.down=buffer(2048); s.router=buffer(64); s.expert_ids=deepseek_v2_metal_allocate(6*sizeof(uint16_t));
    s.expert_weights=buffer(6); s.logits=buffer(DEEPSEEK_V2_VOCAB); s.token=deepseek_v2_metal_allocate(sizeof(uint32_t));
    s.expert_offsets=deepseek_v2_metal_allocate((size_t)DEEPSEEK_V2_LAYERS * DEEPSEEK_V2_ROUTED_EXPERTS * 3 * sizeof(uint64_t));
    if (!s.weights || !s.cache || !s.hidden || !s.attn || !s.rope_q || !s.rope_key || !s.latent_attn || !s.token ||
        !s.q_abs || !s.attention_scores || !s.expert_intermediate || !s.expert_offsets) return 1;
    uint64_t *expert_offsets = deepseek_v2_metal_contents(s.expert_offsets);
    for (uint32_t layer = 1; layer < DEEPSEEK_V2_LAYERS; ++layer)
        for (uint32_t expert = 0; expert < DEEPSEEK_V2_ROUTED_EXPERTS; ++expert) {
            size_t base = ((size_t)layer * DEEPSEEK_V2_ROUTED_EXPERTS + expert) * 3;
            expert_offsets[base] = model.expert_gate[layer][expert].offset;
            expert_offsets[base + 1] = model.expert_up[layer][expert].offset;
            expert_offsets[base + 2] = model.expert_down[layer][expert].offset;
        }
    int server = setup_uds_server(backend_path);
    if (server < 0) return 1;
    qwen_session_record_precision(&session, MOIRAE_MODEL_ID, "fp16");
    printf("[DeepSeek-V2] Ready: session %016llX, 27-layer MLA/MoE FP16 backend.\n", (unsigned long long)id); fflush(stdout);
    uint64_t processed = atomic_load(&session.metadata->start_offset), start = processed;
    uint32_t sequence = 0; int result = 0;
    uint64_t backend_owner =
        qwen_session_owner_value(QWEN_SESSION_OWNER_BACKEND, (uint32_t)getpid());
    for (;;) {
        UDSControlFrame frame;
        if (server_receive_frame(server, &frame) != sizeof(frame) || frame.session_id != id) continue;
        if (frame.cmd == UDS_CMD_SHUTDOWN) break;
        if (frame.cmd != UDS_CMD_SUBMIT_PROMPT) continue;
        uint64_t owner = atomic_load_explicit(&session.metadata->owner, memory_order_acquire);
        uint64_t expected_owner = owner;
        if (qwen_session_owner_role(owner) != QWEN_SESSION_OWNER_INPUT ||
            !atomic_compare_exchange_strong_explicit(&session.metadata->owner, &expected_owner,
                                                     backend_owner, memory_order_acq_rel,
                                                     memory_order_acquire)) {
            fprintf(stderr, "[DeepSeek-V2] Cannot claim prompt history (owner role %u).\n",
                    (unsigned)qwen_session_owner_role(expected_owner));
            continue;
        }
        uint32_t expected = QWEN_SESSION_PROMPT_READY;
        if (!atomic_compare_exchange_strong(&session.metadata->status, &expected, QWEN_SESSION_PROCESSING)) {
            fprintf(stderr, "[DeepSeek-V2] Session is not prompt-ready (status %u).\n", expected);
            atomic_store(&session.metadata->owner, qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0));
            continue;
        }
        uint64_t end = atomic_load(&session.metadata->end_offset);
        if (!frame.token_count || frame.history_offset < processed || frame.history_offset + frame.token_count != end ||
            end - start > DEEPSEEK_V2_CONTEXT) { fprintf(stderr, "[DeepSeek-V2] Invalid session history state.\n"); atomic_store(&session.metadata->status,QWEN_SESSION_ERROR); atomic_store(&session.metadata->owner, qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0)); result=1; continue; }
        struct timespec generation_start, first_token_time, generation_end;
        uint64_t prompt_tokens = end - processed;
        clock_gettime(CLOCK_MONOTONIC, &generation_start);
        for (; processed < end; ++processed, ++sequence) {
            *(uint32_t *)deepseek_v2_metal_contents(s.token) = session.tokens[processed];
            dump_tensor(&s, "token", UINT32_MAX, s.token, 1, sizeof(uint32_t));
            deepseek_v2_embed(s.hidden, s.weights, model.token_embedding.offset, session.tokens[processed]);
            dump_tensor(&s, "embedding", UINT32_MAX, s.hidden, 2048, sizeof(uint16_t));
            forward(&s, sequence);
        }
        uint32_t generated = 0, limit = 512, token = next_token(&s);
        clock_gettime(CLOCK_MONOTONIC, &first_token_time);
        const char *limit_env = getenv("MOIRAE_QWEN_MAX_GEN_TOKENS");
        if (limit_env && *limit_env) { char *tail; unsigned long parsed=strtoul(limit_env,&tail,10); if (!*tail && parsed && parsed<=512) limit=(uint32_t)parsed; }
        int out = connect_uds(output_path), eos = 0;
        while (out >= 0 && generated < limit && token != DEEPSEEK_V2_EOS && sequence < DEEPSEEK_V2_CONTEXT) {
            uint64_t at = atomic_load(&session.metadata->end_offset);
            session.tokens[at] = token; atomic_store(&session.metadata->end_offset, at + 1);
            UDSControlFrame echo={.cmd=UDS_CMD_ECHO_TOKEN,.session_id=id,.token_count=1,.history_offset=at};
            if (send_control_frame(out,&echo) != sizeof(echo)) { result=1; break; }
            *(uint32_t *)deepseek_v2_metal_contents(s.token)=token;
            dump_tensor(&s, "token", UINT32_MAX, s.token, 1, sizeof(uint32_t));
            deepseek_v2_embed(s.hidden,s.weights,model.token_embedding.offset,token);
            dump_tensor(&s, "embedding", UINT32_MAX, s.hidden, 2048, sizeof(uint16_t));
            forward(&s,sequence++); token=next_token(&s); ++generated; processed=at+1;
        }
        eos = token == DEEPSEEK_V2_EOS;
        if (out >= 0 && eos) { UDSControlFrame f={.cmd=UDS_CMD_ECHO_EOS,.session_id=id,.token_id=token}; send_control_frame(out,&f); }
        if (out >= 0) close(out);
        clock_gettime(CLOCK_MONOTONIC, &generation_end);
        atomic_store(&session.metadata->status, sequence >= DEEPSEEK_V2_CONTEXT ? QWEN_SESSION_CONTEXT_FULL : QWEN_SESSION_READY);
        atomic_store_explicit(&session.metadata->owner,
                              qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0),
                              memory_order_release);
        double elapsed = (double)(generation_end.tv_sec - generation_start.tv_sec) +
            (double)(generation_end.tv_nsec - generation_start.tv_nsec) / 1e9;
        printf("[DeepSeek-V2] Generation complete: %u tokens%s in %.3f seconds.\n",
               generated, eos ? " (EOS)" : "", elapsed);
        /* Prefill ends when the first token is available; decode covers the rest. */
        double prefill = (double)(first_token_time.tv_sec - generation_start.tv_sec) +
            (double)(first_token_time.tv_nsec - generation_start.tv_nsec) / 1e9;
        double decode = elapsed - prefill;
        printf("[DeepSeek-V2] Prefill: %llu tokens in %.3f s (%.2f tok/s); decode: %u tokens in %.3f s (%.2f tok/s).\n",
               (unsigned long long)prompt_tokens, prefill, prefill > 0 ? prompt_tokens / prefill : 0.0,
               generated, decode, decode > 0 ? generated / decode : 0.0);
        fflush(stdout);
        if (shutdown_on_complete || (shutdown_on_eos && eos)) break;
    }
    close(server); unlink(backend_path); qwen_session_set_backend_info(&session,0,""); qwen_session_close(&session); close(lock);
    if (created) unlink(cache_path);
    munmap(weight_map,weight_size);
    if (s.dump) fclose(s.dump);
    return result;
}

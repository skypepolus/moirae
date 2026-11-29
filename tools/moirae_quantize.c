/*
 * Requantizes the FP16 matrices of a Moirae AOT weight file as GGML Q4_K and
 * Q6_K blocks in a Q4_K_M-style mix, without llama.cpp.
 *
 *   moirae_quantize --input fp16.bin --output q4_k_m.bin [--as-fp16]
 *
 * Tensor policy, by AOT name (FP32 tensors are always copied):
 *   - kept FP16: norm gains, the MLA KV-B matrix, expert routers, and any
 *     tensor whose size is not a multiple of 256 values;
 *   - Q6_K: the output projection (or the embedding when it doubles as the
 *     output projection), and the value and down/output projections of the
 *     layers llama.cpp's use_more_bits() selects;
 *   - Q4_K: everything else.
 * --as-fp16 writes the quantized values back as FP16, so an FP16 backend can
 * serve as a reference for the K-quant kernels.
 *
 * The block formats and the scale searches follow ggml-quants.c
 * (quantize_row_q4_K_ref, quantize_row_q6_K_ref).
 */
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "shm_ipc_protocol.h"

enum { F32 = 0, F16 = 1, Q4_K = 12, Q6_K = 14, QK = 256, Q4_K_BYTES = 144, Q6_K_BYTES = 210 };

static inline float h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static inline uint16_t f2h(float f) { _Float16 v = (_Float16)f; uint16_t h; memcpy(&h, &v, 2); return h; }
static inline int nearest_int(float f) { return (int)lrintf(f); }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

/* x ~= scale * L + min with L in [0, nmax]; returns scale and -min in *the_min. */
static float make_qkx2_quants(int n, int nmax, const float *x, const float *weights, uint8_t *L, float *the_min,
                              uint8_t *Laux, float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0], sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += weights[i]; sum_x += weights[i] * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) { memset(L, 0, (size_t)n); *the_min = -min; return 0.0f; }
    float iscale = nmax / (max - min), scale = 1 / iscale, best = 0;
    for (int i = 0; i < n; ++i) {
        L[i] = (uint8_t)clampi(nearest_int(iscale * (x[i] - min)), 0, nmax);
        float diff = scale * L[i] + min - x[i];
        best += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = clampi(nearest_int(iscale * (x[i] - min)), 0, nmax);
            Laux[i] = (uint8_t)l;
            float w = weights[i];
            sum_l += w * l; sum_l2 += w * l * l; sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0) continue;
        float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D, this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (this_min > 0) { this_min = 0; this_scale = sum_xl / sum_l2; }
        float mad = 0;
        for (int i = 0; i < n; ++i) { float diff = this_scale * Laux[i] + this_min - x[i]; mad += weights[i] * diff * diff; }
        if (mad < best) { memcpy(L, Laux, (size_t)n); best = mad; scale = this_scale; min = this_min; }
    }
    *the_min = -min;
    return scale;
}

/* x ~= scale * (L - nmax) with L in [0, 2 nmax - 1], weighted by x^2. */
static float make_qx_quants(int n, int nmax, const float *x, int8_t *L) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; ++i) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < 1e-15f) { memset(L, 0, (size_t)n); return 0.0f; }
    float iscale = -nmax / max, sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = clampi(nearest_int(iscale * x[i]), -nmax, nmax - 1);
        L[i] = (int8_t)(l + nmax);
        float w = x[i] * x[i];
        sumlx += w * x[i] * l; suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.0f, best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (!is) continue;
        iscale = -(nmax + 0.1f * is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = clampi(nearest_int(iscale * x[i]), -nmax, nmax - 1);
            float w = x[i] * x[i];
            sumlx += w * x[i] * l; suml2 += w * l * l;
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) L[i] = (int8_t)(nmax + clampi(nearest_int(iscale * x[i]), -nmax, nmax - 1));
            scale = sumlx / suml2; best = scale * sumlx;
        }
    }
    return scale;
}

/* Q4_K block: FP16 d, FP16 dmin, 12 bytes of 6-bit (scale, min) pairs, 128 bytes of 4-bit values. */
static void k4_scale_min(int j, const uint8_t *q, uint8_t *sc, uint8_t *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)); *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}

static void quantize_q4_k(const float *x, uint8_t *out) {
    uint8_t L[QK], Laux[32], *scales_out = out + 4, *qs = out + 16;
    float weights[32], mins[8], scales[8], max_scale = 0, max_min = 0;
    for (int j = 0; j < 8; ++j) {
        float sum_x2 = 0;
        for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
        float av_x = sqrtf(sum_x2 / 32);
        for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32 * j + l]);
        scales[j] = make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.0f, 0.1f, 20);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }
    float inv_scale = max_scale > 0 ? 63.0f / max_scale : 0.0f, inv_min = max_min > 0 ? 63.0f / max_min : 0.0f;
    memset(scales_out, 0, 12);
    for (int j = 0; j < 8; ++j) {
        uint8_t ls = (uint8_t)clampi(nearest_int(inv_scale * scales[j]), 0, 63);
        uint8_t lm = (uint8_t)clampi(nearest_int(inv_min * mins[j]), 0, 63);
        if (j < 4) { scales_out[j] = ls; scales_out[j + 4] = lm; }
        else {
            scales_out[j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
            scales_out[j - 4] |= (uint8_t)((ls >> 4) << 6);
            scales_out[j] |= (uint8_t)((lm >> 4) << 6);
        }
    }
    uint16_t d = f2h(max_scale / 63.0f), dmin = f2h(max_min / 63.0f);
    memcpy(out, &d, 2); memcpy(out + 2, &dmin, 2);
    for (int j = 0; j < 8; ++j) {
        uint8_t sc, m;
        k4_scale_min(j, scales_out, &sc, &m);
        float dj = h2f(d) * sc;
        if (!dj) continue;
        float dm = h2f(dmin) * m;
        for (int i = 0; i < 32; ++i) L[32 * j + i] = (uint8_t)clampi(nearest_int((x[32 * j + i] + dm) / dj), 0, 15);
    }
    for (int j = 0; j < QK; j += 64)
        for (int l = 0; l < 32; ++l) *qs++ = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
}

static void dequantize_q4_k(const uint8_t *in, float *y) {
    uint16_t dh, mh;
    memcpy(&dh, in, 2); memcpy(&mh, in + 2, 2);
    const float d = h2f(dh), dmin = h2f(mh);
    const uint8_t *scales = in + 4, *qs = in + 16;
    for (int j = 0; j < 8; ++j) {
        uint8_t sc, m;
        k4_scale_min(j, scales, &sc, &m);
        const uint8_t *q = qs + (j / 2) * 32;
        for (int l = 0; l < 32; ++l) y[32 * j + l] = d * sc * (j & 1 ? q[l] >> 4 : q[l] & 0xF) - dmin * m;
    }
}

/* Q6_K block: 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 signed scales, FP16 d. */
static void quantize_q6_k(const float *x, uint8_t *out) {
    int8_t L[QK];
    float scales[16], max_scale = 0, max_abs_scale = 0;
    for (int ib = 0; ib < 16; ++ib) {
        scales[ib] = make_qx_quants(16, 32, x + 16 * ib, L + 16 * ib);
        if (fabsf(scales[ib]) > max_abs_scale) { max_abs_scale = fabsf(scales[ib]); max_scale = scales[ib]; }
    }
    memset(out, 0, Q6_K_BYTES);
    if (max_abs_scale < 1e-15f) return;
    uint8_t *ql = out, *qh = out + 128;
    int8_t *sc = (int8_t *)out + 192;
    float iscale = -128.0f / max_scale;
    uint16_t d = f2h(1 / iscale);
    memcpy(out + 208, &d, 2);
    for (int ib = 0; ib < 16; ++ib) sc[ib] = (int8_t)clampi(nearest_int(iscale * scales[ib]), -128, 127);
    for (int j = 0; j < 16; ++j) {
        float dj = h2f(d) * sc[j];
        if (!dj) { for (int i = 0; i < 16; ++i) L[16 * j + i] = 32; continue; }
        for (int i = 0; i < 16; ++i) L[16 * j + i] = (int8_t)(clampi(nearest_int(x[16 * j + i] / dj), -32, 31) + 32);
    }
    for (int j = 0; j < QK; j += 128, ql += 64, qh += 32)
        for (int l = 0; l < 32; ++l) {
            uint8_t q1 = (uint8_t)L[j + l], q2 = (uint8_t)L[j + l + 32], q3 = (uint8_t)L[j + l + 64], q4 = (uint8_t)L[j + l + 96];
            ql[l] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
            ql[l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
            qh[l] = (uint8_t)((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
        }
}

static void dequantize_q6_k(const uint8_t *in, float *y) {
    const uint8_t *ql = in, *qh = in + 128;
    const int8_t *sc = (const int8_t *)in + 192;
    uint16_t dh;
    memcpy(&dh, in + 208, 2);
    const float d = h2f(dh);
    for (int j = 0; j < QK; j += 128, ql += 64, qh += 32, sc += 8)
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32, q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32, q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[j + l] = d * sc[is] * q1; y[j + l + 32] = d * sc[is + 2] * q2;
            y[j + l + 64] = d * sc[is + 4] * q3; y[j + l + 96] = d * sc[is + 6] * q4;
        }
}

static int ends_with(const char *s, const char *suffix) {
    size_t n = strlen(s), m = strlen(suffix);
    return n >= m && !strcmp(s + n - m, suffix);
}

static int layer_of(const char *name) { return strncmp(name, "blk.", 4) ? -1 : atoi(name + 4); }

/* llama.cpp's use_more_bits(). */
static int more_bits(int layer, int layers) {
    return layer < layers / 8 || layer >= 7 * layers / 8 || (layer - layers / 8) % 3 == 2;
}

static uint32_t choose_type(const AOTTensorEntry *e, int layers, int has_output) {
    static const char *const keep[] = {"norm.weight", "kv_b.weight", "router.weight", "router.bias",
                                       "ssm_alpha.weight", "ssm_beta.weight"};
    static const char *const wide[] = {"attn_v.weight", "attn.v.weight", "ffn_down.weight", ".down.weight", ".out.weight"};
    if (e->ggml_type != F16 || (e->size_bytes / 2) % QK) return e->ggml_type;
    for (size_t i = 0; i < sizeof(keep) / sizeof(keep[0]); ++i) if (ends_with(e->name, keep[i])) return F16;
    if (!strcmp(e->name, "output.weight") || (!has_output && !strcmp(e->name, "token_embd.weight"))) return Q6_K;
    int layer = layer_of(e->name);
    if (layer >= 0 && more_bits(layer, layers))
        for (size_t i = 0; i < sizeof(wide) / sizeof(wide[0]); ++i) if (ends_with(e->name, wide[i])) return Q6_K;
    return Q4_K;
}

int main(int argc, char **argv) {
    const char *input = NULL, *output = NULL;
    int as_fp16 = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--input") && i + 1 < argc) input = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
        else if (!strcmp(argv[i], "--as-fp16")) as_fp16 = 1;
        else { input = NULL; break; }
    }
    if (!input || !output) {
        fprintf(stderr, "Usage: %s --input <FP16 AOT weights> --output <Q4_K_M AOT weights> [--as-fp16]\n", argv[0]);
        return 2;
    }
    int in_fd = open(input, O_RDONLY);
    struct stat st;
    if (in_fd < 0 || fstat(in_fd, &st)) { perror(input); return 1; }
    const uint8_t *in = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    if (in == MAP_FAILED) { perror("mmap input"); return 1; }
    const AOTWeightHeader *header = (const AOTWeightHeader *)in;
    if ((size_t)st.st_size < sizeof(*header) || memcmp(header->magic, "AOTW", 4) || header->version != 1) {
        fprintf(stderr, "%s is not an AOT weight file.\n", input);
        return 1;
    }
    uint32_t count = header->num_tensors;
    const AOTTensorEntry *entries = (const AOTTensorEntry *)(in + sizeof(*header));
    AOTTensorEntry *out_entries = calloc(count, sizeof(*out_entries));
    int layers = 0, has_output = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (layer_of(entries[i].name) >= layers) layers = layer_of(entries[i].name) + 1;
        if (!strcmp(entries[i].name, "output.weight")) has_output = 1;
        if (entries[i].ggml_type != F16 && entries[i].ggml_type != F32) {
            fprintf(stderr, "%s is not FP16: tensor %s has GGML type %u.\n", input, entries[i].name, entries[i].ggml_type);
            return 1;
        }
    }
    uint64_t offset = (sizeof(*header) + (uint64_t)count * sizeof(*entries) + PAGE_SIZE_BYTES - 1) & ~(uint64_t)(PAGE_SIZE_BYTES - 1);
    uint64_t counts[3] = {0, 0, 0};
    uint32_t *types = calloc(count, sizeof(*types));
    for (uint32_t i = 0; i < count; ++i) {
        types[i] = choose_type(&entries[i], layers, has_output);
        out_entries[i] = entries[i];
        uint64_t blocks = entries[i].size_bytes / 2 / QK;
        if (types[i] == Q4_K || types[i] == Q6_K) {
            ++counts[types[i] == Q4_K ? 0 : 1];
            if (!as_fp16) {
                out_entries[i].ggml_type = types[i];
                out_entries[i].size_bytes = blocks * (types[i] == Q4_K ? Q4_K_BYTES : Q6_K_BYTES);
            }
        } else ++counts[2];
        out_entries[i].offset = offset;
        offset = (offset + out_entries[i].size_bytes + PAGE_SIZE_BYTES - 1) & ~(uint64_t)(PAGE_SIZE_BYTES - 1);
    }
    int out_fd = open(output, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0 || ftruncate(out_fd, (off_t)offset)) { perror(output); return 1; }
    uint8_t *out = mmap(NULL, (size_t)offset, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out == MAP_FAILED) { perror("mmap output"); return 1; }
    AOTWeightHeader out_header = *header;
    out_header.total_size = offset;
    memcpy(out, &out_header, sizeof(out_header));
    memcpy(out + sizeof(out_header), out_entries, (size_t)count * sizeof(*out_entries));
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *src = in + entries[i].offset;
        uint8_t *dst = out + out_entries[i].offset;
        uint32_t type = types[i];
        if (type != Q4_K && type != Q6_K) { memcpy(dst, src, entries[i].size_bytes); continue; }
        size_t blocks = entries[i].size_bytes / 2 / QK, bytes = type == Q4_K ? Q4_K_BYTES : Q6_K_BYTES;
        dispatch_apply((blocks + 255) / 256, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t chunk) {
            float x[QK];
            uint8_t packed[Q6_K_BYTES];
            size_t end = (chunk + 1) * 256 < blocks ? (chunk + 1) * 256 : blocks;
            for (size_t b = chunk * 256; b < end; ++b) {
                const uint16_t *values = (const uint16_t *)(src + b * QK * 2);
                for (int k = 0; k < QK; ++k) x[k] = h2f(values[k]);
                uint8_t *target = as_fp16 ? packed : dst + b * bytes;
                if (type == Q4_K) quantize_q4_k(x, target); else quantize_q6_k(x, target);
                if (as_fp16) {
                    if (type == Q4_K) dequantize_q4_k(packed, x); else dequantize_q6_k(packed, x);
                    uint16_t *restored = (uint16_t *)(dst + b * QK * 2);
                    for (int k = 0; k < QK; ++k) restored[k] = f2h(x[k]);
                }
            }
        });
    }
    if (msync(out, (size_t)offset, MS_SYNC) || munmap(out, (size_t)offset) || close(out_fd)) { perror("write output"); return 1; }
    printf("Wrote %s: %llu Q4_K, %llu Q6_K and %llu unchanged tensors, %.2f GB%s.\n", output,
           (unsigned long long)counts[0], (unsigned long long)counts[1], (unsigned long long)counts[2], offset / 1e9,
           as_fp16 ? " (quantized values stored as FP16)" : "");
    return 0;
}

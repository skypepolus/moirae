/*
 * Requantizes the FP16 matrices of a Moirae AOT weight file as GGML Q4_K and
 * Q6_K blocks in a Q4_K_M-style mix, without llama.cpp.
 *
 *   moirae_quantize --input fp16.bin --output q4_k_m.bin [--as-fp16]
 *   moirae_quantize --stream q4_k|q6_k --values N < fp16.bin > blocks.bin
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

#include "ananke_kquant.h"
#include "shm_ipc_protocol.h"

enum { F32 = 0, F16 = 1, Q4_K = 12, Q6_K = 14, QK = 256, Q4_K_BYTES = 144, Q6_K_BYTES = 210 };

static inline float h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
static inline uint16_t f2h(float f) { _Float16 v = (_Float16)f; uint16_t h; memcpy(&h, &v, 2); return h; }

static int read_exact(void *destination, size_t count) {
    uint8_t *at = destination;
    while (count) {
        size_t read = fread(at, 1, count, stdin);
        if (!read) return -1;
        at += read;
        count -= read;
    }
    return 0;
}

static int stream_quantize(uint32_t type, uint64_t values) {
    if (values % ANANKE_KQ_BLOCK_VALUES) {
        fprintf(stderr, "streamed K-quant values must be a multiple of %d\n",
                ANANKE_KQ_BLOCK_VALUES);
        return 1;
    }
    const size_t batch_blocks = 256;
    uint16_t *raw = malloc(batch_blocks * ANANKE_KQ_BLOCK_VALUES * sizeof(*raw));
    float *block = malloc(batch_blocks * ANANKE_KQ_BLOCK_VALUES * sizeof(*block));
    uint8_t *packed = malloc(batch_blocks * ANANKE_KQ_Q6_BYTES);
    if (!raw || !block || !packed) {
        free(raw); free(block); free(packed);
        fprintf(stderr, "out of memory preparing streamed K-quant batches\n");
        return 1;
    }
    const size_t bytes = type == ANANKE_GGML_Q4_K ?
                         ANANKE_KQ_Q4_BYTES : ANANKE_KQ_Q6_BYTES;
    int result = 0;
    for (uint64_t offset = 0; offset < values;) {
        size_t count = values - offset > batch_blocks * ANANKE_KQ_BLOCK_VALUES ?
                       batch_blocks * ANANKE_KQ_BLOCK_VALUES :
                       (size_t)(values - offset);
        if (read_exact(raw, count * sizeof(*raw))) {
            fprintf(stderr, "streamed FP16 input ended early\n");
            result = 1;
            break;
        }
        size_t blocks = count / ANANKE_KQ_BLOCK_VALUES;
        dispatch_apply((blocks + 15) / 16,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t group) {
            size_t first = group * 16;
            size_t end = first + 16 < blocks ? first + 16 : blocks;
            for (size_t b = first; b < end; ++b) {
                for (size_t i = 0; i < ANANKE_KQ_BLOCK_VALUES; ++i)
                    block[b * ANANKE_KQ_BLOCK_VALUES + i] =
                        h2f(raw[b * ANANKE_KQ_BLOCK_VALUES + i]);
                if (type == ANANKE_GGML_Q4_K)
                    ananke_kquant_q4_k(
                        block + b * ANANKE_KQ_BLOCK_VALUES, packed + b * bytes);
                else
                    ananke_kquant_q6_k(
                        block + b * ANANKE_KQ_BLOCK_VALUES, packed + b * bytes);
            }
        });
        if (fwrite(packed, 1, blocks * bytes, stdout) != blocks * bytes) {
            perror("streamed quantized output");
            result = 1;
            break;
        }
        offset += count;
    }
    free(raw); free(block); free(packed);
    if (!result && fflush(stdout)) result = 1;
    return result;
}

static int tensor_layer(const char *name) {
    return strncmp(name, "blk.", 4) ? -1 : atoi(name + 4);
}

int main(int argc, char **argv) {
    const char *input = NULL, *output = NULL, *stream_type = NULL, *value_text = NULL;
    int as_fp16 = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--input") && i + 1 < argc) input = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
        else if (!strcmp(argv[i], "--as-fp16")) as_fp16 = 1;
        else if (!strcmp(argv[i], "--stream") && i + 1 < argc) stream_type = argv[++i];
        else if (!strcmp(argv[i], "--values") && i + 1 < argc) value_text = argv[++i];
        else { input = NULL; break; }
    }
    if (stream_type) {
        char *end = NULL;
        uint64_t values = value_text ? strtoull(value_text, &end, 10) : 0;
        if (!end || *end || !values || input || output || as_fp16) {
            fprintf(stderr, "Usage: %s --stream q4_k|q6_k --values N < FP16-BYTES > K-QUANT-BYTES\n",
                    argv[0]);
            return 2;
        }
        if (!strcmp(stream_type, "q4_k")) return stream_quantize(ANANKE_GGML_Q4_K, values);
        if (!strcmp(stream_type, "q6_k")) return stream_quantize(ANANKE_GGML_Q6_K, values);
        fprintf(stderr, "%s: unsupported stream type %s\n", argv[0], stream_type);
        return 2;
    }
    if (!input || !output) {
        fprintf(stderr,
                "Usage: %s --input <FP16 AOT weights> --output <Q4_K_M AOT weights> [--as-fp16]\n"
                "       %s --stream q4_k|q6_k --values N < FP16-BYTES > K-QUANT-BYTES\n",
                argv[0], argv[0]);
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
        if (tensor_layer(entries[i].name) >= layers)
            layers = tensor_layer(entries[i].name) + 1;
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
        types[i] = ananke_kquant_type(
            entries[i].name, entries[i].ggml_type, entries[i].size_bytes / 2,
            layers, has_output);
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
                if (type == Q4_K) ananke_kquant_q4_k(x, target);
                else ananke_kquant_q6_k(x, target);
                if (as_fp16) {
                    if (type == Q4_K) ananke_kquant_dequant_q4_k(packed, x);
                    else ananke_kquant_dequant_q6_k(packed, x);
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

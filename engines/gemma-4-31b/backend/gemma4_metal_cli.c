/*
 * Gemma 4 31B Q8_0 Metal engine CLI (Step 2b).
 *
 *   gemma4_metal_cli --aot /path/gemma-4-31B-it-q8_0.aot \
 *                    --metallib /path/gemma4_kernels.metallib \
 *                    --tokens 2 220 1234 [--layers 6] [--dump FILE] \
 *                    [--decode-steps K] [--precision q8_0|q4_k_m]
 *
 * Prefills the prompt, prints the top-5 last-position logits, writes a
 * dump identical in format to the Step 2a CPU oracle CLI, and (with
 * --decode-steps) greedily decodes K further tokens, printing each.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemma4_config.h"
#include "gemma4_metal_engine.h"

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --aot FILE --metallib FILE --tokens ID... "
            "[--layers N] [--dump FILE] [--decode-steps K] [--precision q8_0|q4_k_m]\n",
            prog);
}

static void print_top5(const float *logits) {
    int top[5];
    for (int i = 0; i < 5; i++) top[i] = -1;
    for (int i = 0; i < GEMMA4_VOCAB; i++) {
        for (int j = 0; j < 5; j++) {
            if (top[j] < 0 || logits[i] > logits[top[j]]) {
                for (int k = 4; k > j; k--) top[k] = top[k - 1];
                top[j] = i;
                break;
            }
        }
    }
    for (int j = 0; j < 5; j++)
        printf("  rank %d: token %d  logit %.6f\n", j, top[j], logits[top[j]]);
}

int main(int argc, char **argv) {
    const char *aot_path = NULL;
    const char *metallib_path = NULL;
    const char *dump_path = NULL;
    int layers = GEMMA4_LAYERS;
    int decode_steps = 0;
    const char *precision = "q8_0";
    int32_t tokens[GEMMA4_INITIAL_CONTEXT_CAP];
    int n_tokens = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--aot") == 0 && i + 1 < argc) {
            aot_path = argv[++i];
        } else if (strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) {
            metallib_path = argv[++i];
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            layers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--decode-steps") == 0 && i + 1 < argc) {
            decode_steps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc) {
            precision = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0) {
            for (i++; i < argc && argv[i][0] != '-'; i++) {
                if (n_tokens >= GEMMA4_INITIAL_CONTEXT_CAP) {
                    fprintf(stderr, "Too many tokens (cap %d).\n", GEMMA4_INITIAL_CONTEXT_CAP);
                    return 1;
                }
                tokens[n_tokens++] = (int32_t)strtol(argv[i], NULL, 10);
            }
            i--;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }
    if (!aot_path || !metallib_path || n_tokens == 0) {
        usage(argv[0]);
        return 1;
    }

    Gemma4MetalSession *s = gemma4_metal_create(aot_path, metallib_path, (uint32_t)layers, precision);
    if (!s) return 1;

    if (gemma4_metal_prefill(s, tokens, (uint32_t)n_tokens, dump_path != NULL) != 0) {
        fprintf(stderr, "Prefill failed.\n");
        gemma4_metal_free(s);
        return 1;
    }

    float *logits = (float *)malloc((size_t)GEMMA4_VOCAB * sizeof(float));
    if (!logits || gemma4_metal_last_logits(s, logits) != 0) {
        fprintf(stderr, "Last-logits extraction failed.\n");
        free(logits);
        gemma4_metal_free(s);
        return 1;
    }
    printf("n_tokens=%d layers=%d\n", n_tokens, layers);
    print_top5(logits);

    if (dump_path) {
        const float *dump = gemma4_metal_hidden_dump(s);
        FILE *f = fopen(dump_path, "wb");
        if (!f || !dump) {
            perror("fopen dump");
            free(logits);
            gemma4_metal_free(s);
            return 1;
        }
        fprintf(f, "GEMMA4_PREFILL_DUMP v1 n_tokens=%d num_layers=%d\n",
                n_tokens, layers);
        size_t hidden_count = (size_t)(layers + 1) * n_tokens * GEMMA4_HIDDEN;
        if (fwrite(dump, sizeof(float), hidden_count, f) != hidden_count ||
            fwrite(logits, sizeof(float), GEMMA4_VOCAB, f) != (size_t)GEMMA4_VOCAB) {
            fprintf(stderr, "Short write to dump.\n");
            fclose(f);
            free(logits);
            gemma4_metal_free(s);
            return 1;
        }
        fclose(f);
        printf("Dump written: %s\n", dump_path);
    }

    /* Greedy decode: the first generated token is the prefill argmax;
     * each decode step ingests the previous generated token. */
    int32_t current = 0;
    for (int i = 0; i < GEMMA4_VOCAB; i++)
        if (i == 0 || logits[i] > logits[current]) current = i;
    free(logits);
    for (int step = 0; step < decode_steps; step++) {
        printf("decode %d: token %d\n", step, current);
        if (step + 1 < decode_steps) {
            int32_t next = -1;
            if (gemma4_metal_decode_step(s, current, &next) != 0) {
                fprintf(stderr, "Decode step %d failed.\n", step);
                gemma4_metal_free(s);
                return 1;
            }
            current = next;
        }
    }

    gemma4_metal_free(s);
    return 0;
}
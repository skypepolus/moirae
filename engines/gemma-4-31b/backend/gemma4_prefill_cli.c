/*
 * Gemma 4 31B FP16 prefill oracle CLI (Step 2a).
 *
 *   gemma4_prefill_cli --aot /path/gemma-4-31B-it-fp16.aot \
 *                      --tokens 2 220 1234 --dump out.dump [--layers 6]
 *
 * Reads an FP16 AOT, runs the CPU prefill forward pass, prints the top-5
 * logits for the last position, and (with --dump) writes a binary dump:
 *   line 1: "GEMMA4_PREFILL_DUMP v1 n_tokens=<n> num_layers=<l>"
 *   then float32 hidden_states: (num_layers+1) * n_tokens * 5376
 *   then float32 logits: 262144 (last position, softcap applied)
 * consumed by tests/test_gemma4_hf_parity.py.
 */

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gemma4_config.h"
#include "gemma4_prefill.h"
#include "gemma4_weights.h"

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --aot FILE --tokens ID... [--layers N] [--dump FILE]\n",
            prog);
}

int main(int argc, char **argv) {
    const char *aot_path = NULL;
    const char *dump_path = NULL;
    int layers = GEMMA4_LAYERS;
    int32_t tokens[GEMMA4_INITIAL_CONTEXT_CAP];
    int n_tokens = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--aot") == 0 && i + 1 < argc) {
            aot_path = argv[++i];
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            layers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--tokens") == 0) {
            for (i++; i < argc && argv[i][0] != '-'; i++) {
                if (n_tokens >= GEMMA4_INITIAL_CONTEXT_CAP) {
                    fprintf(stderr, "Too many tokens (cap %d).\n", GEMMA4_INITIAL_CONTEXT_CAP);
                    return 1;
                }
                tokens[n_tokens++] = (int32_t)strtol(argv[i], NULL, 10);
            }
            i--; /* outer loop increments */
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }
    if (!aot_path || n_tokens == 0) {
        usage(argv[0]);
        return 1;
    }

    int fd = open(aot_path, O_RDONLY);
    if (fd < 0) {
        perror("open AOT");
        return 1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("fstat AOT");
        close(fd);
        return 1;
    }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        perror("mmap AOT");
        close(fd);
        return 1;
    }

    Gemma4ModelWeights model;
    if (gemma4_map_weights(map, (size_t)st.st_size, &model) != 0) {
        fprintf(stderr, "Failed to map %s (FP16 AOT required).\n", aot_path);
        munmap(map, (size_t)st.st_size);
        close(fd);
        return 1;
    }

    Gemma4PrefillOutput out;
    if (gemma4_prefill_fp16(&model, tokens, n_tokens, layers, &out) != 0) {
        fprintf(stderr, "Prefill failed.\n");
        munmap(map, (size_t)st.st_size);
        close(fd);
        return 1;
    }

    /* Top-5 logits for the last position. */
    int top[5];
    for (int i = 0; i < 5; i++) top[i] = -1;
    for (int i = 0; i < GEMMA4_VOCAB; i++) {
        for (int j = 0; j < 5; j++) {
            if (top[j] < 0 || out.logits[i] > out.logits[top[j]]) {
                for (int k = 4; k > j; k--) top[k] = top[k - 1];
                top[j] = i;
                break;
            }
        }
    }
    printf("n_tokens=%d layers=%d\n", out.n_tokens, out.num_layers);
    for (int j = 0; j < 5; j++)
        printf("  rank %d: token %d  logit %.6f\n", j, top[j], out.logits[top[j]]);

    if (dump_path) {
        FILE *f = fopen(dump_path, "wb");
        if (!f) {
            perror("fopen dump");
            gemma4_prefill_free(&out);
            munmap(map, (size_t)st.st_size);
            close(fd);
            return 1;
        }
        fprintf(f, "GEMMA4_PREFILL_DUMP v1 n_tokens=%d num_layers=%d\n",
                out.n_tokens, out.num_layers);
        size_t hidden_count = (size_t)(out.num_layers + 1) * out.n_tokens * GEMMA4_HIDDEN;
        if (fwrite(out.hidden_states, sizeof(float), hidden_count, f) != hidden_count ||
            fwrite(out.logits, sizeof(float), GEMMA4_VOCAB, f) != (size_t)GEMMA4_VOCAB) {
            fprintf(stderr, "Short write to dump.\n");
            fclose(f);
            gemma4_prefill_free(&out);
            munmap(map, (size_t)st.st_size);
            close(fd);
            return 1;
        }
        fclose(f);
        printf("Dump written: %s\n", dump_path);
    }

    gemma4_prefill_free(&out);
    munmap(map, (size_t)st.st_size);
    close(fd);
    return 0;
}
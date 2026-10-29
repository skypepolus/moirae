#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include "shm_ipc_protocol.h"

// External declarations from shared utilities
void* map_readonly_aot_file(const char* filepath, size_t* out_size);
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int connect_uds(const char* socket_path);
int send_control_frame(int sock, const UDSControlFrame* frame);

// Trie Struct Layouts
typedef struct __attribute__((packed)) {
    int32_t token_id;
    uint16_t num_children;
    uint16_t padding;
    uint32_t children_offset; 
} AOTTrieNode;

typedef struct __attribute__((packed)) {
    uint8_t byte_val;
    uint8_t padding[3];
    uint32_t child_node_offset; 
} AOTTrieEdge;

// Greedy Prefix Match using the mapped AOT Trie
int greedy_tokenize(const char* text, uint8_t* trie_base, uint32_t* token_out, uint32_t max_tokens) {
    uint32_t token_count = 0;
    int text_idx = 0;
    int text_len = strlen(text);

    while (text_idx < text_len && token_count < max_tokens) {
		// High-priority match for control tokens
        if (strncmp(text + text_idx, "<|im_start|>", 12) == 0) {
            token_out[token_count++] = 151644;
            text_idx += 12;
            continue;
        }
        if (strncmp(text + text_idx, "<|im_end|>", 10) == 0) {
            token_out[token_count++] = 151645;
            text_idx += 10;
            continue;
        }
        if (strncmp(text + text_idx, "<|endoftext|>", 13) == 0) {
            token_out[token_count++] = 151643;
            text_idx += 13;
            continue;
        }

		// Scan ahead for exact special token delimiters before checking the trie
		if ((size_t)(text_len - text_idx) >= 10 && strncmp(text + text_idx, "<|im_end|>", 10) == 0) {
			token_out[token_count++] = 151645;
			text_idx += 10;
			continue;
		}
		if ((size_t)(text_len - text_idx) >= 12 && strncmp(text + text_idx, "<|im_start|>", 12) == 0) {
			token_out[token_count++] = 151644;
			text_idx += 12;
			continue;
		}
		if ((size_t)(text_len - text_idx) >= 13 && strncmp(text + text_idx, "<|endoftext|>", 13) == 0) {
			token_out[token_count++] = 151643;
			text_idx += 13;
			continue;
		}

        AOTTrieNode* current_node = (AOTTrieNode*)trie_base;
        int longest_match_len = 0;
        int32_t best_token_id = -1;
        int current_match_len = 0;

        // Traverse down the trie as long as bytes match
        while (1) {
            if (current_node->token_id != -1) {
                best_token_id = current_node->token_id;
                longest_match_len = current_match_len;
            }

            if (text_idx + current_match_len >= text_len || current_node->num_children == 0) {
                break;
            }

            uint8_t target_byte = (uint8_t)text[text_idx + current_match_len];
            AOTTrieEdge* edges = (AOTTrieEdge*)(trie_base + current_node->children_offset);
            
			// Binary search of sorted edges
			int found = 0;
			int left = 0;
			int right = current_node->num_children - 1;

			while (left <= right) {
				int mid = left + (right - left) / 2;
				if (edges[mid].byte_val == target_byte) {
					current_node = (AOTTrieNode*)(trie_base + edges[mid].child_node_offset);
					current_match_len++;
					found = 1;
					break;
				} else if (edges[mid].byte_val < target_byte) {
					left = mid + 1;
				} else {
					right = mid - 1;
				}
			}

            if (!found) break;
        }

        // Fallback if no valid token is found (should not happen with proper BPE byte fallbacks)
        if (best_token_id == -1) {
            text_idx++; 
            continue;
        }

        token_out[token_count++] = (uint32_t)best_token_id;
        text_idx += longest_match_len;
    }
    return token_count;
}

int main(int argc, char** argv) {
    if (argc < 3 || strcmp(argv[1], "--prompt") != 0) {
        printf("Usage: %s --prompt \"<text>\"\n", argv[0]);
        return 1;
    }
    const char* prompt = argv[2];

    // Format prompt using Qwen ChatML standard template
    char formatted_prompt[16384];
    snprintf(formatted_prompt, sizeof(formatted_prompt),
             "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
             "<|im_start|>user\n%s<|im_end|>\n"
             "<|im_start|>assistant\n",
             prompt);

    // 1. Map AOT Vocabulary File
    const char* vocab_path = "build/qwen2.5/qwen_vocab_aot.bin";
    size_t vocab_size = 0;
    void* vocab_map = map_readonly_aot_file(vocab_path, &vocab_size);
    if (!vocab_map) return 1;

    AOTVocabHeader* header = (AOTVocabHeader*)vocab_map;
    uint8_t* trie_base = (uint8_t*)vocab_map + header->off_trie;

    // 2. Map SHM Input Ring Buffer
    size_t ring_buffer_size = 8192 * sizeof(SHMTokenSlot);
    SHMTokenSlot* input_ring = (SHMTokenSlot*)create_shared_memory("/moirae_input_ring", ring_buffer_size, NULL);
    if (!input_ring) return 1;

    // 3. Tokenize Formatted Prompt
    uint32_t token_ids[8192];
    int token_count = greedy_tokenize(formatted_prompt, trie_base, token_ids, 8192);
    
    printf("[Input Frontend] Tokenized %d tokens.\n", token_count);

    // 4. Write to SHM
    uint32_t session_id = 1001;
    for (int i = 0; i < token_count; i++) {
        input_ring[i].session_id = session_id;
        input_ring[i].seq_index = i;
        input_ring[i].token_id = token_ids[i];
    }

    // 5. Connect and Signal Backend
    int uds_sock = connect_uds("/tmp/moirae_qwen.sock");
    if (uds_sock < 0) return 1;

    UDSControlFrame frame;
    frame.cmd = UDS_CMD_SUBMIT_PROMPT;
    frame.session_id = session_id;
    frame.token_count = token_count;
    frame.shm_offset = 0;

    send_control_frame(uds_sock, &frame);
    printf("[Input Frontend] Control frame sent. SHM populated.\n");

    close(uds_sock);
    return 0;
}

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

enum {
	SOH = 0x01,
	STX = 0x02,
	ETX = 0x03,
	SUB = 0x1A,
	GS = 0x1D,
	RS = 0x1E,
	US = 0x1F
};

uint32_t control_tokenize(const char* text, int text_len) {
	if('<' == text[0] && '>' == text[text_len - 1]) {
		text++;
		text_len -= 2;
		if('|' == text[0] && '|' == text[text_len - 1]) {
			text++;
			text_len -= 2;
			switch(text_len) {
			case sizeof("im_end") - 1:
				return 0 == memcmp(text, "im_end", sizeof("im_end") - 1) ? 151645 : 0;
			case sizeof("box_end") - 1:
			#if 0
			case sizeof("fim_pad") - 1:
			#endif
				switch(*text) {
				case 'b': return 0 == memcmp(text + 1, "ox_end", sizeof("box_end") - 1 - 1) ? 151649 : 0;
				case 'f': return 0 == memcmp(text + 1, "im_pad", sizeof("fim_pad") - 1 - 1) ? 151662 : 0;
				}
				return 0;
			case sizeof("file_sep") - 1:
			#if 0
			case sizeof("im_start") - 1:
			case sizeof("quad_end") - 1:
			#endif
				switch(*text) {
				case 'f': return 0 == memcmp(text + 1, "ile_sep", sizeof("file_sep") - 1 - 1) ? 151664 : 0;
				case 'i': return 0 == memcmp(text + 1, "m_start", sizeof("im_start") - 1 - 1) ? 151644 : 0;
				case 'q': return 0 == memcmp(text + 1, "uad_end", sizeof("quad_end") - 1 - 1) ? 151651 : 0;
				}
				return 0;
			case sizeof("box_start") - 1:
			#if 0			
			case sizeof("endoftext") - 1:
			case sizeof("image_pad") - 1:
			case sizeof("repo_name") - 1:
			case sizeof("video_pad") - 1:
			#endif
				switch(*text) {
				case 'b': return 0 == memcmp(text + 1, "ox_start", sizeof("box_start") - 1 - 1) ? 151648 : 0;
				case 'e': return 0 == memcmp(text + 1, "ndoftext", sizeof("endoftext") - 1 - 1) ? 151643 : 0;
				case 'i': return 0 == memcmp(text + 1, "mage_pad", sizeof("image_pad") - 1 - 1) ? 151655 : 0;
				case 'r': return 0 == memcmp(text + 1, "epo_name", sizeof("repo_name") - 1 - 1) ? 151663 : 0;
				case 'v': return 0 == memcmp(text + 1, "ideo_pad", sizeof("video_pad") - 1 - 1) ? 151656 : 0;
				}
				return 0;
			case sizeof("fim_middle") - 1:
			#if 0
			case sizeof("fim_prefix") - 1:
			case sizeof("fim_suffix") - 1:
			case sizeof("quad_start") - 1:
			case sizeof("vision_end") - 1:
			case sizeof("vision_pad") - 1:
			#endif
				switch(*text) {
				case 'f':
					if(0 == memcmp(text, "fim_", sizeof("fim_") - 1)) {
						text += sizeof("fim_") - 1;
						text_len -= sizeof("fim_") - 1;
						switch(*text) {
						case 'm': return 0 == memcmp(text + 1, "iddle", sizeof("middle") - 1 - 1) ? 151660 : 0;
						case 'p': return 0 == memcmp(text + 1, "refix", sizeof("prefix") - 1 - 1) ? 151659 : 0;
						case 's': return 0 == memcmp(text + 1, "uffix", sizeof("suffix") - 1 - 1) ? 151661 : 0;
						}
					} 
					return 0;
				case 'q': return 0 == memcmp(text, "quad_start", sizeof("quad_start") - 1) ? 151650 : 0;
				case 'v':
					if(0 == memcmp(text, "vision_", sizeof("vision_") - 1)) {
						text += sizeof("vision_") - 1;
						text_len -= sizeof("vision_") - 1;
						switch(*text) {
						case 'e': return 0 == memcmp(text + 1, "nd", sizeof("end") - 1 - 1) ? 151653 : 0;
						case 'p': return 0 == memcmp(text + 1, "ad", sizeof("pad") - 1 - 1) ? 151654 : 0;
						}
					}
					return 0;
				}
				return 0;
			case sizeof("vision_start") - 1: 
				return 0 == memcmp(text, "vision_start", sizeof("vision_start") - 1) ? 151652 : 0;
			case sizeof("object_ref_end") - 1: 
				return 0 == memcmp(text, "object_ref_end", sizeof("object_ref_end") - 1) ? 151647 : 0;
			case sizeof("object_ref_start") - 1:
				return 0 == memcmp(text, "object_ref_start", sizeof("object_ref_start") - 1) ? 151646 : 0;
			}
		} else {
			switch(text_len) {
			case sizeof("tool_call") - 1:
				return 0 == memcmp(text, "tool_call", sizeof("tool_call") - 1) ? 151657 : 0;
			case sizeof("/tool_call") - 1:
				return 0 == memcmp(text, "/tool_call", sizeof("/tool_call") - 1) ? 151658 : 0;
			}
		}
	}
	return 0;
}

uint32_t decimal_tokenize(const char* text, int text_len) {
	uint32_t token_id = 0;
	for(int i = 0; i < text_len && '0' <= text[i] && text[i] <= '9'; i++) {
		token_id *= 10;
		token_id += text[i] - '0';
	}
	return token_id;
}

// Greedy Prefix Match using the mapped AOT Trie
int greedy_tokenize(const char* text, int text_len, uint8_t* trie_base, uint32_t* token_out, uint32_t max_tokens) {
    uint32_t token_count = 0;
    int text_idx = 0;

    while (text_idx < text_len && token_count < max_tokens) {
        // Traverse down the trie as long as bytes match
        AOTTrieNode* current_node = (AOTTrieNode*)trie_base;
        int longest_match_len = 0;
        int32_t best_token_id = -1;
        int current_match_len = 0;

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

    // Format prompt using Qwen ChatML standard template with ASCII control
    char formatted_prompt[16384];
    int formatted_prompt_len = snprintf(formatted_prompt, sizeof(formatted_prompt),
			"\x02"
			"\x1D""<|im_start|>""\x1A" "\x1E""system\nYou are a helpful assistant.""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" 
			"\x1D""<|im_start|>""\x1A" "\x1E""user\n%s""\x1A" "\x1D""<|im_end|>""\x1A" "\x1E""\n""\x1A" 
			"\x1D""<|im_start|>""\x1A" "\x1E""assistant\n""\x1A"
			"\x03",
			prompt);

    // 1. Map AOT Vocabulary File
    const char* home_dir = getenv("HOME");
    if (!home_dir) {
        fprintf(stderr, "[Input Frontend] HOME environment variable not set.\n");
        return 1;
    }

    char vocab_path[4096];
    int vocab_path_length = snprintf(vocab_path, sizeof(vocab_path),
                                     "%s/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin",
                                     home_dir);
    if (vocab_path_length < 0 || (size_t)vocab_path_length >= sizeof(vocab_path)) {
        fprintf(stderr, "[Input Frontend] AOT vocabulary path is too long.\n");
        return 1;
    }

    size_t vocab_size = 0;
    void* vocab_map = map_readonly_aot_file(vocab_path, &vocab_size);
    if (!vocab_map) {
        fprintf(stderr, "[Input Frontend] Failed to map AOT vocab from %s.\n", vocab_path);
        return 1;
    }

    AOTVocabHeader* header = (AOTVocabHeader*)vocab_map;
    uint8_t* trie_base = (uint8_t*)vocab_map + header->off_trie;

    // 2. Map SHM Input Ring Buffer
    size_t ring_buffer_size = 8192 * sizeof(SHMTokenSlot);
    SHMTokenSlot* input_ring = (SHMTokenSlot*)create_shared_memory("/moirae_input_ring", ring_buffer_size, NULL);
    if (!input_ring) return 1;

    // 3. Tokenize Formatted Prompt
    uint32_t token_ids[8192];
	char state = SOH;
	int token_count = 0;
	int i;
	for(i = 0; i < formatted_prompt_len && STX != formatted_prompt[i]; i++); 
	for(int text_len = 0; ETX != state && i < formatted_prompt_len; i++) {
		char* text;
		switch(formatted_prompt[i]) {
		case STX:
			state = STX;
			break;
		case ETX:
			if(STX == state && 0 < text_len) {
				text = formatted_prompt + i - text_len;
				token_count += greedy_tokenize(text, text_len, trie_base, token_ids + token_count, 8192 - token_count);
			}
			state = ETX;
			break;
		case SUB:
			text = formatted_prompt + i - text_len;
			switch(state) {
			case GS:
				if(0 < (token_ids[token_count] = control_tokenize(text, text_len))) {
					token_count++;
				}
				break;
			case RS:
				token_count += greedy_tokenize(text, text_len, trie_base, token_ids + token_count, 8192 - token_count);
				break;
			case US:
				if(0 < (token_ids[token_count] = decimal_tokenize(text, text_len))) {
					token_count++;
				}
				break;
			}
			state = STX;
			text_len = 0;
			break;
		case GS: 
			state = GS; 
			text_len = 0;
			break;
		case RS: 
			state = RS; 
			text_len = 0;
			break;
		case US: 
			state = US; 
			text_len = 0; 
			break;
		default: 
			text_len++; 
			break;
		}
	}

    printf("[Input Frontend] Tokenized %d tokens.\n", token_count);

	if(0 >= token_count)
		return 0;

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

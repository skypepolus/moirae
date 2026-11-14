#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <stdatomic.h>
#include <ctype.h>
#include "shm_ipc_protocol.h"
#include "qwen_session.h"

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
    uint64_t session_id = QWEN_SESSION_DEFAULT_ID;
    const char* prompt = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--session-id") == 0 && i + 1 < argc) {
            if (qwen_session_parse_id(argv[++i], &session_id) != 0) {
                fprintf(stderr, "[Input Frontend] Session ID must contain 16 hexadecimal digits.\n");
                return 1;
            }
        } else {
            prompt = NULL;
            break;
        }
    }
    if (!prompt) {
        printf("Usage: %s [--session-id <16-hex-digits>] --prompt \"<text>\"\n", argv[0]);
        return 1;
    }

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

    // 3. Tokenize Formatted Prompt
    uint32_t token_ids[QWEN_SESSION_CONTEXT_LIMIT];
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
				token_count += greedy_tokenize(text, text_len, trie_base, token_ids + token_count,
                                               QWEN_SESSION_CONTEXT_LIMIT - token_count);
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
				token_count += greedy_tokenize(text, text_len, trie_base, token_ids + token_count,
                                               QWEN_SESSION_CONTEXT_LIMIT - token_count);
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

    if ((uint32_t)token_count > QWEN_SESSION_CONTEXT_LIMIT) {
        fprintf(stderr, "[Input Frontend] Prompt exceeds the context window.\n");
        return 1;
    }

    QwenSession session;
    if (qwen_session_open(session_id, 1, &session) != 0) return 1;
    if (qwen_session_require_model(&session, QWEN_SESSION_MODEL) != 0) {
        qwen_session_close(&session);
        return 1;
    }

    uint64_t input_owner =
        qwen_session_owner_value(QWEN_SESSION_OWNER_INPUT, (uint32_t)getpid());
    uint64_t no_owner = qwen_session_owner_value(QWEN_SESSION_OWNER_NONE, 0);
    uint64_t observed_owner = no_owner;
    if (!atomic_compare_exchange_strong_explicit(
            &session.metadata->owner, &observed_owner, input_owner,
            memory_order_acq_rel, memory_order_acquire)) {
        QwenSessionOwnerRole role = qwen_session_owner_role(observed_owner);
        if (role == QWEN_SESSION_OWNER_BACKEND) {
            fprintf(stderr, "[Input Frontend] Backend process %u currently owns this session history; prompt not appended.\n",
                    qwen_session_owner_pid(observed_owner));
        } else if (role == QWEN_SESSION_OWNER_INPUT) {
            fprintf(stderr, "[Input Frontend] Input process %u currently owns this session history; prompt not appended.\n",
                    qwen_session_owner_pid(observed_owner));
        } else {
            fprintf(stderr, "[Input Frontend] Session history has an unknown owner; prompt not appended.\n");
        }
        qwen_session_close(&session);
        return 1;
    }

    uint32_t status =
        atomic_load_explicit(&session.metadata->status, memory_order_acquire);
    if (status == QWEN_SESSION_CONTEXT_FULL || status == QWEN_SESSION_HISTORY_FULL) {
        uint64_t old_start =
            atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
        uint64_t old_end =
            atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
        uint64_t old_capacity =
            atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
        if (old_start <= old_end && old_end - old_start < session.metadata->context_limit &&
            old_end < old_capacity) {
            atomic_compare_exchange_strong_explicit(
                &session.metadata->status, &status, QWEN_SESSION_READY,
                memory_order_acq_rel, memory_order_acquire);
        }
    }

    uint32_t expected_status = QWEN_SESSION_READY;
    if (!atomic_compare_exchange_strong_explicit(
            &session.metadata->status, &expected_status, QWEN_SESSION_INPUT_WRITING,
            memory_order_acq_rel, memory_order_acquire)) {
        fprintf(stderr, "[Input Frontend] Session is not ready (status %u).\n",
                expected_status);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return 1;
    }

    uint64_t start_offset =
        atomic_load_explicit(&session.metadata->end_offset, memory_order_acquire);
    uint64_t context_start =
        atomic_load_explicit(&session.metadata->start_offset, memory_order_acquire);
    uint64_t capacity =
        atomic_load_explicit(&session.metadata->history_capacity, memory_order_acquire);
    if (start_offset < context_start || start_offset - context_start > session.metadata->context_limit ||
        (uint64_t)token_count > capacity - start_offset ||
        (uint64_t)token_count >
            session.metadata->context_limit - (start_offset - context_start)) {
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        fprintf(stderr, "[Input Frontend] Prompt exceeds available session history or context capacity.\n");
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return 1;
    }

    char backend_path[4096], output_path[4096];
    if (qwen_session_backend_socket_path(session_id, backend_path, sizeof(backend_path)) != 0 ||
        qwen_session_output_socket_path(session_id, output_path, sizeof(output_path)) != 0) {
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return 1;
    }

    int output_sock = connect_uds(output_path);
    int uds_sock = output_sock >= 0 ? connect_uds(backend_path) : -1;
    if (output_sock >= 0) close(output_sock);
    if (uds_sock < 0) {
        fprintf(stderr, "[Input Frontend] Session backend and output frontend must be running.\n");
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_READY,
                              memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        qwen_session_close(&session);
        return 1;
    }

    memcpy(session.tokens + start_offset, token_ids,
           (size_t)token_count * sizeof(uint32_t));
    atomic_store_explicit(&session.metadata->end_offset, start_offset + token_count,
                          memory_order_release);
    atomic_store_explicit(&session.metadata->status, QWEN_SESSION_PROMPT_READY,
                          memory_order_release);

    UDSControlFrame frame;
    frame.cmd = UDS_CMD_SUBMIT_PROMPT;
    frame.session_id = session_id;
    frame.token_count = token_count;
    frame.history_offset = start_offset;

    if (send_control_frame(uds_sock, &frame) != (int)sizeof(frame)) {
        perror("[Input Frontend] Failed to send control frame");
        atomic_store_explicit(&session.metadata->status, QWEN_SESSION_ERROR,
                              memory_order_release);
        atomic_store_explicit(&session.metadata->owner, no_owner, memory_order_release);
        close(uds_sock);
        qwen_session_close(&session);
        return 1;
    }
    printf("[Input Frontend] Appended prompt at token offset %llu for session %016llX.\n",
           (unsigned long long)start_offset, (unsigned long long)session_id);

    close(uds_sock);
    qwen_session_close(&session);
    return 0;
}

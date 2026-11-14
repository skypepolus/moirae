#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include "shm_ipc_protocol.h"

// External declarations
void* map_readonly_aot_file(const char* filepath, size_t* out_size);
void* create_shared_memory(const char* name, size_t size, int* fd_out);
int setup_uds_server(const char* socket_path);
int server_receive_frame(int sock, UDSControlFrame* frame);

int main() {
    // 1. Map the SAME AOT Vocabulary File
    const char* home_dir = getenv("HOME");
    if (!home_dir) {
        fprintf(stderr, "[Output Frontend] HOME environment variable not set.\n");
        return 1;
    }

    char vocab_path[4096];
    int vocab_path_length = snprintf(vocab_path, sizeof(vocab_path),
                                     "%s/.moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin",
                                     home_dir);
    if (vocab_path_length < 0 || (size_t)vocab_path_length >= sizeof(vocab_path)) {
        fprintf(stderr, "[Output Frontend] AOT vocabulary path is too long.\n");
        return 1;
    }

    size_t vocab_size = 0;
    void* vocab_map = map_readonly_aot_file(vocab_path, &vocab_size);
    if (!vocab_map) {
        fprintf(stderr, "[Output Frontend] Failed to map AOT vocab from %s.\n", vocab_path);
        return 1;
    }

    AOTVocabHeader* header = (AOTVocabHeader*)vocab_map;
    
    // O(1) String lookup pointers[cite: 1]
    uint32_t* offset_table = (uint32_t*)((uint8_t*)vocab_map + header->off_offset_table);
    uint8_t* string_pool = (uint8_t*)vocab_map + header->off_string_pool;

    // 2. Map SHM Output Ring Buffer[cite: 1]
    size_t ring_buffer_size = 8192 * sizeof(SHMTokenSlot);
    SHMTokenSlot* output_ring = (SHMTokenSlot*)create_shared_memory("/moirae_output_ring", ring_buffer_size, NULL);
    if (!output_ring) {
        fprintf(stderr, "[Output Frontend] Failed to map SHM output ring.\n");
        return 1;
    }

    // 3. Setup UDS Datagram Server for Output Signals[cite: 1]
    int server_sock = setup_uds_server("/tmp/moirae_qwen_out.sock");
    if (server_sock < 0) return 1;

    printf("[Output Frontend] Active. Waiting for token stream...\n");

    // 4. Main Detokenization Loop
    while (1) {
        UDSControlFrame frame;
        if (server_receive_frame(server_sock, &frame) <= 0) continue;

        if (frame.cmd == UDS_CMD_ECHO_TOKEN) {
            uint32_t shm_offset = frame.shm_offset;
            uint32_t token_id = output_ring[shm_offset].token_id;
			switch(token_id) {
			case 151643: printf("\033[31m<|%s|>\033[0m", "endoftext"); break;
			case 151644: printf("\033[31m<|%s|>\033[0m", "im_start"); break;
			case 151645: printf("\033[31m<|%s|>\033[0m", "im_end"); break;
			case 151646: printf("\033[31m<|%s|>\033[0m", "object_ref_start"); break;
			case 151647: printf("\033[31m<|%s|>\033[0m", "object_ref_end"); break;
			case 151648: printf("\033[31m<|%s|>\033[0m", "box_start"); break;
			case 151649: printf("\033[31m<|%s|>\033[0m", "box_end"); break;
			case 151650: printf("\033[31m<|%s|>\033[0m", "quad_start"); break;
			case 151651: printf("\033[31m<|%s|>\033[0m", "quad_end"); break;
			case 151652: printf("\033[31m<|%s|>\033[0m", "vision_start"); break;
			case 151653: printf("\033[31m<|%s|>\033[0m", "vision_end"); break;
			case 151654: printf("\033[31m<|%s|>\033[0m", "vision_pad"); break;
			case 151655: printf("\033[31m<|%s|>\033[0m", "image_pad"); break;
			case 151656: printf("\033[31m<|%s|>\033[0m", "video_pad"); break;
			case 151657: printf("\033[32m%s\033[0m", "<tool_call>"); break;
			case 151658: printf("\033[32m%s\033[0m", "</tool_call>"); break;
			case 151659: printf("\033[31m<|%s|>\033[0m", "fim_prefix"); break;
			case 151660: printf("\033[31m<|%s|>\033[0m", "fim_middle"); break;
			case 151661: printf("\033[31m<|%s|>\033[0m", "fim_suffix"); break;
			case 151662: printf("\033[31m<|%s|>\033[0m", "fim_pad"); break;
			case 151663: printf("\033[31m<|%s|>\033[0m", "repo_name"); break;
			case 151664: printf("\033[31m<|%s|>\033[0m", "file_sep"); break;
			default:
				if (token_id < header->vocab_size) {
					// Direct memory offset lookup for zero-allocation detokenization[cite: 1]
					uint64_t str_offset = offset_table[token_id];
					uint64_t next_offset = (token_id + 1 < header->vocab_size)
					    ? offset_table[token_id + 1]
					    : header->string_pool_size;
					if (next_offset <= str_offset || next_offset > header->string_pool_size) {
					    fprintf(stderr, "[Output Frontend] Invalid AOT string offset for token %u.\n",
					            token_id);
					    break;
					}

					size_t token_length = (size_t)(next_offset - str_offset - 1);
					fwrite(string_pool + str_offset, 1, token_length, stdout);
				}
				break;
			}
			fflush(stdout); // Flush immediately for streaming effect[cite: 1]
        }
    }

    close(server_sock);
    return 0;
}

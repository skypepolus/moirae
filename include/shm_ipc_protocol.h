#ifndef SHM_IPC_PROTOCOL_H
#define SHM_IPC_PROTOCOL_H

#include <stdint.h> //[cite: 1]

#define PAGE_SIZE_BYTES 16384 // 16 KB VM Alignment Boundary[cite: 1]

typedef enum {
    UDS_CMD_SUBMIT_PROMPT = 0x01, //[cite: 1]
    UDS_CMD_ECHO_TOKEN    = 0x02, //[cite: 1]
    UDS_CMD_FREE_SESSION  = 0x04  //[cite: 1]
} UDSCmdType;

// POD Control Header sent over Unix Domain Socket
typedef struct __attribute__((packed)) {
    uint32_t cmd;           // UDSCmdType[cite: 1]
    uint32_t session_id;    // Agent / Session identifier[cite: 1]
    uint32_t token_count;   // Token count in ring buffer[cite: 1]
    uint32_t shm_offset;    // Offset in SHM token ring[cite: 1]
} UDSControlFrame; //[cite: 1]

typedef struct {
    uint64_t session_id; //[cite: 1]
    uint32_t seq_index;  //[cite: 1]
    uint32_t token_id;   //[cite: 1]
} SHMTokenSlot; //[cite: 1]

// AOT Binary Header Layout
typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t version;
    uint32_t vocab_size;
    uint64_t reserved;
    uint64_t off_offset_table;
    uint64_t off_string_pool;
    uint64_t off_trie;
    uint64_t total_size;
} AOTVocabHeader;

#endif //[cite: 1]

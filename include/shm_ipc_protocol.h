#ifndef SHM_IPC_PROTOCOL_H
#define SHM_IPC_PROTOCOL_H

#include <stdint.h> //[cite: 1]
#include <ananke_vocab.h>

#define PAGE_SIZE_BYTES 16384 // 16 KB VM Alignment Boundary[cite: 1]

typedef enum {
    UDS_CMD_SUBMIT_PROMPT = 0x01, //[cite: 1]
    UDS_CMD_ECHO_TOKEN    = 0x02, //[cite: 1]
    UDS_CMD_FREE_SESSION  = 0x04, //[cite: 1]
    UDS_CMD_SHUTDOWN      = 0x08,
    /* A reply is framed for the output frontend by one begin frame and one of
     * three end frames, which it writes as the control characters shown. */
    UDS_CMD_ECHO_EOS       = 0x10, // ETX: the model ended its reply
    UDS_CMD_ECHO_BEGIN     = 0x20, // STX: decoding starts
    UDS_CMD_ECHO_TRUNCATED = 0x40, // ETB: cut off by the token limit or a full context or history
    UDS_CMD_ECHO_ERROR     = 0x80, // CAN: the backend failed mid-reply
    UDS_CMD_ROLLBACK       = 0x100, // restore the pre-prompt in-process checkpoint and truncate its history tail
    UDS_CMD_SUBMIT_ROLLBACK = 0x200, // submit a prompt and keep that pre-prompt checkpoint until it is validated
    /* token_count / history_offset: completed and total work, before ECHO_BEGIN */
    UDS_CMD_ECHO_PROGRESS  = 0x400, // includes replay of a persisted history
    UDS_CMD_ECHO_PREFILL   = 0x800  // only the newly submitted prompt
} UDSCmdType;

// POD Control Header sent over Unix Domain Socket
typedef struct __attribute__((packed)) {
    uint32_t cmd;           // UDSCmdType[cite: 1]
    uint64_t session_id;    // Agent / Session identifier[cite: 1]
    union {
        uint32_t token_count; // Number of newly appended tokens
        uint32_t token_id;    // EOS token for UDS_CMD_ECHO_EOS
    };
    uint64_t history_offset;// Absolute token offset in session history[cite: 1]
} UDSControlFrame; //[cite: 1]

// AOT Binary Header Layout
// AOT Weight Header (32 bytes)
typedef struct __attribute__((packed)) {
    char magic[4];          // "AOTW"
    uint32_t version;       // 1
    uint32_t num_tensors;   // Number of tensors
    uint32_t padding;       // Alignment padding
    uint64_t total_size;    // Total aligned size of the binary
    uint64_t reserved;
} AOTWeightHeader;

// Tensor Metadata Entry (64 bytes)[cite: 1]
typedef struct __attribute__((packed)) {
    char name[40];          // Null-terminated tensor name
    uint32_t ggml_type;     // GGML type enum
    uint32_t rank;          // Number of dimensions
    uint64_t offset;        // Absolute byte offset in the mapped file
    uint64_t size_bytes;    // Size of the tensor data
} AOTTensorEntry;

#endif //[cite: 1]

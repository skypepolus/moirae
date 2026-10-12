#ifndef METAL_BRIDGE_H
#define METAL_BRIDGE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Initializes the default Metal device
int metal_init(void);

// Binds a pre-mapped 16 KB aligned host memory pointer directly to a Metal buffer
void* metal_bind_buffer_no_copy(void* host_ptr, size_t length);

#ifdef __cplusplus
}
#endif

#endif // METAL_BRIDGE_H

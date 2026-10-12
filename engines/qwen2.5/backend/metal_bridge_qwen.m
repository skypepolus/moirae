#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"

static id<MTLDevice> device = nil;

int metal_init(void) {
    device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSLog(@"[Metal Bridge] Failed to find a default Metal device.");
        return -1;
    }
    NSLog(@"[Metal Bridge] Initialized device: %@", device.name);
    return 0;
}

void* metal_bind_buffer_no_copy(void* host_ptr, size_t length) {
    if (!device) {
        NSLog(@"[Metal Bridge] Error: Metal device not initialized.");
        return NULL;
    }

    // Zero-Copy Binding on Apple Silicon UMA[cite: 1]
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:host_ptr
                                                     length:length
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    
    if (!buffer) {
        NSLog(@"[Metal Bridge] Failed to bind zero-copy Metal buffer.");
        return NULL;
    }

    // Return the retained buffer pointer to C (cast to void*)
    // In ARC, we must transfer ownership carefully if passing to pure C.
    return (__bridge_retained void*)buffer;
}

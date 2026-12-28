#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Retained for the same lifetime as the slot pipeline. The descriptor
// table is immutable once initialized and references the slot's geometry.
@interface ExactMeshPages : NSObject
@property(strong) id<MTLRenderPipelineState> pipeline;
@property(strong) id<MTLBuffer> directory;

@end
@implementation ExactMeshPages
@end

bool exact_mesh_supported(id<MTLDevice> device) {
    return [device supportsFamily:MTLGPUFamilyApple9] &&
           device.argumentBuffersSupport == MTLArgumentBuffersTier2;
}

void *exact_mesh_create(id<MTLDevice> device, const void *bytes, size_t size, const char *object, const char *mesh, const char *fragment) {
    NSError *error = nil;
    dispatch_data_t data = dispatch_data_create(bytes, size, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
    if (!library) {
        NSLog(@"VSM mesh library failed %@", error);
        return NULL;
    }
    MTLMeshRenderPipelineDescriptor *desc = [MTLMeshRenderPipelineDescriptor new];
    desc.label = @"VSM page clusters";
    desc.objectFunction = [library newFunctionWithName:[NSString stringWithUTF8String:object]];
    desc.meshFunction = [library newFunctionWithName:[NSString stringWithUTF8String:mesh]];
    desc.fragmentFunction = [library newFunctionWithName:[NSString stringWithUTF8String:fragment]];
    desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    desc.maxTotalThreadsPerObjectThreadgroup = 32;
    desc.maxTotalThreadsPerMeshThreadgroup = 32;
    desc.maxTotalThreadgroupsPerMeshGrid = 1;
    desc.payloadMemoryLength = 32*64 + 16;
    ExactMeshPages *pages = [ExactMeshPages new];
    pages.pipeline = [device newRenderPipelineStateWithMeshDescriptor:desc
        options:MTLPipelineOptionNone reflection:nil error:&error];
    if (!pages.pipeline || pages.pipeline.meshThreadExecutionWidth != 32 ||
        pages.pipeline.objectThreadExecutionWidth != 32) {
        NSLog(@"VSM mesh pipeline failed %@", error);
        return NULL;
    }
    return (__bridge_retained void *)pages;
}

bool exact_mesh_draw(ExactMeshPages *pages, id<MTLRenderCommandEncoder> encoder,
                       void *const *buffers, const size_t *offsets, id<MTLBuffer> queue) {
    id<MTLResource> resources[5];
    uint64_t addresses[100];
    for (unsigned i=0; i<5; ++i) {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)buffers[i];
        if (!buffer.gpuAddress) return false;
        resources[i] = buffer;
        uint64_t base = buffer.gpuAddress + offsets[i];
        if (i) addresses[95+i] = base;
        else for (unsigned j=0; j<96; ++j) addresses[j] = base + j*4194304ull;
    }
    if (!pages.directory) {
        pages.directory = [queue.device newBufferWithBytes:addresses length:sizeof(addresses)
                                                  options:MTLResourceStorageModeShared];
        if (!pages.directory) return false;
    } else if (memcmp(pages.directory.contents, addresses, sizeof(addresses))) {
        return false;
    }
    [encoder setRenderPipelineState:pages.pipeline];
    [encoder useResources:resources count:5 usage:MTLResourceUsageRead stages:MTLRenderStageObject];
    [encoder setObjectBuffer:pages.directory offset:0 atIndex:0];
    [encoder setObjectBuffer:queue offset:0 atIndex:1];
    // The indirect grid follows two 7168-word tables and a 64-byte header.
    [encoder drawMeshThreadgroupsWithIndirectBuffer:queue indirectBufferOffset:64+2*7168*4
                     threadsPerObjectThreadgroup:MTLSizeMake(32,1,1)
                       threadsPerMeshThreadgroup:MTLSizeMake(32,1,1)];
    return true;
}

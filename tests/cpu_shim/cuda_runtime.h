// Runs the .cu kernels of this repo on the CPU for tests. `cuda_cpu.py` rewrites the
// `kernel<<<grid, block, 0, stream>>>(args)` launches into host_launch() calls.
#pragma once
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __restrict__

struct dim3 {
    int x, y, z;
    dim3(int x_ = 1, int y_ = 1, int z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct alignas(16) float4 { float x, y, z, w; };
struct float2 { float x, y; };
struct uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

typedef void* cudaStream_t;
inline int cudaGetLastError() { return 0; }

inline dim3 blockIdx, threadIdx, blockDim;

// The threads of a block are fibers on one thread. Each runs until it shuffles or syncs,
// then the next one runs, so after a round every lane's value is in the buffer.
constexpr int MAX_THREADS = 1024;
struct Lane {
    ucontext_t context;
    std::vector<char> stack;
    bool done = false;
};
inline std::vector<Lane> lanes;
inline ucontext_t warp_context;
inline std::function<void()> lane_body;
inline float shuffle_values[2][MAX_THREADS];

inline void next_lane() {
    const dim3 block = blockIdx, thread = threadIdx;
    swapcontext(&lanes[thread.x].context, &warp_context);
    blockIdx = block;
    threadIdx = thread;
}
inline float __shfl_xor_sync(unsigned, float v, int off) {
    static thread_local int rounds[MAX_THREADS];
    const int lane = threadIdx.x, round = rounds[lane]++ & 1;
    shuffle_values[round][lane] = v;
    next_lane();
    return shuffle_values[round][lane ^ off];
}
inline int __shfl_xor_sync(unsigned mask, int v, int off) {
    float f;
    std::memcpy(&f, &v, 4);
    f = __shfl_xor_sync(mask, f, off);
    std::memcpy(&v, &f, 4);
    return v;
}
inline void lane_main() {
    const int lane = threadIdx.x;
    lane_body();
    lanes[lane].done = true;
}
inline void run_block(int threads, std::function<void()> body) {
    lane_body = body;
    lanes = std::vector<Lane>(threads);
    for (auto& lane : lanes) {
        lane.stack.resize(128 * 1024);
        getcontext(&lane.context);
        lane.context.uc_stack.ss_sp = lane.stack.data();
        lane.context.uc_stack.ss_size = lane.stack.size();
        lane.context.uc_link = &warp_context;
        makecontext(&lane.context, lane_main, 0);
    }
    for (bool running = true; running;) {
        running = false;
        for (int t = 0; t < threads; ++t) {
            if (lanes[t].done) continue;
            threadIdx = dim3(t, 0, 0);
            swapcontext(&warp_context, &lanes[t].context);
            running = true;
        }
    }
}
inline void __syncthreads() { if (!lanes.empty()) next_lane(); }
template <typename T> inline T __ldg(const T* p) { return *p; }

template <typename F>
struct HostLaunch {
    dim3 grid, block;
    F body;
    template <typename... Args>
    void operator()(Args... args) {
        blockDim = block;
        for (int y = 0; y < grid.y; ++y)
            for (int x = 0; x < grid.x; ++x) {
                blockIdx = dim3(x, y, 0);
                if (block.x == 32 || block.x == MAX_THREADS) {
                    run_block(block.x, [&] { body(args...); });
                    continue;
                }
                for (int t = 0; t < block.x; ++t) {  // no shuffles: one after another
                    threadIdx = dim3(t, 0, 0);
                    body(args...);
                }
            }
    }
};
template <typename F>
HostLaunch<F> host_launch(dim3 grid, dim3 block, F body) { return {grid, block, body}; }

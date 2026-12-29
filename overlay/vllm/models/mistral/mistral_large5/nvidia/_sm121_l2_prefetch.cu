// SPDX-License-Identifier: Apache-2.0
// Read-only L2 warmup for SM121 GEMV and indexed MXFP4 experts.
#include <cuda_runtime.h>

namespace {
// One explicit hint per 128 B line. ptxas can drop even inline-asm loads
// whose results die. On sm_121a this compiles to CCTL.E.PF2.
__device__ __forceinline__ void touch(const char* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

template<int EXP>
__global__ void __launch_bounds__(256) ml5_l2_prefetch(
        const char* data, const char* codes, int tiles) {
    const int stride = gridDim.x * blockDim.x;
    // One 8-lane group per 16x64 packed tile (or 1 KiB of plain BF16).
    // Same flattened [n_tile, k_tile] as the MMA kernels. Touch both
    // planes of a tile together, skipping the small irregular fixups.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < tiles * 8; i += stride) {
        touch(data + i * 128);
        if constexpr (EXP != 0) {
            const int lane = i & 7;
            if (lane < EXP)
                touch(codes + ((i / 8) * EXP + lane) * 128);
        }
    }
}

// ML5 TP8: at most 8 x 10 routes into 512 experts. Build the same bitmap
// in each CTA to avoid a global workspace, sort kernel or sync with align.
// Humming (CAP=0) consumes aligned experts in ascending ID order. The custom
// kernels consume the busiest slots first, then first occurrence within a
// bucket (CAP=8 for W1, 4 for grouped Z1). Never hint an expert twice.
template<int CAP>
__global__ void __launch_bounds__(256) ml5_l2_experts(
        const int* routes, int count, const char* data,
        int lines_per_expert, int budget_lines) {
    constexpr int words = CAP ? 3 * CAP : 16;
    __shared__ unsigned selected[words];
    const int tid = threadIdx.x;
    if (tid < words) selected[tid] = 0;
    const unsigned id = tid < count ? routes[tid] : ~0u;
    if constexpr (CAP == 0) {
        __syncthreads();
        if (id < 512) atomicOr(selected + (id >> 5), 1u << (id & 31));
    } else {
        // Top-10 is unique within a token. A byte of row bits per expert
        // gives both the number of routes and the first token to use it.
        __shared__ unsigned rows[512];
        rows[tid] = rows[tid + 256] = 0;
        __syncthreads();
        if (id < 512) atomicOr(rows + id, 1u << (tid / 10));
        __syncthreads();
        if (id < 512 && __ffs(rows[id]) == tid / 10 + 1) {
            const int bucket = CAP - min(CAP, __popc(rows[id]));
            atomicOr(selected + bucket * 3 + (tid >> 5), 1u << (tid & 31));
        }
    }
    __syncthreads();

    // Carry a grid-stride cursor across expert boundaries. Even a short
    // scale plane or a partially covered final expert gets one hint per line.
    int line = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    for (int word = 0; word < words; ++word) {
        unsigned mask = selected[word];
        while (mask) {
            const int bit = __ffs(mask) - 1;
            const int expert = CAP ? routes[(word % 3) * 32 + bit] : word * 32 + bit;
            const char* base = data + static_cast<size_t>(expert) * lines_per_expert * 128;
            const int end = min(lines_per_expert, budget_lines);
            for (; line < end; line += stride) touch(base + line * 128);
            budget_lines -= end;
            if (budget_lines == 0) return;
            line -= end;
            mask &= mask - 1;
        }
    }
}
}  // namespace

extern "C" int ml5_prefetch_experts(const int* routes, int count, const char* data,
                                    int lines_per_expert, int budget_lines,
                                    int blocks, int cap, cudaStream_t stream) {
    if (count < 1 || count > 80 || lines_per_expert <= 0 ||
        budget_lines <= 0 || blocks < 1 || blocks > 48)
        return int(cudaErrorInvalidValue);
    if (cap == 0)
        ml5_l2_experts<0><<<blocks, 256, 0, stream>>>(routes, count, data, lines_per_expert, budget_lines);
    else if (cap == 4)
        ml5_l2_experts<4><<<blocks, 256, 0, stream>>>(routes, count, data, lines_per_expert, budget_lines);
    else if (cap == 8)
        ml5_l2_experts<8><<<blocks, 256, 0, stream>>>(routes, count, data, lines_per_expert, budget_lines);
    else
        return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

extern "C" int ml5_prefetch_l2_bytes(int device) {
    int bytes = 0;
    auto err = cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, device);
    return err == cudaSuccess ? bytes : -int(err);
}

// Resolve lazy-loaded kernels before stream capture.
extern "C" int ml5_prefetch_prepare() {
    cudaFuncAttributes a;
    cudaError_t err = cudaFuncGetAttributes(&a, ml5_l2_prefetch<0>);
    if (err == cudaSuccess) err = cudaFuncGetAttributes(&a, ml5_l2_prefetch<3>);
    if (err == cudaSuccess) err = cudaFuncGetAttributes(&a, ml5_l2_prefetch<4>);
    return int(err);
}

extern "C" int ml5_prefetch(int exp, const char* data, const char* codes,
                            int tiles, int blocks, cudaStream_t stream) {
    if (exp == 4)
        ml5_l2_prefetch<4><<<blocks, 256, 0, stream>>>(data, codes, tiles);
    else if (exp == 3)
        ml5_l2_prefetch<3><<<blocks, 256, 0, stream>>>(data, codes, tiles);
    else
        ml5_l2_prefetch<0><<<blocks, 256, 0, stream>>>(data, nullptr, tiles);
    return int(cudaGetLastError());
}

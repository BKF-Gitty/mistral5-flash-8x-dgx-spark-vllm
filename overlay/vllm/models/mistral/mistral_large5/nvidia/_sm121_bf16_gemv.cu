// SPDX-License-Identifier: Apache-2.0
// Exact SM121 (GB10) small-M (M <= 8) BF16 GEMV / skinny GEMM kernels.
//
// Properties:
//   - Exact original BF16 weights & BF16 activations (zero quantization).
//   - 100% IEEE FP32 accumulation (compiled without --use_fast_math).
//   - Single-launch 1-row-per-CTA K-cooperative reduction in shared memory:
//     deterministic summation order, zero atomics, zero split-K workspace
//     (0 bytes extra RAM), minimal register pressure for peak SM occupancy.
//   - Uses streaming ld.global.cs.v4.u32 weight loads with K-matched warp
//     counts (default mode=0: WK=1 for K<=256, WK=2 for 256<K<512, WK=4 for
//     512<=K<1280, WK=8 for 1280<=K<=2048, WK=11=352 threads for K>2048 giving
//     zero-tail-waste coverage of K=5632 -> K/8=704=2*352; opt-in TP8 mode=1:
//     zero-SMEM multi-row WK=1 RN=2/1 for K<=512 [K=192, 320], WK=6 for
//     1280<=K<=1536 [K=1408, 1536]; WK=2 for N=896/1024 x K=5632 was tried and
//     dropped: 52-58 us in a live round against 42-48 us with WK=11),
//     achieving 250-266 GB/s (92-97% of GB10's 273 GB/s LPDDR5x ceiling)
//     across all Mistral 5 Flash non-expert linears and target lm_head.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
    );
    return r;
}

__device__ __forceinline__ float dot8_f2_bf16(
    float2 ax0, float2 ax1, float2 ax2, float2 ax3, uint4 b
) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    float2 bf0 = __bfloat1622float2(b2[0]);
    float2 bf1 = __bfloat1622float2(b2[1]);
    float2 bf2 = __bfloat1622float2(b2[2]);
    float2 bf3 = __bfloat1622float2(b2[3]);
    float s = fmaf(ax0.x, bf0.x, ax0.y * bf0.y);
    s = fmaf(ax1.x, bf1.x, fmaf(ax1.y, bf1.y, s));
    s = fmaf(ax2.x, bf2.x, fmaf(ax2.y, bf2.y, s));
    s = fmaf(ax3.x, bf3.x, fmaf(ax3.y, bf3.y, s));
    return s;
}

// 1-row-per-CTA K-cooperative kernel: WARPS_K warps collaborate along K on 1
// output row across M_VAL tokens simultaneously (single streaming read of W).
// Grid: (N,), Block: (WARPS_K * 32).
template<int M_VAL, int WARPS_K, bool OUT_FP32>
__global__ void sm121_bf16_gemv_1row_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    if (row >= N) return;

    const int K8 = K >> 3;
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc[m] = 0.0f;
    }

    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    constexpr int STRIDE = WARPS_K * 32;
    for (int k8 = threadIdx.x; k8 < K8; k8 += STRIDE) {
        uint4 wv = ld_cs_u4(w_ptr + k8);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * K) + k8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            acc[m] += dot8_f2_bf16(xf0, xf1, xf2, xf3, wv);
        }
    }

    __shared__ float smem[WARPS_K][M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            smem[warp][m] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M_VAL) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_K; ++w) {
            s += smem[w][lane];
        }
        if constexpr (OUT_FP32) {
            reinterpret_cast<float*>(Y_raw)[(int64_t)lane * N + row] = s;
        } else {
            reinterpret_cast<__nv_bfloat16*>(Y_raw)[(int64_t)lane * N + row] =
                __float2bfloat16(s);
        }
    }
}

// Multi-row 1-warp-per-group zero-SMEM kernel for small K (K <= 512, e.g. TP8
// routed_expert_up_proj K=192 and gdp.o_proj K=320). Each warp owns RN rows
// and reduces along K via warp_sum with zero shared memory and zero
// __syncthreads(), reusing X across RN rows and saturating SM warp occupancy
// with WARPS independent warps per CTA.
// Grid: (ceil(N / (WARPS * RN)),), Block: (WARPS * 32).
template<int M_VAL, int WARPS, int RN, bool OUT_FP32>
__global__ void sm121_bf16_gemv_multirow_wk1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * WARPS + warp) * RN;
    if (row_base >= N) return;

    const int K8 = K >> 3;
    float acc[M_VAL][RN];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            acc[m][r] = 0.0f;
        }
    }

    for (int k8 = lane; k8 < K8; k8 += 32) {
        uint4 wv[RN];
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            int row = row_base + r;
            if (row < N) {
                wv[r] = ld_cs_u4(
                    reinterpret_cast<const uint4*>(W + (int64_t)row * K) + k8
                );
            }
        }
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(
                reinterpret_cast<const uint4*>(X + (int64_t)m * K) + k8
            );
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                if (row_base + r < N) {
                    acc[m][r] += dot8_f2_bf16(xf0, xf1, xf2, xf3, wv[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RN; ++r) {
        int row = row_base + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                float s = warp_sum(acc[m][r]);
                if (lane == 0) {
                    if constexpr (OUT_FP32) {
                        reinterpret_cast<float*>(Y_raw)[(int64_t)m * N + row] = s;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(Y_raw)[(int64_t)m * N + row] =
                            __float2bfloat16(s);
                    }
                }
            }
        }
    }
}

template<int WARPS, int RN, bool OUT_FP32>
static inline void dispatch_multirow_wk1_m(
    int M, int N, int K,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    int grid = (N + WARPS * RN - 1) / (WARPS * RN);
    int block = WARPS * 32;
    switch (M) {
        case 1: sm121_bf16_gemv_multirow_wk1_kernel<1, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 2: sm121_bf16_gemv_multirow_wk1_kernel<2, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 3: sm121_bf16_gemv_multirow_wk1_kernel<3, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 4: sm121_bf16_gemv_multirow_wk1_kernel<4, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 5: sm121_bf16_gemv_multirow_wk1_kernel<5, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 6: sm121_bf16_gemv_multirow_wk1_kernel<6, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 7: sm121_bf16_gemv_multirow_wk1_kernel<7, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 8: sm121_bf16_gemv_multirow_wk1_kernel<8, WARPS, RN, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
    }
}

// 2-row-per-CTA K-cooperative kernel: WARPS_K warps collaborate along K on 2
// adjacent output rows across M_VAL tokens simultaneously.
// Cuts X L1/TEX reads & BF16->FP32 X-unpacks by 2x, doubles in-flight streaming
// weight loads per thread, and eliminates wave tails on small-N shapes (e.g.
// shared.w1 N=896 -> 448 CTAs with WK=4 fits in ONE single wave on 48-SM GB10).
// With WARPS_K=11 (K>2048), summation order is 100% identical to 1row<11> (0 bits).
// Grid: (ceil(N / 2),), Block: (WARPS_K * 32).
template<int M_VAL, int WARPS_K, bool OUT_FP32>
__global__ void sm121_bf16_gemv_2row_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    int N,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 2;
    if (row0 >= N) return;
    const bool has_row1 = (row0 + 1) < N;

    const int K8 = K >> 3;
    float acc0[M_VAL];
    float acc1[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const uint4* w0_ptr = reinterpret_cast<const uint4*>(W + (int64_t)row0 * K);
    const uint4* w1_ptr = reinterpret_cast<const uint4*>(
        W + (int64_t)(has_row1 ? (row0 + 1) : row0) * K
    );
    constexpr int STRIDE = WARPS_K * 32;
    for (int k8 = threadIdx.x; k8 < K8; k8 += STRIDE) {
        uint4 wv0 = ld_cs_u4(w0_ptr + k8);
        uint4 wv1 = has_row1 ? ld_cs_u4(w1_ptr + k8) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * K) + k8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            acc0[m] += dot8_f2_bf16(xf0, xf1, xf2, xf3, wv0);
            if (has_row1) {
                acc1[m] += dot8_f2_bf16(xf0, xf1, xf2, xf3, wv1);
            }
        }
    }

    __shared__ float smem[2][WARPS_K][M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v0 = warp_sum(acc0[m]);
        float v1 = has_row1 ? warp_sum(acc1[m]) : 0.0f;
        if (lane == 0) {
            smem[0][warp][m] = v0;
            smem[1][warp][m] = v1;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 2 * M_VAL) {
        const int r = (lane >= M_VAL) ? 1 : 0;
        const int m = r ? (lane - M_VAL) : lane;
        const int row = row0 + r;
        if (row < N) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) {
                s += smem[r][w][m];
            }
            if constexpr (OUT_FP32) {
                reinterpret_cast<float*>(Y_raw)[(int64_t)m * N + row] = s;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y_raw)[(int64_t)m * N + row] =
                    __float2bfloat16(s);
            }
        }
    }
}

template<int WK, bool OUT_FP32>
static inline void dispatch_2row_m(
    int M, int N, int K,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    int grid = (N + 1) >> 1;
    int block = WK * 32;
    switch (M) {
        case 1: sm121_bf16_gemv_2row_kernel<1, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 2: sm121_bf16_gemv_2row_kernel<2, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 3: sm121_bf16_gemv_2row_kernel<3, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 4: sm121_bf16_gemv_2row_kernel<4, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 5: sm121_bf16_gemv_2row_kernel<5, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 6: sm121_bf16_gemv_2row_kernel<6, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 7: sm121_bf16_gemv_2row_kernel<7, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
        case 8: sm121_bf16_gemv_2row_kernel<8, WK, OUT_FP32><<<grid, block, 0, s>>>(X, W, Y, N, K); break;
    }
}

template<int WK, bool OUT_FP32>
static inline void dispatch_1row_m(
    int M, int N, int K,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    int block = WK * 32;
    switch (M) {
        case 1: sm121_bf16_gemv_1row_kernel<1, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
        case 2: sm121_bf16_gemv_1row_kernel<2, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
        case 3: sm121_bf16_gemv_1row_kernel<3, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
        case 4: sm121_bf16_gemv_1row_kernel<4, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
        case 5: sm121_bf16_gemv_1row_kernel<5, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
        case 6: sm121_bf16_gemv_1row_kernel<6, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
        case 7: sm121_bf16_gemv_1row_kernel<7, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
        case 8: sm121_bf16_gemv_1row_kernel<8, WK, OUT_FP32><<<N, block, 0, s>>>(X, W, Y, N, K); break;
    }
}

template<bool OUT_FP32>
static inline void dispatch_mode(
    int mode, int M, int N, int K,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    if (mode == 2) {
        // Opt-in 2-row / zero-SMEM multi-row bandwidth tuning
        // (VLLM_MISTRAL5_SM121_BF16_TP8_TUNE=2): 2x X reuse + eliminates
        // shared.w1 (N=896) 5-wave tail and shared.w2 (K=896) 16-idle-thread tail.
        if (K <= 512) {
            if (N >= 1536) {
                dispatch_multirow_wk1_m<4, 2, OUT_FP32>(M, N, K, X, W, Y, s);
            } else {
                dispatch_multirow_wk1_m<4, 1, OUT_FP32>(M, N, K, X, W, Y, s);
            }
        } else if (K <= 1024) {
            if (N >= 1536) {
                dispatch_multirow_wk1_m<4, 2, OUT_FP32>(M, N, K, X, W, Y, s);
            } else {
                dispatch_1row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
            }
        } else if (K < 1280) {
            dispatch_1row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 1536) {
            dispatch_1row_m<6, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 2048) {
            dispatch_1row_m<8, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (N >= 512 && N <= 1600) {
            // Single-wave 2-row WK=4 (N=896 -> 448 CTAs = 9.33 CTAs/SM, 0 tail).
            dispatch_2row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (N >= 512) {
            dispatch_2row_m<11, OUT_FP32>(M, N, K, X, W, Y, s);
        } else {
            dispatch_1row_m<11, OUT_FP32>(M, N, K, X, W, Y, s);
        }
    } else if (mode == 3) {
        // Opt-in 2-row K-cooperative variant (VLLM_MISTRAL5_SM121_BF16_TP8_TUNE=3):
        // 2row<2> for 512<K<=1024 (shared.w2), 2row<11> for K>2048 (0 bit diffs vs 1row<11>).
        if (K <= 512) {
            if (N >= 1536) {
                dispatch_multirow_wk1_m<4, 2, OUT_FP32>(M, N, K, X, W, Y, s);
            } else {
                dispatch_multirow_wk1_m<4, 1, OUT_FP32>(M, N, K, X, W, Y, s);
            }
        } else if (K <= 1024) {
            if (N >= 1536) {
                dispatch_2row_m<2, OUT_FP32>(M, N, K, X, W, Y, s);
            } else {
                dispatch_1row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
            }
        } else if (K < 1280) {
            dispatch_1row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 1536) {
            dispatch_1row_m<6, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 2048) {
            dispatch_1row_m<8, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (N >= 512) {
            dispatch_2row_m<11, OUT_FP32>(M, N, K, X, W, Y, s);
        } else {
            dispatch_1row_m<11, OUT_FP32>(M, N, K, X, W, Y, s);
        }
    } else if (mode > 0) {
        // Opt-in TP8-tuned dispatch (VLLM_MISTRAL5_SM121_BF16_TP8_TUNE=1).
        if (K <= 512) {
            if (N >= 1536) {
                dispatch_multirow_wk1_m<4, 2, OUT_FP32>(M, N, K, X, W, Y, s);
            } else {
                dispatch_multirow_wk1_m<4, 1, OUT_FP32>(M, N, K, X, W, Y, s);
            }
        } else if (K < 1280) {
            dispatch_1row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 1536) {
            // K=1408 (K8=176 -> 91.7% active) and K=1536 (K8=192 -> 100% active).
            dispatch_1row_m<6, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 2048) {
            dispatch_1row_m<8, OUT_FP32>(M, N, K, X, W, Y, s);
        } else {
            dispatch_1row_m<11, OUT_FP32>(M, N, K, X, W, Y, s);
        }
    } else if (mode < 0) {
        // Legacy TP4-only baseline (WK=4/8/11) for head-to-head benchmarking.
        if (K < 1280) {
            dispatch_1row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 2048) {
            dispatch_1row_m<8, OUT_FP32>(M, N, K, X, W, Y, s);
        } else {
            dispatch_1row_m<11, OUT_FP32>(M, N, K, X, W, Y, s);
        }
    } else {
        // Default mode=0: existing dispatch unchanged.
        if (K <= 256) {
            dispatch_1row_m<1, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K < 512) {
            dispatch_1row_m<2, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K < 1280) {
            dispatch_1row_m<4, OUT_FP32>(M, N, K, X, W, Y, s);
        } else if (K <= 2048) {
            dispatch_1row_m<8, OUT_FP32>(M, N, K, X, W, Y, s);
        } else {
            dispatch_1row_m<11, OUT_FP32>(M, N, K, X, W, Y, s);
        }
    }
}

extern "C" int sm121_launch_bf16_gemv_v2(
    int M,
    int N,
    int K,
    int out_fp32,
    int mode,
    uint64_t x_ptr,
    uint64_t w_ptr,
    uint64_t y_ptr,
    uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 7) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* W = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    void* Y = reinterpret_cast<void*>(y_ptr);

    if (out_fp32) {
        dispatch_mode<true>(mode, M, N, K, X, W, Y, s);
    } else {
        dispatch_mode<false>(mode, M, N, K, X, W, Y, s);
    }
    return (int)cudaGetLastError();
}

extern "C" int sm121_launch_bf16_gemv(
    int M,
    int N,
    int K,
    int out_fp32,
    uint64_t x_ptr,
    uint64_t w_ptr,
    uint64_t y_ptr,
    uint64_t stream_raw
) {
    return sm121_launch_bf16_gemv_v2(
        M, N, K, out_fp32, 0, x_ptr, w_ptr, y_ptr, stream_raw
    );
}

// ============================================================================
// Fused zero-copy dual-output 1-row-per-CTA BF16 GEMV for MoE sharded
// `down_proj` (N1 rows, BF16 out) + `gate` (N2 rows, FP32 out) sharing the
// same BF16 `shortcut` input X ([M, K]). Zero extra VRAM (reads existing
// zero-copy row-slice views W1 and W2 directly), single launch grid=(N1+N2,).
// With WARPS_K=11 (K>2048), arithmetic reduction order is 100% identical to
// separate `sm121_bf16_gemv_1row_kernel<M, 11>` calls -> 0 differing bits.
// ============================================================================
template<int M_VAL, int WARPS_K>
__global__ void sm121_bf16_gemv_1row_dual_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W1,
    const __nv_bfloat16* __restrict__ W2,
    __nv_bfloat16* __restrict__ Y1,
    float* __restrict__ Y2,
    int N1,
    int N2,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x;
    const bool is_w2 = (idx >= N1);
    const int row = is_w2 ? (idx - N1) : idx;
    if (row >= (is_w2 ? N2 : N1)) return;

    const int K8 = K >> 3;
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc[m] = 0.0f;
    }

    const __nv_bfloat16* w_base = is_w2 ? W2 : W1;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_base + (int64_t)row * K);
    constexpr int STRIDE = WARPS_K * 32;
    for (int k8 = threadIdx.x; k8 < K8; k8 += STRIDE) {
        uint4 wv = ld_cs_u4(w_ptr + k8);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * K) + k8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            acc[m] += dot8_f2_bf16(xf0, xf1, xf2, xf3, wv);
        }
    }

    __shared__ float smem[WARPS_K][M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            smem[warp][m] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M_VAL) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_K; ++w) {
            s += smem[w][lane];
        }
        if (is_w2) {
            Y2[(int64_t)lane * N2 + row] = s;
        } else {
            Y1[(int64_t)lane * N1 + row] = __float2bfloat16(s);
        }
    }
}

template<int WK>
static inline void dispatch_dual_m(
    int M, int N1, int N2, int K,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W1,
    const __nv_bfloat16* W2,
    __nv_bfloat16* Y1,
    float* Y2,
    cudaStream_t s
) {
    int grid = N1 + N2;
    int block = WK * 32;
    switch (M) {
        case 1: sm121_bf16_gemv_1row_dual_kernel<1, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
        case 2: sm121_bf16_gemv_1row_dual_kernel<2, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
        case 3: sm121_bf16_gemv_1row_dual_kernel<3, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
        case 4: sm121_bf16_gemv_1row_dual_kernel<4, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
        case 5: sm121_bf16_gemv_1row_dual_kernel<5, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
        case 6: sm121_bf16_gemv_1row_dual_kernel<6, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
        case 7: sm121_bf16_gemv_1row_dual_kernel<7, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
        case 8: sm121_bf16_gemv_1row_dual_kernel<8, WK><<<grid, block, 0, s>>>(X, W1, W2, Y1, Y2, N1, N2, K); break;
    }
}

extern "C" int sm121_launch_bf16_gemv_dual(
    int M,
    int N1,
    int N2,
    int K,
    int mode,
    uint64_t x_ptr,
    uint64_t w1_ptr,
    uint64_t w2_ptr,
    uint64_t y1_ptr,
    uint64_t y2_ptr,
    uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N1 <= 0 || N2 <= 0 || K <= 0 || (K & 7) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* W1 = reinterpret_cast<const __nv_bfloat16*>(w1_ptr);
    const auto* W2 = reinterpret_cast<const __nv_bfloat16*>(w2_ptr);
    auto* Y1 = reinterpret_cast<__nv_bfloat16*>(y1_ptr);
    auto* Y2 = reinterpret_cast<float*>(y2_ptr);

    if (mode == 1 && K > 2048 && (N1 + N2) <= 288) {
        // Single-wave 8-warp mode for 48-SM GB10 (6 CTAs/SM = 288 resident CTAs).
        dispatch_dual_m<8>(M, N1, N2, K, X, W1, W2, Y1, Y2, s);
    } else if (K <= 256) {
        dispatch_dual_m<1>(M, N1, N2, K, X, W1, W2, Y1, Y2, s);
    } else if (K < 512) {
        dispatch_dual_m<2>(M, N1, N2, K, X, W1, W2, Y1, Y2, s);
    } else if (K < 1280) {
        dispatch_dual_m<4>(M, N1, N2, K, X, W1, W2, Y1, Y2, s);
    } else if (K <= 2048) {
        dispatch_dual_m<8>(M, N1, N2, K, X, W1, W2, Y1, Y2, s);
    } else {
        dispatch_dual_m<11>(M, N1, N2, K, X, W1, W2, Y1, Y2, s);
    }
    return (int)cudaGetLastError();
}

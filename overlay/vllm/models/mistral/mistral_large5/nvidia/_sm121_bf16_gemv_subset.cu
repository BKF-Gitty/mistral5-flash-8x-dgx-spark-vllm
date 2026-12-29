// SPDX-License-Identifier: Apache-2.0
// Separate SM121 (GB10) small-M (M <= 8) BF16 GEMV subset / strided-X / exact
// fused-add kernels.
//
// Isolated from `_sm121_bf16_gemv.cu` so the default full-row, contiguous-X,
// store-only path compiles 100% byte-for-byte identically to 7ab3bf3 (zero
// register, occupancy, argument, or startup-compile impact when our opt-in
// flags are OFF).
//
// Properties:
//   - Zero per-row indirection inside any K loop: every block/warp computes its
//     physical base row ONCE before the K loop (one-time block/warp offset for
//     skip boundaries aligned to RN; unaligned odd subsets automatically fall
//     back on the host to RN=1 / 1row with identical reduction order).
//   - Compile-time specialization for `STRIDED_X` and `ADD_OUT`:
//       * `STRIDED_X=false` uses `K` directly (zero x_stride overhead).
//       * `ADD_OUT=false` emits a plain store (zero read-modify-write/branch).
//       * `ADD_OUT=true` emits exact IEEE-754 RN matching separate GEMV + add_:
//           - `OUT_FP32=true`:  `__fadd_rn(*yp, s)` (bit-identical to FP32 add_).
//           - `OUT_FP32=false`: 2-step BF16 RN (`bf16(bf16(*yp) + bf16(s))`).
//   - Exact same WARPS_K / reduction order as `_sm121_bf16_gemv.cu` (0 bit diffs).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum_sub(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4_sub(const uint4* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
    );
    return r;
}

__device__ __forceinline__ float dot8_f2_bf16_sub(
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

template<bool OUT_FP32, bool ADD_OUT>
__device__ __forceinline__ void store_gemv_out_sub(
    void* __restrict__ Y_raw, int64_t idx, float s
) {
    if constexpr (OUT_FP32) {
        float* yp = reinterpret_cast<float*>(Y_raw) + idx;
        if constexpr (ADD_OUT) {
            *yp = __fadd_rn(*yp, s);
        } else {
            *yp = s;
        }
    } else {
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(Y_raw) + idx;
        if constexpr (ADD_OUT) {
            // Exact 2-step BF16 RN matching separate BF16 GEMV + BF16 add_:
            //   1. round GEMV sum s -> bf16(s)
            //   2. FP32 add bf16(*yp) + bf16(s) -> round to BF16
            __nv_bfloat16 r_bf16 = __float2bfloat16_rn(s);
            *yp = __float2bfloat16_rn(__fadd_rn(__bfloat162float(*yp), __bfloat162float(r_bf16)));
        } else {
            *yp = __float2bfloat16(s);
        }
    }
}

// ============================================================================
// 1-row-per-CTA K-cooperative subset/strided/fused-add kernel.
// Computes physical `row` ONCE per block; K loop has zero indirection.
// ============================================================================
template<int M_VAL, int WARPS_K, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
__global__ void sm121_bf16_gemv_1row_subset_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    int N,
    int K,
    int x_stride,
    int row_start,
    int row_count,
    int skip_start,
    int skip_len
) {
    const int loc = blockIdx.x;
    if (loc >= row_count) return;
    const int raw = row_start + loc;
    const int row = (raw >= skip_start) ? (raw + skip_len) : raw;
    if (row >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int K8 = K >> 3;
    const int64_t x_row_stride = STRIDED_X ? (int64_t)x_stride : (int64_t)K;

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc[m] = 0.0f;
    }

    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    constexpr int STRIDE = WARPS_K * 32;
    for (int k8 = threadIdx.x; k8 < K8; k8 += STRIDE) {
        uint4 wv = ld_cs_u4_sub(w_ptr + k8);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(
                reinterpret_cast<const uint4*>(X + (int64_t)m * x_row_stride) + k8
            );
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            acc[m] += dot8_f2_bf16_sub(xf0, xf1, xf2, xf3, wv);
        }
    }

    __shared__ float smem[WARPS_K][M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v = warp_sum_sub(acc[m]);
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
        store_gemv_out_sub<OUT_FP32, ADD_OUT>(Y_raw, (int64_t)lane * N + row, s);
    }
}

// ============================================================================
// Multi-row 1-warp-per-group zero-SMEM subset/strided/fused-add kernel.
// Host guarantees `(row_start | row_count | skip_start | skip_len) % RN == 0`,
// so every warp owns a 100% contiguous block `[row_base, row_base + RN)`
// computed ONCE before the K loop (zero `rows[]` indirection inside K loop).
// ============================================================================
template<int M_VAL, int WARPS, int RN, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
__global__ void sm121_bf16_gemv_multirow_wk1_subset_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    int N,
    int K,
    int x_stride,
    int row_start,
    int row_count,
    int skip_start,
    int skip_len
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int loc_base = (blockIdx.x * WARPS + warp) * RN;
    if (loc_base >= row_count) return;
    const int raw_base = row_start + loc_base;
    const int row_base = (raw_base >= skip_start) ? (raw_base + skip_len) : raw_base;
    if (row_base >= N) return;

    const int K8 = K >> 3;
    const int64_t x_row_stride = STRIDED_X ? (int64_t)x_stride : (int64_t)K;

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
                wv[r] = ld_cs_u4_sub(
                    reinterpret_cast<const uint4*>(W + (int64_t)row * K) + k8
                );
            }
        }
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(
                reinterpret_cast<const uint4*>(X + (int64_t)m * x_row_stride) + k8
            );
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                if (row_base + r < N) {
                    acc[m][r] += dot8_f2_bf16_sub(xf0, xf1, xf2, xf3, wv[r]);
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
                float s = warp_sum_sub(acc[m][r]);
                if (lane == 0) {
                    store_gemv_out_sub<OUT_FP32, ADD_OUT>(
                        Y_raw, (int64_t)m * N + row, s
                    );
                }
            }
        }
    }
}

// ============================================================================
// 2-row-per-CTA K-cooperative subset/fused-add kernel.
// Host guarantees `(row_start | row_count | skip_start | skip_len) % 2 == 0`,
// so `(row0, row0 + 1)` are contiguous (one-time block-level offset).
// ============================================================================
template<int M_VAL, int WARPS_K, bool OUT_FP32, bool ADD_OUT>
__global__ void sm121_bf16_gemv_2row_subset_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    int N,
    int K,
    int row_start,
    int row_count,
    int skip_start,
    int skip_len
) {
    const int loc0 = blockIdx.x * 2;
    if (loc0 >= row_count) return;
    const int raw0 = row_start + loc0;
    const int row0 = (raw0 >= skip_start) ? (raw0 + skip_len) : raw0;
    if (row0 >= N) return;
    const bool has_row1 = (row0 + 1) < N;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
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
        uint4 wv0 = ld_cs_u4_sub(w0_ptr + k8);
        uint4 wv1 = has_row1 ? ld_cs_u4_sub(w1_ptr + k8) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (int64_t)m * K) + k8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            acc0[m] += dot8_f2_bf16_sub(xf0, xf1, xf2, xf3, wv0);
            if (has_row1) {
                acc1[m] += dot8_f2_bf16_sub(xf0, xf1, xf2, xf3, wv1);
            }
        }
    }

    __shared__ float smem[2][WARPS_K][M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float v0 = warp_sum_sub(acc0[m]);
        float v1 = has_row1 ? warp_sum_sub(acc1[m]) : 0.0f;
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
            store_gemv_out_sub<OUT_FP32, ADD_OUT>(Y_raw, (int64_t)m * N + row, s);
        }
    }
}

// ============================================================================
// Template dispatchers
// ============================================================================

template<int WARPS, int RN, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
static inline void dispatch_multirow_wk1_subset_m(
    int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    int grid = (row_count + WARPS * RN - 1) / (WARPS * RN);
    int block = WARPS * 32;
    switch (M) {
        case 1: sm121_bf16_gemv_multirow_wk1_subset_kernel<1, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 2: sm121_bf16_gemv_multirow_wk1_subset_kernel<2, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 3: sm121_bf16_gemv_multirow_wk1_subset_kernel<3, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 4: sm121_bf16_gemv_multirow_wk1_subset_kernel<4, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 5: sm121_bf16_gemv_multirow_wk1_subset_kernel<5, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 6: sm121_bf16_gemv_multirow_wk1_subset_kernel<6, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 7: sm121_bf16_gemv_multirow_wk1_subset_kernel<7, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 8: sm121_bf16_gemv_multirow_wk1_subset_kernel<8, WARPS, RN, OUT_FP32, STRIDED_X, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
    }
}

template<int WK, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
static inline void dispatch_1row_subset_m(
    int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    int block = WK * 32;
    switch (M) {
        case 1: sm121_bf16_gemv_1row_subset_kernel<1, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 2: sm121_bf16_gemv_1row_subset_kernel<2, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 3: sm121_bf16_gemv_1row_subset_kernel<3, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 4: sm121_bf16_gemv_1row_subset_kernel<4, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 5: sm121_bf16_gemv_1row_subset_kernel<5, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 6: sm121_bf16_gemv_1row_subset_kernel<6, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 7: sm121_bf16_gemv_1row_subset_kernel<7, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
        case 8: sm121_bf16_gemv_1row_subset_kernel<8, WK, OUT_FP32, STRIDED_X, ADD_OUT><<<row_count, block, 0, s>>>(X, W, Y, N, K, x_stride, row_start, row_count, skip_start, skip_len); break;
    }
}

template<int WK, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
static inline void dispatch_2row_subset_m(
    int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    // 2row has identical WK reduction order to 1row<WK>; use 1row<WK> when
    // X is strided or boundaries are not even (zero extra instantiations, 0 bit diffs).
    if constexpr (STRIDED_X) {
        dispatch_1row_subset_m<WK, OUT_FP32, true, ADD_OUT>(
            M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
        );
    } else {
        if (((row_start | row_count | (skip_len ? (skip_start | skip_len) : 0)) & 1) != 0) {
            dispatch_1row_subset_m<WK, OUT_FP32, false, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
            return;
        }
        int grid = (row_count + 1) >> 1;
        int block = WK * 32;
        switch (M) {
            case 1: sm121_bf16_gemv_2row_subset_kernel<1, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
            case 2: sm121_bf16_gemv_2row_subset_kernel<2, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
            case 3: sm121_bf16_gemv_2row_subset_kernel<3, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
            case 4: sm121_bf16_gemv_2row_subset_kernel<4, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
            case 5: sm121_bf16_gemv_2row_subset_kernel<5, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
            case 6: sm121_bf16_gemv_2row_subset_kernel<6, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
            case 7: sm121_bf16_gemv_2row_subset_kernel<7, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
            case 8: sm121_bf16_gemv_2row_subset_kernel<8, WK, OUT_FP32, ADD_OUT><<<grid, block, 0, s>>>(X, W, Y, N, K, row_start, row_count, skip_start, skip_len); break;
        }
    }
}

template<bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
static inline void dispatch_subset_mode(
    int mode, int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    const bool even_bounds = (
        ((row_start | row_count | (skip_len ? (skip_start | skip_len) : 0)) & 1) == 0
    );
    if (mode == 2) {
        if (K <= 512) {
            if (N >= 1536 && even_bounds) {
                dispatch_multirow_wk1_subset_m<4, 2, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            } else {
                dispatch_multirow_wk1_subset_m<4, 1, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            }
        } else if (K <= 1024) {
            if (N >= 1536 && even_bounds) {
                dispatch_multirow_wk1_subset_m<4, 2, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            } else if (N >= 1536) {
                dispatch_multirow_wk1_subset_m<4, 1, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            } else {
                dispatch_1row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            }
        } else if (K < 1280) {
            dispatch_1row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 1536) {
            dispatch_1row_subset_m<6, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 2048) {
            dispatch_1row_subset_m<8, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (N >= 512 && N <= 1600) {
            dispatch_2row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (N >= 512) {
            dispatch_2row_subset_m<11, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else {
            dispatch_1row_subset_m<11, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        }
    } else if (mode == 3) {
        if (K <= 512) {
            if (N >= 1536 && even_bounds) {
                dispatch_multirow_wk1_subset_m<4, 2, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            } else {
                dispatch_multirow_wk1_subset_m<4, 1, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            }
        } else if (K <= 1024) {
            if (N >= 1536) {
                dispatch_2row_subset_m<2, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            } else {
                dispatch_1row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            }
        } else if (K < 1280) {
            dispatch_1row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 1536) {
            dispatch_1row_subset_m<6, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 2048) {
            dispatch_1row_subset_m<8, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (N >= 512) {
            dispatch_2row_subset_m<11, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else {
            dispatch_1row_subset_m<11, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        }
    } else if (mode > 0) {
        if (K <= 512) {
            if (N >= 1536 && even_bounds) {
                dispatch_multirow_wk1_subset_m<4, 2, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            } else {
                dispatch_multirow_wk1_subset_m<4, 1, OUT_FP32, STRIDED_X, ADD_OUT>(
                    M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
                );
            }
        } else if (K < 1280) {
            dispatch_1row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 1536) {
            dispatch_1row_subset_m<6, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 2048) {
            dispatch_1row_subset_m<8, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else {
            dispatch_1row_subset_m<11, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        }
    } else if (mode < 0) {
        if (K < 1280) {
            dispatch_1row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 2048) {
            dispatch_1row_subset_m<8, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else {
            dispatch_1row_subset_m<11, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        }
    } else {
        if (K <= 256) {
            dispatch_1row_subset_m<1, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K < 512) {
            dispatch_1row_subset_m<2, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K < 1280) {
            dispatch_1row_subset_m<4, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else if (K <= 2048) {
            dispatch_1row_subset_m<8, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else {
            dispatch_1row_subset_m<11, OUT_FP32, STRIDED_X, ADD_OUT>(
                M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        }
    }
}

template<bool OUT_FP32>
static inline void dispatch_subset_flags(
    int mode, int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    bool strided_x, bool add_out,
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y, cudaStream_t s
) {
    if (!strided_x) {
        if (!add_out) {
            dispatch_subset_mode<OUT_FP32, false, false>(
                mode, M, N, K, K, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else {
            dispatch_subset_mode<OUT_FP32, false, true>(
                mode, M, N, K, K, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        }
    } else {
        if (!add_out) {
            dispatch_subset_mode<OUT_FP32, true, false>(
                mode, M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        } else {
            dispatch_subset_mode<OUT_FP32, true, true>(
                mode, M, N, K, x_stride, row_start, row_count, skip_start, skip_len, X, W, Y, s
            );
        }
    }
}

extern "C" int sm121_launch_bf16_gemv_v3(
    int M,
    int N,
    int K,
    int x_stride,
    int row_start,
    int row_count,
    int skip_start,
    int skip_len,
    int out_fp32,
    int add_out,
    int mode,
    uint64_t x_ptr,
    uint64_t w_ptr,
    uint64_t y_ptr,
    uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 7) != 0) {
        return -1;
    }
    if (x_stride < K || (x_stride & 7) != 0) {
        return -1;
    }
    if (row_start < 0 || row_count < 0 || skip_len < 0) {
        return -1;
    }
    if (skip_start < 0 || skip_start > N || skip_start + skip_len > N) {
        return -1;
    }
    if (row_count == 0) {
        return 0;
    }
    if (skip_len == 0 || row_start + row_count <= skip_start) {
        skip_start = N;
        skip_len = 0;
    } else if (row_start >= skip_start) {
        row_start += skip_len;
        skip_start = N;
        skip_len = 0;
    }
    if (row_start + row_count + skip_len > N) {
        return -1;
    }

    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* W = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    void* Y = reinterpret_cast<void*>(y_ptr);
    const bool strided_x = (M > 1 && x_stride != K);
    const bool do_add = (add_out != 0);

    if (out_fp32) {
        dispatch_subset_flags<true>(
            mode, M, N, K, x_stride, row_start, row_count, skip_start, skip_len,
            strided_x, do_add, X, W, Y, s
        );
    } else {
        dispatch_subset_flags<false>(
            mode, M, N, K, x_stride, row_start, row_count, skip_start, skip_len,
            strided_x, do_add, X, W, Y, s
        );
    }
    return (int)cudaGetLastError();
}

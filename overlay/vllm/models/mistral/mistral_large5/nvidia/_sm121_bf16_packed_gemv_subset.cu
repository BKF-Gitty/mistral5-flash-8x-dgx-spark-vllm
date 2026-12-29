// SPDX-License-Identifier: Apache-2.0
// Separate SM121 (GB10) small-M (M <= 8) BF16 Tensor-Core MMA & lossless-packed
// (EXP4 / EXP3 / EXP3 split-K) row-subset / strided-X / exact fused-add kernels.
//
// Isolated from `_sm121_bf16_packed_gemv.cu` so the default full-row,
// contiguous-X, store-only packed/MMA kernels remain 100% byte-for-byte
// identical to 7ab3bf3 (zero register, occupancy, argument, or startup-compile
// impact when our opt-in flags are OFF).
//
// Properties:
//   - One-time block-level tile offset before the K loop (all skip boundaries
//     are multiples of 16 -> exact 16-row MMA tile granularity, zero per-row
//     indirection inside any K loop).
//   - Compile-time specialization for `STRIDED_X` and `ADD_OUT`:
//       * `STRIDED_X=false, ADD_OUT=false` (shared.w2 / dense.w2 peer 7/8 and
//         own 1/8) compiles to the exact K loop and epilogue of 7ab3bf3.
//       * `ADD_OUT=true` emits exact IEEE-754 RN matching separate GEMV + add_.
//   - 0 differing bits vs `_sm121_bf16_packed_gemv.cu` on every tile.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ============================================================================
// Low-level PTX helpers
// ============================================================================

__device__ __forceinline__ uint4 ld_cs_u4_psub(const void* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
    );
    return r;
}

__device__ __forceinline__ uint32_t ld_cs_u32_psub(const void* ptr) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32_psub(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t get_exp3_code_psub(
    uint32_t e0, uint32_t e1, uint32_t e2, int j
) {
    int bit = j * 3;
    int w = bit >> 5;
    int off = bit & 31;
    if (w == 0) {
        if (off <= 29) return (e0 >> off) & 7u;
        return ((e0 >> 30) | ((e1 & 1u) << 2)) & 7u;
    } else if (w == 1) {
        if (off <= 29) return (e1 >> off) & 7u;
        return ((e1 >> 31) | ((e2 & 3u) << 1)) & 7u;
    } else {
        return (e2 >> off) & 7u;
    }
}

__device__ __forceinline__ uint32_t rebuild_bf16_from_sm_exp_psub(
    uint32_t sm_byte, uint32_t exp_byte
) {
    return ((sm_byte & 0x80u) << 8) | (exp_byte << 7) | (sm_byte & 0x7Fu);
}

template <bool STRIDED_X>
__device__ __forceinline__ uint32_t load_x_pair_u32_psub(
    const uint16_t* __restrict__ X, int M, int K, int x_stride, int m, int k_col
) {
    if (m >= M) return 0u;
    const int64_t row_off = STRIDED_X ? ((int64_t)m * x_stride) : ((int64_t)m * K);
    return __ldg(reinterpret_cast<const uint32_t*>(X + row_off + k_col));
}

template <bool OUT_FP32, bool ADD_OUT>
__device__ __forceinline__ void store_mma_out_psub(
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
            __nv_bfloat16 r_bf16 = __float2bfloat16_rn(s);
            *yp = __float2bfloat16_rn(__fadd_rn(__bfloat162float(*yp), __bfloat162float(r_bf16)));
        } else {
            *yp = __float2bfloat16(s);
        }
    }
}

// ============================================================================
// Shared warp-reduction epilogue (compile-time STRIDED_X & ADD_OUT)
// ============================================================================

template <int WARPS_K, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
__device__ __forceinline__ void mma_epilogue_reduce_store_psub(
    float c0, float c1, float c2, float c3,
    int warp, int lane, int row_base, int M, int N,
    void* __restrict__ Y_raw,
    float smem_out[WARPS_K][16][8],
    const int32_t* __restrict__ exc_off,
    const uint32_t* __restrict__ exc_meta,
    const uint16_t* __restrict__ exc_val,
    const uint16_t* __restrict__ X,
    int K,
    int x_stride,
    int n_tile
) {
    const int group = lane >> 2;
    const int tid   = lane & 3;
    smem_out[warp][group][tid * 2]         = c0;
    smem_out[warp][group][tid * 2 + 1]     = c1;
    smem_out[warp][group + 8][tid * 2]     = c2;
    smem_out[warp][group + 8][tid * 2 + 1] = c3;
    __syncthreads();

    if (warp == 0) {
        if (exc_off != nullptr) {
            int e0 = exc_off[n_tile];
            int e1 = exc_off[n_tile + 1];
            if (e0 < e1) {
                const int64_t x_rs = STRIDED_X ? (int64_t)x_stride : (int64_t)K;
                for (int idx = e0 + lane; idx < e1; idx += 32) {
                    uint32_t meta = exc_meta[idx];
                    int r_in = (int)(meta >> 24);
                    int col  = (int)(meta & 0x00FFFFFFu);
                    uint16_t w_bits = exc_val[idx];
                    float wf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w_bits));
                    for (int m = 0; m < M; ++m) {
                        uint16_t x_bits = __ldg(X + (int64_t)m * x_rs + col);
                        float xf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x_bits));
                        atomicAdd(&smem_out[0][r_in][m], wf * xf);
                    }
                }
                __syncwarp();
            }
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int flat = p * 32 + lane;
            int r = flat >> 3;
            int m = flat & 7;
            if (m < M && (row_base + r) < N) {
                float s = smem_out[0][r][m];
                #pragma unroll
                for (int w = 1; w < WARPS_K; ++w) {
                    s += smem_out[w][r][m];
                }
                store_mma_out_psub<OUT_FP32, ADD_OUT>(
                    Y_raw, (int64_t)m * N + row_base + r, s
                );
            }
        }
    }
}

// ============================================================================
// KERNEL A: Uncompressed Exact BF16 MMA Subset Decode
// ============================================================================

template <int WARPS_K, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
__global__ void __launch_bounds__(WARPS_K * 32)
sm121_bf16_mma_gemv_subset_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K,
    int x_stride,
    int tile_start,
    int tile_count,
    int skip_tile_start,
    int skip_tile_len
) {
    const int loc_tile = blockIdx.x;
    if (loc_tile >= tile_count) return;
    const int raw_tile = tile_start + loc_tile;
    const int n_tile   = (raw_tile >= skip_tile_start) ? (raw_tile + skip_tile_len) : raw_tile;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int r_sub = lane >> 3;
    const int c8    = lane & 7;

    __shared__ alignas(16) union {
        uint16_t w[WARPS_K][16][72];
        float out[WARPS_K][16][8];
    } smem;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int k_tiles = K >> 6;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r = (s << 2) + r_sub;
            uint4 v = ld_cs_u4_psub(W + (int64_t)(row_base + r) * K + k_base + (c8 << 3));
            *reinterpret_cast<uint4*>(&smem.w[warp][r][c8 << 3]) = v;
        }
        __syncwarp();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int kc = kk << 4;
            int c0_off = kc + (tid << 1);
            int c1_off = c0_off + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.w[warp][group][c0_off]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.w[warp][group + 8][c0_off]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.w[warp][group][c1_off]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.w[warp][group + 8][c1_off]);
            uint32_t b0 = load_x_pair_u32_psub<STRIDED_X>(X, M, K, x_stride, group, k_base + c0_off);
            uint32_t b1 = load_x_pair_u32_psub<STRIDED_X>(X, M, K, x_stride, group, k_base + c1_off);
            mma_m16n8k16_bf16_f32_psub(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }
    __syncthreads();

    mma_epilogue_reduce_store_psub<WARPS_K, OUT_FP32, STRIDED_X, ADD_OUT>(
        c0, c1, c2, c3, warp, lane, row_base, M, N, Y_raw, smem.out,
        nullptr, nullptr, nullptr, X, K, x_stride, n_tile
    );
}

// ============================================================================
// KERNEL B: Lossless BF16_EXP4 Subset Decode
// ============================================================================

__device__ __forceinline__ uint32_t decode_bf16x2_exp4_psub(
    uint32_t sm2, uint32_t e_byte,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3
) {
    uint32_t c0 = e_byte & 0xFu;
    uint32_t c1 = e_byte >> 4;
    uint32_t sel0 = c0 & 7u;
    uint32_t sel1 = c1 & 7u;
    uint32_t exp0 = ((c0 < 8u) ? __byte_perm(p0, p1, sel0) : __byte_perm(p2, p3, sel0)) & 0xFFu;
    uint32_t exp1 = ((c1 < 8u) ? __byte_perm(p0, p1, sel1) : __byte_perm(p2, p3, sel1)) & 0xFFu;
    uint32_t s0 = sm2 & 0xFFu;
    uint32_t s1 = (sm2 >> 8) & 0xFFu;
    uint32_t b0 = rebuild_bf16_from_sm_exp_psub(s0, exp0);
    uint32_t b1 = rebuild_bf16_from_sm_exp_psub(s1, exp1);
    return b0 | (b1 << 16);
}

template <int WARPS_K, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
__global__ void __launch_bounds__(WARPS_K * 32)
sm121_bf16_exp4_mma_gemv_subset_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint4* __restrict__ exp4_in,
    const uint4* __restrict__ pal_in,
    const int32_t* __restrict__ exc_off,
    const uint32_t* __restrict__ exc_meta,
    const uint16_t* __restrict__ exc_val,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K,
    int x_stride,
    int tile_start,
    int tile_count,
    int skip_tile_start,
    int skip_tile_len
) {
    const int loc_tile = blockIdx.x;
    if (loc_tile >= tile_count) return;
    const int raw_tile = tile_start + loc_tile;
    const int n_tile   = (raw_tile >= skip_tile_start) ? (raw_tile + skip_tile_len) : raw_tile;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid   = lane & 3;

    const uint4 pal4 = __ldg(pal_in + n_tile);
    const uint32_t p0 = pal4.x, p1 = pal4.y, p2 = pal4.z, p3 = pal4.w;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int k_tiles = K >> 6;
    const int64_t row_tile_base = (int64_t)n_tile * k_tiles;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int64_t tile_idx = row_tile_base + kt;
        const int k_base = kt << 6;

        uint4 sm_lo = ld_cs_u4_psub(&sm_in[(tile_idx * 2 + 0) * 32 + lane]);
        uint4 sm_hi = ld_cs_u4_psub(&sm_in[(tile_idx * 2 + 1) * 32 + lane]);
        uint4 e4    = ld_cs_u4_psub(&exp4_in[tile_idx * 32 + lane]);

        const uint32_t sm_w[8] = {
            sm_lo.x, sm_lo.y, sm_lo.z, sm_lo.w,
            sm_hi.x, sm_hi.y, sm_hi.z, sm_hi.w
        };
        const uint32_t e_w[4] = { e4.x, e4.y, e4.z, e4.w };

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t sw0 = sm_w[kk * 2 + 0];
            uint32_t sw1 = sm_w[kk * 2 + 1];
            uint32_t ew  = e_w[kk];

            uint32_t a0 = decode_bf16x2_exp4_psub(sw0 & 0xFFFFu, ew & 0xFFu,         p0, p1, p2, p3);
            uint32_t a1 = decode_bf16x2_exp4_psub(sw0 >> 16,     (ew >> 8)  & 0xFFu, p0, p1, p2, p3);
            uint32_t a2 = decode_bf16x2_exp4_psub(sw1 & 0xFFFFu, (ew >> 16) & 0xFFu, p0, p1, p2, p3);
            uint32_t a3 = decode_bf16x2_exp4_psub(sw1 >> 16,     (ew >> 24) & 0xFFu, p0, p1, p2, p3);

            int c0_off = k_base + (kk << 4) + (tid << 1);
            uint32_t b0 = load_x_pair_u32_psub<STRIDED_X>(X, M, K, x_stride, group, c0_off);
            uint32_t b1 = load_x_pair_u32_psub<STRIDED_X>(X, M, K, x_stride, group, c0_off + 8);
            mma_m16n8k16_bf16_f32_psub(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
    }

    __shared__ float smem_out[WARPS_K][16][8];
    mma_epilogue_reduce_store_psub<WARPS_K, OUT_FP32, STRIDED_X, ADD_OUT>(
        c0, c1, c2, c3, warp, lane, row_base, M, N, Y_raw, smem_out,
        exc_off, exc_meta, exc_val, X, K, x_stride, n_tile
    );
}

// ============================================================================
// KERNEL C: Lossless BF16_EXP3 Subset & Split-K Decode
// ============================================================================

__device__ __forceinline__ uint32_t decode_1_bf16_exp3_psub(
    uint32_t sm_byte,
    uint32_t c,
    uint32_t p0,
    uint32_t p1,
    const uint8_t*& esc_ptr,
    uint32_t lane_lt_mask
) {
    uint32_t exp = __byte_perm(p0, p1, c) & 0xFFu;
    uint32_t m = __ballot_sync(0xffffffffu, c == 7u);
    if (m) {
        if (c == 7u) {
            exp = (uint32_t)__ldg(esc_ptr + __popc(m & lane_lt_mask));
        }
        esc_ptr += __popc(m);
    }
    return rebuild_bf16_from_sm_exp_psub(sm_byte, exp);
}

template <int WARPS_K, bool STRIDED_X>
__device__ __forceinline__ void exp3_warp_kloop_psub(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    int M,
    int K,
    int x_stride,
    int n_tile,
    int warp,
    int lane,
    float& c0, float& c1, float& c2, float& c3
) {
    const int row_base = n_tile * 16;
    const int group    = lane >> 2;
    const int tid      = lane & 3;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    const uint2 pal_lo = __ldg(pal_in + row_base + group);
    const uint2 pal_hi = __ldg(pal_in + row_base + group + 8);
    const uint32_t p0_lo = pal_lo.x, p1_lo = pal_lo.y;
    const uint32_t p0_hi = pal_hi.x, p1_hi = pal_hi.y;
    const uint8_t* esc_ptr =
        esc_exp_in + __ldg(esc_warp_off + (int64_t)n_tile * WARPS_K + warp);

    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
    const int k_tiles = K >> 6;
    const int64_t row_tile_base = (int64_t)n_tile * k_tiles;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int64_t tile_idx = row_tile_base + kt;
        const int k_base = kt << 6;

        uint4 sm_lo = ld_cs_u4_psub(&sm_in[(tile_idx * 2 + 0) * 32 + lane]);
        uint4 sm_hi = ld_cs_u4_psub(&sm_in[(tile_idx * 2 + 1) * 32 + lane]);
        uint32_t e0 = ld_cs_u32_psub(&exp3_in[(tile_idx * 3 + 0) * 32 + lane]);
        uint32_t e1 = ld_cs_u32_psub(&exp3_in[(tile_idx * 3 + 1) * 32 + lane]);
        uint32_t e2 = ld_cs_u32_psub(&exp3_in[(tile_idx * 3 + 2) * 32 + lane]);

        const uint32_t sm_w[8] = {
            sm_lo.x, sm_lo.y, sm_lo.z, sm_lo.w,
            sm_hi.x, sm_hi.y, sm_hi.z, sm_hi.w
        };

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int j0 = kk << 3;
            uint32_t sw0 = sm_w[kk * 2 + 0];
            uint32_t sw1 = sm_w[kk * 2 + 1];

            uint32_t b_0 = decode_1_bf16_exp3_psub(sw0 & 0xFFu,         get_exp3_code_psub(e0, e1, e2, j0 + 0), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t b_1 = decode_1_bf16_exp3_psub((sw0 >> 8) & 0xFFu,  get_exp3_code_psub(e0, e1, e2, j0 + 1), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t a0  = b_0 | (b_1 << 16);

            uint32_t b_2 = decode_1_bf16_exp3_psub((sw0 >> 16) & 0xFFu, get_exp3_code_psub(e0, e1, e2, j0 + 2), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t b_3 = decode_1_bf16_exp3_psub((sw0 >> 24) & 0xFFu, get_exp3_code_psub(e0, e1, e2, j0 + 3), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t a1  = b_2 | (b_3 << 16);

            uint32_t b_4 = decode_1_bf16_exp3_psub(sw1 & 0xFFu,         get_exp3_code_psub(e0, e1, e2, j0 + 4), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t b_5 = decode_1_bf16_exp3_psub((sw1 >> 8) & 0xFFu,  get_exp3_code_psub(e0, e1, e2, j0 + 5), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t a2  = b_4 | (b_5 << 16);

            uint32_t b_6 = decode_1_bf16_exp3_psub((sw1 >> 16) & 0xFFu, get_exp3_code_psub(e0, e1, e2, j0 + 6), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t b_7 = decode_1_bf16_exp3_psub((sw1 >> 24) & 0xFFu, get_exp3_code_psub(e0, e1, e2, j0 + 7), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t a3  = b_6 | (b_7 << 16);

            int c0_off = k_base + (kk << 4) + (tid << 1);
            uint32_t b0 = load_x_pair_u32_psub<STRIDED_X>(X, M, K, x_stride, group, c0_off);
            uint32_t b1 = load_x_pair_u32_psub<STRIDED_X>(X, M, K, x_stride, group, c0_off + 8);
            mma_m16n8k16_bf16_f32_psub(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
    }
}

template <bool OUT_FP32, bool ADD_OUT>
__device__ __forceinline__ void mma_epilogue_wk1_direct_store_psub(
    float c0, float c1, float c2, float c3,
    int lane, int row_base, int M, int N,
    void* __restrict__ Y_raw
) {
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int r0 = row_base + group;
    const int r1 = r0 + 8;
    const int m0 = tid * 2;
    const int m1 = m0 + 1;
    if (r0 < N) {
        if (m0 < M) store_mma_out_psub<OUT_FP32, ADD_OUT>(Y_raw, (int64_t)m0 * N + r0, c0);
        if (m1 < M) store_mma_out_psub<OUT_FP32, ADD_OUT>(Y_raw, (int64_t)m1 * N + r0, c1);
    }
    if (r1 < N) {
        if (m0 < M) store_mma_out_psub<OUT_FP32, ADD_OUT>(Y_raw, (int64_t)m0 * N + r1, c2);
        if (m1 < M) store_mma_out_psub<OUT_FP32, ADD_OUT>(Y_raw, (int64_t)m1 * N + r1, c3);
    }
}

template <bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
__global__ void __launch_bounds__(32)
sm121_bf16_exp3_mma_gemv_wk1_subset_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K,
    int x_stride,
    int tile_start,
    int tile_count,
    int skip_tile_start,
    int skip_tile_len
) {
    const int loc_tile = blockIdx.x;
    if (loc_tile >= tile_count) return;
    const int raw_tile = tile_start + loc_tile;
    const int n_tile   = (raw_tile >= skip_tile_start) ? (raw_tile + skip_tile_len) : raw_tile;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int lane = threadIdx.x;

    float c0, c1, c2, c3;
    exp3_warp_kloop_psub<1, STRIDED_X>(
        X, sm_in, exp3_in, pal_in, esc_warp_off, esc_exp_in,
        M, K, x_stride, n_tile, 0, lane, c0, c1, c2, c3
    );
    mma_epilogue_wk1_direct_store_psub<OUT_FP32, ADD_OUT>(
        c0, c1, c2, c3, lane, row_base, M, N, Y_raw
    );
}

template <int WARPS_K, bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
__global__ void __launch_bounds__(WARPS_K * 32)
sm121_bf16_exp3_mma_gemv_subset_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K,
    int x_stride,
    int tile_start,
    int tile_count,
    int skip_tile_start,
    int skip_tile_len
) {
    const int loc_tile = blockIdx.x;
    if (loc_tile >= tile_count) return;
    const int raw_tile = tile_start + loc_tile;
    const int n_tile   = (raw_tile >= skip_tile_start) ? (raw_tile + skip_tile_len) : raw_tile;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float c0, c1, c2, c3;
    exp3_warp_kloop_psub<WARPS_K, STRIDED_X>(
        X, sm_in, exp3_in, pal_in, esc_warp_off, esc_exp_in,
        M, K, x_stride, n_tile, warp, lane, c0, c1, c2, c3
    );

    __shared__ float smem_out[WARPS_K][16][8];
    mma_epilogue_reduce_store_psub<WARPS_K, OUT_FP32, STRIDED_X, ADD_OUT>(
        c0, c1, c2, c3, warp, lane, row_base, M, N, Y_raw, smem_out,
        nullptr, nullptr, nullptr, X, K, x_stride, n_tile
    );
}

template <int WARPS_K, bool STRIDED_X>
__global__ void __launch_bounds__(32)
sm121_bf16_exp3_mma_splitk_subset_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    float* __restrict__ partial_out,      // [tile_count, WARPS_K, 16, 8]
    int M,
    int N,
    int K,
    int x_stride,
    int tile_start,
    int tile_count,
    int skip_tile_start,
    int skip_tile_len
) {
    const int loc_tile = blockIdx.x;
    if (loc_tile >= tile_count) return;
    const int raw_tile = tile_start + loc_tile;
    const int n_tile   = (raw_tile >= skip_tile_start) ? (raw_tile + skip_tile_len) : raw_tile;
    const int warp     = blockIdx.y;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int lane = threadIdx.x;

    float c0, c1, c2, c3;
    exp3_warp_kloop_psub<WARPS_K, STRIDED_X>(
        X, sm_in, exp3_in, pal_in, esc_warp_off, esc_exp_in,
        M, K, x_stride, n_tile, warp, lane, c0, c1, c2, c3
    );

    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int64_t slot_base = (int64_t)(loc_tile * WARPS_K + warp) * 128;
    partial_out[slot_base + group * 8 + tid * 2]           = c0;
    partial_out[slot_base + group * 8 + tid * 2 + 1]       = c1;
    partial_out[slot_base + (group + 8) * 8 + tid * 2]     = c2;
    partial_out[slot_base + (group + 8) * 8 + tid * 2 + 1] = c3;
}

template <int WARPS_K, bool OUT_FP32, bool ADD_OUT>
__global__ void __launch_bounds__(128)
sm121_bf16_exp3_splitk_reduce_subset_kernel(
    const float* __restrict__ partial_in, // [tile_count, WARPS_K, 16, 8]
    void* __restrict__ Y_raw,
    int M,
    int N,
    int tile_start,
    int tile_count,
    int skip_tile_start,
    int skip_tile_len
) {
    const int loc_tile = blockIdx.x;
    if (loc_tile >= tile_count) return;
    const int raw_tile = tile_start + loc_tile;
    const int n_tile   = (raw_tile >= skip_tile_start) ? (raw_tile + skip_tile_len) : raw_tile;
    const int flat     = threadIdx.x;
    const int r        = flat >> 3;
    const int m        = flat & 7;
    const int row      = n_tile * 16 + r;
    if (m >= M || row >= N) return;

    const int64_t base = (int64_t)loc_tile * WARPS_K * 128 + flat;
    float s = partial_in[base];
    #pragma unroll
    for (int w = 1; w < WARPS_K; ++w) {
        s += partial_in[base + (int64_t)w * 128];
    }
    store_mma_out_psub<OUT_FP32, ADD_OUT>(Y_raw, (int64_t)m * N + row, s);
}

// ============================================================================
// Host helpers & C entrypoints for ctypes
// ============================================================================

static inline int pick_warps_k_psub(int K) {
    if (K >= 5120) return 8;
    if (K >= 1024) return 4;
    if (K >= 128)  return 2;
    return 1;
}

static inline bool normalize_tile_subset(
    int N,
    int row_start,
    int row_count,
    int skip_start,
    int skip_len,
    int& tile_start,
    int& tile_count,
    int& skip_tile_start,
    int& skip_tile_len
) {
    if ((N & 15) != 0 || (row_start & 15) != 0 || (row_count & 15) != 0 ||
        (skip_start & 15) != 0 || (skip_len & 15) != 0) {
        return false;
    }
    if (row_start < 0 || row_count < 0 || skip_len < 0) return false;
    if (skip_start < 0 || skip_start > N || skip_start + skip_len > N) return false;
    if (skip_len == 0 || row_start + row_count <= skip_start) {
        skip_start = N;
        skip_len = 0;
    } else if (row_start >= skip_start) {
        row_start += skip_len;
        skip_start = N;
        skip_len = 0;
    }
    if (row_start + row_count + skip_len > N) return false;
    tile_start = row_start >> 4;
    tile_count = row_count >> 4;
    skip_tile_start = skip_start >> 4;
    skip_tile_len = skip_len >> 4;
    return true;
}

template <bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
static inline void launch_mma_subset_impl(
    int wk, int tile_count, cudaStream_t s,
    const uint16_t* X, const uint16_t* W, void* Y,
    int M, int N, int K, int x_stride,
    int tile_start, int skip_tile_start, int skip_tile_len
) {
    if (wk == 8)      sm121_bf16_mma_gemv_subset_kernel<8, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count, 256, 0, s>>>(X, W, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else if (wk == 4) sm121_bf16_mma_gemv_subset_kernel<4, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count, 128, 0, s>>>(X, W, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else if (wk == 2) sm121_bf16_mma_gemv_subset_kernel<2, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count,  64, 0, s>>>(X, W, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else              sm121_bf16_mma_gemv_subset_kernel<1, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count,  32, 0, s>>>(X, W, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
}

extern "C" int sm121_launch_bf16_mma_gemv_v2(
    int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    int out_fp32, int add_out,
    uint64_t x_ptr, uint64_t w_ptr, uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
    if (x_stride < K || (x_stride & 1) != 0) return -1;
    int tile_start, tile_count, skip_tile_start, skip_tile_len;
    if (!normalize_tile_subset(
            N, row_start, row_count, skip_start, skip_len,
            tile_start, tile_count, skip_tile_start, skip_tile_len)) {
        return -1;
    }
    if (tile_count == 0) return 0;

    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* W = reinterpret_cast<const uint16_t*>(w_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int wk = pick_warps_k_psub(K);
    const bool strided_x = (M > 1 && x_stride != K);
    const bool do_add = (add_out != 0);

    if (out_fp32) {
        if (!strided_x && !do_add)      launch_mma_subset_impl<true, false, false>(wk, tile_count, s, X, W, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (!strided_x && do_add)  launch_mma_subset_impl<true, false, true>(wk,  tile_count, s, X, W, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (strided_x && !do_add)  launch_mma_subset_impl<true, true,  false>(wk, tile_count, s, X, W, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
        else                            launch_mma_subset_impl<true, true,  true>(wk,  tile_count, s, X, W, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
    } else {
        if (!strided_x && !do_add)      launch_mma_subset_impl<false, false, false>(wk, tile_count, s, X, W, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (!strided_x && do_add)  launch_mma_subset_impl<false, false, true>(wk,  tile_count, s, X, W, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (strided_x && !do_add)  launch_mma_subset_impl<false, true,  false>(wk, tile_count, s, X, W, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
        else                            launch_mma_subset_impl<false, true,  true>(wk,  tile_count, s, X, W, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

template <bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
static inline void launch_exp4_subset_impl(
    int wk, int tile_count, cudaStream_t s,
    const uint16_t* X, const uint4* sm, const uint4* e4, const uint4* pal,
    const int32_t* eoff, const uint32_t* emeta, const uint16_t* eval, void* Y,
    int M, int N, int K, int x_stride,
    int tile_start, int skip_tile_start, int skip_tile_len
) {
    if (wk == 8)      sm121_bf16_exp4_mma_gemv_subset_kernel<8, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count, 256, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else if (wk == 4) sm121_bf16_exp4_mma_gemv_subset_kernel<4, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count, 128, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else if (wk == 2) sm121_bf16_exp4_mma_gemv_subset_kernel<2, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count,  64, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else              sm121_bf16_exp4_mma_gemv_subset_kernel<1, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count,  32, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
}

extern "C" int sm121_launch_bf16_exp4_gemv_v2(
    int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    int out_fp32, int add_out,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t exp4_ptr, uint64_t pal_ptr,
    uint64_t exc_off_ptr, uint64_t exc_meta_ptr, uint64_t exc_val_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
    if (x_stride < K || (x_stride & 1) != 0) return -1;
    int tile_start, tile_count, skip_tile_start, skip_tile_len;
    if (!normalize_tile_subset(
            N, row_start, row_count, skip_start, skip_len,
            tile_start, tile_count, skip_tile_start, skip_tile_len)) {
        return -1;
    }
    if (tile_count == 0) return 0;

    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* e4 = reinterpret_cast<const uint4*>(exp4_ptr);
    const auto* pal = reinterpret_cast<const uint4*>(pal_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(exc_off_ptr);
    const auto* emeta = reinterpret_cast<const uint32_t*>(exc_meta_ptr);
    const auto* eval = reinterpret_cast<const uint16_t*>(exc_val_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int wk = pick_warps_k_psub(K);
    const bool strided_x = (M > 1 && x_stride != K);
    const bool do_add = (add_out != 0);

    if (out_fp32) {
        if (!strided_x && !do_add)      launch_exp4_subset_impl<true, false, false>(wk, tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (!strided_x && do_add)  launch_exp4_subset_impl<true, false, true>(wk,  tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (strided_x && !do_add)  launch_exp4_subset_impl<true, true,  false>(wk, tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
        else                            launch_exp4_subset_impl<true, true,  true>(wk,  tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
    } else {
        if (!strided_x && !do_add)      launch_exp4_subset_impl<false, false, false>(wk, tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (!strided_x && do_add)  launch_exp4_subset_impl<false, false, true>(wk,  tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (strided_x && !do_add)  launch_exp4_subset_impl<false, true,  false>(wk, tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
        else                            launch_exp4_subset_impl<false, true,  true>(wk,  tile_count, s, X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

template <bool OUT_FP32, bool STRIDED_X, bool ADD_OUT>
static inline void launch_exp3_subset_impl(
    int wk, int tile_count, cudaStream_t s,
    const uint16_t* X, const uint4* sm, const uint32_t* e3, const uint2* pal,
    const int32_t* eoff, const uint8_t* eexp, void* Y,
    int M, int N, int K, int x_stride,
    int tile_start, int skip_tile_start, int skip_tile_len
) {
    if (wk == 8)      sm121_bf16_exp3_mma_gemv_subset_kernel<8, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count, 256, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else if (wk == 4) sm121_bf16_exp3_mma_gemv_subset_kernel<4, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count, 128, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else if (wk == 2) sm121_bf16_exp3_mma_gemv_subset_kernel<2, OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count,  64, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
    else              sm121_bf16_exp3_mma_gemv_wk1_subset_kernel<OUT_FP32, STRIDED_X, ADD_OUT><<<tile_count, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
}

extern "C" int sm121_launch_bf16_exp3_gemv_v2(
    int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    int out_fp32, int add_out,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t exp3_ptr, uint64_t pal_ptr,
    uint64_t esc_off_ptr, uint64_t esc_exp_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
    if (x_stride < K || (x_stride & 1) != 0) return -1;
    int tile_start, tile_count, skip_tile_start, skip_tile_len;
    if (!normalize_tile_subset(
            N, row_start, row_count, skip_start, skip_len,
            tile_start, tile_count, skip_tile_start, skip_tile_len)) {
        return -1;
    }
    if (tile_count == 0) return 0;

    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* e3 = reinterpret_cast<const uint32_t*>(exp3_ptr);
    const auto* pal = reinterpret_cast<const uint2*>(pal_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(esc_off_ptr);
    const auto* eexp = reinterpret_cast<const uint8_t*>(esc_exp_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int wk = pick_warps_k_psub(K);
    const bool strided_x = (M > 1 && x_stride != K);
    const bool do_add = (add_out != 0);

    if (out_fp32) {
        if (!strided_x && !do_add)      launch_exp3_subset_impl<true, false, false>(wk, tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (!strided_x && do_add)  launch_exp3_subset_impl<true, false, true>(wk,  tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (strided_x && !do_add)  launch_exp3_subset_impl<true, true,  false>(wk, tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
        else                            launch_exp3_subset_impl<true, true,  true>(wk,  tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
    } else {
        if (!strided_x && !do_add)      launch_exp3_subset_impl<false, false, false>(wk, tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (!strided_x && do_add)  launch_exp3_subset_impl<false, false, true>(wk,  tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, K,        tile_start, skip_tile_start, skip_tile_len);
        else if (strided_x && !do_add)  launch_exp3_subset_impl<false, true,  false>(wk, tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
        else                            launch_exp3_subset_impl<false, true,  true>(wk,  tile_count, s, X, sm, e3, pal, eoff, eexp, Y, M, N, K, x_stride, tile_start, skip_tile_start, skip_tile_len);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

template <int WK, bool OUT_FP32, bool ADD_OUT>
static inline void launch_exp3_splitk_reduce_impl(
    int tile_count, cudaStream_t s,
    const float* partial, void* Y,
    int M, int N, int tile_start, int skip_tile_start, int skip_tile_len
) {
    sm121_bf16_exp3_splitk_reduce_subset_kernel<WK, OUT_FP32, ADD_OUT><<<tile_count, 128, 0, s>>>(
        partial, Y, M, N, tile_start, tile_count, skip_tile_start, skip_tile_len
    );
}

extern "C" int sm121_launch_bf16_exp3_gemv_splitk_v2(
    int M, int N, int K, int x_stride,
    int row_start, int row_count, int skip_start, int skip_len,
    int out_fp32, int add_out,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t exp3_ptr, uint64_t pal_ptr,
    uint64_t esc_off_ptr, uint64_t esc_exp_ptr,
    uint64_t partial_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 63) != 0) return -1;
    if (x_stride < K || (x_stride & 1) != 0) return -1;
    int wk = pick_warps_k_psub(K);
    if (wk <= 1) {
        return sm121_launch_bf16_exp3_gemv_v2(
            M, N, K, x_stride, row_start, row_count, skip_start, skip_len,
            out_fp32, add_out, x_ptr, sm_ptr, exp3_ptr, pal_ptr,
            esc_off_ptr, esc_exp_ptr, y_ptr, stream_raw
        );
    }
    int tile_start, tile_count, skip_tile_start, skip_tile_len;
    if (!normalize_tile_subset(
            N, row_start, row_count, skip_start, skip_len,
            tile_start, tile_count, skip_tile_start, skip_tile_len)) {
        return -1;
    }
    if (tile_count == 0) return 0;

    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* e3 = reinterpret_cast<const uint32_t*>(exp3_ptr);
    const auto* pal = reinterpret_cast<const uint2*>(pal_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(esc_off_ptr);
    const auto* eexp = reinterpret_cast<const uint8_t*>(esc_exp_ptr);
    auto* partial = reinterpret_cast<float*>(partial_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    const bool strided_x = (M > 1 && x_stride != K);
    const bool do_add = (add_out != 0);
    dim3 grid(tile_count, wk);

    if (wk == 8) {
        if (!strided_x) sm121_bf16_exp3_mma_splitk_subset_kernel<8, false><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K, K,        tile_start, tile_count, skip_tile_start, skip_tile_len);
        else            sm121_bf16_exp3_mma_splitk_subset_kernel<8, true><<<grid,  32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
        if (out_fp32) {
            if (!do_add) launch_exp3_splitk_reduce_impl<8, true,  false>(tile_count, s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
            else         launch_exp3_splitk_reduce_impl<8, true,  true>(tile_count,  s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
        } else {
            if (!do_add) launch_exp3_splitk_reduce_impl<8, false, false>(tile_count, s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
            else         launch_exp3_splitk_reduce_impl<8, false, true>(tile_count,  s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
        }
    } else if (wk == 4) {
        if (!strided_x) sm121_bf16_exp3_mma_splitk_subset_kernel<4, false><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K, K,        tile_start, tile_count, skip_tile_start, skip_tile_len);
        else            sm121_bf16_exp3_mma_splitk_subset_kernel<4, true><<<grid,  32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
        if (out_fp32) {
            if (!do_add) launch_exp3_splitk_reduce_impl<4, true,  false>(tile_count, s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
            else         launch_exp3_splitk_reduce_impl<4, true,  true>(tile_count,  s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
        } else {
            if (!do_add) launch_exp3_splitk_reduce_impl<4, false, false>(tile_count, s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
            else         launch_exp3_splitk_reduce_impl<4, false, true>(tile_count,  s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
        }
    } else {
        if (!strided_x) sm121_bf16_exp3_mma_splitk_subset_kernel<2, false><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K, K,        tile_start, tile_count, skip_tile_start, skip_tile_len);
        else            sm121_bf16_exp3_mma_splitk_subset_kernel<2, true><<<grid,  32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K, x_stride, tile_start, tile_count, skip_tile_start, skip_tile_len);
        if (out_fp32) {
            if (!do_add) launch_exp3_splitk_reduce_impl<2, true,  false>(tile_count, s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
            else         launch_exp3_splitk_reduce_impl<2, true,  true>(tile_count,  s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
        } else {
            if (!do_add) launch_exp3_splitk_reduce_impl<2, false, false>(tile_count, s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
            else         launch_exp3_splitk_reduce_impl<2, false, true>(tile_count,  s, partial, Y, M, N, tile_start, skip_tile_start, skip_tile_len);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

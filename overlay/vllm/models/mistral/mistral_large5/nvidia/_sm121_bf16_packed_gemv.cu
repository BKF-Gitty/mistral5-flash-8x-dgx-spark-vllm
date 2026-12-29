// SPDX-License-Identifier: Apache-2.0
// Exact SM121 (GB10) small-M (M <= 8) BF16 Tensor-Core MMA decode kernels with
// optional 100% bit-exact lossless BF16 exponent packing (EXP4 12.0 b/w = 0.75x
// and EXP3 ~11.2 b/w = ~0.70x).
//
// Properties:
//   - 100% bit-exact BF16 weight preservation (zero quantization error, zero KL
//     change; round-trip unpack reproduces every uint16_t 0x0000..0xFFFF).
//   - Exact Blackwell Tensor-Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//     (exact BF16xBF16 -> IEEE FP32 accumulation, compiled without --use_fast_math).
//   - Eliminates the M=5..8 scalar unpack/FMA bottleneck (225 -> ~260 GB/s
//     uncompressed) AND shrinks DRAM weight traffic by 25% (EXP4) to 30% (EXP3),
//     delivering ~330-370 GB/s effective original-BF16 weight bandwidth on GB10.
//   - Pre-permuted lane-contiguous MMA layout for EXP4 & EXP3: zero shared
//     memory for weights, zero ldmatrix, zero warp shuffles, 100% coalesced
//     128B/512B ld.global.cs streaming loads.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ============================================================================
// Low-level PTX helpers
// ============================================================================

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
    );
    return r;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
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

// Exact bijection between (lane in 0..31, j in 0..31) and (r in 0..15, c in 0..63)
// matching 4 consecutive mma.sync.aligned.m16n8k16.row.col A-operand fragments.
__device__ __forceinline__ void mma_tile16x64_coord(
    int lane, int j, int& r_in_tile, int& c_in_tile
) {
    int group = lane >> 2;  // 0..7
    int tid   = lane & 3;   // 0..3
    int kk    = j >> 3;     // 0..3 (which of the 4 k16 MMA steps)
    int sub   = j & 7;      // 0..7 (8 bf16 elems = a0,a1,a2,a3)
    int a_idx = sub >> 1;   // 0:a0, 1:a1, 2:a2, 3:a3
    int half  = sub & 1;    // 0:low16, 1:high16
    r_in_tile = group + ((a_idx & 1) ? 8 : 0);
    c_in_tile = (kk << 4) + ((a_idx & 2) ? 8 : 0) + (tid << 1) + half;
}

__device__ __forceinline__ uint32_t get_exp3_code(
    uint32_t e0, uint32_t e1, uint32_t e2, int j
) {
    int bit = j * 3;
    int w = bit >> 5;
    int off = bit & 31;
    if (w == 0) {
        if (off <= 29) return (e0 >> off) & 7u;
        // j == 10: bit 30..31 in e0, bit 0 in e1
        return ((e0 >> 30) | ((e1 & 1u) << 2)) & 7u;
    } else if (w == 1) {
        if (off <= 29) return (e1 >> off) & 7u;
        // j == 21: bit 31 in e1, bit 0..1 in e2
        return ((e1 >> 31) | ((e2 & 3u) << 1)) & 7u;
    } else {
        return (e2 >> off) & 7u;
    }
}

__device__ __forceinline__ void set_exp3_code(
    uint32_t& e0, uint32_t& e1, uint32_t& e2, int j, uint32_t c
) {
    int bit = j * 3;
    int w = bit >> 5;
    int off = bit & 31;
    if (w == 0) {
        if (off <= 29) {
            e0 |= (c << off);
        } else {
            e0 |= ((c & 3u) << 30);
            e1 |= ((c >> 2) & 1u);
        }
    } else if (w == 1) {
        if (off <= 29) {
            e1 |= (c << off);
        } else {
            e1 |= ((c & 1u) << 31);
            e2 |= ((c >> 1) & 3u);
        }
    } else {
        e2 |= (c << off);
    }
}

__device__ __forceinline__ uint32_t rebuild_bf16_from_sm_exp(
    uint32_t sm_byte, uint32_t exp_byte
) {
    return ((sm_byte & 0x80u) << 8) | (exp_byte << 7) | (sm_byte & 0x7Fu);
}

__device__ __forceinline__ uint32_t load_x_pair_u32(
    const uint16_t* __restrict__ X, int M, int K, int m, int k_col
) {
    if (m >= M) return 0u;
    return __ldg(reinterpret_cast<const uint32_t*>(X + (int64_t)m * K + k_col));
}

// ============================================================================
// Shared warp-reduction epilogue for MMA kernels (16 rows x M tokens)
// ============================================================================

template <int WARPS_K, bool OUT_FP32>
__device__ __forceinline__ void mma_epilogue_reduce_store(
    float c0, float c1, float c2, float c3,
    int warp, int lane, int row_base, int M, int N,
    void* __restrict__ Y_raw,
    float smem_out[WARPS_K][16][8],
    const int32_t* __restrict__ exc_off,
    const uint32_t* __restrict__ exc_meta,
    const uint16_t* __restrict__ exc_val,
    const uint16_t* __restrict__ X,
    int K,
    int n_tile
) {
    const int group = lane >> 2;
    const int tid   = lane & 3;
    smem_out[warp][group][tid * 2]         = c0;
    smem_out[warp][group][tid * 2 + 1]     = c1;
    smem_out[warp][group + 8][tid * 2]     = c2;
    smem_out[warp][group + 8][tid * 2 + 1] = c3;
    __syncthreads();

    // Warp 0 reduces all 16 x 8 entries (4 entries per lane).
    if (warp == 0) {
        // Optional rare sparse exception fixup for EXP4 (<0.02% of weights).
        if (exc_off != nullptr) {
            int e0 = exc_off[n_tile];
            int e1 = exc_off[n_tile + 1];
            if (e0 < e1) {
                for (int idx = e0 + lane; idx < e1; idx += 32) {
                    uint32_t meta = exc_meta[idx];
                    int r_in = (int)(meta >> 24);
                    int col  = (int)(meta & 0x00FFFFFFu);
                    uint16_t w_bits = exc_val[idx];
                    float wf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w_bits));
                    for (int m = 0; m < M; ++m) {
                        uint16_t x_bits = __ldg(X + (int64_t)m * K + col);
                        float xf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x_bits));
                        atomicAdd(&smem_out[0][r_in][m], wf * xf);
                    }
                }
                __syncwarp();
            }
        }

        // 128 entries (16 rows x 8 cols): 4 per lane in warp 0.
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
                if constexpr (OUT_FP32) {
                    reinterpret_cast<float*>(Y_raw)[(int64_t)m * N + row_base + r] = s;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y_raw)[(int64_t)m * N + row_base + r] =
                        __float2bfloat16(s);
                }
            }
        }
    }
}

// ============================================================================
// KERNEL A: Uncompressed Exact BF16 MMA Decode (M=1..8, N%16==0, K%64==0)
// Zero extra memory; 100%-coalesced 128B streaming weight loads via tiny
// per-warp SMEM tile [16][72] -> mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32.
// ============================================================================

template <int WARPS_K, bool OUT_FP32>
__global__ void __launch_bounds__(WARPS_K * 32)
sm121_bf16_mma_gemv_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int r_sub = lane >> 3;  // 0..3
    const int c8    = lane & 7;   // 0..7 (8 lanes x 16B = 128B full cache line!)

    // Overlap smem_w and smem_out (reduces SMEM from 22.5 KB to 18.4 KB at WK=8,
    // fitting 5 blocks/SM instead of 4 on GB10). Padded stride 72 (144 B) is
    // 16B-aligned for uint4 stores and 100% bank-conflict-free for 32-bit reads.
    __shared__ alignas(16) union {
        uint16_t w[WARPS_K][16][72];
        float out[WARPS_K][16][8];
    } smem;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int k_tiles = K >> 6;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        // 16 rows x 64 bf16 = 128 uint4s = 4 coalesced 128B loads per lane.
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r = (s << 2) + r_sub;
            uint4 v = ld_cs_u4(W + (int64_t)(row_base + r) * K + k_base + (c8 << 3));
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
            uint32_t b0 = load_x_pair_u32(X, M, K, group, k_base + c0_off);
            uint32_t b1 = load_x_pair_u32(X, M, K, group, k_base + c1_off);
            mma_m16n8k16_bf16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }
    __syncthreads();

    mma_epilogue_reduce_store<WARPS_K, OUT_FP32>(
        c0, c1, c2, c3, warp, lane, row_base, M, N, Y_raw, smem.out,
        nullptr, nullptr, nullptr, X, K, n_tile
    );
}

// ============================================================================
// GPU PACKER: Per-16-row-tile top-P exponent palette builder (P=7 or P=15)
// ============================================================================

template <int P>
__global__ void build_bf16_palettes_kernel(
    const uint16_t* __restrict__ W,
    uint8_t* __restrict__ pal_out,      // [n_tiles, 16] (or [n_tiles, 8] for P=7)
    uint8_t* __restrict__ inv_lut_out,  // [n_tiles, 256]
    int K
) {
    const int n_tile = blockIdx.x;
    const int tid    = threadIdx.x;
    const int row_base = n_tile * 16;

    __shared__ uint32_t hist[256];
    if (tid < 256) hist[tid] = 0u;
    __syncthreads();

    const int total = 16 * K;
    const uint16_t* base = W + (int64_t)row_base * K;
    for (int i = tid; i < total; i += blockDim.x) {
        uint32_t exp = (base[i] >> 7) & 0xFFu;
        atomicAdd(&hist[exp], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint8_t* lut = inv_lut_out + (int64_t)n_tile * 256;
        for (int e = 0; e < 256; ++e) lut[e] = (uint8_t)P;

        constexpr int PAL_STRIDE = (P <= 7) ? 8 : 16;
        uint8_t* pal = pal_out + (int64_t)n_tile * PAL_STRIDE;
        for (int c = 0; c < PAL_STRIDE; ++c) pal[c] = 0u;

        bool used[256];
        for (int e = 0; e < 256; ++e) used[e] = false;

        for (int c = 0; c < P; ++c) {
            uint32_t best_cnt = 0u;
            int best_e = -1;
            for (int e = 0; e < 256; ++e) {
                if (!used[e] && hist[e] > best_cnt) {
                    best_cnt = hist[e];
                    best_e = e;
                }
            }
            if (best_e < 0) break;
            used[best_e] = true;
            pal[c] = (uint8_t)best_e;
            lut[best_e] = (uint8_t)c;
        }
    }
}

template <int P>
__global__ void build_bf16_palettes_per_row_kernel(
    const uint16_t* __restrict__ W,
    uint8_t* __restrict__ pal_out,      // [N, 8] (for P=7) or [N, 16] (for P=15)
    uint8_t* __restrict__ inv_lut_out,  // [N, 256]
    int K
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint32_t hist[256];
    if (tid < 256) hist[tid] = 0u;
    __syncthreads();

    const uint16_t* base = W + (int64_t)row * K;
    for (int i = tid; i < K; i += blockDim.x) {
        uint32_t exp = (base[i] >> 7) & 0xFFu;
        atomicAdd(&hist[exp], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint8_t* lut = inv_lut_out + (int64_t)row * 256;
        for (int e = 0; e < 256; ++e) lut[e] = (uint8_t)P;

        constexpr int PAL_STRIDE = (P <= 7) ? 8 : 16;
        uint8_t* pal = pal_out + (int64_t)row * PAL_STRIDE;
        for (int c = 0; c < PAL_STRIDE; ++c) pal[c] = 0u;

        bool used[256];
        for (int e = 0; e < 256; ++e) used[e] = false;

        for (int c = 0; c < P; ++c) {
            uint32_t best_cnt = 0u;
            int best_e = -1;
            for (int e = 0; e < 256; ++e) {
                if (!used[e] && hist[e] > best_cnt) {
                    best_cnt = hist[e];
                    best_e = e;
                }
            }
            if (best_e < 0) break;
            used[best_e] = true;
            pal[c] = (uint8_t)best_e;
            lut[best_e] = (uint8_t)c;
        }
    }
}

// ============================================================================
// KERNEL B: Lossless BF16_EXP4 (12.0 b/w = 0.75x) Packer, Unpacker & MMA GEMV
// Layout (lane-striped for 100%-coalesced 512B loads):
//   sm   : [n_tiles, k_tiles, 2, 32] uint4  (32 bytes/lane = 1024 B/tile)
//   exp4 : [n_tiles, k_tiles, 32]    uint4  (16 bytes/lane =  512 B/tile)
//   pal  : [n_tiles, 16] uint8_t  (pal[0..14] = top-15 exps, pal[15] = 0)
//   exc_off[n_tiles+1], exc_meta[], exc_val[] (<0.02% rare outliers)
// ============================================================================

__global__ void count_exp4_exc_kernel(
    const uint16_t* __restrict__ W,
    const uint8_t* __restrict__ inv_lut,
    int32_t* __restrict__ counts,
    int K
) {
    const int n_tile = blockIdx.x;
    const int tid    = threadIdx.x;
    const uint8_t* lut = inv_lut + (int64_t)n_tile * 256;
    const uint16_t* base = W + (int64_t)(n_tile * 16) * K;

    __shared__ uint32_t s_cnt;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    uint32_t local = 0u;
    const int total = 16 * K;
    for (int i = tid; i < total; i += blockDim.x) {
        uint32_t exp = (base[i] >> 7) & 0xFFu;
        if (lut[exp] == 15u) local++;
    }
    atomicAdd(&s_cnt, local);
    __syncthreads();
    if (tid == 0) counts[n_tile] = (int32_t)s_cnt;
}

__global__ void pack_bf16_exp4_kernel(
    const uint16_t* __restrict__ W,
    const uint8_t* __restrict__ inv_lut,
    uint4* __restrict__ sm_out,
    uint4* __restrict__ exp4_out,
    const int32_t* __restrict__ exc_off,
    uint32_t* __restrict__ exc_meta,
    uint16_t* __restrict__ exc_val,
    int K
) {
    const int n_tile = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int k_tiles = K >> 6;
    const int row_base = n_tile * 16;
    const uint8_t* lut = inv_lut + (int64_t)n_tile * 256;

    __shared__ uint32_t exc_cursor;
    if (threadIdx.x == 0) exc_cursor = (uint32_t)exc_off[n_tile];
    __syncthreads();

    for (int kt = warp; kt < k_tiles; kt += nwarps) {
        const int k_base = kt << 6;
        alignas(16) uint8_t sm_bytes[32];
        alignas(16) uint8_t e4_bytes[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) e4_bytes[i] = 0u;

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int r_in, c_in;
            mma_tile16x64_coord(lane, j, r_in, c_in);
            int col = k_base + c_in;
            uint16_t b = W[(int64_t)(row_base + r_in) * K + col];
            uint32_t exp = (b >> 7) & 0xFFu;
            uint8_t code = lut[exp];
            if (code == 15u) {
                sm_bytes[j] = 0u;  // main loop contributes exact +0.0f
                uint32_t pos = atomicAdd(&exc_cursor, 1u);
                exc_meta[pos] = ((uint32_t)r_in << 24) | (uint32_t)col;
                exc_val[pos]  = b;
            } else {
                sm_bytes[j] = (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
            }
            if ((j & 1) == 0) {
                e4_bytes[j >> 1] = code;
            } else {
                e4_bytes[j >> 1] |= (uint8_t)(code << 4);
            }
        }

        const int64_t tile_idx = (int64_t)n_tile * k_tiles + kt;
        sm_out[(tile_idx * 2 + 0) * 32 + lane] = *reinterpret_cast<const uint4*>(&sm_bytes[0]);
        sm_out[(tile_idx * 2 + 1) * 32 + lane] = *reinterpret_cast<const uint4*>(&sm_bytes[16]);
        exp4_out[tile_idx * 32 + lane]         = *reinterpret_cast<const uint4*>(&e4_bytes[0]);
    }
}

__global__ void unpack_bf16_exp4_kernel(
    const uint4* __restrict__ sm_in,
    const uint4* __restrict__ exp4_in,
    const uint8_t* __restrict__ pal_in,
    const int32_t* __restrict__ exc_off,
    const uint32_t* __restrict__ exc_meta,
    const uint16_t* __restrict__ exc_val,
    uint16_t* __restrict__ W_out,
    int K
) {
    const int n_tile = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int k_tiles = K >> 6;
    const int row_base = n_tile * 16;
    const uint8_t* pal = pal_in + (int64_t)n_tile * 16;

    for (int kt = warp; kt < k_tiles; kt += nwarps) {
        const int k_base = kt << 6;
        const int64_t tile_idx = (int64_t)n_tile * k_tiles + kt;
        uint4 sm_lo = sm_in[(tile_idx * 2 + 0) * 32 + lane];
        uint4 sm_hi = sm_in[(tile_idx * 2 + 1) * 32 + lane];
        uint4 e4    = exp4_in[tile_idx * 32 + lane];
        const uint32_t sm_w[8] = {
            sm_lo.x, sm_lo.y, sm_lo.z, sm_lo.w,
            sm_hi.x, sm_hi.y, sm_hi.z, sm_hi.w
        };
        const uint32_t e_w[4] = { e4.x, e4.y, e4.z, e4.w };

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t eb = (e_w[j >> 3] >> ((j & 6) << 2)) & 0xFFu;
            uint8_t code = (j & 1) ? (uint8_t)(eb >> 4) : (uint8_t)(eb & 0xFu);
            if (code != 15u) {
                uint32_t sm = (sm_w[j >> 2] >> ((j & 3) << 3)) & 0xFFu;
                uint16_t b = (uint16_t)rebuild_bf16_from_sm_exp(sm, pal[code]);
                int r_in, c_in;
                mma_tile16x64_coord(lane, j, r_in, c_in);
                W_out[(int64_t)(row_base + r_in) * K + k_base + c_in] = b;
            }
        }
    }
    __syncthreads();
    int e0 = exc_off[n_tile];
    int e1 = exc_off[n_tile + 1];
    for (int idx = e0 + threadIdx.x; idx < e1; idx += blockDim.x) {
        uint32_t meta = exc_meta[idx];
        int r_in = (int)(meta >> 24);
        int col  = (int)(meta & 0x00FFFFFFu);
        W_out[(int64_t)(row_base + r_in) * K + col] = exc_val[idx];
    }
}

__device__ __forceinline__ uint32_t decode_bf16x2_exp4(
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
    uint32_t b0 = rebuild_bf16_from_sm_exp(s0, exp0);
    uint32_t b1 = rebuild_bf16_from_sm_exp(s1, exp1);
    return b0 | (b1 << 16);
}

template <int WARPS_K, bool OUT_FP32>
__global__ void __launch_bounds__(WARPS_K * 32)
sm121_bf16_exp4_mma_gemv_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint4* __restrict__ exp4_in,
    const uint4* __restrict__ pal_in,     // [n_tiles] uint4 (16 bytes/tile)
    const int32_t* __restrict__ exc_off,
    const uint32_t* __restrict__ exc_meta,
    const uint16_t* __restrict__ exc_val,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid   = lane & 3;

    // Load 16-byte exponent palette once into 4 u32 regs for single-cycle PRMT.
    const uint4 pal4 = __ldg(pal_in + n_tile);
    const uint32_t p0 = pal4.x, p1 = pal4.y, p2 = pal4.z, p3 = pal4.w;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int k_tiles = K >> 6;
    const int64_t row_tile_base = (int64_t)n_tile * k_tiles;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int64_t tile_idx = row_tile_base + kt;
        const int k_base = kt << 6;

        // 3 coalesced 512B streaming loads = 48 bytes/lane = 1.50 B/weight (0.75x BF16).
        uint4 sm_lo = ld_cs_u4(&sm_in[(tile_idx * 2 + 0) * 32 + lane]);
        uint4 sm_hi = ld_cs_u4(&sm_in[(tile_idx * 2 + 1) * 32 + lane]);
        uint4 e4    = ld_cs_u4(&exp4_in[tile_idx * 32 + lane]);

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

            uint32_t a0 = decode_bf16x2_exp4(sw0 & 0xFFFFu, ew & 0xFFu,         p0, p1, p2, p3);
            uint32_t a1 = decode_bf16x2_exp4(sw0 >> 16,     (ew >> 8)  & 0xFFu, p0, p1, p2, p3);
            uint32_t a2 = decode_bf16x2_exp4(sw1 & 0xFFFFu, (ew >> 16) & 0xFFu, p0, p1, p2, p3);
            uint32_t a3 = decode_bf16x2_exp4(sw1 >> 16,     (ew >> 24) & 0xFFu, p0, p1, p2, p3);

            int c0_off = k_base + (kk << 4) + (tid << 1);
            uint32_t b0 = load_x_pair_u32(X, M, K, group, c0_off);
            uint32_t b1 = load_x_pair_u32(X, M, K, group, c0_off + 8);
            mma_m16n8k16_bf16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
    }

    __shared__ float smem_out[WARPS_K][16][8];
    mma_epilogue_reduce_store<WARPS_K, OUT_FP32>(
        c0, c1, c2, c3, warp, lane, row_base, M, N, Y_raw, smem_out,
        exc_off, exc_meta, exc_val, X, K, n_tile
    );
}

// ============================================================================
// KERNEL C: Lossless BF16_EXP3 (~11.2 b/w = ~0.70x) Packer, Unpacker & MMA GEMV
// Layout:
//   sm           : [n_tiles, k_tiles, 2, 32] uint4     (32 B/lane)
//   exp3         : [n_tiles, k_tiles, 3, 32] uint32_t  (12 B/lane, 32x3b=96b)
//   pal          : [N] uint2                           (per-row 7-byte palette!)
//   esc_warp_off : [n_tiles * WARPS_K] int32_t         (per-warp escape cursor)
//   esc_exp      : [total_esc] uint8_t                 (1B/escape, ballot order)
// ============================================================================

template <int WARPS_K>
__global__ void count_exp3_esc_kernel(
    const uint16_t* __restrict__ W,
    const uint8_t* __restrict__ inv_lut,  // [N, 256] per-row LUT
    int32_t* __restrict__ warp_counts,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int k_tiles  = K >> 6;
    const int row_base = n_tile * 16;

    uint32_t cnt = 0u;
    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int r_in, c_in;
            mma_tile16x64_coord(lane, j, r_in, c_in);
            int r_abs = row_base + r_in;
            uint16_t b = W[(int64_t)r_abs * K + k_base + c_in];
            uint8_t code = inv_lut[(int64_t)r_abs * 256 + ((b >> 7) & 0xFFu)];
            uint32_t m = __ballot_sync(0xffffffffu, code == 7u);
            cnt += (uint32_t)__popc(m);
        }
    }
    if (lane == 0) {
        warp_counts[(int64_t)n_tile * WARPS_K + warp] = (int32_t)cnt;
    }
}

template <int WARPS_K>
__global__ void pack_bf16_exp3_kernel(
    const uint16_t* __restrict__ W,
    const uint8_t* __restrict__ inv_lut,  // [N, 256] per-row LUT
    uint4* __restrict__ sm_out,
    uint32_t* __restrict__ exp3_out,
    const int32_t* __restrict__ esc_warp_off,
    uint8_t* __restrict__ esc_exp_out,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int k_tiles  = K >> 6;
    const int row_base = n_tile * 16;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    uint32_t ep = (uint32_t)esc_warp_off[(int64_t)n_tile * WARPS_K + warp];

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        alignas(16) uint8_t sm_bytes[32];
        uint32_t e0 = 0u, e1 = 0u, e2 = 0u;

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int r_in, c_in;
            mma_tile16x64_coord(lane, j, r_in, c_in);
            int r_abs = row_base + r_in;
            uint16_t b = W[(int64_t)r_abs * K + k_base + c_in];
            uint8_t exp_raw = (uint8_t)((b >> 7) & 0xFFu);
            uint8_t code = inv_lut[(int64_t)r_abs * 256 + exp_raw];
            sm_bytes[j] = (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
            set_exp3_code(e0, e1, e2, j, (uint32_t)code);
            uint32_t m = __ballot_sync(0xffffffffu, code == 7u);
            if (m) {
                if (code == 7u) {
                    esc_exp_out[ep + (uint32_t)__popc(m & lane_lt_mask)] = exp_raw;
                }
                ep += (uint32_t)__popc(m);
            }
        }

        const int64_t tile_idx = (int64_t)n_tile * k_tiles + kt;
        sm_out[(tile_idx * 2 + 0) * 32 + lane]   = *reinterpret_cast<const uint4*>(&sm_bytes[0]);
        sm_out[(tile_idx * 2 + 1) * 32 + lane]   = *reinterpret_cast<const uint4*>(&sm_bytes[16]);
        exp3_out[(tile_idx * 3 + 0) * 32 + lane] = e0;
        exp3_out[(tile_idx * 3 + 1) * 32 + lane] = e1;
        exp3_out[(tile_idx * 3 + 2) * 32 + lane] = e2;
    }
}

template <int WARPS_K>
__global__ void unpack_bf16_exp3_kernel(
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,     // [N] uint2 per-row palette
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    uint16_t* __restrict__ W_out,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int group    = lane >> 2;
    const int k_tiles  = K >> 6;
    const int row_base = n_tile * 16;
    const uint2 pal_lo = pal_in[row_base + group];
    const uint2 pal_hi = pal_in[row_base + group + 8];
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const uint8_t* esc_ptr = esc_exp_in + esc_warp_off[(int64_t)n_tile * WARPS_K + warp];

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        const int64_t tile_idx = (int64_t)n_tile * k_tiles + kt;
        uint4 sm_lo = sm_in[(tile_idx * 2 + 0) * 32 + lane];
        uint4 sm_hi = sm_in[(tile_idx * 2 + 1) * 32 + lane];
        uint32_t e0 = exp3_in[(tile_idx * 3 + 0) * 32 + lane];
        uint32_t e1 = exp3_in[(tile_idx * 3 + 1) * 32 + lane];
        uint32_t e2 = exp3_in[(tile_idx * 3 + 2) * 32 + lane];
        const uint32_t sm_w[8] = {
            sm_lo.x, sm_lo.y, sm_lo.z, sm_lo.w,
            sm_hi.x, sm_hi.y, sm_hi.z, sm_hi.w
        };

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t c = get_exp3_code(e0, e1, e2, j);
            const uint2 p = ((j >> 1) & 1) ? pal_hi : pal_lo;
            uint32_t exp = __byte_perm(p.x, p.y, c) & 0xFFu;
            uint32_t m = __ballot_sync(0xffffffffu, c == 7u);
            if (m) {
                if (c == 7u) {
                    exp = (uint32_t)__ldg(esc_ptr + __popc(m & lane_lt_mask));
                }
                esc_ptr += __popc(m);
            }
            uint32_t sm = (sm_w[j >> 2] >> ((j & 3) << 3)) & 0xFFu;
            int r_in, c_in;
            mma_tile16x64_coord(lane, j, r_in, c_in);
            W_out[(int64_t)(row_base + r_in) * K + k_base + c_in] =
                (uint16_t)rebuild_bf16_from_sm_exp(sm, exp);
        }
    }
}

__device__ __forceinline__ uint32_t decode_1_bf16_exp3(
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
            // Read-only L1-cached load (__ldg): hits L1 on 127/128 consecutive
            // escape bytes (~4 cyc) instead of bypassing L1 on every byte with
            // __ldcs (+10-14 us cold-DRAM regression on shared.w1/w2 & dsa.qkv).
            exp = (uint32_t)__ldg(esc_ptr + __popc(m & lane_lt_mask));
        }
        esc_ptr += __popc(m);
    }
    return rebuild_bf16_from_sm_exp(sm_byte, exp);
}

template <int WARPS_K>
__device__ __forceinline__ void exp3_warp_kloop(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,     // [N] uint2 per-row palette
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    int M,
    int K,
    int n_tile,
    int warp,
    int lane,
    float& c0, float& c1, float& c2, float& c3
) {
    const int row_base = n_tile * 16;
    const int group    = lane >> 2;
    const int tid      = lane & 3;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    // Each MMA lane only ever decodes two rows: row_base+group (a0,a2) and
    // row_base+group+8 (a1,a3). Per-row palettes cut dense/shared w1 escapes
    // from ~18% to ~2.4% with zero extra K-loop instructions.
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

        // 2x16B (SM) + 3x4B (EXP3) = 44 bytes/lane (+ ~0.8B esc) = ~1.40 B/w (~0.70x BF16).
        uint4 sm_lo = ld_cs_u4(&sm_in[(tile_idx * 2 + 0) * 32 + lane]);
        uint4 sm_hi = ld_cs_u4(&sm_in[(tile_idx * 2 + 1) * 32 + lane]);
        uint32_t e0 = ld_cs_u32(&exp3_in[(tile_idx * 3 + 0) * 32 + lane]);
        uint32_t e1 = ld_cs_u32(&exp3_in[(tile_idx * 3 + 1) * 32 + lane]);
        uint32_t e2 = ld_cs_u32(&exp3_in[(tile_idx * 3 + 2) * 32 + lane]);

        const uint32_t sm_w[8] = {
            sm_lo.x, sm_lo.y, sm_lo.z, sm_lo.w,
            sm_hi.x, sm_hi.y, sm_hi.z, sm_hi.w
        };

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int j0 = kk << 3;
            uint32_t sw0 = sm_w[kk * 2 + 0];
            uint32_t sw1 = sm_w[kk * 2 + 1];

            uint32_t b_0 = decode_1_bf16_exp3(sw0 & 0xFFu,         get_exp3_code(e0, e1, e2, j0 + 0), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t b_1 = decode_1_bf16_exp3((sw0 >> 8) & 0xFFu,  get_exp3_code(e0, e1, e2, j0 + 1), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t a0  = b_0 | (b_1 << 16);

            uint32_t b_2 = decode_1_bf16_exp3((sw0 >> 16) & 0xFFu, get_exp3_code(e0, e1, e2, j0 + 2), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t b_3 = decode_1_bf16_exp3((sw0 >> 24) & 0xFFu, get_exp3_code(e0, e1, e2, j0 + 3), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t a1  = b_2 | (b_3 << 16);

            uint32_t b_4 = decode_1_bf16_exp3(sw1 & 0xFFu,         get_exp3_code(e0, e1, e2, j0 + 4), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t b_5 = decode_1_bf16_exp3((sw1 >> 8) & 0xFFu,  get_exp3_code(e0, e1, e2, j0 + 5), p0_lo, p1_lo, esc_ptr, lane_lt_mask);
            uint32_t a2  = b_4 | (b_5 << 16);

            uint32_t b_6 = decode_1_bf16_exp3((sw1 >> 16) & 0xFFu, get_exp3_code(e0, e1, e2, j0 + 6), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t b_7 = decode_1_bf16_exp3((sw1 >> 24) & 0xFFu, get_exp3_code(e0, e1, e2, j0 + 7), p0_hi, p1_hi, esc_ptr, lane_lt_mask);
            uint32_t a3  = b_6 | (b_7 << 16);

            int c0_off = k_base + (kk << 4) + (tid << 1);
            uint32_t b0 = load_x_pair_u32(X, M, K, group, c0_off);
            uint32_t b1 = load_x_pair_u32(X, M, K, group, c0_off + 8);
            mma_m16n8k16_bf16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
    }
}

template <bool OUT_FP32>
__device__ __forceinline__ void mma_epilogue_wk1_direct_store(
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
    if constexpr (OUT_FP32) {
        float* Y = reinterpret_cast<float*>(Y_raw);
        if (r0 < N) {
            if (m0 < M) Y[(int64_t)m0 * N + r0] = c0;
            if (m1 < M) Y[(int64_t)m1 * N + r0] = c1;
        }
        if (r1 < N) {
            if (m0 < M) Y[(int64_t)m0 * N + r1] = c2;
            if (m1 < M) Y[(int64_t)m1 * N + r1] = c3;
        }
    } else {
        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if (r0 < N) {
            if (m0 < M) Y[(int64_t)m0 * N + r0] = __float2bfloat16(c0);
            if (m1 < M) Y[(int64_t)m1 * N + r0] = __float2bfloat16(c1);
        }
        if (r1 < N) {
            if (m0 < M) Y[(int64_t)m0 * N + r1] = __float2bfloat16(c2);
            if (m1 < M) Y[(int64_t)m1 * N + r1] = __float2bfloat16(c3);
        }
    }
}

// Zero-SMEM, zero-barrier single-warp EXP3 kernel for small K (K <= 384,
// e.g. TP8 gdp.o_proj K=320 and moe.up_proj K=192): eliminates warp imbalance.
template <bool OUT_FP32>
__global__ void __launch_bounds__(32)
sm121_bf16_exp3_mma_gemv_wk1_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int lane = threadIdx.x;

    float c0, c1, c2, c3;
    exp3_warp_kloop<1>(
        X, sm_in, exp3_in, pal_in, esc_warp_off, esc_exp_in,
        M, K, n_tile, 0, lane, c0, c1, c2, c3
    );
    mma_epilogue_wk1_direct_store<OUT_FP32>(
        c0, c1, c2, c3, lane, row_base, M, N, Y_raw
    );
}

template <int WARPS_K, bool OUT_FP32>
__global__ void __launch_bounds__(WARPS_K * 32)
sm121_bf16_exp3_mma_gemv_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,     // [N] uint2 per-row palette
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float c0, c1, c2, c3;
    exp3_warp_kloop<WARPS_K>(
        X, sm_in, exp3_in, pal_in, esc_warp_off, esc_exp_in,
        M, K, n_tile, warp, lane, c0, c1, c2, c3
    );

    __shared__ float smem_out[WARPS_K][16][8];
    mma_epilogue_reduce_store<WARPS_K, OUT_FP32>(
        c0, c1, c2, c3, warp, lane, row_base, M, N, Y_raw, smem_out,
        nullptr, nullptr, nullptr, X, K, n_tile
    );
}

// Deterministic 1-warp/CTA split-K EXP3 kernel for wave-tail shapes (e.g.
// shared.w1 N=896, K=5632 -> grid=(56, 8)=448 CTAs across 48 SMs instead of
// 56 CTAs = 48+8 2-wave cliff). Reuses the exact packed layout and esc_warp_off
// with zero SMEM, zero __syncthreads(), and bit-identical reduction order.
template <int WARPS_K>
__global__ void __launch_bounds__(32)
sm121_bf16_exp3_mma_splitk_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint32_t* __restrict__ exp3_in,
    const uint2* __restrict__ pal_in,
    const int32_t* __restrict__ esc_warp_off,
    const uint8_t* __restrict__ esc_exp_in,
    float* __restrict__ partial_out,      // [n_tiles, WARPS_K, 16, 8]
    int M,
    int N,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = blockIdx.y;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int lane = threadIdx.x;

    float c0, c1, c2, c3;
    exp3_warp_kloop<WARPS_K>(
        X, sm_in, exp3_in, pal_in, esc_warp_off, esc_exp_in,
        M, K, n_tile, warp, lane, c0, c1, c2, c3
    );

    const int group = lane >> 2;
    const int tid   = lane & 3;
    const int64_t slot_base = (int64_t)(n_tile * WARPS_K + warp) * 128;
    partial_out[slot_base + group * 8 + tid * 2]           = c0;
    partial_out[slot_base + group * 8 + tid * 2 + 1]       = c1;
    partial_out[slot_base + (group + 8) * 8 + tid * 2]     = c2;
    partial_out[slot_base + (group + 8) * 8 + tid * 2 + 1] = c3;
}

template <int WARPS_K, bool OUT_FP32>
__global__ void __launch_bounds__(128)
sm121_bf16_exp3_splitk_reduce_kernel(
    const float* __restrict__ partial_in, // [n_tiles, WARPS_K, 16, 8]
    void* __restrict__ Y_raw,
    int M,
    int N
) {
    const int n_tile = blockIdx.x;
    const int flat   = threadIdx.x;  // 0..127 -> (r in 0..15, m in 0..7)
    const int r      = flat >> 3;
    const int m      = flat & 7;
    const int row    = n_tile * 16 + r;
    if (m >= M || row >= N) return;

    const int64_t base = (int64_t)n_tile * WARPS_K * 128 + flat;
    float s = partial_in[base];
    #pragma unroll
    for (int w = 1; w < WARPS_K; ++w) {
        s += partial_in[base + (int64_t)w * 128];
    }
    if constexpr (OUT_FP32) {
        reinterpret_cast<float*>(Y_raw)[(int64_t)m * N + row] = s;
    } else {
        reinterpret_cast<__nv_bfloat16*>(Y_raw)[(int64_t)m * N + row] =
            __float2bfloat16(s);
    }
}

// ============================================================================
// C entrypoints for ctypes
// ============================================================================

static inline int pick_warps_k(int K) {
    // Keep occupancy >= 14.7 warps/SM on 352-tile shapes (e.g. K=320 gdp.o_proj
    // and K=896 shared.w2 use WK=2; WK=1 only for K=64 single-tile shapes).
    if (K >= 5120) return 8;
    if (K >= 1024) return 4;
    if (K >= 128)  return 2;
    return 1;
}

extern "C" int sm121_bf16_packed_warps_k(int K) {
    return pick_warps_k(K);
}

extern "C" int sm121_launch_bf16_mma_gemv(
    int M, int N, int K, int out_fp32,
    uint64_t x_ptr, uint64_t w_ptr, uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* W = reinterpret_cast<const uint16_t*>(w_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    if (out_fp32) {
        if (wk == 8)      sm121_bf16_mma_gemv_kernel<8, true><<<grid, 256, 0, s>>>(X, W, Y, M, N, K);
        else if (wk == 4) sm121_bf16_mma_gemv_kernel<4, true><<<grid, 128, 0, s>>>(X, W, Y, M, N, K);
        else if (wk == 2) sm121_bf16_mma_gemv_kernel<2, true><<<grid,  64, 0, s>>>(X, W, Y, M, N, K);
        else              sm121_bf16_mma_gemv_kernel<1, true><<<grid,  32, 0, s>>>(X, W, Y, M, N, K);
    } else {
        if (wk == 8)      sm121_bf16_mma_gemv_kernel<8, false><<<grid, 256, 0, s>>>(X, W, Y, M, N, K);
        else if (wk == 4) sm121_bf16_mma_gemv_kernel<4, false><<<grid, 128, 0, s>>>(X, W, Y, M, N, K);
        else if (wk == 2) sm121_bf16_mma_gemv_kernel<2, false><<<grid,  64, 0, s>>>(X, W, Y, M, N, K);
        else              sm121_bf16_mma_gemv_kernel<1, false><<<grid,  32, 0, s>>>(X, W, Y, M, N, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_build_bf16_palettes(
    int N, int K, int p_entries,
    uint64_t w_ptr, uint64_t pal_ptr, uint64_t inv_lut_ptr, uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* W = reinterpret_cast<const uint16_t*>(w_ptr);
    auto* pal = reinterpret_cast<uint8_t*>(pal_ptr);
    auto* lut = reinterpret_cast<uint8_t*>(inv_lut_ptr);
    int n_tiles = N >> 4;
    if (p_entries == 15) {
        build_bf16_palettes_kernel<15><<<n_tiles, 256, 0, s>>>(W, pal, lut, K);
    } else if (p_entries == 7) {
        build_bf16_palettes_per_row_kernel<7><<<N, 256, 0, s>>>(W, pal, lut, K);
    } else {
        return -1;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_count_bf16_exp4_exc(
    int N, int K, uint64_t w_ptr, uint64_t inv_lut_ptr, uint64_t counts_ptr, uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    count_exp4_exc_kernel<<<N >> 4, 256, 0, s>>>(
        reinterpret_cast<const uint16_t*>(w_ptr),
        reinterpret_cast<const uint8_t*>(inv_lut_ptr),
        reinterpret_cast<int32_t*>(counts_ptr),
        K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_pack_bf16_exp4(
    int N, int K,
    uint64_t w_ptr, uint64_t inv_lut_ptr,
    uint64_t sm_ptr, uint64_t exp4_ptr,
    uint64_t exc_off_ptr, uint64_t exc_meta_ptr, uint64_t exc_val_ptr,
    uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int wk = pick_warps_k(K);
    pack_bf16_exp4_kernel<<<N >> 4, wk * 32, 0, s>>>(
        reinterpret_cast<const uint16_t*>(w_ptr),
        reinterpret_cast<const uint8_t*>(inv_lut_ptr),
        reinterpret_cast<uint4*>(sm_ptr),
        reinterpret_cast<uint4*>(exp4_ptr),
        reinterpret_cast<const int32_t*>(exc_off_ptr),
        reinterpret_cast<uint32_t*>(exc_meta_ptr),
        reinterpret_cast<uint16_t*>(exc_val_ptr),
        K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_unpack_bf16_exp4(
    int N, int K,
    uint64_t sm_ptr, uint64_t exp4_ptr, uint64_t pal_ptr,
    uint64_t exc_off_ptr, uint64_t exc_meta_ptr, uint64_t exc_val_ptr,
    uint64_t w_out_ptr, uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int wk = pick_warps_k(K);
    unpack_bf16_exp4_kernel<<<N >> 4, wk * 32, 0, s>>>(
        reinterpret_cast<const uint4*>(sm_ptr),
        reinterpret_cast<const uint4*>(exp4_ptr),
        reinterpret_cast<const uint8_t*>(pal_ptr),
        reinterpret_cast<const int32_t*>(exc_off_ptr),
        reinterpret_cast<const uint32_t*>(exc_meta_ptr),
        reinterpret_cast<const uint16_t*>(exc_val_ptr),
        reinterpret_cast<uint16_t*>(w_out_ptr),
        K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_launch_bf16_exp4_gemv(
    int M, int N, int K, int out_fp32,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t exp4_ptr, uint64_t pal_ptr,
    uint64_t exc_off_ptr, uint64_t exc_meta_ptr, uint64_t exc_val_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* e4 = reinterpret_cast<const uint4*>(exp4_ptr);
    const auto* pal = reinterpret_cast<const uint4*>(pal_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(exc_off_ptr);
    const auto* emeta = reinterpret_cast<const uint32_t*>(exc_meta_ptr);
    const auto* eval = reinterpret_cast<const uint16_t*>(exc_val_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    if (out_fp32) {
        if (wk == 8)      sm121_bf16_exp4_mma_gemv_kernel<8, true><<<grid, 256, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
        else if (wk == 4) sm121_bf16_exp4_mma_gemv_kernel<4, true><<<grid, 128, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
        else if (wk == 2) sm121_bf16_exp4_mma_gemv_kernel<2, true><<<grid,  64, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
        else              sm121_bf16_exp4_mma_gemv_kernel<1, true><<<grid,  32, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
    } else {
        if (wk == 8)      sm121_bf16_exp4_mma_gemv_kernel<8, false><<<grid, 256, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
        else if (wk == 4) sm121_bf16_exp4_mma_gemv_kernel<4, false><<<grid, 128, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
        else if (wk == 2) sm121_bf16_exp4_mma_gemv_kernel<2, false><<<grid,  64, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
        else              sm121_bf16_exp4_mma_gemv_kernel<1, false><<<grid,  32, 0, s>>>(X, sm, e4, pal, eoff, emeta, eval, Y, M, N, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_count_bf16_exp3_esc(
    int N, int K, uint64_t w_ptr, uint64_t inv_lut_ptr, uint64_t counts_ptr, uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    const auto* W = reinterpret_cast<const uint16_t*>(w_ptr);
    const auto* lut = reinterpret_cast<const uint8_t*>(inv_lut_ptr);
    auto* cnt = reinterpret_cast<int32_t*>(counts_ptr);
    if (wk == 8)      count_exp3_esc_kernel<8><<<grid, 256, 0, s>>>(W, lut, cnt, K);
    else if (wk == 4) count_exp3_esc_kernel<4><<<grid, 128, 0, s>>>(W, lut, cnt, K);
    else if (wk == 2) count_exp3_esc_kernel<2><<<grid,  64, 0, s>>>(W, lut, cnt, K);
    else              count_exp3_esc_kernel<1><<<grid,  32, 0, s>>>(W, lut, cnt, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_pack_bf16_exp3(
    int N, int K,
    uint64_t w_ptr, uint64_t inv_lut_ptr,
    uint64_t sm_ptr, uint64_t exp3_ptr,
    uint64_t esc_off_ptr, uint64_t esc_exp_ptr,
    uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    const auto* W = reinterpret_cast<const uint16_t*>(w_ptr);
    const auto* lut = reinterpret_cast<const uint8_t*>(inv_lut_ptr);
    auto* sm = reinterpret_cast<uint4*>(sm_ptr);
    auto* e3 = reinterpret_cast<uint32_t*>(exp3_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(esc_off_ptr);
    auto* eexp = reinterpret_cast<uint8_t*>(esc_exp_ptr);
    if (wk == 8)      pack_bf16_exp3_kernel<8><<<grid, 256, 0, s>>>(W, lut, sm, e3, eoff, eexp, K);
    else if (wk == 4) pack_bf16_exp3_kernel<4><<<grid, 128, 0, s>>>(W, lut, sm, e3, eoff, eexp, K);
    else if (wk == 2) pack_bf16_exp3_kernel<2><<<grid,  64, 0, s>>>(W, lut, sm, e3, eoff, eexp, K);
    else              pack_bf16_exp3_kernel<1><<<grid,  32, 0, s>>>(W, lut, sm, e3, eoff, eexp, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_unpack_bf16_exp3(
    int N, int K,
    uint64_t sm_ptr, uint64_t exp3_ptr, uint64_t pal_ptr,
    uint64_t esc_off_ptr, uint64_t esc_exp_ptr,
    uint64_t w_out_ptr, uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* e3 = reinterpret_cast<const uint32_t*>(exp3_ptr);
    const auto* pal = reinterpret_cast<const uint2*>(pal_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(esc_off_ptr);
    const auto* eexp = reinterpret_cast<const uint8_t*>(esc_exp_ptr);
    auto* wout = reinterpret_cast<uint16_t*>(w_out_ptr);
    if (wk == 8)      unpack_bf16_exp3_kernel<8><<<grid, 256, 0, s>>>(sm, e3, pal, eoff, eexp, wout, K);
    else if (wk == 4) unpack_bf16_exp3_kernel<4><<<grid, 128, 0, s>>>(sm, e3, pal, eoff, eexp, wout, K);
    else if (wk == 2) unpack_bf16_exp3_kernel<2><<<grid,  64, 0, s>>>(sm, e3, pal, eoff, eexp, wout, K);
    else              unpack_bf16_exp3_kernel<1><<<grid,  32, 0, s>>>(sm, e3, pal, eoff, eexp, wout, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_launch_bf16_exp3_gemv(
    int M, int N, int K, int out_fp32,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t exp3_ptr, uint64_t pal_ptr,
    uint64_t esc_off_ptr, uint64_t esc_exp_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* e3 = reinterpret_cast<const uint32_t*>(exp3_ptr);
    const auto* pal = reinterpret_cast<const uint2*>(pal_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(esc_off_ptr);
    const auto* eexp = reinterpret_cast<const uint8_t*>(esc_exp_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    if (out_fp32) {
        if (wk == 8)      sm121_bf16_exp3_mma_gemv_kernel<8, true><<<grid, 256, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
        else if (wk == 4) sm121_bf16_exp3_mma_gemv_kernel<4, true><<<grid, 128, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
        else if (wk == 2) sm121_bf16_exp3_mma_gemv_kernel<2, true><<<grid,  64, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
        else              sm121_bf16_exp3_mma_gemv_wk1_kernel<true><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
    } else {
        if (wk == 8)      sm121_bf16_exp3_mma_gemv_kernel<8, false><<<grid, 256, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
        else if (wk == 4) sm121_bf16_exp3_mma_gemv_kernel<4, false><<<grid, 128, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
        else if (wk == 2) sm121_bf16_exp3_mma_gemv_kernel<2, false><<<grid,  64, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
        else              sm121_bf16_exp3_mma_gemv_wk1_kernel<false><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, Y, M, N, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_launch_bf16_exp3_gemv_splitk(
    int M, int N, int K, int out_fp32,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t exp3_ptr, uint64_t pal_ptr,
    uint64_t esc_off_ptr, uint64_t esc_exp_ptr,
    uint64_t partial_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) {
        return -1;
    }
    int wk = pick_warps_k(K);
    if (wk <= 1) {
        return sm121_launch_bf16_exp3_gemv(
            M, N, K, out_fp32, x_ptr, sm_ptr, exp3_ptr, pal_ptr,
            esc_off_ptr, esc_exp_ptr, y_ptr, stream_raw
        );
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* e3 = reinterpret_cast<const uint32_t*>(exp3_ptr);
    const auto* pal = reinterpret_cast<const uint2*>(pal_ptr);
    const auto* eoff = reinterpret_cast<const int32_t*>(esc_off_ptr);
    const auto* eexp = reinterpret_cast<const uint8_t*>(esc_exp_ptr);
    auto* partial = reinterpret_cast<float*>(partial_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int n_tiles = N >> 4;
    dim3 grid(n_tiles, wk);
    if (wk == 8) {
        sm121_bf16_exp3_mma_splitk_kernel<8><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K);
        if (out_fp32) sm121_bf16_exp3_splitk_reduce_kernel<8, true><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
        else          sm121_bf16_exp3_splitk_reduce_kernel<8, false><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
    } else if (wk == 4) {
        sm121_bf16_exp3_mma_splitk_kernel<4><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K);
        if (out_fp32) sm121_bf16_exp3_splitk_reduce_kernel<4, true><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
        else          sm121_bf16_exp3_splitk_reduce_kernel<4, false><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
    } else {
        sm121_bf16_exp3_mma_splitk_kernel<2><<<grid, 32, 0, s>>>(X, sm, e3, pal, eoff, eexp, partial, M, N, K);
        if (out_fp32) sm121_bf16_exp3_splitk_reduce_kernel<2, true><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
        else          sm121_bf16_exp3_splitk_reduce_kernel<2, false><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}


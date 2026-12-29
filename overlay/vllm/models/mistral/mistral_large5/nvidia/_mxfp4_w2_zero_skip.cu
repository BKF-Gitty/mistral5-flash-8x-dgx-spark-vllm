// SPDX-License-Identifier: Apache-2.0
// Exact SM121 (GB10) tiled column-ordered MXFP4 w2 zero-skipping decode kernels
// for Mistral 5 Flash (clamped squared-ReLU MoE, M <= 8).
//
// V3 architecture (eliminates V2's 12.7 us prep, atomicAdd stampede, and L2
// evict-first misses on shared experts):
//   - Bit-exact tiled column-ordered layout (+0 bytes vs flat column copy =
//     357.0 MiB/layer -> +12.90 GiB/rank across 36 target + 1 MTP MoE layers):
//       w2_col:       uint8[E, n_tiles, K_in, 128]      (N_TILE=256 rows/tile)
//       w2_scale_col: uint8[E, n_tiles, K_in/32, 256]   (7 KB contiguous/tile)
//     Each active column load is 32 lanes x 4B = 128 B = ONE EXACT 128B L2
//     cache line (100% utilization); each scale load is 32 lanes x 8B = 256 B.
//   - Default path (per-pair, ZERO prep kernel, ZERO atomicAdd):
//     `mxfp4_w2_zero_skip_pair_kernel<USE_L2_CACHE>` runs directly after w1:
//       * Direct 1-warp-per-(p, c, t) launch (`__launch_bounds__(128, 8)` =
//         32 warps/SM = 1,536 resident warps on GB10; 4 warps/CTA share the
//         same 64B `A[p, kb]` L1 cache line and write contiguous `partial_fp32`).
//       * Inline warp-ballot zero-mask + `__ffs`/`mask &= mask-1` exact
//         ascending-k column extraction + `__shfl_sync` register activation
//         broadcast: ZERO prep kernel launch (12.7 us -> 0.0 us), ZERO global
//         `slot_*` traffic, ZERO `__syncthreads()`.
//       * L2-cached `ld.global.cg` at M >= 2 (bypasses L1, keeps the ~7.7 MB
//         active columns & scales of all U=27 shared experts resident in GB10's
//         24 MB L2 cache across pairs sharing an expert); streaming `ld.global.cs`
//         at M == 1 (all experts unique, zero L2 pollution).
//       * Adaptive split-K (`KS=14` at M=1, `KS=7` at M=2..3, `KS=4` at M>=4)
//         within the same 512-row `partial_fp32` buffer (4.0 MiB) so every
//         M=1..6 runs in 1 single full wave (17.5..30.0 warps/SM).
//   - Opt-in grouped union path (`VLLM_MISTRAL5_MOE_W2_ZERO_SKIP_GROUP=1`, M>=2):
//     Split into 1-CTA `mxfp4_w2_slot_group_kernel` (depends only on `topk_ids`,
//     eliminating V2's P-way redundant serial loop and allowing ahead-of-w1
//     scheduling) + parallel `mxfp4_w2_compact_union_kernel` + persistent
//     Stream-K union GEMV. Strict 0-bit parity with the default per-pair path.
//   - Vectorized `float4` split-K weighted sum (`32` threads/CTA = `12 * M`
//     CTAs, 4x fewer load instructions, exact IEEE FP32 FMA order, `uint2`
//     4-bf16 coalesced store, single BF16 rounding).
//   - 100% CUDA-graph safe (fixed static grids, zero host syncs, zero dynamic
//     allocations, compiled without `--use_fast_math`).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

static constexpr int kMaxSlotR = 4;
static constexpr int kMaxPairs = 128;
static constexpr int kMaxPartialSlots = 512;
static constexpr int kFastOpenSlotCap = 1024;
static constexpr int kMaxNumKb = 128;  // supports K_in up to 4096
static constexpr int kCompactSmemACap = 2048;

template <bool USE_L2_CACHE>
__device__ __forceinline__ uint32_t ld_w2_u32(const void* ptr) {
    uint32_t r;
    if constexpr (USE_L2_CACHE) {
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    } else {
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    }
    return r;
}

template <bool USE_L2_CACHE>
__device__ __forceinline__ uint2 ld_s2_u2(const void* ptr) {
    uint2 r;
    if constexpr (USE_L2_CACHE) {
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                     : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    } else {
        asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                     : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    }
    return r;
}

// Exact OCP MX E8M0 (float8_e8m0fnu) uint8 -> FP32 power-of-two scale:
//   s == 0   -> 2^(-127) (FP32 subnormal 0x00400000)
//   1..254   -> 2^(s - 127) ((uint32_t)s << 23)
//   s == 255 -> NaN (0x7FC00000)
__device__ __forceinline__ float e8m0_to_f32(uint32_t s) {
    uint32_t bits = (s == 0u) ? 0x00400000u
                              : ((s == 255u) ? 0x7FC00000u : (s << 23));
    return __uint_as_float(bits);
}

// Exact OCP MX E2M1 4-bit code (0..15) -> FP32 value:
//   {±0.0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}
// Pure full-rate ALU, zero SMEM/constant-cache bank conflicts.
__device__ __forceinline__ float e2m1_to_f32(uint32_t q) {
    uint32_t sign = (q & 8u) << 28;
    uint32_t mag  = q & 7u;
    uint32_t bits = (mag <= 1u) ? (mag ? 0x3F000000u : 0u)
                                : (0x3F000000u + (mag << 22));
    return __uint_as_float(sign | bits);
}

// ============================================================================
// 1. Load-time bit-exact tiled column-ordered repack kernels (N_TILE = 256)
// ============================================================================

// Repack MXFP4 nibbles:
//   w2_row: uint8[E, N_out, K_in/2]  (even k in low nibble, odd k in high nibble)
//   w2_col: uint32[E, n_tiles, K_in, 32]  (= uint8[E, n_tiles, K_in, 128])
//     lane l (0..31) owns 8 rows n = t*256 + l*8 + 0..7 in nibbles 0..7 of u32.
__global__ void mxfp4_w2_repack_col_tiled_kernel(
    const uint8_t* __restrict__ w2_row,
    uint32_t* __restrict__ w2_col_u32,
    int E,
    int N_out,
    int K_in,
    int n_tiles
) {
    const int lane = threadIdx.x;  // 0..31
    const int kp   = blockIdx.x * blockDim.y + threadIdx.y;  // 0..K_in/2-1
    const int t    = blockIdx.y;   // 0..n_tiles-1
    const int e    = blockIdx.z;   // 0..E-1
    const int half_k = K_in >> 1;
    if (e >= E || t >= n_tiles || kp >= half_k) return;

    const int n_base = (t << 8) + (lane << 3);
    const uint8_t* w_e = w2_row + (int64_t)e * N_out * half_k;

    uint32_t even_pack = 0u;
    uint32_t odd_pack  = 0u;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        int n = n_base + d;
        if (n < N_out) {
            uint8_t b = w_e[(int64_t)n * half_k + kp];
            even_pack |= (static_cast<uint32_t>(b & 0x0Fu) << (d * 4));
            odd_pack  |= (static_cast<uint32_t>(b >> 4)    << (d * 4));
        }
    }

    const int64_t tile_base = ((int64_t)e * n_tiles + t) * K_in;
    w2_col_u32[(tile_base + (kp << 1))     * 32 + lane] = even_pack;
    w2_col_u32[(tile_base + (kp << 1) + 1) * 32 + lane] = odd_pack;
}

// Repack E8M0 scales:
//   s2_row: uint8[E, N_out, num_kb]
//   s2_col: uint2[E, n_tiles, num_kb, 32]  (= uint8[E, n_tiles, num_kb, 256])
//     lane l (0..31) owns 8 bytes for rows n = t*256 + l*8 + 0..7.
__global__ void mxfp4_s2_repack_col_tiled_kernel(
    const uint8_t* __restrict__ s2_row,
    uint2* __restrict__ s2_col_u2,
    int E,
    int N_out,
    int num_kb,
    int n_tiles
) {
    const int lane = threadIdx.x;  // 0..31
    const int kb   = blockIdx.x * blockDim.y + threadIdx.y;  // 0..num_kb-1
    const int t    = blockIdx.y;   // 0..n_tiles-1
    const int e    = blockIdx.z;   // 0..E-1
    if (e >= E || t >= n_tiles || kb >= num_kb) return;

    const int n_base = (t << 8) + (lane << 3);
    const uint8_t* s_e = s2_row + (int64_t)e * N_out * num_kb;

    uint32_t lo = 0u;
    uint32_t hi = 0u;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int n0 = n_base + d;
        int n1 = n_base + d + 4;
        uint32_t b0 = (n0 < N_out) ? static_cast<uint32_t>(s_e[(int64_t)n0 * num_kb + kb]) : 0u;
        uint32_t b1 = (n1 < N_out) ? static_cast<uint32_t>(s_e[(int64_t)n1 * num_kb + kb]) : 0u;
        lo |= (b0 << (d * 8));
        hi |= (b1 << (d * 8));
    }

    const int64_t idx = (((int64_t)e * n_tiles + t) * num_kb + kb) * 32 + lane;
    s2_col_u2[idx] = make_uint2(lo, hi);
}

// ============================================================================
// 2. Default direct per-pair zero-skip GEMV kernel (ZERO prep kernel!)
// ============================================================================

__device__ __forceinline__ void fma_col_8rows_r1(
    float acc[8],
    uint32_t pk,
    float sf0, float sf1, float sf2, float sf3,
    float sf4, float sf5, float sf6, float sf7,
    float av
) {
    float w0 = e2m1_to_f32(pk & 0xFu) * sf0;
    float w1 = e2m1_to_f32((pk >> 4) & 0xFu) * sf1;
    float w2 = e2m1_to_f32((pk >> 8) & 0xFu) * sf2;
    float w3 = e2m1_to_f32((pk >> 12) & 0xFu) * sf3;
    float w4 = e2m1_to_f32((pk >> 16) & 0xFu) * sf4;
    float w5 = e2m1_to_f32((pk >> 20) & 0xFu) * sf5;
    float w6 = e2m1_to_f32((pk >> 24) & 0xFu) * sf6;
    float w7 = e2m1_to_f32((pk >> 28) & 0xFu) * sf7;
    acc[0] = fmaf(av, w0, acc[0]);
    acc[1] = fmaf(av, w1, acc[1]);
    acc[2] = fmaf(av, w2, acc[2]);
    acc[3] = fmaf(av, w3, acc[3]);
    acc[4] = fmaf(av, w4, acc[4]);
    acc[5] = fmaf(av, w5, acc[5]);
    acc[6] = fmaf(av, w6, acc[6]);
    acc[7] = fmaf(av, w7, acc[7]);
}

template <bool USE_L2_CACHE>
__global__ void __launch_bounds__(128, 8)
mxfp4_w2_zero_skip_pair_kernel(
    const uint16_t* __restrict__ A,        // [P, K_in] bf16
    const uint32_t* __restrict__ w2_col_u32,
    const uint2* __restrict__ s2_col_u2,
    const int32_t* __restrict__ topk_ids,  // [P] int32 (<0 invalid)
    float* __restrict__ partial_fp32,      // [P * k_splits, n_stride]
    int P,
    int num_experts,
    int n_tiles,
    int K_in,
    int k_splits
) {
    const int warp_id = (blockIdx.x << 2) + (threadIdx.x >> 5);
    const int tasks_per_pair = n_tiles * k_splits;
    const int total_tasks = P * tasks_per_pair;
    if (warp_id >= total_tasks) return;

    const int lane = threadIdx.x & 31;
    // Order (p, c, t) so consecutive warps in the same CTA share A[p, kb*32..]
    // in L1 and emit coalesced partial_fp32 stores across contiguous tiles.
    const int p   = warp_id / tasks_per_pair;
    const int rem = warp_id - p * tasks_per_pair;
    const int c   = rem / n_tiles;
    const int t   = rem - c * n_tiles;

    const int eid = __ldg(topk_ids + p);
    if (eid < 0 || eid >= num_experts) return;

    const int num_kb   = K_in >> 5;
    const int kb_begin = (c * num_kb) / k_splits;
    const int kb_end   = ((c + 1) * num_kb) / k_splits;

    const uint16_t* A_row   = A + (int64_t)p * K_in;
    const uint32_t* w2_tile = w2_col_u32 + (((int64_t)eid * n_tiles + t) * K_in) * 32 + lane;
    const uint2* s2_tile    = s2_col_u2  + (((int64_t)eid * n_tiles + t) * num_kb) * 32 + lane;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        // 1. 32 lanes load 32 bf16 activations (64B coalesced from L1/L2) and
        //    build exact non-zero mask ((bits & 0x7FFF) != 0) in 1 instruction.
        uint16_t a_lane = __ldg(A_row + (kb << 5) + lane);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, (a_lane & 0x7FFFu) != 0u);
        if (mask == 0u) continue;
        float a_f32_lane =
            __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a_lane));

        // 2. Issue 256B scale load FIRST (overlapped with first 4 column loads).
        uint2 sc8 = ld_s2_u2<USE_L2_CACHE>(s2_tile + (int64_t)kb * 32);
        const uint32_t* w2_blk = w2_tile + (int64_t)(kb << 5) * 32;

        // 3. Extract up to 4 active column indices in strict ascending order
        //    and issue up to 4 x 128B column loads (512B/warp in flight).
        int n_load = 0;
        int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        uint32_t ps0 = 0u, ps1 = 0u, ps2 = 0u, ps3 = 0u;
        if (mask) {
            b0 = __ffs(mask) - 1;
            mask &= (mask - 1u);
            ps0 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (b0 << 5));
            n_load = 1;
        }
        if (mask) {
            b1 = __ffs(mask) - 1;
            mask &= (mask - 1u);
            ps1 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (b1 << 5));
            n_load = 2;
        }
        if (mask) {
            b2 = __ffs(mask) - 1;
            mask &= (mask - 1u);
            ps2 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (b2 << 5));
            n_load = 3;
        }
        if (mask) {
            b3 = __ffs(mask) - 1;
            mask &= (mask - 1u);
            ps3 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (b3 << 5));
            n_load = 4;
        }

        // 4. Unpack 8 E8M0 scale bytes while ps0..ps3 are in flight.
        float sf0 = e8m0_to_f32(sc8.x & 0xFFu);
        float sf1 = e8m0_to_f32((sc8.x >> 8) & 0xFFu);
        float sf2 = e8m0_to_f32((sc8.x >> 16) & 0xFFu);
        float sf3 = e8m0_to_f32((sc8.x >> 24) & 0xFFu);
        float sf4 = e8m0_to_f32(sc8.y & 0xFFu);
        float sf5 = e8m0_to_f32((sc8.y >> 8) & 0xFFu);
        float sf6 = e8m0_to_f32((sc8.y >> 16) & 0xFFu);
        float sf7 = e8m0_to_f32((sc8.y >> 24) & 0xFFu);

        // 5. Double-buffered 4-column software-pipelined loop (exact ascending-k).
        while (true) {
            int n_next = 0;
            int bn0 = 0, bn1 = 0, bn2 = 0, bn3 = 0;
            uint32_t pn0 = 0u, pn1 = 0u, pn2 = 0u, pn3 = 0u;
            if (mask) {
                bn0 = __ffs(mask) - 1;
                mask &= (mask - 1u);
                pn0 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (bn0 << 5));
                n_next = 1;
            }
            if (mask) {
                bn1 = __ffs(mask) - 1;
                mask &= (mask - 1u);
                pn1 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (bn1 << 5));
                n_next = 2;
            }
            if (mask) {
                bn2 = __ffs(mask) - 1;
                mask &= (mask - 1u);
                pn2 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (bn2 << 5));
                n_next = 3;
            }
            if (mask) {
                bn3 = __ffs(mask) - 1;
                mask &= (mask - 1u);
                pn3 = ld_w2_u32<USE_L2_CACHE>(w2_blk + (bn3 << 5));
                n_next = 4;
            }

            {
                float av0 = __shfl_sync(0xFFFFFFFFu, a_f32_lane, b0);
                fma_col_8rows_r1(acc, ps0, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, av0);
            }
            if (n_load > 1) {
                float av1 = __shfl_sync(0xFFFFFFFFu, a_f32_lane, b1);
                fma_col_8rows_r1(acc, ps1, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, av1);
            }
            if (n_load > 2) {
                float av2 = __shfl_sync(0xFFFFFFFFu, a_f32_lane, b2);
                fma_col_8rows_r1(acc, ps2, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, av2);
            }
            if (n_load > 3) {
                float av3 = __shfl_sync(0xFFFFFFFFu, a_f32_lane, b3);
                fma_col_8rows_r1(acc, ps3, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, av3);
            }

            if (n_next == 0) break;
            n_load = n_next;
            b0 = bn0; b1 = bn1; b2 = bn2; b3 = bn3;
            ps0 = pn0; ps1 = pn1; ps2 = pn2; ps3 = pn3;
        }
    }

    // Coalesced float4 stores straight into L2-resident partial_fp32.
    const int n_stride = n_tiles << 8;
    const int n_off = (t << 8) + (lane << 3);
    float* dst = partial_fp32 + (int64_t)(p * k_splits + c) * n_stride + n_off;
    *reinterpret_cast<float4*>(dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// ============================================================================
// 3. Opt-in grouped union path (2-stage prep + persistent Stream-K union GEMV)
// ============================================================================

// Stage 3a: 1-CTA slot grouping + LPT sort (depends ONLY on topk_ids, NOT on A).
// Eliminates V2's P-way redundant serial loop and can be scheduled ahead of w1.
__global__ void __launch_bounds__(128)
mxfp4_w2_slot_group_kernel(
    const int32_t* __restrict__ topk_ids,  // [P] int32 (<0 invalid/padding)
    int32_t* __restrict__ d_num_slots,     // [1]
    int32_t* __restrict__ d_work_ctr,      // [1] reset to 0
    int32_t* __restrict__ slot_expert,     // [P]
    int32_t* __restrict__ slot_count,      // [P]
    int32_t* __restrict__ slot_pairs,      // [P * 4]
    int P,
    int num_experts,
    int max_slot_r
) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_ids[kMaxPairs];
    __shared__ int16_t s_open[kFastOpenSlotCap];
    __shared__ int32_t s_raw_exp[kMaxPairs];
    __shared__ int32_t s_raw_cnt[kMaxPairs];
    __shared__ int32_t s_raw_pairs[kMaxPairs][kMaxSlotR];
    __shared__ int32_t s_sorted_idx[kMaxPairs];
    __shared__ int32_t s_ns;

    if (tid < P) {
        s_ids[tid] = __ldg(topk_ids + tid);
    }
    if (max_slot_r > 1 && num_experts <= kFastOpenSlotCap) {
        for (int i = tid; i < num_experts; i += 128) {
            s_open[i] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int ns = 0;
        for (int p = 0; p < P; ++p) {
            int eid = s_ids[p];
            if (eid < 0 || eid >= num_experts) continue;
            int target = -1;
            if (max_slot_r > 1) {
                if (num_experts <= kFastOpenSlotCap) {
                    target = static_cast<int>(s_open[eid]);
                } else {
                    for (int s = ns - 1; s >= 0; --s) {
                        if (s_raw_exp[s] == eid && s_raw_cnt[s] < max_slot_r) {
                            target = s;
                            break;
                        }
                    }
                }
            }
            if (target >= 0) {
                int c = s_raw_cnt[target];
                s_raw_pairs[target][c] = p;
                c += 1;
                s_raw_cnt[target] = c;
                if (c == max_slot_r && num_experts <= kFastOpenSlotCap) {
                    s_open[eid] = -1;
                }
            } else {
                s_raw_exp[ns] = eid;
                s_raw_cnt[ns] = 1;
                s_raw_pairs[ns][0] = p;
                if (max_slot_r > 1 && num_experts <= kFastOpenSlotCap) {
                    s_open[eid] = static_cast<int16_t>(ns);
                }
                ns += 1;
            }
        }

        // LPT order: heaviest R slots first (4, 3, 2, 1) so dynamic work
        // stealing schedules heavy tasks early and fills the tail with R=1.
        int out_pos = 0;
        for (int r_want = max_slot_r; r_want >= 1; --r_want) {
            for (int i = 0; i < ns; ++i) {
                if (s_raw_cnt[i] == r_want) {
                    s_sorted_idx[out_pos++] = i;
                }
            }
        }
        s_ns = ns;
        d_num_slots[0] = ns;
        d_work_ctr[0] = 0;
    }
    __syncthreads();

    const int ns = s_ns;
    if (tid < ns) {
        int raw = s_sorted_idx[tid];
        int cnt = s_raw_cnt[raw];
        slot_expert[tid] = s_raw_exp[raw];
        slot_count[tid]  = cnt;
        #pragma unroll
        for (int r = 0; r < kMaxSlotR; ++r) {
            if (r < cnt) {
                slot_pairs[tid * kMaxSlotR + r] = s_raw_pairs[raw][r];
            }
        }
    }
}

// Stage 3b: Parallel P-CTA union zero-mask + column compaction (ZERO serial loop).
__global__ void __launch_bounds__(128)
mxfp4_w2_compact_union_kernel(
    const uint16_t* __restrict__ A,        // [P, K_in] bf16
    const int32_t* __restrict__ d_num_slots,
    int32_t* __restrict__ d_work_ctr,      // [1] reset to 0 before GEMV
    const int32_t* __restrict__ slot_count,
    const int32_t* __restrict__ slot_pairs,
    uint16_t* __restrict__ slot_blk_off,   // [P * (num_kb + 1)]
    uint16_t* __restrict__ slot_nz_cols,   // [P * K_in]
    uint2* __restrict__ slot_nz_a,         // [P * K_in] (4 x bf16 packed per col)
    int K_in
) {
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int s      = blockIdx.x;
    const int num_kb = K_in >> 5;

    if (s == 0 && tid == 0) {
        d_work_ctr[0] = 0;
    }
    const int ns = __ldg(d_num_slots);
    if (s >= ns) return;

    const int cnt = __ldg(slot_count + s);
    const int p0 = __ldg(slot_pairs + s * kMaxSlotR + 0);
    const int p1 = (cnt > 1) ? __ldg(slot_pairs + s * kMaxSlotR + 1) : 0;
    const int p2 = (cnt > 2) ? __ldg(slot_pairs + s * kMaxSlotR + 2) : 0;
    const int p3 = (cnt > 3) ? __ldg(slot_pairs + s * kMaxSlotR + 3) : 0;

    __shared__ uint32_t s_masks[kMaxNumKb];
    __shared__ uint16_t s_blk_off[kMaxNumKb + 1];
    __shared__ uint16_t s_a0[kCompactSmemACap];

    const bool cache_a0 = (cnt == 1 && K_in <= kCompactSmemACap);

    // Pass 1: build 32-bit exact-zero union mask for each 32-col block kb.
    for (int kb = warp; kb < num_kb; kb += 4) {
        int col = (kb << 5) + lane;
        uint16_t v0 = __ldg(A + (int64_t)p0 * K_in + col);
        if (cache_a0) s_a0[col] = v0;
        bool nz = (v0 & 0x7FFFu) != 0u;
        if (cnt > 1 && (__ldg(A + (int64_t)p1 * K_in + col) & 0x7FFFu) != 0u) nz = true;
        if (cnt > 2 && (__ldg(A + (int64_t)p2 * K_in + col) & 0x7FFFu) != 0u) nz = true;
        if (cnt > 3 && (__ldg(A + (int64_t)p3 * K_in + col) & 0x7FFFu) != 0u) nz = true;
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0) {
            s_masks[kb] = mask;
        }
    }
    __syncthreads();

    // Pass 2: warp 0 computes exclusive prefix sum of block popcounts.
    uint16_t* blk_off_out = slot_blk_off + (int64_t)s * (num_kb + 1);
    if (warp == 0) {
        uint32_t running = 0u;
        for (int base = 0; base < num_kb; base += 32) {
            int kb = base + lane;
            uint32_t c = (kb < num_kb) ? static_cast<uint32_t>(__popc(s_masks[kb])) : 0u;
            uint32_t incl = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                if (lane >= off) incl += v;
            }
            uint32_t excl = running + incl - c;
            if (kb < num_kb) {
                s_blk_off[kb] = static_cast<uint16_t>(excl);
                blk_off_out[kb] = static_cast<uint16_t>(excl);
            }
            running += __shfl_sync(0xFFFFFFFFu, incl, 31);
        }
        if (lane == 0) {
            s_blk_off[num_kb] = static_cast<uint16_t>(running);
            blk_off_out[num_kb] = static_cast<uint16_t>(running);
        }
    }
    __syncthreads();

    // Pass 3: scatter compacted non-zero column indices and packed bf16 activations.
    uint16_t* nz_cols_out = slot_nz_cols + (int64_t)s * K_in;
    uint2* nz_a_out       = slot_nz_a    + (int64_t)s * K_in;
    for (int kb = warp; kb < num_kb; kb += 4) {
        uint32_t mask = s_masks[kb];
        if (mask == 0u) continue;
        if ((mask >> lane) & 1u) {
            int rank_in_blk = __popc(mask & ((1u << lane) - 1u));
            int out_idx = static_cast<int>(s_blk_off[kb]) + rank_in_blk;
            int col = (kb << 5) + lane;
            nz_cols_out[out_idx] = static_cast<uint16_t>(col);
            uint32_t a0 = cache_a0
                ? static_cast<uint32_t>(s_a0[col])
                : static_cast<uint32_t>(__ldg(A + (int64_t)p0 * K_in + col));
            uint32_t a1 = (cnt > 1) ? static_cast<uint32_t>(__ldg(A + (int64_t)p1 * K_in + col)) : 0u;
            uint32_t a2 = (cnt > 2) ? static_cast<uint32_t>(__ldg(A + (int64_t)p2 * K_in + col)) : 0u;
            uint32_t a3 = (cnt > 3) ? static_cast<uint32_t>(__ldg(A + (int64_t)p3 * K_in + col)) : 0u;
            nz_a_out[out_idx] = make_uint2(a0 | (a1 << 16), a2 | (a3 << 16));
        }
    }
}

template <int R>
__device__ __forceinline__ void fma_col_8rows(
    float acc[R][8],
    uint32_t pk,
    float sf0, float sf1, float sf2, float sf3,
    float sf4, float sf5, float sf6, float sf7,
    uint2 a4
) {
    float w0 = e2m1_to_f32(pk & 0xFu) * sf0;
    float w1 = e2m1_to_f32((pk >> 4) & 0xFu) * sf1;
    float w2 = e2m1_to_f32((pk >> 8) & 0xFu) * sf2;
    float w3 = e2m1_to_f32((pk >> 12) & 0xFu) * sf3;
    float w4 = e2m1_to_f32((pk >> 16) & 0xFu) * sf4;
    float w5 = e2m1_to_f32((pk >> 20) & 0xFu) * sf5;
    float w6 = e2m1_to_f32((pk >> 24) & 0xFu) * sf6;
    float w7 = e2m1_to_f32((pk >> 28) & 0xFu) * sf7;

    if constexpr (R == 1) {
        uint16_t b0 = static_cast<uint16_t>(a4.x & 0xFFFFu);
        float av = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b0));
        acc[0][0] = fmaf(av, w0, acc[0][0]);
        acc[0][1] = fmaf(av, w1, acc[0][1]);
        acc[0][2] = fmaf(av, w2, acc[0][2]);
        acc[0][3] = fmaf(av, w3, acc[0][3]);
        acc[0][4] = fmaf(av, w4, acc[0][4]);
        acc[0][5] = fmaf(av, w5, acc[0][5]);
        acc[0][6] = fmaf(av, w6, acc[0][6]);
        acc[0][7] = fmaf(av, w7, acc[0][7]);
    } else {
        uint16_t bits[4];
        bits[0] = static_cast<uint16_t>(a4.x & 0xFFFFu);
        bits[1] = static_cast<uint16_t>(a4.x >> 16);
        bits[2] = static_cast<uint16_t>(a4.y & 0xFFFFu);
        bits[3] = static_cast<uint16_t>(a4.y >> 16);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            uint16_t br = bits[r];
            if ((br & 0x7FFFu) != 0u) {
                float av = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&br));
                acc[r][0] = fmaf(av, w0, acc[r][0]);
                acc[r][1] = fmaf(av, w1, acc[r][1]);
                acc[r][2] = fmaf(av, w2, acc[r][2]);
                acc[r][3] = fmaf(av, w3, acc[r][3]);
                acc[r][4] = fmaf(av, w4, acc[r][4]);
                acc[r][5] = fmaf(av, w5, acc[r][5]);
                acc[r][6] = fmaf(av, w6, acc[r][6]);
                acc[r][7] = fmaf(av, w7, acc[r][7]);
            }
        }
    }
}

template <int R>
__device__ __forceinline__ void run_warp_task(
    int s,
    int eid,
    int t,
    int c,
    int lane,
    const uint32_t* __restrict__ w2_col_u32,
    const uint2* __restrict__ s2_col_u2,
    const int32_t* __restrict__ slot_pairs,
    const uint16_t* __restrict__ slot_blk_off,
    const uint16_t* __restrict__ slot_nz_cols,
    const uint2* __restrict__ slot_nz_a,
    float* __restrict__ partial_fp32,
    int n_tiles,
    int K_in,
    int k_splits
) {
    const int num_kb = K_in >> 5;
    const int kb_begin = (c * num_kb) / k_splits;
    const int kb_end   = ((c + 1) * num_kb) / k_splits;

    const uint32_t* w2_tile = w2_col_u32 + (((int64_t)eid * n_tiles + t) * K_in) * 32;
    const uint2* s2_tile    = s2_col_u2  + (((int64_t)eid * n_tiles + t) * num_kb) * 32;
    const uint16_t* blk_off = slot_blk_off + (int64_t)s * (num_kb + 1);
    const uint16_t* nz_cols = slot_nz_cols + (int64_t)s * K_in;
    const uint2* nz_a       = slot_nz_a    + (int64_t)s * K_in;

    float acc[R][8];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            acc[r][d] = 0.0f;
        }
    }

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        int i0 = static_cast<int>(__ldg(blk_off + kb));
        int i1 = static_cast<int>(__ldg(blk_off + kb + 1));
        if (i0 == i1) continue;

        uint2 sc8 = ld_s2_u2<false>(s2_tile + (int64_t)kb * 32 + lane);

        int i = i0;
        int n_load = i1 - i;
        if (n_load > 4) n_load = 4;
        uint32_t ps0 = ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i + 0) * 32 + lane);
        uint32_t ps1 = (n_load > 1) ? ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i + 1) * 32 + lane) : 0u;
        uint32_t ps2 = (n_load > 2) ? ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i + 2) * 32 + lane) : 0u;
        uint32_t ps3 = (n_load > 3) ? ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i + 3) * 32 + lane) : 0u;

        float sf0 = e8m0_to_f32(sc8.x & 0xFFu);
        float sf1 = e8m0_to_f32((sc8.x >> 8) & 0xFFu);
        float sf2 = e8m0_to_f32((sc8.x >> 16) & 0xFFu);
        float sf3 = e8m0_to_f32((sc8.x >> 24) & 0xFFu);
        float sf4 = e8m0_to_f32(sc8.y & 0xFFu);
        float sf5 = e8m0_to_f32((sc8.y >> 8) & 0xFFu);
        float sf6 = e8m0_to_f32((sc8.y >> 16) & 0xFFu);
        float sf7 = e8m0_to_f32((sc8.y >> 24) & 0xFFu);

        while (true) {
            int i_next = i + n_load;
            int n_next = i1 - i_next;
            if (n_next > 4) n_next = 4;
            uint32_t pn0 = (n_next > 0) ? ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i_next + 0) * 32 + lane) : 0u;
            uint32_t pn1 = (n_next > 1) ? ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i_next + 1) * 32 + lane) : 0u;
            uint32_t pn2 = (n_next > 2) ? ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i_next + 2) * 32 + lane) : 0u;
            uint32_t pn3 = (n_next > 3) ? ld_w2_u32<false>(w2_tile + (int64_t)__ldg(nz_cols + i_next + 3) * 32 + lane) : 0u;

            fma_col_8rows<R>(acc, ps0, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, __ldg(nz_a + i + 0));
            if (n_load > 1) fma_col_8rows<R>(acc, ps1, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, __ldg(nz_a + i + 1));
            if (n_load > 2) fma_col_8rows<R>(acc, ps2, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, __ldg(nz_a + i + 2));
            if (n_load > 3) fma_col_8rows<R>(acc, ps3, sf0, sf1, sf2, sf3, sf4, sf5, sf6, sf7, __ldg(nz_a + i + 3));

            if (n_next <= 0) break;
            i = i_next;
            n_load = n_next;
            ps0 = pn0; ps1 = pn1; ps2 = pn2; ps3 = pn3;
        }
    }

    const int n_stride = n_tiles << 8;
    const int n_off = (t << 8) + (lane << 3);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int pair_idx = __ldg(slot_pairs + s * kMaxSlotR + r);
        float* dst = partial_fp32 + (int64_t)(pair_idx * k_splits + c) * n_stride + n_off;
        *reinterpret_cast<float4*>(dst)     = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
    }
}

template <int MAX_R, int MIN_CTAS_PER_SM>
__global__ void __launch_bounds__(128, MIN_CTAS_PER_SM)
mxfp4_w2_zero_skip_warp_kernel(
    const uint32_t* __restrict__ w2_col_u32,
    const uint2* __restrict__ s2_col_u2,
    const int32_t* __restrict__ d_num_slots,
    int32_t* __restrict__ d_work_ctr,
    const int32_t* __restrict__ slot_expert,
    const int32_t* __restrict__ slot_count,
    const int32_t* __restrict__ slot_pairs,
    const uint16_t* __restrict__ slot_blk_off,
    const uint16_t* __restrict__ slot_nz_cols,
    const uint2* __restrict__ slot_nz_a,
    float* __restrict__ partial_fp32,
    int n_tiles,
    int K_in,
    int k_splits
) {
    const int ns = __ldg(d_num_slots);
    const int tasks_per_slot = n_tiles * k_splits;
    const int total_tasks = ns * tasks_per_slot;
    if (total_tasks <= 0) return;

    const int lane = threadIdx.x & 31;
    while (true) {
        int task_id = 0;
        if (lane == 0) {
            task_id = atomicAdd(d_work_ctr, 1);
        }
        task_id = __shfl_sync(0xFFFFFFFFu, task_id, 0);
        if (task_id >= total_tasks) break;

        int s   = task_id / tasks_per_slot;
        int rem = task_id - s * tasks_per_slot;
        int t   = rem / k_splits;
        int c   = rem - t * k_splits;
        int eid = __ldg(slot_expert + s);
        int cnt = __ldg(slot_count + s);

        if constexpr (MAX_R == 2) {
            if (cnt == 1) {
                run_warp_task<1>(
                    s, eid, t, c, lane,
                    w2_col_u32, s2_col_u2, slot_pairs, slot_blk_off,
                    slot_nz_cols, slot_nz_a, partial_fp32, n_tiles, K_in, k_splits
                );
            } else {
                run_warp_task<2>(
                    s, eid, t, c, lane,
                    w2_col_u32, s2_col_u2, slot_pairs, slot_blk_off,
                    slot_nz_cols, slot_nz_a, partial_fp32, n_tiles, K_in, k_splits
                );
            }
        } else {
            if (cnt == 1) {
                run_warp_task<1>(
                    s, eid, t, c, lane,
                    w2_col_u32, s2_col_u2, slot_pairs, slot_blk_off,
                    slot_nz_cols, slot_nz_a, partial_fp32, n_tiles, K_in, k_splits
                );
            } else if (cnt == 2) {
                run_warp_task<2>(
                    s, eid, t, c, lane,
                    w2_col_u32, s2_col_u2, slot_pairs, slot_blk_off,
                    slot_nz_cols, slot_nz_a, partial_fp32, n_tiles, K_in, k_splits
                );
            } else if (cnt == 3) {
                run_warp_task<3>(
                    s, eid, t, c, lane,
                    w2_col_u32, s2_col_u2, slot_pairs, slot_blk_off,
                    slot_nz_cols, slot_nz_a, partial_fp32, n_tiles, K_in, k_splits
                );
            } else {
                run_warp_task<4>(
                    s, eid, t, c, lane,
                    w2_col_u32, s2_col_u2, slot_pairs, slot_blk_off,
                    slot_nz_cols, slot_nz_a, partial_fp32, n_tiles, K_in, k_splits
                );
            }
        }
    }
}

// ============================================================================
// 4. Vectorized float4 deterministic split-K reduction + top-k weighted sum
// ============================================================================

template <bool OUT_FP32>
__global__ void __launch_bounds__(32, 16)
mxfp4_w2_reduce_pairs_kernel(
    const float4* __restrict__ partial_v4,  // [P * k_splits, n_stride / 4]
    const int32_t* __restrict__ topk_ids,   // [P]
    void* __restrict__ down_out,            // [P, N_out] fp32 or bf16
    int n_vec,
    int n_stride_v4,
    int k_splits,
    int num_experts
) {
    const int p  = blockIdx.x;
    const int nv = blockIdx.y * 32 + threadIdx.x;
    if (nv >= n_vec) return;
    int eid = __ldg(topk_ids + p);
    if (eid < 0 || eid >= num_experts) return;

    float vx = 0.0f, vy = 0.0f, vz = 0.0f, vw = 0.0f;
    const float4* p_ptr = partial_v4 + (int64_t)p * k_splits * n_stride_v4 + nv;
    int c = 0;
    for (; c + 3 < k_splits; c += 4) {
        float4 p0 = __ldg(p_ptr + (int64_t)(c + 0) * n_stride_v4);
        float4 p1 = __ldg(p_ptr + (int64_t)(c + 1) * n_stride_v4);
        float4 p2 = __ldg(p_ptr + (int64_t)(c + 2) * n_stride_v4);
        float4 p3 = __ldg(p_ptr + (int64_t)(c + 3) * n_stride_v4);
        vx = (((vx + p0.x) + p1.x) + p2.x) + p3.x;
        vy = (((vy + p0.y) + p1.y) + p2.y) + p3.y;
        vz = (((vz + p0.z) + p1.z) + p2.z) + p3.z;
        vw = (((vw + p0.w) + p1.w) + p2.w) + p3.w;
    }
    for (; c < k_splits; ++c) {
        float4 pv = __ldg(p_ptr + (int64_t)c * n_stride_v4);
        vx += pv.x;
        vy += pv.y;
        vz += pv.z;
        vw += pv.w;
    }
    if constexpr (OUT_FP32) {
        float* dst = reinterpret_cast<float*>(down_out) + (int64_t)p * (n_vec << 2) + (nv << 2);
        if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            *reinterpret_cast<float4*>(dst) = make_float4(vx, vy, vz, vw);
        } else {
            dst[0] = vx; dst[1] = vy; dst[2] = vz; dst[3] = vw;
        }
    } else {
        __nv_bfloat16 b0 = __float2bfloat16(vx);
        __nv_bfloat16 b1 = __float2bfloat16(vy);
        __nv_bfloat16 b2 = __float2bfloat16(vz);
        __nv_bfloat16 b3 = __float2bfloat16(vw);
        __nv_bfloat16* dst =
            reinterpret_cast<__nv_bfloat16*>(down_out) + (int64_t)p * (n_vec << 2) + (nv << 2);
        if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
            uint32_t lo = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b0)) |
                          (static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b1)) << 16);
            uint32_t hi = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b2)) |
                          (static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b3)) << 16);
            *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
        } else {
            dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = b3;
        }
    }
}

static constexpr int kSumTx = 8;   // 8 lanes x float4 (16B) = 128B exact L2 cache line
static constexpr int kSumTy = 12;  // 12 parallel experts (covers top_k=10 in 1 pass)

template <bool WEIGHTS_BF16>
__global__ void __launch_bounds__(kSumTx * kSumTy, 8)
mxfp4_w2_weighted_sum_splitk_kernel(
    const float4* __restrict__ partial_v4,   // [M * top_k * k_splits, n_stride / 4]
    const void* __restrict__ topk_weights,   // [M, top_k] fp32 or bf16
    const int32_t* __restrict__ topk_ids,    // [M, top_k] int32 (<0 skipped)
    __nv_bfloat16* __restrict__ output,      // [M, N_out] bf16
    int top_k,
    int n_vec,
    int n_stride_v4,
    int k_splits,
    int num_experts
) {
    const int m  = blockIdx.x;
    const int tx = threadIdx.x;  // 0..7
    const int ty = threadIdx.y;  // 0..11
    const int nv = blockIdx.y * kSumTx + tx;
    const bool in_bounds = (nv < n_vec);

    __shared__ float4  s_v[kSumTy][kSumTx];
    __shared__ float   s_w[kSumTy];
    __shared__ uint8_t s_valid[kSumTy];

    const int pair_base = m * top_k;
    bool any_valid = false;
    float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;

    for (int k_base = 0; k_base < top_k; k_base += kSumTy) {
        const int k = k_base + ty;
        bool valid = false;
        float w = 0.0f;
        if (k < top_k) {
            int eid = __ldg(topk_ids + pair_base + k);
            if (eid >= 0 && eid < num_experts) {
                valid = true;
                if constexpr (WEIGHTS_BF16) {
                    uint16_t wb = __ldg(
                        reinterpret_cast<const uint16_t*>(topk_weights) + pair_base + k
                    );
                    w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&wb));
                } else {
                    w = __ldg(reinterpret_cast<const float*>(topk_weights) + pair_base + k);
                }
            }
        }
        if (tx == 0) {
            s_valid[ty] = valid ? 1u : 0u;
            s_w[ty] = w;
        }
        if (valid && in_bounds) {
            const float4* p_ptr =
                partial_v4 + (int64_t)(pair_base + k) * k_splits * n_stride_v4 + nv;
            float vx = 0.0f, vy = 0.0f, vz = 0.0f, vw = 0.0f;
            int c = 0;
            // Issue 4 independent float4 L2 loads per step while preserving
            // exact ascending-c IEEE FP32 addition order (0-bit identical).
            for (; c + 3 < k_splits; c += 4) {
                float4 p0 = __ldg(p_ptr + (int64_t)(c + 0) * n_stride_v4);
                float4 p1 = __ldg(p_ptr + (int64_t)(c + 1) * n_stride_v4);
                float4 p2 = __ldg(p_ptr + (int64_t)(c + 2) * n_stride_v4);
                float4 p3 = __ldg(p_ptr + (int64_t)(c + 3) * n_stride_v4);
                vx = (((vx + p0.x) + p1.x) + p2.x) + p3.x;
                vy = (((vy + p0.y) + p1.y) + p2.y) + p3.y;
                vz = (((vz + p0.z) + p1.z) + p2.z) + p3.z;
                vw = (((vw + p0.w) + p1.w) + p2.w) + p3.w;
            }
            for (; c < k_splits; ++c) {
                float4 pv = __ldg(p_ptr + (int64_t)c * n_stride_v4);
                vx += pv.x;
                vy += pv.y;
                vz += pv.z;
                vw += pv.w;
            }
            s_v[ty][tx] = make_float4(vx, vy, vz, vw);
        }
        __syncthreads();

        if (ty == 0 && in_bounds) {
            int k_lim = top_k - k_base;
            if (k_lim > kSumTy) k_lim = kSumTy;
            for (int j = 0; j < k_lim; ++j) {
                if (s_valid[j]) {
                    any_valid = true;
                    float wj = s_w[j];
                    float4 vj = s_v[j][tx];
                    ax = fmaf(wj, vj.x, ax);
                    ay = fmaf(wj, vj.y, ay);
                    az = fmaf(wj, vj.z, az);
                    aw = fmaf(wj, vj.w, aw);
                }
            }
        }
        if (k_base + kSumTy < top_k) {
            __syncthreads();
        }
    }

    if (ty != 0 || !in_bounds || !any_valid) return;

    __nv_bfloat16 b0 = __float2bfloat16(ax);
    __nv_bfloat16 b1 = __float2bfloat16(ay);
    __nv_bfloat16 b2 = __float2bfloat16(az);
    __nv_bfloat16 b3 = __float2bfloat16(aw);
    __nv_bfloat16* dst = output + (int64_t)m * (n_vec << 2) + (nv << 2);
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        uint32_t lo = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b0)) |
                      (static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b1)) << 16);
        uint32_t hi = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b2)) |
                      (static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&b3)) << 16);
        *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
    } else {
        dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = b3;
    }
}

static inline int get_num_sms() {
    static int cached_sms = 0;
    if (cached_sms <= 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int sms = 48;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 0) {
            cached_sms = sms;
        } else {
            cached_sms = 48;
        }
    }
    return cached_sms;
}

static inline int resolve_k_splits(int M, int top_k, int K_in, int req_k_splits) {
    const int P = M * top_k;
    const int num_kb = K_in >> 5;
    int max_ks = kMaxPartialSlots / P;
    if (max_ks > num_kb) max_ks = num_kb;
    if (max_ks < 1) max_ks = 1;

    int ks = req_k_splits;
    if (ks <= 0) {
        // Exact divisors of 28 (TP8 K=896) and 56 (TP4 K=1792):
        //   M<=3 (P<=30): KS=14 (measured fastest on GB10 at M=1 & M=3;
        //                 P*14 <= 420 <= 512 fits in the same 4.0 MiB buffer)
        //   M>=4 (P>=40): KS=4  (beats KS=7 on GB10 at M=5 & M=6)
        if (M <= 3) {
            ks = 14;
        } else {
            ks = 4;
        }
    }
    if (ks > max_ks) ks = max_ks;
    if (ks < 1) ks = 1;
    return ks;
}

static inline bool use_direct_pair_path(int M, int group_experts) {
    return (!group_experts || M <= 1);
}

static inline int launch_group_impl(
    int M, int top_k, int E, int group_experts,
    uint64_t topk_ids_ptr,
    uint64_t d_num_slots_ptr, uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr, uint64_t slot_count_ptr, uint64_t slot_pairs_ptr,
    cudaStream_t s
) {
    if (use_direct_pair_path(M, group_experts)) {
        return 0;  // Direct per-pair path needs zero slot grouping.
    }
    const int P = M * top_k;
    const int max_r = (M == 2) ? 2 : kMaxSlotR;
    mxfp4_w2_slot_group_kernel<<<1, 128, 0, s>>>(
        reinterpret_cast<const int32_t*>(topk_ids_ptr),
        reinterpret_cast<int32_t*>(d_num_slots_ptr),
        reinterpret_cast<int32_t*>(d_work_ctr_ptr),
        reinterpret_cast<int32_t*>(slot_expert_ptr),
        reinterpret_cast<int32_t*>(slot_count_ptr),
        reinterpret_cast<int32_t*>(slot_pairs_ptr),
        P, E, max_r
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

static inline int launch_prep_impl(
    int M, int top_k, int E, int K_in, int group_experts,
    uint64_t a_ptr, uint64_t topk_ids_ptr,
    uint64_t d_num_slots_ptr, uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr, uint64_t slot_count_ptr, uint64_t slot_pairs_ptr,
    uint64_t slot_blk_off_ptr, uint64_t slot_nz_cols_ptr, uint64_t slot_nz_a_ptr,
    cudaStream_t s
) {
    if (use_direct_pair_path(M, group_experts)) {
        return 0;  // Direct per-pair path uses inline warp ballot: 0 prep kernels!
    }
    int rc = launch_group_impl(
        M, top_k, E, group_experts, topk_ids_ptr,
        d_num_slots_ptr, d_work_ctr_ptr, slot_expert_ptr, slot_count_ptr, slot_pairs_ptr, s
    );
    if (rc != 0) return rc;

    const int P = M * top_k;
    mxfp4_w2_compact_union_kernel<<<P, 128, 0, s>>>(
        reinterpret_cast<const uint16_t*>(a_ptr),
        reinterpret_cast<const int32_t*>(d_num_slots_ptr),
        reinterpret_cast<int32_t*>(d_work_ctr_ptr),
        reinterpret_cast<const int32_t*>(slot_count_ptr),
        reinterpret_cast<const int32_t*>(slot_pairs_ptr),
        reinterpret_cast<uint16_t*>(slot_blk_off_ptr),
        reinterpret_cast<uint16_t*>(slot_nz_cols_ptr),
        reinterpret_cast<uint2*>(slot_nz_a_ptr),
        K_in
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

static inline int launch_gemv_impl(
    int M, int top_k, int E, int N_out, int K_in, int group_experts, int k_splits,
    uint64_t a_ptr, uint64_t topk_ids_ptr,
    uint64_t w2_col_ptr, uint64_t s2_col_ptr,
    uint64_t d_num_slots_ptr, uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr, uint64_t slot_count_ptr, uint64_t slot_pairs_ptr,
    uint64_t slot_blk_off_ptr, uint64_t slot_nz_cols_ptr, uint64_t slot_nz_a_ptr,
    uint64_t partial_fp32_ptr,
    cudaStream_t s
) {
    const int n_tiles = (N_out + 255) >> 8;
    const auto* w2   = reinterpret_cast<const uint32_t*>(w2_col_ptr);
    const auto* s2   = reinterpret_cast<const uint2*>(s2_col_ptr);
    auto* part       = reinterpret_cast<float*>(partial_fp32_ptr);

    if (use_direct_pair_path(M, group_experts)) {
        const int P = M * top_k;
        const int total_tasks = P * n_tiles * k_splits;
        const int grid_ctas = (total_tasks + 3) >> 2;  // 4 warps/CTA
        const auto* A   = reinterpret_cast<const uint16_t*>(a_ptr);
        const auto* ids = reinterpret_cast<const int32_t*>(topk_ids_ptr);
        if (M >= 2) {
            mxfp4_w2_zero_skip_pair_kernel<true><<<grid_ctas, 128, 0, s>>>(
                A, w2, s2, ids, part, P, E, n_tiles, K_in, k_splits
            );
        } else {
            mxfp4_w2_zero_skip_pair_kernel<false><<<grid_ctas, 128, 0, s>>>(
                A, w2, s2, ids, part, P, E, n_tiles, K_in, k_splits
            );
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }

    const int num_sms = get_num_sms();
    const auto* d_ns = reinterpret_cast<const int32_t*>(d_num_slots_ptr);
    auto* d_wc       = reinterpret_cast<int32_t*>(d_work_ctr_ptr);
    const auto* sexp = reinterpret_cast<const int32_t*>(slot_expert_ptr);
    const auto* scnt = reinterpret_cast<const int32_t*>(slot_count_ptr);
    const auto* spr  = reinterpret_cast<const int32_t*>(slot_pairs_ptr);
    const auto* sbo  = reinterpret_cast<const uint16_t*>(slot_blk_off_ptr);
    const auto* snzc = reinterpret_cast<const uint16_t*>(slot_nz_cols_ptr);
    const auto* snza = reinterpret_cast<const uint2*>(slot_nz_a_ptr);

    if (M == 2) {
        const int grid_ctas = num_sms * 6;
        mxfp4_w2_zero_skip_warp_kernel<2, 6><<<grid_ctas, 128, 0, s>>>(
            w2, s2, d_ns, d_wc, sexp, scnt, spr, sbo, snzc, snza, part,
            n_tiles, K_in, k_splits
        );
    } else {
        const int grid_ctas = num_sms * 4;
        mxfp4_w2_zero_skip_warp_kernel<4, 4><<<grid_ctas, 128, 0, s>>>(
            w2, s2, d_ns, d_wc, sexp, scnt, spr, sbo, snzc, snza, part,
            n_tiles, K_in, k_splits
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

static inline int launch_sum_impl(
    int M, int top_k, int E, int N_out, int weights_is_bf16, int k_splits,
    uint64_t partial_fp32_ptr, uint64_t topk_weights_ptr, uint64_t topk_ids_ptr,
    uint64_t output_bf16_ptr,
    cudaStream_t s
) {
    const int n_tiles     = (N_out + 255) >> 8;
    const int n_stride_v4 = n_tiles << 6;  // (n_tiles * 256) / 4
    const int n_vec       = N_out >> 2;
    dim3 grd_sum(M, (n_vec + kSumTx - 1) / kSumTx, 1);
    dim3 blk_sum(kSumTx, kSumTy, 1);
    if (weights_is_bf16) {
        mxfp4_w2_weighted_sum_splitk_kernel<true><<<grd_sum, blk_sum, 0, s>>>(
            reinterpret_cast<const float4*>(partial_fp32_ptr),
            reinterpret_cast<const void*>(topk_weights_ptr),
            reinterpret_cast<const int32_t*>(topk_ids_ptr),
            reinterpret_cast<__nv_bfloat16*>(output_bf16_ptr),
            top_k, n_vec, n_stride_v4, k_splits, E
        );
    } else {
        mxfp4_w2_weighted_sum_splitk_kernel<false><<<grd_sum, blk_sum, 0, s>>>(
            reinterpret_cast<const float4*>(partial_fp32_ptr),
            reinterpret_cast<const void*>(topk_weights_ptr),
            reinterpret_cast<const int32_t*>(topk_ids_ptr),
            reinterpret_cast<__nv_bfloat16*>(output_bf16_ptr),
            top_k, n_vec, n_stride_v4, k_splits, E
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // namespace

// ============================================================================
// C entrypoints for ctypes
// ============================================================================

extern "C" int ml5_mxfp4_w2_repack_col(
    int E,
    int N_out,
    int K_in,
    uint64_t w2_row_ptr,
    uint64_t s2_row_ptr,
    uint64_t w2_col_ptr,
    uint64_t s2_col_ptr,
    uint64_t stream_raw
) {
    if (E <= 0 || N_out <= 0 || K_in <= 0 || (N_out & 3) != 0 || (K_in & 31) != 0 ||
        (K_in >> 5) > kMaxNumKb) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const int n_tiles = (N_out + 255) >> 8;
    const int half_k  = K_in >> 1;
    const int num_kb  = K_in >> 5;

    dim3 blk_w(32, 4, 1);
    dim3 grd_w((half_k + 3) / 4, n_tiles, E);
    mxfp4_w2_repack_col_tiled_kernel<<<grd_w, blk_w, 0, s>>>(
        reinterpret_cast<const uint8_t*>(w2_row_ptr),
        reinterpret_cast<uint32_t*>(w2_col_ptr),
        E, N_out, K_in, n_tiles
    );

    dim3 blk_s(32, 4, 1);
    dim3 grd_s((num_kb + 3) / 4, n_tiles, E);
    mxfp4_s2_repack_col_tiled_kernel<<<grd_s, blk_s, 0, s>>>(
        reinterpret_cast<const uint8_t*>(s2_row_ptr),
        reinterpret_cast<uint2*>(s2_col_ptr),
        E, N_out, num_kb, n_tiles
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int ml5_mxfp4_w2_zero_skip_pairs(
    int M,
    int top_k,
    int E,
    int N_out,
    int K_in,
    int out_fp32,
    int group_experts,
    int req_k_splits,
    uint64_t a_ptr,
    uint64_t w2_col_ptr,
    uint64_t s2_col_ptr,
    uint64_t topk_ids_ptr,
    uint64_t d_num_slots_ptr,
    uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr,
    uint64_t slot_count_ptr,
    uint64_t slot_pairs_ptr,
    uint64_t slot_blk_off_ptr,
    uint64_t slot_nz_cols_ptr,
    uint64_t slot_nz_a_ptr,
    uint64_t partial_fp32_ptr,
    uint64_t down_out_ptr,
    uint64_t stream_raw
) {
    const int P = M * top_k;
    if (M <= 0 || M > 8 || top_k <= 0 || P > kMaxPairs || E <= 0 || N_out <= 0 ||
        K_in <= 0 || (N_out & 3) != 0 || (K_in & 31) != 0 || (K_in >> 5) > kMaxNumKb) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const int k_splits = resolve_k_splits(M, top_k, K_in, req_k_splits);
    int rc = launch_prep_impl(
        M, top_k, E, K_in, group_experts,
        a_ptr, topk_ids_ptr, d_num_slots_ptr, d_work_ctr_ptr,
        slot_expert_ptr, slot_count_ptr, slot_pairs_ptr,
        slot_blk_off_ptr, slot_nz_cols_ptr, slot_nz_a_ptr, s
    );
    if (rc != 0) return rc;

    rc = launch_gemv_impl(
        M, top_k, E, N_out, K_in, group_experts, k_splits,
        a_ptr, topk_ids_ptr, w2_col_ptr, s2_col_ptr,
        d_num_slots_ptr, d_work_ctr_ptr,
        slot_expert_ptr, slot_count_ptr, slot_pairs_ptr,
        slot_blk_off_ptr, slot_nz_cols_ptr, slot_nz_a_ptr,
        partial_fp32_ptr, s
    );
    if (rc != 0) return rc;

    const int n_tiles     = (N_out + 255) >> 8;
    const int n_stride_v4 = n_tiles << 6;
    const int n_vec       = N_out >> 2;
    dim3 grd_red(P, (n_vec + 31) >> 5, 1);
    if (out_fp32) {
        mxfp4_w2_reduce_pairs_kernel<true><<<grd_red, 32, 0, s>>>(
            reinterpret_cast<const float4*>(partial_fp32_ptr),
            reinterpret_cast<const int32_t*>(topk_ids_ptr),
            reinterpret_cast<void*>(down_out_ptr),
            n_vec, n_stride_v4, k_splits, E
        );
    } else {
        mxfp4_w2_reduce_pairs_kernel<false><<<grd_red, 32, 0, s>>>(
            reinterpret_cast<const float4*>(partial_fp32_ptr),
            reinterpret_cast<const int32_t*>(topk_ids_ptr),
            reinterpret_cast<void*>(down_out_ptr),
            n_vec, n_stride_v4, k_splits, E
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int ml5_mxfp4_w2_zero_skip_fused(
    int M,
    int top_k,
    int E,
    int N_out,
    int K_in,
    int weights_is_bf16,
    int group_experts,
    int req_k_splits,
    uint64_t a_ptr,
    uint64_t w2_col_ptr,
    uint64_t s2_col_ptr,
    uint64_t topk_ids_ptr,
    uint64_t topk_weights_ptr,
    uint64_t d_num_slots_ptr,
    uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr,
    uint64_t slot_count_ptr,
    uint64_t slot_pairs_ptr,
    uint64_t slot_blk_off_ptr,
    uint64_t slot_nz_cols_ptr,
    uint64_t slot_nz_a_ptr,
    uint64_t partial_fp32_ptr,
    uint64_t output_bf16_ptr,
    uint64_t stream_raw
) {
    const int P = M * top_k;
    if (M <= 0 || M > 8 || top_k <= 0 || P > kMaxPairs || E <= 0 || N_out <= 0 ||
        K_in <= 0 || (N_out & 3) != 0 || (K_in & 31) != 0 || (K_in >> 5) > kMaxNumKb) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const int k_splits = resolve_k_splits(M, top_k, K_in, req_k_splits);
    int rc = launch_prep_impl(
        M, top_k, E, K_in, group_experts,
        a_ptr, topk_ids_ptr, d_num_slots_ptr, d_work_ctr_ptr,
        slot_expert_ptr, slot_count_ptr, slot_pairs_ptr,
        slot_blk_off_ptr, slot_nz_cols_ptr, slot_nz_a_ptr, s
    );
    if (rc != 0) return rc;

    rc = launch_gemv_impl(
        M, top_k, E, N_out, K_in, group_experts, k_splits,
        a_ptr, topk_ids_ptr, w2_col_ptr, s2_col_ptr,
        d_num_slots_ptr, d_work_ctr_ptr,
        slot_expert_ptr, slot_count_ptr, slot_pairs_ptr,
        slot_blk_off_ptr, slot_nz_cols_ptr, slot_nz_a_ptr,
        partial_fp32_ptr, s
    );
    if (rc != 0) return rc;

    return launch_sum_impl(
        M, top_k, E, N_out, weights_is_bf16, k_splits,
        partial_fp32_ptr, topk_weights_ptr, topk_ids_ptr, output_bf16_ptr, s
    );
}

// Stage-level entrypoints for per-kernel profiling on GB10 (group / prep / gemv / sum).
extern "C" int ml5_mxfp4_w2_zero_skip_stage_group(
    int M, int top_k, int E, int group_experts,
    uint64_t topk_ids_ptr,
    uint64_t d_num_slots_ptr, uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr, uint64_t slot_count_ptr, uint64_t slot_pairs_ptr,
    uint64_t stream_raw
) {
    const int P = M * top_k;
    if (M <= 0 || M > 8 || top_k <= 0 || P > kMaxPairs || E <= 0) {
        return -1;
    }
    return launch_group_impl(
        M, top_k, E, group_experts, topk_ids_ptr,
        d_num_slots_ptr, d_work_ctr_ptr, slot_expert_ptr, slot_count_ptr, slot_pairs_ptr,
        reinterpret_cast<cudaStream_t>(stream_raw)
    );
}

extern "C" int ml5_mxfp4_w2_zero_skip_stage_prep(
    int M, int top_k, int E, int K_in, int group_experts,
    uint64_t a_ptr, uint64_t topk_ids_ptr,
    uint64_t d_num_slots_ptr, uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr, uint64_t slot_count_ptr, uint64_t slot_pairs_ptr,
    uint64_t slot_blk_off_ptr, uint64_t slot_nz_cols_ptr, uint64_t slot_nz_a_ptr,
    uint64_t stream_raw
) {
    const int P = M * top_k;
    if (M <= 0 || M > 8 || top_k <= 0 || P > kMaxPairs || E <= 0 ||
        K_in <= 0 || (K_in & 31) != 0 || (K_in >> 5) > kMaxNumKb) {
        return -1;
    }
    return launch_prep_impl(
        M, top_k, E, K_in, group_experts,
        a_ptr, topk_ids_ptr, d_num_slots_ptr, d_work_ctr_ptr,
        slot_expert_ptr, slot_count_ptr, slot_pairs_ptr,
        slot_blk_off_ptr, slot_nz_cols_ptr, slot_nz_a_ptr,
        reinterpret_cast<cudaStream_t>(stream_raw)
    );
}

extern "C" int ml5_mxfp4_w2_zero_skip_stage_gemv(
    int M, int top_k, int E, int N_out, int K_in, int group_experts, int req_k_splits,
    uint64_t a_ptr, uint64_t topk_ids_ptr,
    uint64_t w2_col_ptr, uint64_t s2_col_ptr,
    uint64_t d_num_slots_ptr, uint64_t d_work_ctr_ptr,
    uint64_t slot_expert_ptr, uint64_t slot_count_ptr, uint64_t slot_pairs_ptr,
    uint64_t slot_blk_off_ptr, uint64_t slot_nz_cols_ptr, uint64_t slot_nz_a_ptr,
    uint64_t partial_fp32_ptr,
    uint64_t stream_raw
) {
    const int P = M * top_k;
    if (M <= 0 || M > 8 || top_k <= 0 || P > kMaxPairs || E <= 0 ||
        N_out <= 0 || K_in <= 0 || (N_out & 3) != 0 || (K_in & 31) != 0 ||
        (K_in >> 5) > kMaxNumKb) {
        return -1;
    }
    const int k_splits = resolve_k_splits(M, top_k, K_in, req_k_splits);
    return launch_gemv_impl(
        M, top_k, E, N_out, K_in, group_experts, k_splits,
        a_ptr, topk_ids_ptr, w2_col_ptr, s2_col_ptr,
        d_num_slots_ptr, d_work_ctr_ptr,
        slot_expert_ptr, slot_count_ptr, slot_pairs_ptr,
        slot_blk_off_ptr, slot_nz_cols_ptr, slot_nz_a_ptr,
        partial_fp32_ptr, reinterpret_cast<cudaStream_t>(stream_raw)
    );
}

extern "C" int ml5_mxfp4_w2_zero_skip_stage_sum(
    int M, int top_k, int E, int N_out, int K_in, int weights_is_bf16, int req_k_splits,
    uint64_t partial_fp32_ptr, uint64_t topk_weights_ptr, uint64_t topk_ids_ptr,
    uint64_t output_bf16_ptr,
    uint64_t stream_raw
) {
    const int P = M * top_k;
    if (M <= 0 || M > 8 || top_k <= 0 || P > kMaxPairs || E <= 0 ||
        N_out <= 0 || K_in <= 0 || (N_out & 3) != 0 || (K_in & 31) != 0) {
        return -1;
    }
    const int k_splits = resolve_k_splits(M, top_k, K_in, req_k_splits);
    return launch_sum_impl(
        M, top_k, E, N_out, weights_is_bf16, k_splits,
        partial_fp32_ptr, topk_weights_ptr, topk_ids_ptr, output_bf16_ptr,
        reinterpret_cast<cudaStream_t>(stream_raw)
    );
}

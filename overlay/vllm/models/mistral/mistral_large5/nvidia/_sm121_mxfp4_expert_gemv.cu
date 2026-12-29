// SPDX-License-Identifier: Apache-2.0
// Dedicated SM121 (GB10) zero-copy MXFP4 MoE w1 decode kernel (M <= 8).
//
// Reads Humming's ALREADY-RESIDENT repacked w13_weight and w13_weight_scale
// directly in place (+0.00 GiB extra VRAM) and fuses exact Mistral 5
// clamped_relu2 (or unfused identity BF16) into ONE single kernel launch
// (eliminating moe_align_block_size when paired with w2_zero_skip, Stream-K
// locks, global partial buffers, and separate reduce/activation launches).
//
// Key properties:
//   - Zero-copy in-place Humming layout:
//       w13_weight:       uint32[E, K/16, padded_N * 2]
//         -> [E, K/16, padded_N/64, 32 lanes, 4 uint32]
//         Each lane issues ONE 16-byte ld.global.cs.v4.u32 (512B = 4 exact
//         128B cache lines per warp) directly into registers (0 SMEM for W).
//       w13_weight_scale: uint8[E, K/32, padded_N]
//         -> [E, K/32, padded_N/64, 8 groups, 8 bytes]
//         Each lane (group = lane >> 2) reads 8 contiguous E8M0 bytes
//         (64B/warp coalesced, 0 SMEM for scales).
//     Supports BOTH Humming use_native_dequant=0 (interleave_mode=3) and
//     use_native_dequant=1 (CUDA >= 13.2 native cvt.rn.bf16x2.e2m1x2).
//   - Flipped Tensor Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32):
//       W is the M=16 operand (4 tiles x 16 = 64 output rows per warp),
//       X is the N=8 operand (up to R <= 8 tokens sharing the same expert
//       computed in a single weight read, zero M-padding waste).
//   - Exact IEEE FP32 group-32 scale-and-accumulate:
//       E2M1 -> BF16 dequant is 100% bit-exact (all 16 values fit in BF16
//       with zero rounding error); 2 k16 MMAs accumulate each k32 group in
//       FP32, then fmaf(t, e8m0_to_f32(s), acc) applies exact power-of-two
//       E8M0 scaling in FP32 (strictly immune to BF16 subnormal flushing at
//       small E8M0 scales and immune to Humming Stream-K BF16 slice rounding).
//   - Exact clamped_relu2 epilogue matching Humming's gmem_writer.cuh:
//       x_bf16 = bf16(acc_f32);
//       r = (x_bf16 > 0) ? bf16(limit * tanh.approx.f32(x_bf16 * inv_limit)) : 0;
//       y = bf16(r * r);
//   - Single-launch, 100% deterministic (fixed-order FP32 reduction across
//     warps 0..WARPS_K-1), static grid, zero host syncs, zero global scratch,
//     100% CUDA-graph safe for dynamic routing, -1 padding rows, and repeated
//     experts (R > 8 splits cleanly into multiple slots).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

static constexpr int kMaxM = 8;
static constexpr int kMaxPairs = 128;
static constexpr int kMaxSlotR = 8;
static constexpr int kFastOpenSlotCap = 1024;

// Native PTX 9.2 cvt.rn.bf16x2.e2m1x2 availability (matches Humming dequant_native.cuh).
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define ML5_HAS_NATIVE_E2M1_BF16X2 1
#else
#define ML5_HAS_NATIVE_E2M1_BF16X2 0
#endif

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr)
    );
    return r;
}

__device__ __forceinline__ void prefetch_global_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
#else
    (void)ptr;
#endif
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

// Exact OCP MX E8M0 (float8_e8m0fnu) uint8 -> FP32 power-of-two scale:
//   s == 0   -> 2^(-127) (FP32 subnormal 0x00400000)
//   1..254   -> 2^(s - 127) ((uint32_t)s << 23)
//   s == 255 -> NaN (0x7FC00000)
__device__ __forceinline__ float e8m0_to_f32(uint32_t s) {
    uint32_t bits = (s == 0u) ? 0x00400000u
                              : ((s == 255u) ? 0x7FC00000u : (s << 23));
    return __uint_as_float(bits);
}

// Convert two E2M1 nibbles sitting in bits [15:12] (low) and [31:28] (high) of `v`
// into two exact normal BF16 values packed in a uint32_t.
// For every E2M1 code (0..15, including +-0.0 and subnormal +-0.5):
//   raw = (v & 0x80008000) | ((v & 0x70007000) >> 6)  ==  e2m1_val * 2^(-126)
//   mul.rn.bf16x2(raw, 0x7E807E80 /* 2^126 */)        ==  e2m1_val (exact, no FTZ!)
__device__ __forceinline__ uint32_t e2m1_top_nibbles_to_bf16x2(uint32_t v) {
    uint32_t raw = (v & 0x80008000u) | ((v & 0x70007000u) >> 6);
    uint32_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x7E807E80u));
#else
    __nv_bfloat162 r2 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    uint32_t sc_bits = 0x7E807E80u;
    __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&sc_bits);
    __nv_bfloat162 p2 = __hmul2(r2, s2);
    out = *reinterpret_cast<const uint32_t*>(&p2);
#endif
    return out;
}

// Decode one Humming-packed uint32_t (8 E2M1 nibbles) into the 4 operand-A
// bf16x2 registers {a0, a1, a2, a3} for mma.sync.aligned.m16n8k16.row.col.
//
// In Humming weight_repack_nk<4, 16, ...>:
//   - USE_NATIVE == false (interleave_mode=3):
//       nibble order in q_word is:
//         k=0: a0.lo, k=1: a2.lo, k=2: a1.lo, k=3: a3.lo,
//         k=4: a0.hi, k=5: a2.hi, k=6: a1.hi, k=7: a3.hi
//       so (q_word << 0/4/8/12) places (a3, a1, a2, a0) in bits [31:28, 15:12].
//   - USE_NATIVE == true:
//       byte 0 -> a0, byte 1 -> a2, byte 2 -> a1, byte 3 -> a3.
template <bool USE_NATIVE>
__device__ __forceinline__ void decode_humming_e2m1_x8(
    uint32_t q_word,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if constexpr (USE_NATIVE) {
#if ML5_HAS_NATIVE_E2M1_BF16X2
        asm volatile(
            "{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
            "cvt.rn.bf16x2.e2m1x2 %0, b0; "
            "cvt.rn.bf16x2.e2m1x2 %1, b1; "
            "cvt.rn.bf16x2.e2m1x2 %2, b2; "
            "cvt.rn.bf16x2.e2m1x2 %3, b3; }"
            : "=r"(a0), "=r"(a2), "=r"(a1), "=r"(a3)
            : "r"(q_word)
        );
#else
        uint32_t b0 = q_word & 0xFFu;
        uint32_t b1 = (q_word >> 8) & 0xFFu;
        uint32_t b2 = (q_word >> 16) & 0xFFu;
        uint32_t b3 = (q_word >> 24) & 0xFFu;
        a0 = e2m1_top_nibbles_to_bf16x2(((b0 & 0x0Fu) << 12) | ((b0 & 0xF0u) << 24));
        a2 = e2m1_top_nibbles_to_bf16x2(((b1 & 0x0Fu) << 12) | ((b1 & 0xF0u) << 24));
        a1 = e2m1_top_nibbles_to_bf16x2(((b2 & 0x0Fu) << 12) | ((b2 & 0xF0u) << 24));
        a3 = e2m1_top_nibbles_to_bf16x2(((b3 & 0x0Fu) << 12) | ((b3 & 0xF0u) << 24));
#endif
    } else {
        a3 = e2m1_top_nibbles_to_bf16x2(q_word);
        a1 = e2m1_top_nibbles_to_bf16x2(q_word << 4);
        a2 = e2m1_top_nibbles_to_bf16x2(q_word << 8);
        a0 = e2m1_top_nibbles_to_bf16x2(q_word << 12);
    }
}

template <bool USE_NATIVE>
__device__ __forceinline__ void mma_k32_subtile(
    uint32_t q0, uint32_t q1,
    uint32_t b0_0, uint32_t b1_0,
    uint32_t b0_1, uint32_t b1_1,
    uint32_t s_lo_u8, uint32_t s_hi_u8,
    float& acc0, float& acc1, float& acc2, float& acc3
) {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    uint32_t a0, a1, a2, a3;

    decode_humming_e2m1_x8<USE_NATIVE>(q0, a0, a1, a2, a3);
    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0_0, b1_0);

    decode_humming_e2m1_x8<USE_NATIVE>(q1, a0, a1, a2, a3);
    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0_1, b1_1);

    float s_lo = e8m0_to_f32(s_lo_u8);
    float s_hi = e8m0_to_f32(s_hi_u8);
    acc0 = fmaf(t0, s_lo, acc0);
    acc1 = fmaf(t1, s_lo, acc1);
    acc2 = fmaf(t2, s_hi, acc2);
    acc3 = fmaf(t3, s_hi, acc3);
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    float y;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
#else
    y = tanhf(x);
#endif
    return y;
}

template <bool FUSE_CLAMPED_RELU2>
__device__ __forceinline__ uint16_t finalize_out_bf16(
    float acc, float limit, float inv_limit
) {
    __nv_bfloat16 b = __float2bfloat16_rn(acc);
    if constexpr (!FUSE_CLAMPED_RELU2) {
        return *reinterpret_cast<const uint16_t*>(&b);
    } else {
        float fx = __bfloat162float(b);
        if (fx <= 0.0f) {
            return 0u;  // exact +0.0 bf16
        }
        float r = __bfloat162float(__float2bfloat16_rn(limit * fast_tanh_f32(fx * inv_limit)));
        __nv_bfloat16 out = __float2bfloat16_rn(r * r);
        return *reinterpret_cast<const uint16_t*>(&out);
    }
}

struct SlotTable {
    int32_t exp[kMaxPairs];
    uint8_t cnt[kMaxPairs];
    uint8_t tok[kMaxPairs][kMaxSlotR];
    uint8_t pair[kMaxPairs][kMaxSlotR];
    int32_t ns;
};

struct PrepScratch {
    int32_t ids[kMaxPairs];
    int16_t open_slot[kFastOpenSlotCap];
    int32_t raw_exp[kMaxPairs];
    uint8_t raw_cnt[kMaxPairs];
    uint8_t raw_tok[kMaxPairs][kMaxSlotR];
    uint8_t raw_pair[kMaxPairs][kMaxSlotR];
};

// Build expert slot table in SMEM (with O(P) LPT bucket sort by R=8..1) and
// cooperatively zero any invalid (topk_ids < 0 or >= num_experts) rows in Y.
__device__ __forceinline__ void build_slots_and_zero_invalid(
    const int32_t* __restrict__ topk_ids,
    uint16_t* __restrict__ Y_u16,
    int M,
    int top_k,
    int P,
    int num_experts,
    int N,
    PrepScratch& prep,
    SlotTable& slots
) {
    const int tid = threadIdx.x;
    for (int i = tid; i < P; i += blockDim.x) {
        prep.ids[i] = __ldg(topk_ids + i);
    }
    if (num_experts <= kFastOpenSlotCap) {
        for (int i = tid; i < num_experts; i += blockDim.x) {
            prep.open_slot[i] = -1;
        }
    }
    __syncthreads();

    // Cooperatively zero invalid/padding rows of Y (each invalid p handled by one CTA).
    const int n_u4 = N >> 3;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int p = blockIdx.x; p < P; p += gridDim.x) {
        int eid = prep.ids[p];
        if (eid < 0 || eid >= num_experts) {
            uint4* y_row = reinterpret_cast<uint4*>(Y_u16 + (int64_t)p * N);
            for (int c = tid; c < n_u4; c += blockDim.x) {
                y_row[c] = zero4;
            }
        }
    }

    if (tid == 0) {
        int ns = 0;
        int p = 0;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k, ++p) {
                int eid = prep.ids[p];
                if (eid < 0 || eid >= num_experts) continue;
                int target = -1;
                if (num_experts <= kFastOpenSlotCap) {
                    target = static_cast<int>(prep.open_slot[eid]);
                } else {
                    for (int s = ns - 1; s >= 0; --s) {
                        if (prep.raw_exp[s] == eid && prep.raw_cnt[s] < kMaxSlotR) {
                            target = s;
                            break;
                        }
                    }
                }
                if (target >= 0) {
                    int c = static_cast<int>(prep.raw_cnt[target]);
                    prep.raw_tok[target][c] = static_cast<uint8_t>(m);
                    prep.raw_pair[target][c] = static_cast<uint8_t>(p);
                    c += 1;
                    prep.raw_cnt[target] = static_cast<uint8_t>(c);
                    if (c == kMaxSlotR && num_experts <= kFastOpenSlotCap) {
                        prep.open_slot[eid] = -1;
                    }
                } else {
                    prep.raw_exp[ns] = eid;
                    prep.raw_cnt[ns] = 1u;
                    prep.raw_tok[ns][0] = static_cast<uint8_t>(m);
                    prep.raw_pair[ns][0] = static_cast<uint8_t>(p);
                    if (num_experts <= kFastOpenSlotCap) {
                        prep.open_slot[eid] = static_cast<int16_t>(ns);
                    }
                    ns += 1;
                }
            }
        }

        // Stable O(ns) counting sort by R = 8 down to 1 (LPT).
        int bcnt[kMaxSlotR + 1] = {0};
        for (int i = 0; i < ns; ++i) {
            bcnt[prep.raw_cnt[i]] += 1;
        }
        int boff[kMaxSlotR + 1];
        int pos = 0;
        for (int r = kMaxSlotR; r >= 1; --r) {
            boff[r] = pos;
            pos += bcnt[r];
        }
        for (int i = 0; i < ns; ++i) {
            int c = static_cast<int>(prep.raw_cnt[i]);
            int dst = boff[c]++;
            slots.exp[dst] = prep.raw_exp[i];
            slots.cnt[dst] = static_cast<uint8_t>(c);
            for (int j = 0; j < c; ++j) {
                slots.tok[dst][j] = prep.raw_tok[i][j];
                slots.pair[dst][j] = prep.raw_pair[i][j];
            }
        }
        slots.ns = ns;
    }
    __syncthreads();
}

// Warp-level K-slice mainloop for one (eid, n64, kb_start..kb_end) tile.
// Computes 64 output rows (4 x 16) x R <= 8 tokens into 16 FP32 accumulators.
template <bool USE_NATIVE, bool PREFETCH_L2>
__device__ __forceinline__ void mxfp4_w1_warp_kloop(
    const uint32_t* __restrict__ x_row,   // nullptr if lane's group >= R
    const uint4* __restrict__ w_u4,
    const uint2* __restrict__ s_u2,
    int eid,
    int n64,
    int padded_n64,
    int K,
    int kb_start,
    int kb_end,
    int lane,
    float (&acc)[4][4]
) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = 0.0f;
        acc[i][1] = 0.0f;
        acc[i][2] = 0.0f;
        acc[i][3] = 0.0f;
    }
    if (kb_start >= kb_end) return;

    const int group = lane >> 2;  // 0..7
    const int tid   = lane & 3;   // 0..3
    const int k16_total = K >> 4;
    const int kb_total  = K >> 5;
    const int w_stride_u4 = padded_n64 * 32;  // uint4s per k16 row
    const int s_stride_u2 = padded_n64 * 8;   // uint2s per kb row

    const uint4* w_ptr =
        w_u4 + ((int64_t)eid * k16_total + (kb_start << 1)) * w_stride_u4
             + n64 * 32 + lane;
    const uint2* s_ptr =
        s_u2 + ((int64_t)eid * kb_total + kb_start) * s_stride_u2
             + n64 * 8 + group;

    uint4 q0_cur = ld_cs_u4(w_ptr);
    uint4 q1_cur = ld_cs_u4(w_ptr + w_stride_u4);
    uint2 sc_cur = __ldg(s_ptr);

    for (int kb = kb_start; kb < kb_end; ++kb) {
        uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint2 sc_nxt = make_uint2(0u, 0u);
        if (kb + 1 < kb_end) {
            const uint4* w_nxt = w_ptr + 2 * w_stride_u4;
            q0_nxt = ld_cs_u4(w_nxt);
            q1_nxt = ld_cs_u4(w_nxt + w_stride_u4);
            sc_nxt = __ldg(s_ptr + s_stride_u2);
        }
        if constexpr (PREFETCH_L2) {
            if (kb + 2 < kb_end && (lane & 7) == 0) {
                const uint4* w_pf = w_ptr + 4 * w_stride_u4;
                prefetch_global_l2(w_pf);
                prefetch_global_l2(w_pf + w_stride_u4);
            }
        }

        const int k_u32_base = (kb << 4) + tid;  // 16 uint32s = 32 bf16s per kb
        uint32_t b0_0 = (x_row != nullptr) ? __ldg(x_row + k_u32_base)      : 0u;
        uint32_t b1_0 = (x_row != nullptr) ? __ldg(x_row + k_u32_base + 4)  : 0u;
        uint32_t b0_1 = (x_row != nullptr) ? __ldg(x_row + k_u32_base + 8)  : 0u;
        uint32_t b1_1 = (x_row != nullptr) ? __ldg(x_row + k_u32_base + 12) : 0u;

        mma_k32_subtile<USE_NATIVE>(
            q0_cur.x, q1_cur.x, b0_0, b1_0, b0_1, b1_1,
            sc_cur.x & 0xFFu, (sc_cur.x >> 8) & 0xFFu,
            acc[0][0], acc[0][1], acc[0][2], acc[0][3]
        );
        mma_k32_subtile<USE_NATIVE>(
            q0_cur.y, q1_cur.y, b0_0, b1_0, b0_1, b1_1,
            (sc_cur.x >> 16) & 0xFFu, (sc_cur.x >> 24) & 0xFFu,
            acc[1][0], acc[1][1], acc[1][2], acc[1][3]
        );
        mma_k32_subtile<USE_NATIVE>(
            q0_cur.z, q1_cur.z, b0_0, b1_0, b0_1, b1_1,
            sc_cur.y & 0xFFu, (sc_cur.y >> 8) & 0xFFu,
            acc[2][0], acc[2][1], acc[2][2], acc[2][3]
        );
        mma_k32_subtile<USE_NATIVE>(
            q0_cur.w, q1_cur.w, b0_0, b1_0, b0_1, b1_1,
            (sc_cur.y >> 16) & 0xFFu, (sc_cur.y >> 24) & 0xFFu,
            acc[3][0], acc[3][1], acc[3][2], acc[3][3]
        );

        q0_cur = q0_nxt;
        q1_cur = q1_nxt;
        sc_cur = sc_nxt;
        w_ptr += 2 * w_stride_u4;
        s_ptr += s_stride_u2;
    }
}

// ============================================================================
// KERNEL A: CTA-level Split-K (WARPS_K = 2 or 4) -> deterministic SMEM reduce
// Single launch, zero global partials, full occupancy even at M=1 (U=10).
// ============================================================================
template <int WARPS_K, bool USE_NATIVE, bool FUSE_CLAMPED_RELU2, bool PREFETCH_L2>
__global__ void __launch_bounds__(WARPS_K * 32, (WARPS_K == 4 ? 4 : 6))
sm121_mxfp4_w1_ctak_kernel(
    const uint32_t* __restrict__ X_u32,    // [M, K/2] uint32 (bf16[M, K])
    const uint4* __restrict__ W_u4,        // [E, K/16, padded_N/64, 32] uint4
    const uint2* __restrict__ S_u2,        // [E, K/32, padded_N/64, 8] uint2
    const int32_t* __restrict__ topk_ids,  // [M, top_k] int32
    uint16_t* __restrict__ Y_u16,          // [M * top_k, N] bf16
    int M,
    int top_k,
    int num_experts,
    int N,
    int padded_N,
    int K,
    float clamp_limit,
    float inv_clamp_limit
) {
    __shared__ SlotTable slots;
    __shared__ alignas(16) union {
        PrepScratch prep;
        float red[WARPS_K][kMaxSlotR][68];  // +4 padding eliminates 4-way bank conflicts
    } scratch;

    const int P = M * top_k;
    build_slots_and_zero_invalid(
        topk_ids, Y_u16, M, top_k, P, num_experts, N, scratch.prep, slots
    );

    const int ns = slots.ns;
    const int num_n64 = (N + 63) >> 6;
    const int padded_n64 = padded_N >> 6;
    const int total_tasks = ns * num_n64;
    if (total_tasks == 0) return;

    const int tid_blk = threadIdx.x;
    const int warp    = tid_blk >> 5;
    const int lane    = tid_blk & 31;
    const int group   = lane >> 2;  // 0..7
    const int tid     = lane & 3;   // 0..3

    const int num_kb   = K >> 5;
    const int kb_start = (num_kb * warp) / WARPS_K;
    const int kb_end   = (num_kb * (warp + 1)) / WARPS_K;
    const int k_u32_stride = K >> 1;
    const int n_u32_stride = N >> 1;
    uint32_t* Y_u32 = reinterpret_cast<uint32_t*>(Y_u16);

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int s   = task / num_n64;
        const int n64 = task - s * num_n64;
        const int eid = slots.exp[s];
        const int R   = static_cast<int>(slots.cnt[s]);

        const uint32_t* x_row = nullptr;
        if (group < R) {
            int tok_m = static_cast<int>(slots.tok[s][group]);
            x_row = X_u32 + (int64_t)tok_m * k_u32_stride;
        }

        float acc[4][4];
        mxfp4_w1_warp_kloop<USE_NATIVE, PREFETCH_L2>(
            x_row, W_u4, S_u2, eid, n64, padded_n64, K, kb_start, kb_end, lane, acc
        );

        const int r0 = tid << 1;
        const int r1 = r0 + 1;
        #pragma unroll
        for (int i3 = 0; i3 < 4; ++i3) {
            int c_lo = (i3 << 4) + group;
            int c_hi = c_lo + 8;
            if (r0 < R) {
                scratch.red[warp][r0][c_lo] = acc[i3][0];
                scratch.red[warp][r0][c_hi] = acc[i3][2];
            }
            if (r1 < R) {
                scratch.red[warp][r1][c_lo] = acc[i3][1];
                scratch.red[warp][r1][c_hi] = acc[i3][3];
            }
        }
        __syncthreads();

        // Fixed-order deterministic FP32 reduction + optional fused clamped_relu2 +
        // coalesced 128B BF16 stores (32 lanes x uint32_t = 64 bf16s = 128B per row).
        const int total_pairs = R * 32;
        const int col_base = n64 << 6;
        for (int idx = tid_blk; idx < total_pairs; idx += WARPS_K * 32) {
            int r  = idx >> 5;
            int c2 = idx & 31;
            int col0 = col_base + (c2 << 1);
            if (col0 < N) {
                float s0 = scratch.red[0][r][c2 << 1];
                float s1 = scratch.red[0][r][(c2 << 1) + 1];
                #pragma unroll
                for (int w = 1; w < WARPS_K; ++w) {
                    s0 += scratch.red[w][r][c2 << 1];
                    s1 += scratch.red[w][r][(c2 << 1) + 1];
                }
                uint16_t b0 = finalize_out_bf16<FUSE_CLAMPED_RELU2>(s0, clamp_limit, inv_clamp_limit);
                uint16_t b1 = finalize_out_bf16<FUSE_CLAMPED_RELU2>(s1, clamp_limit, inv_clamp_limit);
                int pair_idx = static_cast<int>(slots.pair[s][r]);
                Y_u32[(int64_t)pair_idx * n_u32_stride + (col0 >> 1)] =
                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// KERNEL B: Warp-Independent (WARPS_K = 1, 4 independent warps/CTA)
// Zero __syncthreads() across the entire mainloop & epilogue; each warp owns
// a full (slot, n64) tile across all K, and 4 warps in a CTA stream 4 adjacent
// n64 tiles (2 KB contiguous LPDDR5x page) in lockstep.
// ============================================================================
template <bool USE_NATIVE, bool FUSE_CLAMPED_RELU2, bool PREFETCH_L2>
__global__ void __launch_bounds__(128, 4)
sm121_mxfp4_w1_warp1_kernel(
    const uint32_t* __restrict__ X_u32,
    const uint4* __restrict__ W_u4,
    const uint2* __restrict__ S_u2,
    const int32_t* __restrict__ topk_ids,
    uint16_t* __restrict__ Y_u16,
    int M,
    int top_k,
    int num_experts,
    int N,
    int padded_N,
    int K,
    float clamp_limit,
    float inv_clamp_limit
) {
    __shared__ SlotTable slots;
    __shared__ alignas(16) union {
        PrepScratch prep;
        uint16_t out_bf16[4][kMaxSlotR][68];
    } scratch;

    const int P = M * top_k;
    build_slots_and_zero_invalid(
        topk_ids, Y_u16, M, top_k, P, num_experts, N, scratch.prep, slots
    );

    const int ns = slots.ns;
    const int num_n64 = (N + 63) >> 6;
    const int padded_n64 = padded_N >> 6;
    const int total_tasks = ns * num_n64;
    if (total_tasks == 0) return;

    const int warp  = threadIdx.x >> 5;  // 0..3
    const int lane  = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid   = lane & 3;

    const int num_kb = K >> 5;
    const int k_u32_stride = K >> 1;
    const int n_u32_stride = N >> 1;
    uint32_t* Y_u32 = reinterpret_cast<uint32_t*>(Y_u16);

    const int global_warp = (blockIdx.x << 2) + warp;
    const int total_warps = gridDim.x << 2;

    for (int task = global_warp; task < total_tasks; task += total_warps) {
        const int s   = task / num_n64;
        const int n64 = task - s * num_n64;
        const int eid = slots.exp[s];
        const int R   = static_cast<int>(slots.cnt[s]);

        const uint32_t* x_row = nullptr;
        if (group < R) {
            int tok_m = static_cast<int>(slots.tok[s][group]);
            x_row = X_u32 + (int64_t)tok_m * k_u32_stride;
        }

        float acc[4][4];
        mxfp4_w1_warp_kloop<USE_NATIVE, PREFETCH_L2>(
            x_row, W_u4, S_u2, eid, n64, padded_n64, K, 0, num_kb, lane, acc
        );

        const int r0 = tid << 1;
        const int r1 = r0 + 1;
        #pragma unroll
        for (int i3 = 0; i3 < 4; ++i3) {
            int c_lo = (i3 << 4) + group;
            int c_hi = c_lo + 8;
            if (r0 < R) {
                scratch.out_bf16[warp][r0][c_lo] =
                    finalize_out_bf16<FUSE_CLAMPED_RELU2>(acc[i3][0], clamp_limit, inv_clamp_limit);
                scratch.out_bf16[warp][r0][c_hi] =
                    finalize_out_bf16<FUSE_CLAMPED_RELU2>(acc[i3][2], clamp_limit, inv_clamp_limit);
            }
            if (r1 < R) {
                scratch.out_bf16[warp][r1][c_lo] =
                    finalize_out_bf16<FUSE_CLAMPED_RELU2>(acc[i3][1], clamp_limit, inv_clamp_limit);
                scratch.out_bf16[warp][r1][c_hi] =
                    finalize_out_bf16<FUSE_CLAMPED_RELU2>(acc[i3][3], clamp_limit, inv_clamp_limit);
            }
        }
        __syncwarp();

        const int col0 = (n64 << 6) + (lane << 1);
        if (col0 < N) {
            for (int r = 0; r < R; ++r) {
                uint32_t pair2 = *reinterpret_cast<const uint32_t*>(
                    &scratch.out_bf16[warp][r][lane << 1]
                );
                int pair_idx = static_cast<int>(slots.pair[s][r]);
                Y_u32[(int64_t)pair_idx * n_u32_stride + (col0 >> 1)] = pair2;
            }
        }
        __syncwarp();
    }
}

template <bool USE_NATIVE, bool FUSE_CLAMPED_RELU2>
cudaError_t dispatch_variant(
    int variant,
    int M, int top_k, int num_experts, int N, int padded_N, int K,
    float clamp_limit, int num_sms,
    const uint32_t* X_u32,
    const uint4* W_u4,
    const uint2* S_u2,
    const int32_t* topk_ids,
    uint16_t* Y_u16,
    cudaStream_t stream
) {
    const int P = M * top_k;
    const int num_n64 = (N + 63) >> 6;
    const int max_tasks = P * num_n64;
    const float inv_limit = FUSE_CLAMPED_RELU2 ? (1.0f / clamp_limit) : 0.0f;

    // Auto selection: WK=4 for M <= 2 (saturates 48 SMs at U=10..15 with 12+ warps/SM),
    // WK=2 for M >= 3 (6 CTAs/SM = 12 warps/SM, 2x longer contiguous kb stream/warp,
    // half the CTA reduction syncs).
    int v = variant;
    if (v == 0) {
        v = (M <= 2) ? 1 : 2;
    }

    int sms = (num_sms > 0) ? num_sms : 48;

    switch (v) {
        case 1: {  // WK=4, no L2 prefetch
            int grid = sms * 4;
            if (max_tasks < grid) grid = max_tasks;
            if (grid < 1) grid = 1;
            sm121_mxfp4_w1_ctak_kernel<4, USE_NATIVE, FUSE_CLAMPED_RELU2, false>
                <<<grid, 128, 0, stream>>>(
                    X_u32, W_u4, S_u2, topk_ids, Y_u16,
                    M, top_k, num_experts, N, padded_N, K, clamp_limit, inv_limit
                );
            return cudaGetLastError();
        }
        case 2: {  // WK=2, no L2 prefetch
            int grid = sms * 6;
            if (max_tasks < grid) grid = max_tasks;
            if (grid < 1) grid = 1;
            sm121_mxfp4_w1_ctak_kernel<2, USE_NATIVE, FUSE_CLAMPED_RELU2, false>
                <<<grid, 64, 0, stream>>>(
                    X_u32, W_u4, S_u2, topk_ids, Y_u16,
                    M, top_k, num_experts, N, padded_N, K, clamp_limit, inv_limit
                );
            return cudaGetLastError();
        }
        case 3: {  // WK=1 (4 independent warps/CTA), no L2 prefetch
            int max_ctas = (max_tasks + 3) >> 2;
            int grid = sms * 4;
            if (max_ctas < grid) grid = max_ctas;
            if (grid < 1) grid = 1;
            sm121_mxfp4_w1_warp1_kernel<USE_NATIVE, FUSE_CLAMPED_RELU2, false>
                <<<grid, 128, 0, stream>>>(
                    X_u32, W_u4, S_u2, topk_ids, Y_u16,
                    M, top_k, num_experts, N, padded_N, K, clamp_limit, inv_limit
                );
            return cudaGetLastError();
        }
        case 4: {  // WK=4 + explicit L2 prefetch
            int grid = sms * 4;
            if (max_tasks < grid) grid = max_tasks;
            if (grid < 1) grid = 1;
            sm121_mxfp4_w1_ctak_kernel<4, USE_NATIVE, FUSE_CLAMPED_RELU2, true>
                <<<grid, 128, 0, stream>>>(
                    X_u32, W_u4, S_u2, topk_ids, Y_u16,
                    M, top_k, num_experts, N, padded_N, K, clamp_limit, inv_limit
                );
            return cudaGetLastError();
        }
        case 5: {  // WK=2 + explicit L2 prefetch
            int grid = sms * 6;
            if (max_tasks < grid) grid = max_tasks;
            if (grid < 1) grid = 1;
            sm121_mxfp4_w1_ctak_kernel<2, USE_NATIVE, FUSE_CLAMPED_RELU2, true>
                <<<grid, 64, 0, stream>>>(
                    X_u32, W_u4, S_u2, topk_ids, Y_u16,
                    M, top_k, num_experts, N, padded_N, K, clamp_limit, inv_limit
                );
            return cudaGetLastError();
        }
        case 6: {  // WK=1 + explicit L2 prefetch
            int max_ctas = (max_tasks + 3) >> 2;
            int grid = sms * 4;
            if (max_ctas < grid) grid = max_ctas;
            if (grid < 1) grid = 1;
            sm121_mxfp4_w1_warp1_kernel<USE_NATIVE, FUSE_CLAMPED_RELU2, true>
                <<<grid, 128, 0, stream>>>(
                    X_u32, W_u4, S_u2, topk_ids, Y_u16,
                    M, top_k, num_experts, N, padded_N, K, clamp_limit, inv_limit
                );
            return cudaGetLastError();
        }
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" int ml5_sm121_mxfp4_w1_gemv(
    int M,
    int top_k,
    int num_experts,
    int N,
    int padded_N,
    int K,
    int use_native_dequant,
    int fuse_clamped_relu2,
    float clamp_limit,
    int variant,
    int num_sms,
    uint64_t x_ptr,
    uint64_t w_ptr,
    uint64_t s_ptr,
    uint64_t topk_ids_ptr,
    uint64_t y_ptr,
    uint64_t stream_ptr
) {
    if (M <= 0 || M > kMaxM || top_k <= 0 || M * top_k > kMaxPairs ||
        num_experts <= 0 || N <= 0 || (N & 7) != 0 ||
        padded_N < N || (padded_N & 63) != 0 ||
        K <= 0 || (K & 31) != 0 ||
        (fuse_clamped_relu2 != 0 && !(clamp_limit > 0.0f))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const uint32_t* X_u32 = reinterpret_cast<const uint32_t*>(x_ptr);
    const uint4* W_u4 = reinterpret_cast<const uint4*>(w_ptr);
    const uint2* S_u2 = reinterpret_cast<const uint2*>(s_ptr);
    const int32_t* topk_ids = reinterpret_cast<const int32_t*>(topk_ids_ptr);
    uint16_t* Y_u16 = reinterpret_cast<uint16_t*>(y_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    cudaError_t err;
    if (use_native_dequant) {
        if (fuse_clamped_relu2) {
            err = dispatch_variant<true, true>(
                variant, M, top_k, num_experts, N, padded_N, K,
                clamp_limit, num_sms, X_u32, W_u4, S_u2, topk_ids, Y_u16, stream
            );
        } else {
            err = dispatch_variant<true, false>(
                variant, M, top_k, num_experts, N, padded_N, K,
                clamp_limit, num_sms, X_u32, W_u4, S_u2, topk_ids, Y_u16, stream
            );
        }
    } else {
        if (fuse_clamped_relu2) {
            err = dispatch_variant<false, true>(
                variant, M, top_k, num_experts, N, padded_N, K,
                clamp_limit, num_sms, X_u32, W_u4, S_u2, topk_ids, Y_u16, stream
            );
        } else {
            err = dispatch_variant<false, false>(
                variant, M, top_k, num_experts, N, padded_N, K,
                clamp_limit, num_sms, X_u32, W_u4, S_u2, topk_ids, Y_u16, stream
            );
        }
    }
    return static_cast<int>(err);
}

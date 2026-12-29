// Two-shot (Reduce-Scatter + All-Gather) and low-register / block-0-polled
// one-shot fused RoCEnante all-reduce + ML5 3-stream wide-residual kernels.
//
// Shares the exact RoCEnante pinned region, proxy thread, epoch, stage/tail
// counters, and timeout poison protocol of b12x.comm.roce.RoceOneshotAllReduce
// and _roce_wide_residual.cu so two-shot, one-shot, split start/finish, and
// standalone RoCEnante AR/AG interleave seamlessly in the same CUDA graph.
//
// Two-shot protocol (WORLD in {4, 8}, H=5632 -> kPacks=704, kSlicePacks=704/WORLD):
//   Phase 1 (seq1 = epoch + 1, slot1 = seq1 & 1, ctrl[4+slot1] bit 2 -> SCATTER):
//     - Kernel 1 (roce_wr_twoshot_rs_start_kernel):
//         Copies peer p's slice (p != rank) into send[slot1] + p * peer_bytes
//         (+ optional down_slice/gate_slice for GATHER_DG) and rings doorbell seq1.
//     - Kernel 2 (roce_wr_twoshot_rs_reduce_ag_start_kernel):
//         Block 0 ONLY polls peer flags for seq1; other blocks wait on GPU-local
//         ready_seq_ptr == 1. Reduces rank's own 1/WORLD slice in strict rank
//         order 0..WORLD-1 in FP32 (rounding to BF16 for BF16 updates, matching
//         one-shot rounding bit-for-bit) into send[slot2]. For GATHER_DG, also
//         scatters down_out/gate_out from recv[src][slot1] BEFORE ringing seq2
//         so no peer can advance to seq3 (reusing slot1) while slot1 is read.
//         Rings Phase 2 doorbell seq2 = epoch + 2 (slot2 = slot1 ^ 1, BROADCAST).
//   Phase 2 (seq2 = epoch + 2, slot2 = seq2 & 1, BROADCAST of slice_bytes):
//     - Kernel 3 (roce_wr_twoshot_finish_kernel, __launch_bounds__(704, 2) -> <=40 regs):
//         Block 0 ONLY polls peer flags for seq2; other blocks wait on GPU-local
//         ready_seq_ptr == 1. Reads own reduced slice from send[slot2] and
//         peers' reduced slices from recv[owner][slot2], runs wide-residual
//         write/read + RMSNorm (+ optional MXFP8 quant), and advances epoch = seq2.
//
// Wire bytes per rank at M=6, WORLD=8:
//   - FFN FP32:       7*16,896 + 7*16,896 = 236,544 B (~237 KB vs 946 KB one-shot)
//   - Mixer + Gather: 7*(8,448+3,840) + 7*8,448 = 145,152 B (~145 KB vs 500 KB one-shot)
//   - Mixer BF16:     7*8,448 + 7*8,448 = 118,272 B (~118 KB vs 473 KB one-shot)

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr int kHidden = 5632;
static constexpr int kPacks = kHidden / 8;       // 704 = 22 * 32
static constexpr int kWarps = kPacks / 32;       // 22
static constexpr int kStreams = 3;
static constexpr int kPackBytes = 16;
static constexpr int kP1Threads = 256;
static constexpr int kDownTotal = 1536;
static constexpr int kDownTotalPacks = kDownTotal / 8;  // 192 x 16B
static constexpr int kGateTotal = 512;
static constexpr int kGateTotalPacks = kGateTotal / 4;  // 128 x 16B

// Common valid-row prefix length from a GPU bool is_padding[num_tokens] mask
// (0 = valid, nonzero = padding), clamped to [1, num_tokens].
__device__ __forceinline__ int compute_valid_rows(uint64_t is_padding_ptr, int num_tokens) {
    if (is_padding_ptr == 0ull || num_tokens <= 1) {
        return num_tokens;
    }
    const uint8_t* pad = reinterpret_cast<const uint8_t*>(is_padding_ptr);
    int valid = num_tokens;
    while (valid > 1 && pad[valid - 1] != 0u) {
        --valid;
    }
    return valid;
}

template <int WORLD, bool UPDATE_FP32, bool GATHER_DG>
__device__ __forceinline__ int64_t compute_actual_full_bytes(int valid_rows) {
    constexpr int64_t kRowMixerBytes = UPDATE_FP32 ? (kHidden * 4) : (kHidden * 2);
    constexpr int64_t kRowGatherBytes = GATHER_DG
        ? ((kDownTotalPacks / WORLD) * kPackBytes + (kGateTotalPacks / WORLD) * kPackBytes)
        : 0;
    return static_cast<int64_t>(valid_rows) * (kRowMixerBytes + kRowGatherBytes);
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(uint64_t addr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(uint64_t addr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint32_t atomic_add_relaxed_gpu_u32(uint64_t addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val));
    return old;
}

__device__ __forceinline__ void st_release_gpu_u32(uint64_t addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint64_t addr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void fence_sc_sys() {
    asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_sc_gpu() {
    asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t spin_until_eq_acquire_sys(
    uint64_t addr, uint32_t expected, uint32_t limit) {
    uint32_t timed_out;
    asm volatile(
        "{\n"
        "  .reg .pred pending, expired;\n"
        "  .reg .b32 seen, polls;\n"
        "  mov.u32 polls, 0;\n"
        "  mov.u32 %0, 0;\n"
        "roce_ts_sys_wait:\n"
        "  ld.acquire.sys.global.u32 seen, [%1];\n"
        "  setp.ne.u32 pending, seen, %2;\n"
        "  @!pending bra roce_ts_sys_done;\n"
        "  add.u32 polls, polls, 1;\n"
        "  setp.ge.u32 expired, polls, %3;\n"
        "  @!expired bra roce_ts_sys_wait;\n"
        "  mov.u32 %0, 1;\n"
        "roce_ts_sys_done:\n"
        "}\n"
        : "=r"(timed_out)
        : "l"(addr), "r"(expected), "r"(limit)
        : "memory");
    return timed_out;
}

__device__ __forceinline__ void spin_until_eq_acquire_gpu(
    uint64_t addr, uint32_t expected) {
    asm volatile(
        "{\n"
        "  .reg .pred pending;\n"
        "  .reg .b32 seen;\n"
        "roce_ts_gpu_wait:\n"
        "  ld.acquire.gpu.global.u32 seen, [%0];\n"
        "  setp.ne.u32 pending, seen, %1;\n"
        "  @!pending bra roce_ts_gpu_done;\n"
        "  nanosleep.u32 64;\n"
        "  bra roce_ts_gpu_wait;\n"
        "roce_ts_gpu_done:\n"
        "}\n"
        :: "l"(addr), "r"(expected)
        : "memory");
}

__device__ __forceinline__ uint4 ld_global_v4_u32(uint64_t addr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4_u32(uint64_t addr) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
}

__device__ __forceinline__ uint4 ld_recv_v4_u32(uint64_t addr) {
#ifdef ROCE_WR_RECV_CG
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
#else
    return ld_relaxed_sys_v4_u32(addr);
#endif
}

__device__ __forceinline__ void st_global_v4_u32(uint64_t addr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

template <
    bool STREAMS_BF16,
    bool STORE_NORMED1,
    bool QUANTIZE1,
    bool READ2,
    bool STORE_NORMED2,
    bool QUANTIZE2,
    bool GATHER_DG>
__device__ __forceinline__ void zero_dead_wide_residual_outputs(
    int valid_rows,
    int num_tokens,
    int bidx,
    int gdim,
    int tidx,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* __restrict__ q1_ptr,
    uint64_t out2_base,
    uint8_t* __restrict__ q2_ptr,
    uint64_t down_out_base,
    uint64_t gate_out_base) {
    if (valid_rows >= num_tokens) {
        return;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const float4 zf4 = make_float4(0.f, 0.f, 0.f, 0.f);
    const uint2 z2 = make_uint2(0u, 0u);
    for (int row = valid_rows + bidx; row < num_tokens; row += gdim) {
        const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
        if constexpr (STREAMS_BF16) {
            const uint64_t row_out = new_streams_base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                st_global_v4_u32(row_out + ((int64_t)s * kPacks + tidx) * kPackBytes, z4);
            }
        } else {
            float* row_out =
                reinterpret_cast<float*>(new_streams_base) + (int64_t)row * (kStreams * kHidden);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                float* dp = row_out + (int64_t)s * kHidden + (int64_t)tidx * 8;
                *reinterpret_cast<float4*>(dp) = zf4;
                *reinterpret_cast<float4*>(dp + 4) = zf4;
            }
        }
        if constexpr (STORE_NORMED1) {
            st_global_v4_u32(out1_base + byte_off, z4);
        }
        if constexpr (QUANTIZE1) {
            *reinterpret_cast<uint2*>(q1_ptr + (int64_t)row * kHidden + (int64_t)tidx * 8) = z2;
        }
        if constexpr (READ2) {
            if constexpr (STORE_NORMED2) {
                st_global_v4_u32(out2_base + byte_off, z4);
            }
            if constexpr (QUANTIZE2) {
                *reinterpret_cast<uint2*>(
                    q2_ptr + (int64_t)row * kHidden + (int64_t)tidx * 8) = z2;
            }
        }
        if constexpr (GATHER_DG) {
            if (tidx < kDownTotalPacks) {
                st_global_v4_u32(
                    down_out_base + ((int64_t)row * kDownTotalPacks + tidx) * kPackBytes, z4);
            } else if (tidx < kDownTotalPacks + kGateTotalPacks) {
                const int g_idx = tidx - kDownTotalPacks;
                st_global_v4_u32(
                    gate_out_base + ((int64_t)row * kGateTotalPacks + g_idx) * kPackBytes, z4);
            }
        }
    }
}

__device__ __forceinline__ void unpack_bf16x8(uint4 p, float out[8]) {
    const uint32_t w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
        float2 f2 = __bfloat1622float2(b2);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

__device__ __forceinline__ void accum_bf16x8(uint4 p, float acc[8]) {
    const uint32_t w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
        float2 f2 = __bfloat1622float2(b2);
        acc[2 * i] += f2.x;
        acc[2 * i + 1] += f2.y;
    }
}

__device__ __forceinline__ void unpack_f32x8(uint4 lo, uint4 hi, float out[8]) {
    out[0] = __uint_as_float(lo.x);
    out[1] = __uint_as_float(lo.y);
    out[2] = __uint_as_float(lo.z);
    out[3] = __uint_as_float(lo.w);
    out[4] = __uint_as_float(hi.x);
    out[5] = __uint_as_float(hi.y);
    out[6] = __uint_as_float(hi.z);
    out[7] = __uint_as_float(hi.w);
}

__device__ __forceinline__ void accum_f32x8(uint4 lo, uint4 hi, float acc[8]) {
    acc[0] += __uint_as_float(lo.x);
    acc[1] += __uint_as_float(lo.y);
    acc[2] += __uint_as_float(lo.z);
    acc[3] += __uint_as_float(lo.w);
    acc[4] += __uint_as_float(hi.x);
    acc[5] += __uint_as_float(hi.y);
    acc[6] += __uint_as_float(hi.z);
    acc[7] += __uint_as_float(hi.w);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat16 lo = __float2bfloat16_rn(in[2 * i]);
        __nv_bfloat16 hi = __float2bfloat16_rn(in[2 * i + 1]);
        __nv_bfloat162 b2 = __halves2bfloat162(lo, hi);
        w[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int WORLD, int RAILS>
__device__ __forceinline__ void block0_wait_for_peers(
    int bidx,
    int gdim,
    int tidx,
    int rank,
    int64_t slot,
    uint32_t seq,
    uint32_t descriptor,
    uint64_t flag_base,
    int flag_stride,
    uint64_t ctrl_base,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t ready_seq_ptr) {
    if (bidx == 0) {
        if (tidx < WORLD * RAILS) {
            int peer = tidx / RAILS;
            int rail = tidx - peer * RAILS;
            if (peer != rank) {
                uint64_t flag_addr = flag_base
                    + (((int64_t)peer * 2 + slot) * RAILS + rail) * (int64_t)flag_stride;
                uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, seq ^ descriptor, spin_limit);
                if (timed_out != 0u) {
                    st_relaxed_sys_u32(ctrl_base + 12, static_cast<uint32_t>(peer));
                    st_relaxed_sys_u32(ctrl_base + 24, static_cast<uint32_t>(rail));
                    st_relaxed_sys_u32(ctrl_base + 28, seq);
                    fence_sc_sys();
                    st_relaxed_sys_u32(ctrl_base + 8, 1u);
                    st_release_gpu_u32(poison_ptr, 1u);
                }
            }
        }
        __syncthreads();
        if (tidx == 0 && gdim > 1) {
            // Kernel-local latch, cleared by the last CTA. This kernel can
            // be skipped for an entire epoch cycle, so seq is not a safe tag.
            // Release unconditionally (including on timeout, after poison_ptr
            // is written) so blocks 1..gdim-1 never deadlock on timeout.
            st_release_gpu_u32(ready_seq_ptr, 1u);
        }
    } else {
        if (tidx == 0) {
            spin_until_eq_acquire_gpu(ready_seq_ptr, 1u);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void store_mxfp8_pack(
    const float out_f[8],
    uint8_t* q_ptr,
    uint8_t* scale_ptr,
    int row,
    int tidx,
    int lane) {
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_max = fmaxf(local_max, fabsf(out_f[i]));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    int32_t bits = __float_as_int(local_max * (1.0f / 448.0f));
    int32_t exponent = (bits >> 23) & 0xFF;
    int32_t mantissa = bits & 0x7FFFFF;
    int32_t round_up = (mantissa != 0) && ((exponent != 0) || (mantissa > 0x400000));
    int32_t e8m0 = exponent + round_up;
    if (e8m0 > 254) e8m0 = 254;
    float inv_scale = (e8m0 == 0) ? 0.0f : __int_as_float((254 - e8m0) << 23);

    uint8_t qbytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float qv = fminf(fmaxf(out_f[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 fp8(qv);
        qbytes[i] = *reinterpret_cast<const uint8_t*>(&fp8);
    }
    uint2 qvec = *reinterpret_cast<const uint2*>(qbytes);
    *reinterpret_cast<uint2*>(q_ptr + (int64_t)row * kHidden + (int64_t)tidx * 8) = qvec;

    if ((lane & 3) == 0) {
        int group = tidx >> 2;
        int64_t sf_offs = (int64_t)(group & 3)
            + (int64_t)(group >> 2) * 512
            + (int64_t)(row & 31) * 16
            + (int64_t)((row & 127) >> 5) * 4
            + (int64_t)(row >> 7) * 128 * (kHidden / 32);
        scale_ptr[sf_offs] = static_cast<uint8_t>(e8m0);
    }
}

// ============================================================================
// Low-register wide-residual stream write/read + RMSNorm (+ MXFP8 quant)
// device helper shared by:
//   - Two-shot Kernel 3 (roce_wr_twoshot_finish_kernel)
//   - One-shot low-reg / block-0-polled kernel (roce_fused_wide_residual_lowreg_kernel)
//
// Keeps register pressure <= 40 regs/thread under __launch_bounds__(704, 2):
//   - Scalar write/retention/read coefficients live in __shared__ (0 persistent regs).
//   - No StreamPrefetch / gamma prefetch held live across the RDMA wait.
//   - Stream update processes 2 elements at a time in-place inside uint4 (no xv[8]).
//   - mix1 (and mix2) are packed into 4-reg uint4 BF16x8 before RMSNorm scale/store.
// ============================================================================
template <
    bool STREAMS_BF16,
    bool STORE_NORMED1,
    bool QUANTIZE1,
    bool READ2,
    bool STORE_NORMED2,
    bool QUANTIZE2>
__device__ __forceinline__ void apply_wide_residual_row_lowreg(
    int row,
    int tidx,
    int warp,
    int lane,
    const float acc[8],
    const float s_w[kStreams],
    const float s_ret[kStreams],
    const float s_r1[kStreams],
    const float s_r2[kStreams],
    float smem1[kWarps],
    float smem2[kWarps],
    uint64_t streams_base,
    uint64_t new_streams_base,
    uint64_t weight1_base,
    float eps1,
    uint64_t out1_base,
    uint8_t* __restrict__ q1_ptr,
    uint8_t* __restrict__ scale1_ptr,
    uint64_t weight2_base,
    float eps2,
    uint64_t out2_base,
    uint8_t* __restrict__ q2_ptr,
    uint8_t* __restrict__ scale2_ptr) {

    const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
    float mix1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mix2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (STREAMS_BF16) {
        const uint64_t row_in = streams_base + (int64_t)row * (kStreams * kHidden * 2);
        const uint64_t row_out = new_streams_base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int64_t s_off = ((int64_t)s * kPacks + tidx) * kPackBytes;
            uint4 raw = ld_global_v4_u32(row_in + s_off);
            const float ws = s_w[s];
            const float rs = s_ret[s];
            const float f1 = s_r1[s];
            const float f2_r = READ2 ? s_r2[s] : 0.0f;
            uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&rw[i]);
                float2 fv = __bfloat1622float2(b2);
                __nv_bfloat16 h0 = __float2bfloat16_rn(fmaf(acc[2 * i], ws, fv.x * rs));
                __nv_bfloat16 h1 = __float2bfloat16_rn(fmaf(acc[2 * i + 1], ws, fv.y * rs));
                float x0 = __bfloat162float(h0);
                float x1 = __bfloat162float(h1);
                mix1[2 * i] = fmaf(f1, x0, mix1[2 * i]);
                mix1[2 * i + 1] = fmaf(f1, x1, mix1[2 * i + 1]);
                if constexpr (READ2) {
                    mix2[2 * i] = fmaf(f2_r, x0, mix2[2 * i]);
                    mix2[2 * i + 1] = fmaf(f2_r, x1, mix2[2 * i + 1]);
                }
                __nv_bfloat162 out2 = __halves2bfloat162(h0, h1);
                rw[i] = *reinterpret_cast<const uint32_t*>(&out2);
            }
            st_global_v4_u32(row_out + s_off, make_uint4(rw[0], rw[1], rw[2], rw[3]));
        }
    } else {
        const float* row_in =
            reinterpret_cast<const float*>(streams_base) + (int64_t)row * (kStreams * kHidden);
        float* row_out =
            reinterpret_cast<float*>(new_streams_base) + (int64_t)row * (kStreams * kHidden);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float ws = s_w[s];
            const float rs = s_ret[s];
            const float f1 = s_r1[s];
            const float f2_r = READ2 ? s_r2[s] : 0.0f;
            const float* sp = row_in + (int64_t)s * kHidden + (int64_t)tidx * 8;
            float* dp = row_out + (int64_t)s * kHidden + (int64_t)tidx * 8;

            float4 lo = *reinterpret_cast<const float4*>(sp);
            lo.x = fmaf(acc[0], ws, lo.x * rs);
            lo.y = fmaf(acc[1], ws, lo.y * rs);
            lo.z = fmaf(acc[2], ws, lo.z * rs);
            lo.w = fmaf(acc[3], ws, lo.w * rs);
            *reinterpret_cast<float4*>(dp) = lo;
            mix1[0] = fmaf(f1, lo.x, mix1[0]);
            mix1[1] = fmaf(f1, lo.y, mix1[1]);
            mix1[2] = fmaf(f1, lo.z, mix1[2]);
            mix1[3] = fmaf(f1, lo.w, mix1[3]);
            if constexpr (READ2) {
                mix2[0] = fmaf(f2_r, lo.x, mix2[0]);
                mix2[1] = fmaf(f2_r, lo.y, mix2[1]);
                mix2[2] = fmaf(f2_r, lo.z, mix2[2]);
                mix2[3] = fmaf(f2_r, lo.w, mix2[3]);
            }

            float4 hi = *reinterpret_cast<const float4*>(sp + 4);
            hi.x = fmaf(acc[4], ws, hi.x * rs);
            hi.y = fmaf(acc[5], ws, hi.y * rs);
            hi.z = fmaf(acc[6], ws, hi.z * rs);
            hi.w = fmaf(acc[7], ws, hi.w * rs);
            *reinterpret_cast<float4*>(dp + 4) = hi;
            mix1[4] = fmaf(f1, hi.x, mix1[4]);
            mix1[5] = fmaf(f1, hi.y, mix1[5]);
            mix1[6] = fmaf(f1, hi.z, mix1[6]);
            mix1[7] = fmaf(f1, hi.w, mix1[7]);
            if constexpr (READ2) {
                mix2[4] = fmaf(f2_r, hi.x, mix2[4]);
                mix2[5] = fmaf(f2_r, hi.y, mix2[5]);
                mix2[6] = fmaf(f2_r, hi.z, mix2[6]);
                mix2[7] = fmaf(f2_r, hi.w, mix2[7]);
            }
        }
    }

    // Round mix1 (+ mix2) to BF16, pack into 4-register uint4, and reduce sum-of-squares.
    uint32_t m1_w[4];
    float ss1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat16 h0 = __float2bfloat16_rn(mix1[2 * i]);
        __nv_bfloat16 h1 = __float2bfloat16_rn(mix1[2 * i + 1]);
        float v0 = __bfloat162float(h0);
        float v1 = __bfloat162float(h1);
        ss1 += v0 * v0;
        ss1 += v1 * v1;
        __nv_bfloat162 b2 = __halves2bfloat162(h0, h1);
        m1_w[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    ss1 = warp_sum(ss1);
    if (lane == 0) {
        smem1[warp] = ss1;
    }

    uint32_t m2_w[4] = {0u, 0u, 0u, 0u};
    if constexpr (READ2) {
        float ss2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat16 h0 = __float2bfloat16_rn(mix2[2 * i]);
            __nv_bfloat16 h1 = __float2bfloat16_rn(mix2[2 * i + 1]);
            float v0 = __bfloat162float(h0);
            float v1 = __bfloat162float(h1);
            ss2 += v0 * v0;
            ss2 += v1 * v1;
            __nv_bfloat162 b2 = __halves2bfloat162(h0, h1);
            m2_w[i] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        ss2 = warp_sum(ss2);
        if (lane == 0) {
            smem2[warp] = ss2;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float bsum1 = (lane < kWarps) ? smem1[lane] : 0.0f;
        bsum1 = warp_sum(bsum1);
        if (lane == 0) {
            smem1[0] = rsqrtf(__fdiv_rn(bsum1, static_cast<float>(kHidden)) + eps1);
        }
        if constexpr (READ2) {
            float bsum2 = (lane < kWarps) ? smem2[lane] : 0.0f;
            bsum2 = warp_sum(bsum2);
            if (lane == 0) {
                smem2[0] = rsqrtf(__fdiv_rn(bsum2, static_cast<float>(kHidden)) + eps2);
            }
        }
    }
    __syncthreads();

    // Output 1: load gamma1 lazily right when needed (m1_w is only 4 regs).
    {
        const float inv1 = smem1[0];
        uint4 g1_raw = ld_global_v4_u32(weight1_base + (int64_t)tidx * kPackBytes);
        const uint32_t gw[4] = {g1_raw.x, g1_raw.y, g1_raw.z, g1_raw.w};
        if constexpr (QUANTIZE1) {
            float out1_f[8];
            uint32_t ow[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 mv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m1_w[i]));
                float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[i]));
                __nv_bfloat16 h0 = __float2bfloat16_rn(mv.x * inv1 * gv.x);
                __nv_bfloat16 h1 = __float2bfloat16_rn(mv.y * inv1 * gv.y);
                out1_f[2 * i] = __bfloat162float(h0);
                out1_f[2 * i + 1] = __bfloat162float(h1);
                __nv_bfloat162 b2 = __halves2bfloat162(h0, h1);
                ow[i] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            if constexpr (STORE_NORMED1) {
                st_global_v4_u32(out1_base + byte_off, make_uint4(ow[0], ow[1], ow[2], ow[3]));
            }
            store_mxfp8_pack(out1_f, q1_ptr, scale1_ptr, row, tidx, lane);
        } else if constexpr (STORE_NORMED1) {
            uint32_t ow[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 mv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m1_w[i]));
                float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[i]));
                __nv_bfloat16 h0 = __float2bfloat16_rn(mv.x * inv1 * gv.x);
                __nv_bfloat16 h1 = __float2bfloat16_rn(mv.y * inv1 * gv.y);
                __nv_bfloat162 b2 = __halves2bfloat162(h0, h1);
                ow[i] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            st_global_v4_u32(out1_base + byte_off, make_uint4(ow[0], ow[1], ow[2], ow[3]));
        }
    }

    // Output 2 (if READ2): m1_w & g1_raw are dead here.
    if constexpr (READ2) {
        const float inv2 = smem2[0];
        uint4 g2_raw = ld_global_v4_u32(weight2_base + (int64_t)tidx * kPackBytes);
        const uint32_t gw[4] = {g2_raw.x, g2_raw.y, g2_raw.z, g2_raw.w};
        if constexpr (QUANTIZE2) {
            float out2_f[8];
            uint32_t ow[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 mv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m2_w[i]));
                float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[i]));
                __nv_bfloat16 h0 = __float2bfloat16_rn(mv.x * inv2 * gv.x);
                __nv_bfloat16 h1 = __float2bfloat16_rn(mv.y * inv2 * gv.y);
                out2_f[2 * i] = __bfloat162float(h0);
                out2_f[2 * i + 1] = __bfloat162float(h1);
                __nv_bfloat162 b2 = __halves2bfloat162(h0, h1);
                ow[i] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            if constexpr (STORE_NORMED2) {
                st_global_v4_u32(out2_base + byte_off, make_uint4(ow[0], ow[1], ow[2], ow[3]));
            }
            store_mxfp8_pack(out2_f, q2_ptr, scale2_ptr, row, tidx, lane);
        } else if constexpr (STORE_NORMED2) {
            uint32_t ow[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 mv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m2_w[i]));
                float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[i]));
                __nv_bfloat16 h0 = __float2bfloat16_rn(mv.x * inv2 * gv.x);
                __nv_bfloat16 h1 = __float2bfloat16_rn(mv.y * inv2 * gv.y);
                __nv_bfloat162 b2 = __halves2bfloat162(h0, h1);
                ow[i] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            st_global_v4_u32(out2_base + byte_off, make_uint4(ow[0], ow[1], ow[2], ow[3]));
        }
    }
}

// ============================================================================
// TWO-SHOT KERNEL 1: Phase 1 Reduce-Scatter Stage + Doorbell (ctrl[4+slot] bit 2)
//
// When VLLM_ROCENANTE_WIDE_VALID_ROWS=1 dynamically shortens valid_rows so that
// actual_full_bytes < min_twoshot_bytes, this kernel automatically falls back
// to one-shot BROADCAST staging (clearing bit 2, K2 skips, and
// K3 finishes in one-shot mode advancing epoch += 1) with zero host sync.
// ============================================================================
template <int WORLD, bool UPDATE_FP32, bool GATHER_DG>
__global__ void __launch_bounds__(kP1Threads, 4) roce_wr_twoshot_rs_start_kernel(
    const uint64_t update_base,
    const int num_tokens,
    const int rank,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const uint64_t epoch_ptr,
    const uint64_t stage_counter_ptr,
    const uint64_t poison_ptr,
    const uint64_t down_in_base,
    const uint64_t gate_in_base,
    const uint64_t is_padding_ptr,
    const int64_t min_twoshot_bytes) {

    static_assert(kPacks % WORLD == 0, "WORLD must divide kPacks (704)");
    static_assert(
        !GATHER_DG || (!UPDATE_FP32 && kDownTotalPacks % WORLD == 0 && kGateTotalPacks % WORLD == 0),
        "Invalid GATHER_DG configuration");

    constexpr int kSlicePacks = kPacks / WORLD;  // 88 @ TP8, 176 @ TP4
    constexpr int kElemBytes = UPDATE_FP32 ? 32 : 16;
    constexpr int kDownSlicePacks = kDownTotalPacks / WORLD;  // 24 @ TP8, 48 @ TP4
    constexpr int kGateSlicePacks = kGateTotalPacks / WORLD;  // 16 @ TP8, 32 @ TP4

    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }

    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;
    const int stride = gdim * kP1Threads;

    const int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);
    const int64_t actual_full_bytes =
        compute_actual_full_bytes<WORLD, UPDATE_FP32, GATHER_DG>(valid_rows);
    const bool do_twoshot = (actual_full_bytes >= min_twoshot_bytes);

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq1 = epoch + 1u;
    const int64_t slot1 = static_cast<int64_t>(seq1 & 1u);
    const uint64_t send_slot1 = send_base + slot1 * slot_bytes;

    const int64_t down_bytes =
        GATHER_DG ? (static_cast<int64_t>(valid_rows) * kDownSlicePacks * kPackBytes) : 0;
    const int64_t gate_bytes =
        GATHER_DG ? (static_cast<int64_t>(valid_rows) * kGateSlicePacks * kPackBytes) : 0;

    uint32_t nbytes_u32 = 0u;
    if (do_twoshot) {
        const int64_t slice_bytes = static_cast<int64_t>(valid_rows) * kSlicePacks * kElemBytes;
        const int64_t peer_bytes = slice_bytes + down_bytes + gate_bytes;
        nbytes_u32 = static_cast<uint32_t>(peer_bytes);

        // 1. Copy each peer's 1/WORLD slice (p != rank) for valid rows into send[slot1] + p * peer_bytes.
        const int total_packs = valid_rows * kPacks;
        for (int idx = bidx * kP1Threads + tidx; idx < total_packs; idx += stride) {
            const int row = idx / kPacks;
            const int col = idx - row * kPacks;
            const int p = col / kSlicePacks;
            if (p == rank) {
                continue;
            }
            const int local_c = col - p * kSlicePacks;
            const int64_t dst_off =
                (int64_t)p * peer_bytes + ((int64_t)row * kSlicePacks + local_c) * kElemBytes;
            if constexpr (UPDATE_FP32) {
                const int64_t src_off = (int64_t)idx * 32;
                uint4 lo = ld_global_v4_u32(update_base + src_off);
                uint4 hi = ld_global_v4_u32(update_base + src_off + kPackBytes);
                st_global_v4_u32(send_slot1 + dst_off, lo);
                st_global_v4_u32(send_slot1 + dst_off + kPackBytes, hi);
            } else {
                const int64_t src_off = (int64_t)idx * 16;
                uint4 v = ld_global_v4_u32(update_base + src_off);
                st_global_v4_u32(send_slot1 + dst_off, v);
            }
        }

        // 2. If GATHER_DG, read local down_slice/gate_slice ONCE and replicate into
        // each peer's contiguous scatter packet [slice_p | down_slice | gate_slice].
        if constexpr (GATHER_DG) {
            constexpr int kGatherPerRow = kDownSlicePacks + kGateSlicePacks;
            const int total_g = valid_rows * kGatherPerRow;
            for (int g_idx = bidx * kP1Threads + tidx; g_idx < total_g; g_idx += stride) {
                const int row = g_idx / kGatherPerRow;
                const int col = g_idx - row * kGatherPerRow;
                uint4 v;
                int64_t tail_off;
                if (col < kDownSlicePacks) {
                    const int64_t d_off = ((int64_t)row * kDownSlicePacks + col) * kPackBytes;
                    v = ld_global_v4_u32(down_in_base + d_off);
                    tail_off = slice_bytes + d_off;
                } else {
                    const int gp = col - kDownSlicePacks;
                    const int64_t g_off = ((int64_t)row * kGateSlicePacks + gp) * kPackBytes;
                    v = ld_global_v4_u32(gate_in_base + g_off);
                    tail_off = slice_bytes + down_bytes + g_off;
                }
#pragma unroll
                for (int p = 0; p < WORLD; ++p) {
                    if (p != rank) {
                        st_global_v4_u32(send_slot1 + (int64_t)p * peer_bytes + tail_off, v);
                    }
                }
            }
        }
    } else {
        // Dynamic one-shot BROADCAST layout on valid rows [0, valid_rows):
        //   [mixer_bytes | down_bytes | gate_bytes]
        const int64_t mixer_bytes = static_cast<int64_t>(valid_rows) * kPacks * kElemBytes;
        const int64_t off_down = mixer_bytes;
        const int64_t off_gate = mixer_bytes + down_bytes;
        nbytes_u32 = static_cast<uint32_t>(actual_full_bytes);

        const int total_packs = valid_rows * kPacks;
        for (int idx = bidx * kP1Threads + tidx; idx < total_packs; idx += stride) {
            if constexpr (UPDATE_FP32) {
                const int64_t off = (int64_t)idx * 32;
                uint4 lo = ld_global_v4_u32(update_base + off);
                uint4 hi = ld_global_v4_u32(update_base + off + kPackBytes);
                st_global_v4_u32(send_slot1 + off, lo);
                st_global_v4_u32(send_slot1 + off + kPackBytes, hi);
            } else {
                const int64_t off = (int64_t)idx * 16;
                st_global_v4_u32(send_slot1 + off, ld_global_v4_u32(update_base + off));
            }
        }
        if constexpr (GATHER_DG) {
            constexpr int kGatherPerRow = kDownSlicePacks + kGateSlicePacks;
            const int total_g = valid_rows * kGatherPerRow;
            for (int g_idx = bidx * kP1Threads + tidx; g_idx < total_g; g_idx += stride) {
                const int row = g_idx / kGatherPerRow;
                const int col = g_idx - row * kGatherPerRow;
                if (col < kDownSlicePacks) {
                    const int64_t d_off = ((int64_t)row * kDownSlicePacks + col) * kPackBytes;
                    st_global_v4_u32(
                        send_slot1 + off_down + d_off, ld_global_v4_u32(down_in_base + d_off));
                } else {
                    const int gp = col - kDownSlicePacks;
                    const int64_t g_off = ((int64_t)row * kGateSlicePacks + gp) * kPackBytes;
                    st_global_v4_u32(
                        send_slot1 + off_gate + g_off, ld_global_v4_u32(gate_in_base + g_off));
                }
            }
        }
    }

    __syncthreads();
    if (tidx == 0) {
        fence_sc_sys();
        uint32_t prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_relaxed_sys_u32(ctrl_base + 4, nbytes_u32);
            // All byte counts are multiples of 16. Broadcast writers
            // already clear bit 2, even when reusing a scatter slot.
            st_relaxed_sys_u32(ctrl_base + 16 + slot1 * 4,
                               nbytes_u32 | (do_twoshot ? 4u : 0u));
            fence_sc_sys();
            st_relaxed_sys_u32(ctrl_base, seq1);
        }
    }
}

// ============================================================================
// TWO-SHOT KERNEL 2: Phase 1 Wait (block-0-only poll) + Strict-Order Slice
// Reduce into send[slot2] + Optional Gather Scatter + Phase 2 Doorbell (seq2)
// ============================================================================
template <int WORLD, int RAILS, bool UPDATE_FP32, bool GATHER_DG>
__global__ void __launch_bounds__(kP1Threads, 4) roce_wr_twoshot_rs_reduce_ag_start_kernel(
    const uint64_t update_base,
    const int num_tokens,
    const int rank,
    const uint64_t recv_base,
    const uint64_t flag_base,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const int flag_stride,
    const uint64_t epoch_ptr,
    const uint64_t stage_counter_ptr,
    const uint64_t poison_ptr,
    const uint32_t spin_limit,
    const uint64_t ready_seq_ptr,
    const uint64_t down_in_base,
    const uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    const uint64_t is_padding_ptr,
    const int64_t min_twoshot_bytes) {

    constexpr int kSlicePacks = kPacks / WORLD;
    constexpr int kElemBytes = UPDATE_FP32 ? 32 : 16;
    constexpr int kDownSlicePacks = kDownTotalPacks / WORLD;
    constexpr int kGateSlicePacks = kGateTotalPacks / WORLD;

    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }

    const int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);
    if (compute_actual_full_bytes<WORLD, UPDATE_FP32, GATHER_DG>(valid_rows) < min_twoshot_bytes) {
        // K1 staged one-shot broadcast; K3 will finish it directly.
        return;
    }

    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;
    const int stride = gdim * kP1Threads;

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq1 = epoch + 1u;
    const int64_t slot1 = static_cast<int64_t>(seq1 & 1u);
    const uint32_t seq2 = epoch + 2u;
    const int64_t slot2 = static_cast<int64_t>(seq2 & 1u);
    const uint64_t send_slot2 = send_base + slot2 * slot_bytes;

    const int64_t slice_bytes = static_cast<int64_t>(valid_rows) * kSlicePacks * kElemBytes;
    const int64_t down_bytes =
        GATHER_DG ? (static_cast<int64_t>(valid_rows) * kDownSlicePacks * kPackBytes) : 0;

    const int64_t gate_bytes =
        GATHER_DG ? (static_cast<int64_t>(valid_rows) * kGateSlicePacks * kPackBytes) : 0;
    const uint32_t descriptor = uint32_t(slice_bytes + down_bytes + gate_bytes) | 4u;
    // 1. Wait for Phase 1 scatter arrivals — ONLY block 0 polls RDMA flags!
    block0_wait_for_peers<WORLD, RAILS>(
        bidx, gdim, tidx, rank, slot1, seq1, descriptor, flag_base, flag_stride,
        ctrl_base, poison_ptr, spin_limit, ready_seq_ptr);

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        // 2a. Reduce rank's own 1/WORLD slice in strict rank order 0..WORLD-1 into send[slot2].
        const int total_slice_packs = valid_rows * kSlicePacks;
        for (int idx = bidx * kP1Threads + tidx; idx < total_slice_packs; idx += stride) {
            const int row = idx / kSlicePacks;
            const int local_c = idx - row * kSlicePacks;
            const int own_col = rank * kSlicePacks + local_c;
            float acc[8];
            if constexpr (UPDATE_FP32) {
                const int64_t peer_off = (int64_t)idx * 32;
                const int64_t own_off = ((int64_t)row * kPacks + own_col) * 32;
#pragma unroll
                for (int src = 0; src < WORLD; ++src) {
                    uint4 lo, hi;
                    if (src == rank) {
                        lo = ld_global_v4_u32(update_base + own_off);
                        hi = ld_global_v4_u32(update_base + own_off + kPackBytes);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot1) * slot_bytes;
                        lo = ld_recv_v4_u32(peer_slot + peer_off);
                        hi = ld_recv_v4_u32(peer_slot + peer_off + kPackBytes);
                    }
                    if (src == 0) {
                        unpack_f32x8(lo, hi, acc);
                    } else {
                        accum_f32x8(lo, hi, acc);
                    }
                }
                uint4 out_lo = make_uint4(
                    __float_as_uint(acc[0]), __float_as_uint(acc[1]),
                    __float_as_uint(acc[2]), __float_as_uint(acc[3]));
                uint4 out_hi = make_uint4(
                    __float_as_uint(acc[4]), __float_as_uint(acc[5]),
                    __float_as_uint(acc[6]), __float_as_uint(acc[7]));
                st_global_v4_u32(send_slot2 + peer_off, out_lo);
                st_global_v4_u32(send_slot2 + peer_off + kPackBytes, out_hi);
            } else {
                const int64_t peer_off = (int64_t)idx * 16;
                const int64_t own_off = ((int64_t)row * kPacks + own_col) * 16;
#pragma unroll
                for (int src = 0; src < WORLD; ++src) {
                    uint4 words;
                    if (src == rank) {
                        words = ld_global_v4_u32(update_base + own_off);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot1) * slot_bytes;
                        words = ld_recv_v4_u32(peer_slot + peer_off);
                    }
                    if (src == 0) {
                        unpack_bf16x8(words, acc);
                    } else {
                        accum_bf16x8(words, acc);
                    }
                }
                // Round reduced slice to BF16 (exact same rounding point as one-shot).
                st_global_v4_u32(send_slot2 + peer_off, pack_bf16x8(acc));
            }
        }

        // 2b. For GATHER_DG, scatter down_out and gate_out from recv[src][slot1]
        // for valid rows [0, valid_rows) BEFORE ringing seq2 (dead rows are
        // zeroed uniformly in Kernel 3).
        if constexpr (GATHER_DG) {
            constexpr int kTotalGatherRow = kDownTotalPacks + kGateTotalPacks;  // 320
            const int total_g = valid_rows * kTotalGatherRow;
            for (int g_flat = bidx * kP1Threads + tidx; g_flat < total_g; g_flat += stride) {
                const int row = g_flat / kTotalGatherRow;
                const int col = g_flat - row * kTotalGatherRow;
                if (col < kDownTotalPacks) {
                    const int src = col / kDownSlicePacks;
                    const int local_p = col - src * kDownSlicePacks;
                    const int64_t src_off = ((int64_t)row * kDownSlicePacks + local_p) * kPackBytes;
                    uint4 val;
                    if (src == rank) {
                        val = ld_global_v4_u32(down_in_base + src_off);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot1) * slot_bytes;
                        val = ld_recv_v4_u32(peer_slot + slice_bytes + src_off);
                    }
                    st_global_v4_u32(
                        down_out_base + ((int64_t)row * kDownTotalPacks + col) * kPackBytes, val);
                } else {
                    const int g_idx = col - kDownTotalPacks;
                    const int src = g_idx / kGateSlicePacks;
                    const int local_p = g_idx - src * kGateSlicePacks;
                    const int64_t src_off = ((int64_t)row * kGateSlicePacks + local_p) * kPackBytes;
                    uint4 val;
                    if (src == rank) {
                        val = ld_global_v4_u32(gate_in_base + src_off);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot1) * slot_bytes;
                        val = ld_recv_v4_u32(peer_slot + slice_bytes + down_bytes + src_off);
                    }
                    st_global_v4_u32(
                        gate_out_base + ((int64_t)row * kGateTotalPacks + g_idx) * kPackBytes, val);
                }
            }
        }
    }

    // 3. Ring Phase 2 broadcast doorbell (seq2, mode=BROADCAST, nbytes=slice_bytes).
    __syncthreads();
    if (tidx == 0) {
        fence_sc_sys();
        uint32_t prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_release_gpu_u32(ready_seq_ptr, 0u);
            if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
                const uint32_t nbytes_u32 = static_cast<uint32_t>(slice_bytes);
                st_relaxed_sys_u32(ctrl_base + 4, nbytes_u32);
                st_relaxed_sys_u32(ctrl_base + 16 + slot2 * 4, nbytes_u32);
                fence_sc_sys();
                st_relaxed_sys_u32(ctrl_base, seq2);
            }
        }
    }
}

// ============================================================================
// TWO-SHOT KERNEL 3: Phase 2 Wait (or dynamic 1-shot fallback wait) +
// Low-Reg (<=40 regs) Wide-Residual Write/Read + RMSNorm (+ MXFP8) +
// Dead-Row Zeroing + Advance Epoch (seq2 for 2-shot, seq1 for 1-shot)
// ============================================================================
template <
    int WORLD,
    int RAILS,
    bool STREAMS_BF16,
    bool EXTRA_UPDATE,
    bool STORE_NORMED1,
    bool QUANTIZE1,
    bool READ2,
    bool STORE_NORMED2,
    bool QUANTIZE2,
    bool UPDATE_FP32,
    bool GATHER_DG>
__global__ void __launch_bounds__(kPacks, 2) roce_wr_twoshot_finish_kernel(
    const uint64_t update_base,
    const int num_tokens,
    const int rank,
    const uint64_t recv_base,
    const uint64_t flag_base,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const int flag_stride,
    const uint64_t epoch_ptr,
    const uint64_t tail_counter_ptr,
    const uint64_t poison_ptr,
    const uint32_t spin_limit,
    const uint64_t ready_seq_ptr,
    const uint64_t streams_base,
    const uint64_t extra_update_base,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float max_forget,
    const float* __restrict__ read_logit1,
    const uint64_t weight1_base,
    const float eps1,
    const float* __restrict__ read_logit2,
    const uint64_t weight2_base,
    const float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* __restrict__ q1_ptr,
    uint8_t* __restrict__ scale1_ptr,
    uint64_t out2_base,
    uint8_t* __restrict__ q2_ptr,
    uint8_t* __restrict__ scale2_ptr,
    const uint64_t down_in_base,
    const uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    const uint64_t is_padding_ptr,
    const int64_t min_twoshot_bytes) {

    constexpr int kSlicePacks = kPacks / WORLD;
    constexpr int kElemBytes = UPDATE_FP32 ? 32 : 16;
    constexpr int kDownSlicePacks = kDownTotalPacks / WORLD;
    constexpr int kGateSlicePacks = kGateTotalPacks / WORLD;

    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }

    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;
    const int warp = tidx >> 5;
    const int lane = tidx & 31;

    const int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);
    const int64_t actual_full_bytes =
        compute_actual_full_bytes<WORLD, UPDATE_FP32, GATHER_DG>(valid_rows);
    const bool do_twoshot = (actual_full_bytes >= min_twoshot_bytes);

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t target_seq = do_twoshot ? (epoch + 2u) : (epoch + 1u);
    const int64_t target_slot = static_cast<int64_t>(target_seq & 1u);
    const uint64_t send_target = send_base + target_slot * slot_bytes;

    __shared__ float s_w[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_r1[kStreams];
    __shared__ float s_r2[kStreams];
    __shared__ float smem1[kWarps];
    __shared__ float smem2[kWarps];

    // Compute scalar coefficients into __shared__ while RDMA is in flight.
    if (tidx < kStreams) {
        s_w[tidx] = (1.0f / (1.0f + expf(-write_logit[tidx]))) * 2.0f;
        s_ret[tidx] = fmaf(1.0f / (1.0f + expf(retention_logit[tidx])), -max_forget, 1.0f);
        float f1 = 1.0f / (1.0f + expf(-read_logit1[tidx]));
        if constexpr (STREAMS_BF16) {
            f1 = __bfloat162float(__float2bfloat16_rn(f1));
        }
        s_r1[tidx] = f1;
        if constexpr (READ2) {
            float f2 = 1.0f / (1.0f + expf(-read_logit2[tidx]));
            if constexpr (STREAMS_BF16) {
                f2 = __bfloat162float(__float2bfloat16_rn(f2));
            }
            s_r2[tidx] = f2;
        }
    }

    const uint32_t descriptor = do_twoshot ? uint32_t(valid_rows * kSlicePacks * kElemBytes)
                                            : uint32_t(actual_full_bytes);
    // 1. Wait for target_seq arrivals (Phase 2 AG if do_twoshot, else 1-shot broadcast)
    // — ONLY block 0 polls RDMA flags!
    block0_wait_for_peers<WORLD, RAILS>(
        bidx, gdim, tidx, rank, target_slot, target_seq, descriptor, flag_base, flag_stride,
        ctrl_base, poison_ptr, spin_limit, ready_seq_ptr);

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        const int owner = tidx / kSlicePacks;
        const int local_c = tidx - owner * kSlicePacks;
        const uint64_t src_slice_base = (owner == rank)
            ? send_target
            : (recv_base + ((int64_t)owner * 2 + target_slot) * slot_bytes);
        const int64_t off_down = static_cast<int64_t>(valid_rows) * (kHidden * 2);
        const int64_t off_gate = off_down
            + (GATHER_DG ? (static_cast<int64_t>(valid_rows) * kDownSlicePacks * kPackBytes) : 0);

        for (int row = bidx; row < valid_rows; row += gdim) {
            float acc[8];
            if (do_twoshot) {
                const int64_t slice_off = ((int64_t)row * kSlicePacks + local_c) * kElemBytes;
                if constexpr (UPDATE_FP32) {
                    uint4 lo, hi;
                    if (owner == rank) {
                        lo = ld_global_v4_u32(src_slice_base + slice_off);
                        hi = ld_global_v4_u32(src_slice_base + slice_off + kPackBytes);
                    } else {
                        lo = ld_recv_v4_u32(src_slice_base + slice_off);
                        hi = ld_recv_v4_u32(src_slice_base + slice_off + kPackBytes);
                    }
                    unpack_f32x8(lo, hi, acc);
                } else {
                    uint4 w = (owner == rank)
                        ? ld_global_v4_u32(src_slice_base + slice_off)
                        : ld_recv_v4_u32(src_slice_base + slice_off);
                    unpack_bf16x8(w, acc);
                }
            } else {
                // Dynamic one-shot fallback: strict rank-order reduction over WORLD peers.
                if constexpr (UPDATE_FP32) {
                    const int64_t u_off = ((int64_t)row * kPacks + tidx) * (kPackBytes * 2);
#pragma unroll
                    for (int src = 0; src < WORLD; ++src) {
                        uint4 lo, hi;
                        if (src == rank) {
                            lo = ld_global_v4_u32(update_base + u_off);
                            hi = ld_global_v4_u32(update_base + u_off + kPackBytes);
                        } else {
                            uint64_t peer_slot =
                                recv_base + ((int64_t)src * 2 + target_slot) * slot_bytes;
                            lo = ld_recv_v4_u32(peer_slot + u_off);
                            hi = ld_recv_v4_u32(peer_slot + u_off + kPackBytes);
                        }
                        if (src == 0) {
                            unpack_f32x8(lo, hi, acc);
                        } else {
                            accum_f32x8(lo, hi, acc);
                        }
                    }
                } else {
                    const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
#pragma unroll
                    for (int src = 0; src < WORLD; ++src) {
                        uint4 words;
                        if (src == rank) {
                            words = ld_global_v4_u32(update_base + byte_off);
                        } else {
                            uint64_t peer_slot =
                                recv_base + ((int64_t)src * 2 + target_slot) * slot_bytes;
                            words = ld_recv_v4_u32(peer_slot + byte_off);
                        }
                        if (src == 0) {
                            unpack_bf16x8(words, acc);
                        } else {
                            accum_bf16x8(words, acc);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = __bfloat162float(__float2bfloat16_rn(acc[i]));
                    }
                }
            }
            if constexpr (EXTRA_UPDATE) {
                const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
                accum_bf16x8(ld_global_v4_u32(extra_update_base + byte_off), acc);
            }

            apply_wide_residual_row_lowreg<
                STREAMS_BF16, STORE_NORMED1, QUANTIZE1, READ2, STORE_NORMED2, QUANTIZE2>(
                row, tidx, warp, lane, acc, s_w, s_ret, s_r1, s_r2, smem1, smem2,
                streams_base, new_streams_base,
                weight1_base, eps1, out1_base, q1_ptr, scale1_ptr,
                weight2_base, eps2, out2_base, q2_ptr, scale2_ptr);

            if constexpr (GATHER_DG) {
                if (!do_twoshot) {
                    if (tidx < kDownTotalPacks) {
                        const int src = tidx / kDownSlicePacks;
                        const int local_p = tidx - src * kDownSlicePacks;
                        const int64_t src_off =
                            ((int64_t)row * kDownSlicePacks + local_p) * kPackBytes;
                        uint4 val = (src == rank)
                            ? ld_global_v4_u32(down_in_base + src_off)
                            : ld_recv_v4_u32(
                                  recv_base + ((int64_t)src * 2 + target_slot) * slot_bytes
                                  + off_down + src_off);
                        st_global_v4_u32(
                            down_out_base + ((int64_t)row * kDownTotalPacks + tidx) * kPackBytes,
                            val);
                    } else if (tidx < kDownTotalPacks + kGateTotalPacks) {
                        const int g_idx = tidx - kDownTotalPacks;
                        const int src = g_idx / kGateSlicePacks;
                        const int local_p = g_idx - src * kGateSlicePacks;
                        const int64_t src_off =
                            ((int64_t)row * kGateSlicePacks + local_p) * kPackBytes;
                        uint4 val = (src == rank)
                            ? ld_global_v4_u32(gate_in_base + src_off)
                            : ld_recv_v4_u32(
                                  recv_base + ((int64_t)src * 2 + target_slot) * slot_bytes
                                  + off_gate + src_off);
                        st_global_v4_u32(
                            gate_out_base + ((int64_t)row * kGateTotalPacks + g_idx) * kPackBytes,
                            val);
                    }
                }
            }

            if (row + gdim < valid_rows) {
                __syncthreads();
            }
        }

        zero_dead_wide_residual_outputs<
            STREAMS_BF16, STORE_NORMED1, QUANTIZE1, READ2, STORE_NORMED2, QUANTIZE2, GATHER_DG>(
            valid_rows, num_tokens, bidx, gdim, tidx,
            new_streams_base, out1_base, q1_ptr, out2_base, q2_ptr,
            down_out_base, gate_out_base);

        if constexpr (QUANTIZE1 || QUANTIZE2) {
            const int padded_rows = ((num_tokens + 127) / 128) * 128;
            const int group = tidx >> 2;
            const int sub = tidx & 3;
            for (int row = valid_rows + (bidx << 2) + sub; row < padded_rows; row += (gdim << 2)) {
                int64_t sf_offs = (int64_t)(group & 3)
                    + (int64_t)(group >> 2) * 512
                    + (int64_t)(row & 31) * 16
                    + (int64_t)((row & 127) >> 5) * 4
                    + (int64_t)(row >> 7) * 128 * (kHidden / 32);
                if constexpr (QUANTIZE1) scale1_ptr[sf_offs] = 0;
                if constexpr (QUANTIZE2) scale2_ptr[sf_offs] = 0;
            }
        }
    }

    // 2. Last block to finish advances the device-resident epoch to target_seq
    // (epoch + 2 for two-shot, epoch + 1 for dynamic one-shot fallback).
    fence_sc_gpu();
    __syncthreads();
    if (tidx == 0) {
        uint32_t prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_release_gpu_u32(ready_seq_ptr, 0u);
            fence_sc_gpu();
            if (ld_relaxed_sys_u32(ctrl_base + 8) == 0u) {
                st_release_gpu_u32(epoch_ptr, target_seq);
            }
        }
    }
}

// ============================================================================
// ONE-SHOT LOW-REGISTER + BLOCK-0-ONLY-POLL KERNEL
// (VLLM_ROCENANTE_WIDE_LOW_REG=1 / VLLM_ROCENANTE_WIDE_BLOCK0_POLL=1)
//
// Same single-launch one-shot protocol (advances epoch by 1), but:
//   - __launch_bounds__(704, 2) -> <= 40 registers/thread (2 CTAs/SM residency)
//   - Only block 0 polls RDMA peer flags, and ONLY AFTER doorbell_seq_ptr == 1
//   - All other blocks wait in device memory on ready_seq_ptr == 1
// ============================================================================
template <
    int WORLD,
    int RAILS,
    bool STREAMS_BF16,
    bool EXTRA_UPDATE,
    bool STORE_NORMED1,
    bool QUANTIZE1,
    bool READ2,
    bool STORE_NORMED2,
    bool QUANTIZE2,
    bool UPDATE_FP32,
    bool GATHER_DG>
__global__ void __launch_bounds__(kPacks, 2) roce_fused_wide_residual_lowreg_kernel(
    const uint64_t update_base,
    const int num_tokens,
    const int rank,
    const uint64_t recv_base,
    const uint64_t flag_base,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const int flag_stride,
    const uint64_t epoch_ptr,
    const uint64_t stage_counter_ptr,
    const uint64_t tail_counter_ptr,
    const uint64_t poison_ptr,
    const uint32_t spin_limit,
    const uint64_t doorbell_seq_ptr,
    const uint64_t ready_seq_ptr,
    const uint64_t streams_base,
    const uint64_t extra_update_base,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float max_forget,
    const float* __restrict__ read_logit1,
    const uint64_t weight1_base,
    const float eps1,
    const float* __restrict__ read_logit2,
    const uint64_t weight2_base,
    const float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* __restrict__ q1_ptr,
    uint8_t* __restrict__ scale1_ptr,
    uint64_t out2_base,
    uint8_t* __restrict__ q2_ptr,
    uint8_t* __restrict__ scale2_ptr,
    const uint64_t down_in_base,
    const uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    const uint64_t is_padding_ptr) {

    constexpr int kDownSlicePacks = kDownTotalPacks / WORLD;
    constexpr int kGateSlicePacks = kGateTotalPacks / WORLD;

    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }

    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;
    const int warp = tidx >> 5;
    const int lane = tidx & 31;
    const int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq = epoch + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint64_t send_slot = send_base + slot * slot_bytes;
    const int64_t mixer_bytes = static_cast<int64_t>(valid_rows)
        * (UPDATE_FP32 ? (kHidden * 4) : (kHidden * 2));
    const int64_t down_bytes =
        GATHER_DG ? (static_cast<int64_t>(valid_rows) * kDownSlicePacks * kPackBytes) : 0;
    const int64_t gate_bytes =
        GATHER_DG ? (static_cast<int64_t>(valid_rows) * kGateSlicePacks * kPackBytes) : 0;
    const int64_t off_down = mixer_bytes;
    const int64_t off_gate = mixer_bytes + down_bytes;
    const uint32_t nbytes = static_cast<uint32_t>(mixer_bytes + down_bytes + gate_bytes);

    // 1. Stage local update (+ optional down/gate slices) into send[slot] for valid rows.
    for (int row = bidx; row < valid_rows; row += gdim) {
        if constexpr (UPDATE_FP32) {
            const int64_t u_off = ((int64_t)row * kPacks + tidx) * (kPackBytes * 2);
            uint4 u_lo = ld_global_v4_u32(update_base + u_off);
            uint4 u_hi = ld_global_v4_u32(update_base + u_off + kPackBytes);
            st_global_v4_u32(send_slot + u_off, u_lo);
            st_global_v4_u32(send_slot + u_off + kPackBytes, u_hi);
        } else {
            const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
            uint4 u = ld_global_v4_u32(update_base + byte_off);
            st_global_v4_u32(send_slot + byte_off, u);
            if constexpr (GATHER_DG) {
                if (tidx < kDownSlicePacks) {
                    const int64_t d_off = ((int64_t)row * kDownSlicePacks + tidx) * kPackBytes;
                    st_global_v4_u32(send_slot + off_down + d_off, ld_global_v4_u32(down_in_base + d_off));
                } else if (tidx < kDownSlicePacks + kGateSlicePacks) {
                    const int g_p = tidx - kDownSlicePacks;
                    const int64_t g_off = ((int64_t)row * kGateSlicePacks + g_p) * kPackBytes;
                    st_global_v4_u32(send_slot + off_gate + g_off, ld_global_v4_u32(gate_in_base + g_off));
                }
            }
        }
    }
    __syncthreads();

    // 2. Last block to finish staging rings proxy doorbell, then notifies block 0.
    if (tidx == 0) {
        fence_sc_sys();
        uint32_t prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_relaxed_sys_u32(ctrl_base + 4, nbytes);
            st_relaxed_sys_u32(ctrl_base + 16 + slot * 4, nbytes);
            fence_sc_sys();
            st_relaxed_sys_u32(ctrl_base, seq);
            if (gdim > 1) {
                st_release_gpu_u32(doorbell_seq_ptr, 1u);
            }
        }
    }

    __shared__ float s_w[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_r1[kStreams];
    __shared__ float s_r2[kStreams];
    __shared__ float smem1[kWarps];
    __shared__ float smem2[kWarps];

    if (tidx < kStreams) {
        s_w[tidx] = (1.0f / (1.0f + expf(-write_logit[tidx]))) * 2.0f;
        s_ret[tidx] = fmaf(1.0f / (1.0f + expf(retention_logit[tidx])), -max_forget, 1.0f);
        float f1 = 1.0f / (1.0f + expf(-read_logit1[tidx]));
        if constexpr (STREAMS_BF16) {
            f1 = __bfloat162float(__float2bfloat16_rn(f1));
        }
        s_r1[tidx] = f1;
        if constexpr (READ2) {
            float f2 = 1.0f / (1.0f + expf(-read_logit2[tidx]));
            if constexpr (STREAMS_BF16) {
                f2 = __bfloat162float(__float2bfloat16_rn(f2));
            }
            s_r2[tidx] = f2;
        }
    }

    // 3. Block 0 waits for doorbell_seq_ptr == 1 BEFORE polling system-scope
    // peer flags (zero polling contention during staging); blocks 1..gdim-1
    // wait solely in device memory for block 0's ready_seq_ptr == 1.
    if (bidx == 0 && gdim > 1) {
        if (tidx == 0) {
            spin_until_eq_acquire_gpu(doorbell_seq_ptr, 1u);
        }
        __syncthreads();
    }
    block0_wait_for_peers<WORLD, RAILS>(
        bidx, gdim, tidx, rank, slot, seq, nbytes, flag_base, flag_stride,
        ctrl_base, poison_ptr, spin_limit, ready_seq_ptr);

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        for (int row = bidx; row < valid_rows; row += gdim) {
            const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
            float acc[8];
            if constexpr (UPDATE_FP32) {
                const int64_t u_off = ((int64_t)row * kPacks + tidx) * (kPackBytes * 2);
#pragma unroll
                for (int src = 0; src < WORLD; ++src) {
                    uint4 lo, hi;
                    if (src == rank) {
                        lo = ld_global_v4_u32(update_base + u_off);
                        hi = ld_global_v4_u32(update_base + u_off + kPackBytes);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot) * slot_bytes;
                        lo = ld_recv_v4_u32(peer_slot + u_off);
                        hi = ld_recv_v4_u32(peer_slot + u_off + kPackBytes);
                    }
                    if (src == 0) {
                        unpack_f32x8(lo, hi, acc);
                    } else {
                        accum_f32x8(lo, hi, acc);
                    }
                }
            } else {
#pragma unroll
                for (int src = 0; src < WORLD; ++src) {
                    uint4 words;
                    if (src == rank) {
                        words = ld_global_v4_u32(update_base + byte_off);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot) * slot_bytes;
                        words = ld_recv_v4_u32(peer_slot + byte_off);
                    }
                    if (src == 0) {
                        unpack_bf16x8(words, acc);
                    } else {
                        accum_bf16x8(words, acc);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = __bfloat162float(__float2bfloat16_rn(acc[i]));
                }
            }
            if constexpr (EXTRA_UPDATE) {
                accum_bf16x8(ld_global_v4_u32(extra_update_base + byte_off), acc);
            }

            apply_wide_residual_row_lowreg<
                STREAMS_BF16, STORE_NORMED1, QUANTIZE1, READ2, STORE_NORMED2, QUANTIZE2>(
                row, tidx, warp, lane, acc, s_w, s_ret, s_r1, s_r2, smem1, smem2,
                streams_base, new_streams_base,
                weight1_base, eps1, out1_base, q1_ptr, scale1_ptr,
                weight2_base, eps2, out2_base, q2_ptr, scale2_ptr);

            if constexpr (GATHER_DG) {
                if (tidx < kDownTotalPacks) {
                    const int src = tidx / kDownSlicePacks;
                    const int local_p = tidx - src * kDownSlicePacks;
                    const int64_t src_off = ((int64_t)row * kDownSlicePacks + local_p) * kPackBytes;
                    uint4 val = (src == rank)
                        ? ld_global_v4_u32(down_in_base + src_off)
                        : ld_recv_v4_u32(recv_base + ((int64_t)src * 2 + slot) * slot_bytes + off_down + src_off);
                    st_global_v4_u32(
                        down_out_base + ((int64_t)row * kDownTotalPacks + tidx) * kPackBytes, val);
                } else if (tidx < kDownTotalPacks + kGateTotalPacks) {
                    const int g_idx = tidx - kDownTotalPacks;
                    const int src = g_idx / kGateSlicePacks;
                    const int local_p = g_idx - src * kGateSlicePacks;
                    const int64_t src_off = ((int64_t)row * kGateSlicePacks + local_p) * kPackBytes;
                    uint4 val = (src == rank)
                        ? ld_global_v4_u32(gate_in_base + src_off)
                        : ld_recv_v4_u32(recv_base + ((int64_t)src * 2 + slot) * slot_bytes + off_gate + src_off);
                    st_global_v4_u32(
                        gate_out_base + ((int64_t)row * kGateTotalPacks + g_idx) * kPackBytes, val);
                }
            }

            if (row + gdim < valid_rows) {
                __syncthreads();
            }
        }

        zero_dead_wide_residual_outputs<
            STREAMS_BF16, STORE_NORMED1, QUANTIZE1, READ2, STORE_NORMED2, QUANTIZE2, GATHER_DG>(
            valid_rows, num_tokens, bidx, gdim, tidx,
            new_streams_base, out1_base, q1_ptr, out2_base, q2_ptr,
            down_out_base, gate_out_base);

        if constexpr (QUANTIZE1 || QUANTIZE2) {
            const int padded_rows = ((num_tokens + 127) / 128) * 128;
            const int group = tidx >> 2;
            const int sub = tidx & 3;
            for (int row = valid_rows + (bidx << 2) + sub; row < padded_rows; row += (gdim << 2)) {
                int64_t sf_offs = (int64_t)(group & 3)
                    + (int64_t)(group >> 2) * 512
                    + (int64_t)(row & 31) * 16
                    + (int64_t)((row & 127) >> 5) * 4
                    + (int64_t)(row >> 7) * 128 * (kHidden / 32);
                if constexpr (QUANTIZE1) scale1_ptr[sf_offs] = 0;
                if constexpr (QUANTIZE2) scale2_ptr[sf_offs] = 0;
            }
        }
    }

    fence_sc_gpu();
    __syncthreads();
    if (tidx == 0) {
        uint32_t prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_release_gpu_u32(doorbell_seq_ptr, 0u);
            st_release_gpu_u32(ready_seq_ptr, 0u);
            fence_sc_gpu();
            if (ld_relaxed_sys_u32(ctrl_base + 8) == 0u) {
                st_release_gpu_u32(epoch_ptr, seq);
            }
        }
    }
}

// ============================================================================
// Dispatch helpers
// ============================================================================

template <int WORLD, int RAILS, bool STREAMS_BF16, bool UPDATE_FP32, bool GATHER_DG>
int dispatch_twoshot_finish_flags(
    int flags,
    int grid_x,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t ready_seq_ptr,
    uint64_t streams_base,
    uint64_t extra_update_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    const float* read_logit2,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t out2_base,
    uint8_t* q2_ptr,
    uint8_t* scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr,
    int64_t min_twoshot_bytes) {

#define LAUNCH_TS_FIN(EU, SN1, Q1, R2, SN2, Q2)                                                   \
    case (((EU) << 0) | ((SN1) << 1) | ((Q1) << 2) | ((R2) << 3) | ((SN2) << 4) | ((Q2) << 5)):   \
        roce_wr_twoshot_finish_kernel<                                                            \
            WORLD, RAILS, STREAMS_BF16, EU, SN1, Q1, R2, SN2, Q2, UPDATE_FP32, GATHER_DG>         \
            <<<grid_x, kPacks, 0, stream>>>(                                                      \
                update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,        \
                slot_bytes, flag_stride, epoch_ptr, tail_counter_ptr,                             \
                poison_ptr, spin_limit, ready_seq_ptr, streams_base, extra_update_base,           \
                write_logit, retention_logit, max_forget, read_logit1, weight1_base, eps1,        \
                read_logit2, weight2_base, eps2, new_streams_base, out1_base, q1_ptr, scale1_ptr, \
                out2_base, q2_ptr, scale2_ptr, down_in_base, gate_in_base, down_out_base,         \
                gate_out_base, is_padding_ptr, min_twoshot_bytes);                                \
        return 0

    if constexpr (GATHER_DG) {
        switch (flags) {
            LAUNCH_TS_FIN(0, 1, 0, 0, 0, 0);
            LAUNCH_TS_FIN(0, 0, 1, 0, 0, 0);
            LAUNCH_TS_FIN(0, 1, 1, 0, 0, 0);
            default:
                return -1;
        }
    } else if constexpr (UPDATE_FP32) {
        switch (flags) {
            LAUNCH_TS_FIN(0, 1, 0, 0, 0, 0);
            LAUNCH_TS_FIN(0, 1, 0, 1, 1, 0);
            LAUNCH_TS_FIN(0, 0, 1, 0, 0, 0);
            LAUNCH_TS_FIN(0, 1, 1, 0, 0, 0);
            LAUNCH_TS_FIN(0, 0, 1, 1, 1, 0);
            LAUNCH_TS_FIN(0, 1, 1, 1, 1, 0);
            LAUNCH_TS_FIN(0, 0, 1, 1, 1, 1);
            LAUNCH_TS_FIN(0, 1, 1, 1, 1, 1);
            default:
                return -1;
        }
    } else {
        switch (flags) {
            LAUNCH_TS_FIN(0, 1, 0, 0, 0, 0);
            LAUNCH_TS_FIN(1, 1, 0, 0, 0, 0);
            LAUNCH_TS_FIN(0, 1, 0, 1, 1, 0);
            LAUNCH_TS_FIN(1, 1, 0, 1, 1, 0);
            LAUNCH_TS_FIN(0, 0, 1, 0, 0, 0);
            LAUNCH_TS_FIN(0, 1, 1, 0, 0, 0);
            LAUNCH_TS_FIN(1, 0, 1, 0, 0, 0);
            LAUNCH_TS_FIN(1, 1, 1, 0, 0, 0);
            LAUNCH_TS_FIN(0, 0, 1, 1, 1, 0);
            LAUNCH_TS_FIN(0, 1, 1, 1, 1, 0);
            LAUNCH_TS_FIN(0, 0, 1, 1, 1, 1);
            LAUNCH_TS_FIN(0, 1, 1, 1, 1, 1);
            LAUNCH_TS_FIN(1, 0, 1, 1, 1, 0);
            LAUNCH_TS_FIN(1, 1, 1, 1, 1, 0);
            LAUNCH_TS_FIN(1, 0, 1, 1, 1, 1);
            LAUNCH_TS_FIN(1, 1, 1, 1, 1, 1);
            default:
                return -1;
        }
    }
#undef LAUNCH_TS_FIN
}

template <bool UPDATE_FP32, bool GATHER_DG>
__host__ inline bool validate_twoshot_flags(int flags) {
    if constexpr (GATHER_DG) {
        return flags == 2 || flags == 4 || flags == 6;
    } else if constexpr (UPDATE_FP32) {
        switch (flags) {
            case 2:
            case 4:
            case 6:
            case 26:
            case 28:
            case 30:
            case 60:
            case 62:
                return true;
            default:
                return false;
        }
    } else {
        switch (flags) {
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 26:
            case 27:
            case 28:
            case 29:
            case 30:
            case 31:
            case 60:
            case 61:
            case 62:
            case 63:
                return true;
            default:
                return false;
        }
    }
}

template <int WORLD, bool UPDATE_FP32, bool GATHER_DG>
int launch_twoshot_p1_typed(
    int flags,
    int grid_p1,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t stage_counter_p1_ptr,
    uint64_t poison_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t is_padding_ptr,
    int64_t min_twoshot_bytes) {

    // Validate finish flags BEFORE launching Phase 1 so an invalid flag mask
    // never leaves a dangling Phase 1 doorbell in flight.
    if (!validate_twoshot_flags<UPDATE_FP32, GATHER_DG>(flags)) {
        return -1;
    }

    // Kernel 1: Phase 1 Reduce-Scatter stage + doorbell (seq1), or dynamic
    // one-shot broadcast stage if actual_full_bytes < min_twoshot_bytes.
    roce_wr_twoshot_rs_start_kernel<WORLD, UPDATE_FP32, GATHER_DG>
        <<<grid_p1, kP1Threads, 0, stream>>>(
            update_base, num_tokens, rank, send_base, ctrl_base, slot_bytes,
            epoch_ptr, stage_counter_p1_ptr, poison_ptr, down_in_base, gate_in_base,
            is_padding_ptr, min_twoshot_bytes);
    return 0;
}

template <int WORLD, int RAILS, bool UPDATE_FP32, bool GATHER_DG>
int launch_twoshot_p2p3_typed(
    int streams_is_bf16,
    int flags,
    int grid_p1,
    int grid_p2,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_p1_ptr,
    uint64_t tail_counter_p2_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t ready_seq_ptr,
    uint64_t streams_base,
    uint64_t extra_update_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    const float* read_logit2,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t out2_base,
    uint8_t* q2_ptr,
    uint8_t* scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr,
    int64_t min_twoshot_bytes) {

    if (!validate_twoshot_flags<UPDATE_FP32, GATHER_DG>(flags)) {
        return -1;
    }

    // Kernel 2: Phase 1 wait (block 0 poll) + reduce own slice into send[slot2]
    // (+ optional down/gate scatter) + Phase 2 doorbell (seq2); no-op when
    // actual_full_bytes < min_twoshot_bytes.
    roce_wr_twoshot_rs_reduce_ag_start_kernel<WORLD, RAILS, UPDATE_FP32, GATHER_DG>
        <<<grid_p1, kP1Threads, 0, stream>>>(
            update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,
            slot_bytes, flag_stride, epoch_ptr, stage_counter_p1_ptr, poison_ptr,
            spin_limit, ready_seq_ptr, down_in_base, gate_in_base, down_out_base, gate_out_base,
            is_padding_ptr, min_twoshot_bytes);

    // Kernel 3: Wait (block 0 poll) + <=40-reg wide-residual + dead-row zeroing
    // + advance epoch (seq2 for 2-shot, seq1 for dynamic 1-shot fallback).
    if (streams_is_bf16) {
        return dispatch_twoshot_finish_flags<WORLD, RAILS, true, UPDATE_FP32, GATHER_DG>(
            flags, grid_p2, stream, update_base, num_tokens, rank, recv_base, flag_base, send_base,
            ctrl_base, slot_bytes, flag_stride, epoch_ptr, tail_counter_p2_ptr, poison_ptr,
            spin_limit, ready_seq_ptr, streams_base, extra_update_base, write_logit,
            retention_logit, max_forget, read_logit1, weight1_base, eps1, read_logit2,
            weight2_base, eps2, new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base,
            q2_ptr, scale2_ptr, down_in_base, gate_in_base, down_out_base, gate_out_base,
            is_padding_ptr, min_twoshot_bytes);
    }
    return dispatch_twoshot_finish_flags<WORLD, RAILS, false, UPDATE_FP32, GATHER_DG>(
        flags, grid_p2, stream, update_base, num_tokens, rank, recv_base, flag_base, send_base,
        ctrl_base, slot_bytes, flag_stride, epoch_ptr, tail_counter_p2_ptr, poison_ptr,
        spin_limit, ready_seq_ptr, streams_base, extra_update_base, write_logit,
        retention_logit, max_forget, read_logit1, weight1_base, eps1, read_logit2,
        weight2_base, eps2, new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base,
        q2_ptr, scale2_ptr, down_in_base, gate_in_base, down_out_base, gate_out_base,
        is_padding_ptr, min_twoshot_bytes);
}

template <int WORLD, int RAILS, bool UPDATE_FP32, bool GATHER_DG>
int launch_twoshot_typed(
    int streams_is_bf16,
    int flags,
    int grid_p1,
    int grid_p2,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_p1_ptr,
    uint64_t tail_counter_p2_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t ready_seq_ptr,
    uint64_t streams_base,
    uint64_t extra_update_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    const float* read_logit2,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t out2_base,
    uint8_t* q2_ptr,
    uint8_t* scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr,
    int64_t min_twoshot_bytes) {

    int rc = launch_twoshot_p1_typed<WORLD, UPDATE_FP32, GATHER_DG>(
        flags, grid_p1, stream, update_base, num_tokens, rank, send_base, ctrl_base, slot_bytes,
        epoch_ptr, stage_counter_p1_ptr, poison_ptr, down_in_base, gate_in_base, is_padding_ptr,
        min_twoshot_bytes);
    if (rc != 0) {
        return rc;
    }
    return launch_twoshot_p2p3_typed<WORLD, RAILS, UPDATE_FP32, GATHER_DG>(
        streams_is_bf16, flags, grid_p1, grid_p2, stream, update_base, num_tokens, rank,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,
        stage_counter_p1_ptr, tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr,
        streams_base, extra_update_base, write_logit, retention_logit, max_forget, read_logit1,
        weight1_base, eps1, read_logit2, weight2_base, eps2, new_streams_base, out1_base, q1_ptr,
        scale1_ptr, out2_base, q2_ptr, scale2_ptr, down_in_base, gate_in_base, down_out_base,
        gate_out_base, is_padding_ptr, min_twoshot_bytes);
}

template <int WORLD, int RAILS, bool STREAMS_BF16, bool UPDATE_FP32, bool GATHER_DG>
int dispatch_oneshot_lowreg_flags(
    int flags,
    int grid_x,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t doorbell_seq_ptr,
    uint64_t ready_seq_ptr,
    uint64_t streams_base,
    uint64_t extra_update_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    const float* read_logit2,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t out2_base,
    uint8_t* q2_ptr,
    uint8_t* scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr) {

#define LAUNCH_OS_LR(EU, SN1, Q1, R2, SN2, Q2)                                                    \
    case (((EU) << 0) | ((SN1) << 1) | ((Q1) << 2) | ((R2) << 3) | ((SN2) << 4) | ((Q2) << 5)):   \
        roce_fused_wide_residual_lowreg_kernel<                                                   \
            WORLD, RAILS, STREAMS_BF16, EU, SN1, Q1, R2, SN2, Q2, UPDATE_FP32, GATHER_DG>         \
            <<<grid_x, kPacks, 0, stream>>>(                                                      \
                update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,        \
                slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,          \
                poison_ptr, spin_limit, doorbell_seq_ptr, ready_seq_ptr, streams_base,            \
                extra_update_base, write_logit, retention_logit, max_forget, read_logit1,         \
                weight1_base, eps1, read_logit2, weight2_base, eps2, new_streams_base,            \
                out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,                     \
                down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);        \
        return 0

    if constexpr (GATHER_DG) {
        switch (flags) {
            LAUNCH_OS_LR(0, 1, 0, 0, 0, 0);
            LAUNCH_OS_LR(0, 0, 1, 0, 0, 0);
            LAUNCH_OS_LR(0, 1, 1, 0, 0, 0);
            default:
                return -1;
        }
    } else if constexpr (UPDATE_FP32) {
        switch (flags) {
            LAUNCH_OS_LR(0, 1, 0, 0, 0, 0);
            LAUNCH_OS_LR(0, 1, 0, 1, 1, 0);
            LAUNCH_OS_LR(0, 0, 1, 0, 0, 0);
            LAUNCH_OS_LR(0, 1, 1, 0, 0, 0);
            LAUNCH_OS_LR(0, 0, 1, 1, 1, 0);
            LAUNCH_OS_LR(0, 1, 1, 1, 1, 0);
            LAUNCH_OS_LR(0, 0, 1, 1, 1, 1);
            LAUNCH_OS_LR(0, 1, 1, 1, 1, 1);
            default:
                return -1;
        }
    } else {
        switch (flags) {
            LAUNCH_OS_LR(0, 1, 0, 0, 0, 0);
            LAUNCH_OS_LR(1, 1, 0, 0, 0, 0);
            LAUNCH_OS_LR(0, 1, 0, 1, 1, 0);
            LAUNCH_OS_LR(1, 1, 0, 1, 1, 0);
            LAUNCH_OS_LR(0, 0, 1, 0, 0, 0);
            LAUNCH_OS_LR(0, 1, 1, 0, 0, 0);
            LAUNCH_OS_LR(1, 0, 1, 0, 0, 0);
            LAUNCH_OS_LR(1, 1, 1, 0, 0, 0);
            LAUNCH_OS_LR(0, 0, 1, 1, 1, 0);
            LAUNCH_OS_LR(0, 1, 1, 1, 1, 0);
            LAUNCH_OS_LR(0, 0, 1, 1, 1, 1);
            LAUNCH_OS_LR(0, 1, 1, 1, 1, 1);
            LAUNCH_OS_LR(1, 0, 1, 1, 1, 0);
            LAUNCH_OS_LR(1, 1, 1, 1, 1, 0);
            LAUNCH_OS_LR(1, 0, 1, 1, 1, 1);
            LAUNCH_OS_LR(1, 1, 1, 1, 1, 1);
            default:
                return -1;
        }
    }
#undef LAUNCH_OS_LR
}

template <int WORLD, int RAILS, bool UPDATE_FP32, bool GATHER_DG>
int launch_oneshot_lowreg_typed(
    int streams_is_bf16,
    int flags,
    int grid_x,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t doorbell_seq_ptr,
    uint64_t ready_seq_ptr,
    uint64_t streams_base,
    uint64_t extra_update_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    const float* read_logit2,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t out2_base,
    uint8_t* q2_ptr,
    uint8_t* scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr) {
    if (streams_is_bf16) {
        return dispatch_oneshot_lowreg_flags<WORLD, RAILS, true, UPDATE_FP32, GATHER_DG>(
            flags, grid_x, stream, update_base, num_tokens, rank, recv_base, flag_base, send_base,
            ctrl_base, slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,
            poison_ptr, spin_limit, doorbell_seq_ptr, ready_seq_ptr, streams_base,
            extra_update_base, write_logit, retention_logit, max_forget, read_logit1,
            weight1_base, eps1, read_logit2, weight2_base, eps2, new_streams_base,
            out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    return dispatch_oneshot_lowreg_flags<WORLD, RAILS, false, UPDATE_FP32, GATHER_DG>(
        flags, grid_x, stream, update_base, num_tokens, rank, recv_base, flag_base, send_base,
        ctrl_base, slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,
        poison_ptr, spin_limit, doorbell_seq_ptr, ready_seq_ptr, streams_base,
        extra_update_base, write_logit, retention_logit, max_forget, read_logit1,
        weight1_base, eps1, read_logit2, weight2_base, eps2, new_streams_base,
        out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
        down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
}

}  // namespace

// ============================================================================
// C entry points (bound via ctypes in _roce_wide_residual_ops.py)
// ============================================================================

extern "C" int roce_launch_fused_wide_residual_twoshot_vr(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int update_is_fp32,
    int gather_dg,
    int flags,
    int grid_p1,
    int grid_p2,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_p1_ptr,
    uint64_t tail_counter_p2_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t ready_seq_ptr,
    uint64_t streams_ptr,
    uint64_t extra_update_base,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t read_logit2_ptr,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t out2_base,
    uint64_t q2_ptr,
    uint64_t scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr,
    int64_t min_twoshot_bytes) {

    if (grid_p1 <= 0 || grid_p2 <= 0 || num_tokens <= 0) {
        return -1;
    }
    if (update_is_fp32 && gather_dg) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    const float* read_logit2 = reinterpret_cast<const float*>(read_logit2_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);
    uint8_t* q2 = reinterpret_cast<uint8_t*>(q2_ptr);
    uint8_t* s2 = reinterpret_cast<uint8_t*>(scale2_ptr);

#define DISPATCH_TS_MODE(W, R)                                                                    \
    if (world_size == (W) && rail_count == (R)) {                                                 \
        if (gather_dg) {                                                                          \
            return launch_twoshot_typed<W, R, false, true>(                                       \
                streams_is_bf16, flags, grid_p1, grid_p2, stream, update_base, num_tokens, rank,  \
                recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,   \
                stage_counter_p1_ptr, tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr, \
                streams_ptr, 0, write_logit, retention_logit, max_forget, read_logit1,            \
                weight1_base, eps1, nullptr, 0, 0.0f, new_streams_ptr, out1_base, q1, s1,         \
                0, nullptr, nullptr, down_in_base, gate_in_base, down_out_base, gate_out_base,    \
                is_padding_ptr, min_twoshot_bytes);                                               \
        }                                                                                         \
        if (update_is_fp32) {                                                                     \
            return launch_twoshot_typed<W, R, true, false>(                                       \
                streams_is_bf16, flags, grid_p1, grid_p2, stream, update_base, num_tokens, rank,  \
                recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,   \
                stage_counter_p1_ptr, tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr, \
                streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,         \
                read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,                 \
                new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, 0, 0, 0, 0,                \
                is_padding_ptr, min_twoshot_bytes);                                               \
        }                                                                                         \
        return launch_twoshot_typed<W, R, false, false>(                                          \
            streams_is_bf16, flags, grid_p1, grid_p2, stream, update_base, num_tokens, rank,      \
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,       \
            stage_counter_p1_ptr, tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr,     \
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,             \
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,                     \
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, 0, 0, 0, 0,                    \
            is_padding_ptr, min_twoshot_bytes);                                                   \
    }

    DISPATCH_TS_MODE(8, 2);
    DISPATCH_TS_MODE(8, 1);
    DISPATCH_TS_MODE(4, 2);
    DISPATCH_TS_MODE(4, 1);
#undef DISPATCH_TS_MODE
    return -2;
}

extern "C" int roce_launch_fused_wide_residual_twoshot_p1_vr(
    int world_size,
    int rail_count,
    int update_is_fp32,
    int gather_dg,
    int flags,
    int grid_p1,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t stage_counter_p1_ptr,
    uint64_t poison_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t is_padding_ptr,
    int64_t min_twoshot_bytes) {

    if (grid_p1 <= 0 || num_tokens <= 0) {
        return -1;
    }
    if (update_is_fp32 && gather_dg) {
        return -1;
    }
    if (rail_count != 1 && rail_count != 2) {
        return -2;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

#define DISPATCH_TS_P1(W)                                                                         \
    if (world_size == (W)) {                                                                      \
        if (gather_dg) {                                                                          \
            return launch_twoshot_p1_typed<W, false, true>(                                       \
                flags, grid_p1, stream, update_base, num_tokens, rank, send_base, ctrl_base,      \
                slot_bytes, epoch_ptr, stage_counter_p1_ptr, poison_ptr, down_in_base,            \
                gate_in_base, is_padding_ptr, min_twoshot_bytes);                                 \
        }                                                                                         \
        if (update_is_fp32) {                                                                     \
            return launch_twoshot_p1_typed<W, true, false>(                                       \
                flags, grid_p1, stream, update_base, num_tokens, rank, send_base, ctrl_base,      \
                slot_bytes, epoch_ptr, stage_counter_p1_ptr, poison_ptr, 0, 0, is_padding_ptr,    \
                min_twoshot_bytes);                                                               \
        }                                                                                         \
        return launch_twoshot_p1_typed<W, false, false>(                                          \
            flags, grid_p1, stream, update_base, num_tokens, rank, send_base, ctrl_base,          \
            slot_bytes, epoch_ptr, stage_counter_p1_ptr, poison_ptr, 0, 0, is_padding_ptr,        \
            min_twoshot_bytes);                                                                   \
    }

    DISPATCH_TS_P1(8);
    DISPATCH_TS_P1(4);
#undef DISPATCH_TS_P1
    return -2;
}

extern "C" int roce_launch_fused_wide_residual_twoshot_p2p3_vr(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int update_is_fp32,
    int gather_dg,
    int flags,
    int grid_p1,
    int grid_p2,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_p1_ptr,
    uint64_t tail_counter_p2_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t ready_seq_ptr,
    uint64_t streams_ptr,
    uint64_t extra_update_base,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t read_logit2_ptr,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t out2_base,
    uint64_t q2_ptr,
    uint64_t scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr,
    int64_t min_twoshot_bytes) {

    if (grid_p1 <= 0 || grid_p2 <= 0 || num_tokens <= 0) {
        return -1;
    }
    if (update_is_fp32 && gather_dg) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    const float* read_logit2 = reinterpret_cast<const float*>(read_logit2_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);
    uint8_t* q2 = reinterpret_cast<uint8_t*>(q2_ptr);
    uint8_t* s2 = reinterpret_cast<uint8_t*>(scale2_ptr);

#define DISPATCH_TS_P2P3(W, R)                                                                    \
    if (world_size == (W) && rail_count == (R)) {                                                 \
        if (gather_dg) {                                                                          \
            return launch_twoshot_p2p3_typed<W, R, false, true>(                                  \
                streams_is_bf16, flags, grid_p1, grid_p2, stream, update_base, num_tokens, rank,  \
                recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,   \
                stage_counter_p1_ptr, tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr, \
                streams_ptr, 0, write_logit, retention_logit, max_forget, read_logit1,            \
                weight1_base, eps1, nullptr, 0, 0.0f, new_streams_ptr, out1_base, q1, s1,         \
                0, nullptr, nullptr, down_in_base, gate_in_base, down_out_base, gate_out_base,    \
                is_padding_ptr, min_twoshot_bytes);                                               \
        }                                                                                         \
        if (update_is_fp32) {                                                                     \
            return launch_twoshot_p2p3_typed<W, R, true, false>(                                  \
                streams_is_bf16, flags, grid_p1, grid_p2, stream, update_base, num_tokens, rank,  \
                recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,   \
                stage_counter_p1_ptr, tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr, \
                streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,         \
                read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,                 \
                new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, 0, 0, 0, 0,                \
                is_padding_ptr, min_twoshot_bytes);                                               \
        }                                                                                         \
        return launch_twoshot_p2p3_typed<W, R, false, false>(                                     \
            streams_is_bf16, flags, grid_p1, grid_p2, stream, update_base, num_tokens, rank,      \
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,       \
            stage_counter_p1_ptr, tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr,     \
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,             \
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,                     \
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, 0, 0, 0, 0,                    \
            is_padding_ptr, min_twoshot_bytes);                                                   \
    }

    DISPATCH_TS_P2P3(8, 2);
    DISPATCH_TS_P2P3(8, 1);
    DISPATCH_TS_P2P3(4, 2);
    DISPATCH_TS_P2P3(4, 1);
#undef DISPATCH_TS_P2P3
    return -2;
}

extern "C" int roce_launch_fused_wide_residual_twoshot(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int update_is_fp32,
    int gather_dg,
    int flags,
    int grid_p1,
    int grid_p2,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_p1_ptr,
    uint64_t tail_counter_p2_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t ready_seq_ptr,
    uint64_t streams_ptr,
    uint64_t extra_update_base,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t read_logit2_ptr,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t out2_base,
    uint64_t q2_ptr,
    uint64_t scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base) {
    return roce_launch_fused_wide_residual_twoshot_vr(
        world_size, rail_count, streams_is_bf16, update_is_fp32, gather_dg, flags,
        grid_p1, grid_p2, stream_ptr, update_base, num_tokens, rank, recv_base, flag_base,
        send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr, stage_counter_p1_ptr,
        tail_counter_p2_ptr, poison_ptr, spin_limit, ready_seq_ptr, streams_ptr,
        extra_update_base, write_logit_ptr, retention_logit_ptr, max_forget,
        read_logit1_ptr, weight1_base, eps1, read_logit2_ptr, weight2_base, eps2,
        new_streams_ptr, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
        down_in_base, gate_in_base, down_out_base, gate_out_base, 0ull, 0ll);
}

extern "C" int roce_launch_fused_wide_residual_lowreg_vr(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int update_is_fp32,
    int gather_dg,
    int flags,
    int grid_x,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t doorbell_seq_ptr,
    uint64_t ready_seq_ptr,
    uint64_t streams_ptr,
    uint64_t extra_update_base,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t read_logit2_ptr,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t out2_base,
    uint64_t q2_ptr,
    uint64_t scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr) {

    if (grid_x <= 0 || num_tokens <= 0) {
        return -1;
    }
    if (update_is_fp32 && gather_dg) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    const float* read_logit2 = reinterpret_cast<const float*>(read_logit2_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);
    uint8_t* q2 = reinterpret_cast<uint8_t*>(q2_ptr);
    uint8_t* s2 = reinterpret_cast<uint8_t*>(scale2_ptr);

#define DISPATCH_LR_MODE(W, R)                                                                    \
    if (world_size == (W) && rail_count == (R)) {                                                 \
        if (gather_dg) {                                                                          \
            return launch_oneshot_lowreg_typed<W, R, false, true>(                                \
                streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,            \
                recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,   \
                stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit, doorbell_seq_ptr,    \
                ready_seq_ptr, streams_ptr, 0, write_logit, retention_logit, max_forget,          \
                read_logit1, weight1_base, eps1, nullptr, 0, 0.0f, new_streams_ptr, out1_base,    \
                q1, s1, 0, nullptr, nullptr, down_in_base, gate_in_base, down_out_base,           \
                gate_out_base, is_padding_ptr);                                                   \
        }                                                                                         \
        if (update_is_fp32) {                                                                     \
            return launch_oneshot_lowreg_typed<W, R, true, false>(                                \
                streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,            \
                recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,   \
                stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit, doorbell_seq_ptr,    \
                ready_seq_ptr, streams_ptr, extra_update_base, write_logit, retention_logit,      \
                max_forget, read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,     \
                new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, 0, 0, 0, 0,                \
                is_padding_ptr);                                                                  \
        }                                                                                         \
        return launch_oneshot_lowreg_typed<W, R, false, false>(                                   \
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,                \
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr,       \
            stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit, doorbell_seq_ptr,        \
            ready_seq_ptr, streams_ptr, extra_update_base, write_logit, retention_logit,          \
            max_forget, read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,         \
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, 0, 0, 0, 0, is_padding_ptr);   \
    }

    DISPATCH_LR_MODE(8, 2);
    DISPATCH_LR_MODE(8, 1);
    DISPATCH_LR_MODE(4, 2);
    DISPATCH_LR_MODE(4, 1);
    DISPATCH_LR_MODE(2, 2);
    DISPATCH_LR_MODE(2, 1);
#undef DISPATCH_LR_MODE
    return -2;
}

extern "C" int roce_launch_fused_wide_residual_lowreg(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int update_is_fp32,
    int gather_dg,
    int flags,
    int grid_x,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t doorbell_seq_ptr,
    uint64_t ready_seq_ptr,
    uint64_t streams_ptr,
    uint64_t extra_update_base,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t read_logit2_ptr,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t out2_base,
    uint64_t q2_ptr,
    uint64_t scale2_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base) {
    return roce_launch_fused_wide_residual_lowreg_vr(
        world_size, rail_count, streams_is_bf16, update_is_fp32, gather_dg, flags,
        grid_x, stream_ptr, update_base, num_tokens, rank, recv_base, flag_base,
        send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr,
        tail_counter_ptr, poison_ptr, spin_limit, doorbell_seq_ptr, ready_seq_ptr,
        streams_ptr, extra_update_base, write_logit_ptr, retention_logit_ptr, max_forget,
        read_logit1_ptr, weight1_base, eps1, read_logit2_ptr, weight2_base, eps2,
        new_streams_ptr, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
        down_in_base, gate_in_base, down_out_base, gate_out_base, 0ull);
}

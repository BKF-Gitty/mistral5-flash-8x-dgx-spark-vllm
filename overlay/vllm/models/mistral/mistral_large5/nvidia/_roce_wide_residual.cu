// Fused RoCEnante one-shot all-reduce + ML5 3-stream wide-residual write/read + RMSNorm (+ MXFP8 quant).
//
// Shares the exact RoCEnante pinned region, proxy thread, epoch, stage/tail counters,
// and poison protocol of b12x.comm.roce.RoceOneshotAllReduce so fused and standalone
// collectives interleave seamlessly inside the same CUDA graph.
//
// Specialized for hidden_size = 5632 (704 bf16x8 packs -> 704 threads = 22 warps/CTA),
// num_streams = 3, BF16 or FP32 residual streams, BF16 update/extra_update/weights.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr int kHidden = 5632;
static constexpr int kPacks = kHidden / 8;  // 704 = 22 * 32
static constexpr int kWarps = kPacks / 32;  // 22
static constexpr int kStreams = 3;
static constexpr int kPackBytes = 16;
// Fused down_proj + gate all-gather geometry (ML5 latent=1536 BF16, experts=512 FP32).
static constexpr int kDownTotal = 1536;
static constexpr int kDownTotalPacks = kDownTotal / 8;  // 192 x 16B
static constexpr int kGateTotal = 512;
static constexpr int kGateTotalPacks = kGateTotal / 4;  // 128 x 16B

// Compute common valid-row prefix length from a GPU bool is_padding[num_tokens]
// mask (0 = valid, nonzero = padding). Clamped to [1, num_tokens] so all-padding
// capture/dummy runs still post a >= 1-row RoCE doorbell. Multi-user safe:
// preserves exact row indices for every valid row in [0, valid_rows) and trims
// only trailing dead rows [valid_rows, num_tokens).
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
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val));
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
        "roce_wr_wait:\n"
        "  ld.acquire.sys.global.u32 seen, [%1];\n"
        "  setp.ne.u32 pending, seen, %2;\n"
        "  @!pending bra roce_wr_done;\n"
        "  add.u32 polls, polls, 1;\n"
        "  setp.ge.u32 expired, polls, %3;\n"
        "  @!expired bra roce_wr_wait;\n"
        "  mov.u32 %0, 1;\n"
        "roce_wr_done:\n"
        "}\n"
        : "=r"(timed_out)
        : "l"(addr), "r"(expected), "r"(limit)
        : "memory");
    return timed_out;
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
    // Experimental opt-in (VLLM_ROCENANTE_FUSED_WIDE_RECV_CG=1): bypass L1 and
    // read peer recv slots through L2 after ld.acquire.sys + __syncthreads().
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
    // 4 consecutive lanes = 32 elements = 1 MXFP8 block.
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
        int group = tidx >> 2;  // 0..175
        int64_t sf_offs = (int64_t)(group & 3)
            + (int64_t)(group >> 2) * 512
            + (int64_t)(row & 31) * 16
            + (int64_t)((row & 127) >> 5) * 4
            + (int64_t)(row >> 7) * 128 * (kHidden / 32);
        scale_ptr[sf_offs] = static_cast<uint8_t>(e8m0);
    }
}

template <bool STREAMS_BF16>
struct StreamPrefetch;

template <>
struct StreamPrefetch<true> {
    uint4 v[kStreams];

    __device__ __forceinline__ void load(uint64_t base, int row, int tidx) {
        uint64_t row_base = base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            v[s] = ld_global_v4_u32(row_base + ((int64_t)s * kPacks + tidx) * kPackBytes);
        }
    }
};

template <>
struct StreamPrefetch<false> {
    float4 lo[kStreams];
    float4 hi[kStreams];

    __device__ __forceinline__ void load(uint64_t base, int row, int tidx) {
        const float* row_in = reinterpret_cast<const float*>(base) + (int64_t)row * (kStreams * kHidden);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float* sp = row_in + (int64_t)s * kHidden + (int64_t)tidx * 8;
            lo[s] = *reinterpret_cast<const float4*>(sp);
            hi[s] = *reinterpret_cast<const float4*>(sp + 4);
        }
    }
};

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
    bool UPDATE_FP32 = false,
    bool GATHER_DG = false>
__global__ void __launch_bounds__(kPacks, 1) roce_fused_wide_residual_kernel(
    // RoCEnante transport arguments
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
    // Wide-residual arguments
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
    // Optional fused down_proj + gate all-gather arguments (GATHER_DG=true)
    const uint64_t down_in_base = 0,
    const uint64_t gate_in_base = 0,
    uint64_t down_out_base = 0,
    uint64_t gate_out_base = 0,
    // Optional GPU bool is_padding[num_tokens] mask for VLLM_ROCENANTE_WIDE_VALID_ROWS=1
    const uint64_t is_padding_ptr = 0) {

    static_assert(
        !GATHER_DG || (!UPDATE_FP32 && !EXTRA_UPDATE && !READ2),
        "GATHER_DG is only used for single-read BF16 mixer wide-residual boundaries");
    static_assert(
        !GATHER_DG || (kDownTotalPacks % WORLD == 0 && kGateTotalPacks % WORLD == 0),
        "WORLD must evenly divide kDownTotalPacks and kGateTotalPacks");
    static_assert(
        !GATHER_DG || (kDownTotalPacks + kGateTotalPacks <= kPacks),
        "Combined gather packs must fit in one CTA wave");

    constexpr int kDownSlicePacks = kDownTotalPacks / WORLD;  // 24 @ TP8, 48 @ TP4, 96 @ TP2
    constexpr int kGateSlicePacks = kGateTotalPacks / WORLD;  // 16 @ TP8, 32 @ TP4, 64 @ TP2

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
    const int64_t down_bytes = GATHER_DG
        ? (static_cast<int64_t>(valid_rows) * kDownSlicePacks * kPackBytes)
        : 0;
    const int64_t gate_bytes = GATHER_DG
        ? (static_cast<int64_t>(valid_rows) * kGateSlicePacks * kPackBytes)
        : 0;
    const int64_t off_down = mixer_bytes;
    const int64_t off_gate = mixer_bytes + down_bytes;
    const uint32_t nbytes = static_cast<uint32_t>(mixer_bytes + down_bytes + gate_bytes);

    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }

    // 1. Stage local update (+ optional down/gate slices) into pinned send[slot]
    // for valid rows [0, valid_rows); retain row==bidx mixer partial in registers.
    uint4 my_u0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 my_u0_hi = make_uint4(0u, 0u, 0u, 0u);
    for (int row = bidx; row < valid_rows; row += gdim) {
        if constexpr (UPDATE_FP32) {
            int64_t u_off = ((int64_t)row * kPacks + tidx) * (kPackBytes * 2);
            uint4 u_lo = ld_global_v4_u32(update_base + u_off);
            uint4 u_hi = ld_global_v4_u32(update_base + u_off + kPackBytes);
            st_global_v4_u32(send_slot + u_off, u_lo);
            st_global_v4_u32(send_slot + u_off + kPackBytes, u_hi);
            if (row == bidx) {
                my_u0 = u_lo;
                my_u0_hi = u_hi;
            }
        } else {
            int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
            uint4 u = ld_global_v4_u32(update_base + byte_off);
            st_global_v4_u32(send_slot + byte_off, u);
            if (row == bidx) {
                my_u0 = u;
            }
            if constexpr (GATHER_DG) {
                if (tidx < kDownSlicePacks) {
                    int64_t d_off = ((int64_t)row * kDownSlicePacks + tidx) * kPackBytes;
                    uint4 d = ld_global_v4_u32(down_in_base + d_off);
                    st_global_v4_u32(send_slot + off_down + d_off, d);
                } else if (tidx < kDownSlicePacks + kGateSlicePacks) {
                    int g_p = tidx - kDownSlicePacks;
                    int64_t g_off = ((int64_t)row * kGateSlicePacks + g_p) * kPackBytes;
                    uint4 g = ld_global_v4_u32(gate_in_base + g_off);
                    st_global_v4_u32(send_slot + off_gate + g_off, g);
                }
            }
        }
    }
    __syncthreads();

    // 2. Last block to finish staging rings the proxy doorbell.
    if (tidx == 0) {
        fence_sc_sys();
        uint32_t prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_relaxed_sys_u32(ctrl_base + 4, nbytes);
            st_relaxed_sys_u32(ctrl_base + 16 + slot * 4, nbytes);
            fence_sc_sys();
            st_relaxed_sys_u32(ctrl_base, seq);
        }
    }

    // 2.5 Prefetch weights, scalar logits, and row0 streams/extra_update while RDMA is in flight!
    float w_s[kStreams];
    float ret_s[kStreams];
    float r1_s[kStreams];
    float r2_s[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        w_s[s] = (1.0f / (1.0f + expf(-write_logit[s]))) * 2.0f;
        ret_s[s] = fmaf(1.0f / (1.0f + expf(retention_logit[s])), -max_forget, 1.0f);
        float f1 = 1.0f / (1.0f + expf(-read_logit1[s]));
        if constexpr (STREAMS_BF16) {
            f1 = __bfloat162float(__float2bfloat16_rn(f1));
        }
        r1_s[s] = f1;
        if constexpr (READ2) {
            float f2 = 1.0f / (1.0f + expf(-read_logit2[s]));
            if constexpr (STREAMS_BF16) {
                f2 = __bfloat162float(__float2bfloat16_rn(f2));
            }
            r2_s[s] = f2;
        }
    }
    uint4 g1_raw = ld_global_v4_u32(weight1_base + (int64_t)tidx * kPackBytes);
    uint4 g2_raw = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (READ2) {
        g2_raw = ld_global_v4_u32(weight2_base + (int64_t)tidx * kPackBytes);
    }

    StreamPrefetch<STREAMS_BF16> s0;
    uint4 eu0 = make_uint4(0u, 0u, 0u, 0u);
    if (bidx < valid_rows) {
        s0.load(streams_base, bidx, tidx);
        if constexpr (EXTRA_UPDATE) {
            eu0 = ld_global_v4_u32(
                extra_update_base + ((int64_t)bidx * kPacks + tidx) * kPackBytes);
        }
    }

    // 3. Wait for every peer's payload-stripe flags.
    if (tidx < WORLD * RAILS) {
        int peer = tidx / RAILS;
        int rail = tidx - peer * RAILS;
        if (peer != rank) {
            uint64_t flag_addr = flag_base
                + (((int64_t)peer * 2 + slot) * RAILS + rail) * (int64_t)flag_stride;
            const uint32_t arrival = seq ^ nbytes;
            uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, arrival, spin_limit);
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

    __shared__ float smem1[kWarps];
    __shared__ float smem2[kWarps];

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        // 4. Reduce in strict rank order + wide-residual write/read + RMSNorm (+ MXFP8 quant)
        // for valid rows [0, valid_rows) only.
        for (int row = bidx; row < valid_rows; row += gdim) {
            int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
            float acc[8];
            if constexpr (UPDATE_FP32) {
                int64_t u_off = ((int64_t)row * kPacks + tidx) * (kPackBytes * 2);
#pragma unroll
                for (int src = 0; src < WORLD; ++src) {
                    uint4 w_lo, w_hi;
                    if (src == rank) {
                        w_lo = (row == bidx) ? my_u0 : ld_global_v4_u32(update_base + u_off);
                        w_hi = (row == bidx)
                            ? my_u0_hi
                            : ld_global_v4_u32(update_base + u_off + kPackBytes);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot) * slot_bytes;
                        w_lo = ld_recv_v4_u32(peer_slot + u_off);
                        w_hi = ld_recv_v4_u32(peer_slot + u_off + kPackBytes);
                    }
                    if (src == 0) {
                        unpack_f32x8(w_lo, w_hi, acc);
                    } else {
                        accum_f32x8(w_lo, w_hi, acc);
                    }
                }
            } else {
#pragma unroll
                for (int src = 0; src < WORLD; ++src) {
                    uint4 words;
                    if (src == rank) {
                        words = (row == bidx) ? my_u0 : ld_global_v4_u32(update_base + byte_off);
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
                // Match unfused RoCEnante BF16 rounding point before wide-residual update.
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = __bfloat162float(__float2bfloat16_rn(acc[i]));
                }
            }
            if constexpr (EXTRA_UPDATE) {
                uint4 eu = (row == bidx)
                    ? eu0
                    : ld_global_v4_u32(extra_update_base + byte_off);
                accum_bf16x8(eu, acc);
            }

            float mix1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float mix2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            if constexpr (STREAMS_BF16) {
                uint64_t row_in = streams_base + (int64_t)row * (kStreams * kHidden * 2);
                uint64_t row_out = new_streams_base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    uint4 raw = (row == bidx)
                        ? s0.v[s]
                        : ld_global_v4_u32(row_in + ((int64_t)s * kPacks + tidx) * kPackBytes);
                    float xv[8];
                    unpack_bf16x8(raw, xv);
                    const float ws = w_s[s];
                    const float rs = ret_s[s];
                    const float f1 = r1_s[s];
                    const float f2 = READ2 ? r2_s[s] : 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float xn = fmaf(acc[i], ws, xv[i] * rs);
                        xn = __bfloat162float(__float2bfloat16_rn(xn));
                        xv[i] = xn;
                        mix1[i] = fmaf(f1, xn, mix1[i]);
                        if constexpr (READ2) {
                            mix2[i] = fmaf(f2, xn, mix2[i]);
                        }
                    }
                    st_global_v4_u32(
                        row_out + ((int64_t)s * kPacks + tidx) * kPackBytes,
                        pack_bf16x8(xv));
                }
            } else {
                const float* row_in = reinterpret_cast<const float*>(streams_base) + (int64_t)row * (kStreams * kHidden);
                float* row_out = reinterpret_cast<float*>(new_streams_base) + (int64_t)row * (kStreams * kHidden);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    float4 lo, hi;
                    if (row == bidx) {
                        lo = s0.lo[s];
                        hi = s0.hi[s];
                    } else {
                        const float* sp = row_in + (int64_t)s * kHidden + (int64_t)tidx * 8;
                        lo = *reinterpret_cast<const float4*>(sp);
                        hi = *reinterpret_cast<const float4*>(sp + 4);
                    }
                    float xv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    const float ws = w_s[s];
                    const float rs = ret_s[s];
                    const float f1 = r1_s[s];
                    const float f2 = READ2 ? r2_s[s] : 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float xn = fmaf(acc[i], ws, xv[i] * rs);
                        xv[i] = xn;
                        mix1[i] = fmaf(f1, xn, mix1[i]);
                        if constexpr (READ2) {
                            mix2[i] = fmaf(f2, xn, mix2[i]);
                        }
                    }
                    float* dp = row_out + (int64_t)s * kHidden + (int64_t)tidx * 8;
                    *reinterpret_cast<float4*>(dp) = make_float4(xv[0], xv[1], xv[2], xv[3]);
                    *reinterpret_cast<float4*>(dp + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
                }
            }

            // RMSNorm 1 (+ optional RMSNorm 2) sharing one block barrier.
            float ss1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(__float2bfloat16_rn(mix1[i]));
                mix1[i] = v;
                ss1 += v * v;
            }
            ss1 = warp_sum(ss1);
            if (lane == 0) {
                smem1[warp] = ss1;
            }

            if constexpr (READ2) {
                float ss2 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = __bfloat162float(__float2bfloat16_rn(mix2[i]));
                    mix2[i] = v;
                    ss2 += v * v;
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

            {
                const float inv1 = smem1[0];
                float gamma1[8];
                unpack_bf16x8(g1_raw, gamma1);
                float out1_f[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out1_f[i] = __bfloat162float(__float2bfloat16_rn(mix1[i] * inv1 * gamma1[i]));
                }
                if constexpr (STORE_NORMED1) {
                    st_global_v4_u32(out1_base + byte_off, pack_bf16x8(out1_f));
                }
                if constexpr (QUANTIZE1) {
                    store_mxfp8_pack(out1_f, q1_ptr, scale1_ptr, row, tidx, lane);
                }
            }

            if constexpr (READ2) {
                const float inv2 = smem2[0];
                float gamma2[8];
                unpack_bf16x8(g2_raw, gamma2);
                float out2_f[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out2_f[i] = __bfloat162float(__float2bfloat16_rn(mix2[i] * inv2 * gamma2[i]));
                }
                if constexpr (STORE_NORMED2) {
                    st_global_v4_u32(out2_base + byte_off, pack_bf16x8(out2_f));
                }
                if constexpr (QUANTIZE2) {
                    store_mxfp8_pack(out2_f, q2_ptr, scale2_ptr, row, tidx, lane);
                }
            }

            if constexpr (GATHER_DG) {
                // Scatter all peers' down_slice [1536 BF16 = 192 packs] and
                // gate_slice [512 FP32 = 128 packs] in one coalesced wave (320 <= 704 threads).
                if (tidx < kDownTotalPacks) {
                    const int src = tidx / kDownSlicePacks;
                    const int local_p = tidx - src * kDownSlicePacks;
                    const int64_t src_off =
                        ((int64_t)row * kDownSlicePacks + local_p) * kPackBytes;
                    uint4 val;
                    if (src == rank) {
                        val = ld_global_v4_u32(down_in_base + src_off);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot) * slot_bytes;
                        val = ld_recv_v4_u32(peer_slot + off_down + src_off);
                    }
                    st_global_v4_u32(
                        down_out_base + ((int64_t)row * kDownTotalPacks + tidx) * kPackBytes,
                        val);
                } else if (tidx < kDownTotalPacks + kGateTotalPacks) {
                    const int g_idx = tidx - kDownTotalPacks;
                    const int src = g_idx / kGateSlicePacks;
                    const int local_p = g_idx - src * kGateSlicePacks;
                    const int64_t src_off =
                        ((int64_t)row * kGateSlicePacks + local_p) * kPackBytes;
                    uint4 val;
                    if (src == rank) {
                        val = ld_global_v4_u32(gate_in_base + src_off);
                    } else {
                        uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot) * slot_bytes;
                        val = ld_recv_v4_u32(peer_slot + off_gate + src_off);
                    }
                    st_global_v4_u32(
                        gate_out_base + ((int64_t)row * kGateTotalPacks + g_idx) * kPackBytes,
                        val);
                }
            }

            // Prevent warp 0 from overwriting smem1[0]/smem2[0] on row+gdim
            // before other warps finish reading inv1/inv2 for the current row.
            if (row + gdim < valid_rows) {
                __syncthreads();
            }
        }

        // Explicitly zero trailing dead output rows [valid_rows, num_tokens)
        // without ever reading dead input rows.
        if (valid_rows < num_tokens) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            const float4 zf4 = make_float4(0.f, 0.f, 0.f, 0.f);
            const uint2 z2 = make_uint2(0u, 0u);
            for (int row = valid_rows + bidx; row < num_tokens; row += gdim) {
                const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
                if constexpr (STREAMS_BF16) {
                    uint64_t row_out = new_streams_base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
                    for (int s = 0; s < kStreams; ++s) {
                        st_global_v4_u32(
                            row_out + ((int64_t)s * kPacks + tidx) * kPackBytes, z4);
                    }
                } else {
                    float* row_out = reinterpret_cast<float*>(new_streams_base)
                        + (int64_t)row * (kStreams * kHidden);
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
                    *reinterpret_cast<uint2*>(
                        q1_ptr + (int64_t)row * kHidden + (int64_t)tidx * 8) = z2;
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
                            down_out_base + ((int64_t)row * kDownTotalPacks + tidx) * kPackBytes,
                            z4);
                    } else if (tidx < kDownTotalPacks + kGateTotalPacks) {
                        const int g_idx = tidx - kDownTotalPacks;
                        st_global_v4_u32(
                            gate_out_base + ((int64_t)row * kGateTotalPacks + g_idx) * kPackBytes,
                            z4);
                    }
                }
            }
        }

        // Zero-fill MXFP8 scale dead + padding rows [valid_rows, ceil(num_tokens/128)*128).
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

    // 5. Last block to finish advances the device-resident epoch.
    fence_sc_gpu();
    __syncthreads();
    if (tidx == 0) {
        uint32_t prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys_u32(ctrl_base + 8) == 0u) {
                st_release_gpu_u32(epoch_ptr, seq);
            }
        }
    }
}

template <int WORLD, int RAILS, bool STREAMS_BF16>
int dispatch_flags(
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
    uint64_t is_padding_ptr) {

#define LAUNCH_CASE(EU, SN1, Q1, R2, SN2, Q2)                                                     \
    case (((EU) << 0) | ((SN1) << 1) | ((Q1) << 2) | ((R2) << 3) | ((SN2) << 4) | ((Q2) << 5)):  \
        roce_fused_wide_residual_kernel<WORLD, RAILS, STREAMS_BF16, EU, SN1, Q1, R2, SN2, Q2>     \
            <<<grid_x, kPacks, 0, stream>>>(                                                      \
                update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,        \
                slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,          \
                poison_ptr, spin_limit, streams_base, extra_update_base, write_logit,             \
                retention_logit, max_forget, read_logit1, weight1_base, eps1, read_logit2,        \
                weight2_base, eps2, new_streams_base, out1_base, q1_ptr, scale1_ptr,              \
                out2_base, q2_ptr, scale2_ptr, 0, 0, 0, 0, is_padding_ptr);                       \
        return 0

    switch (flags) {
        // BF16 variants
        LAUNCH_CASE(0, 1, 0, 0, 0, 0);
        LAUNCH_CASE(1, 1, 0, 0, 0, 0);
        LAUNCH_CASE(0, 1, 0, 1, 1, 0);
        LAUNCH_CASE(1, 1, 0, 1, 1, 0);
        // MXFP8 variants (compatible with online MXFP8 non-expert quantization!)
        LAUNCH_CASE(0, 0, 1, 0, 0, 0);
        LAUNCH_CASE(0, 1, 1, 0, 0, 0);
        LAUNCH_CASE(1, 0, 1, 0, 0, 0);
        LAUNCH_CASE(1, 1, 1, 0, 0, 0);
        LAUNCH_CASE(0, 0, 1, 1, 1, 0);
        LAUNCH_CASE(0, 1, 1, 1, 1, 0);
        LAUNCH_CASE(0, 0, 1, 1, 1, 1);
        LAUNCH_CASE(0, 1, 1, 1, 1, 1);
        LAUNCH_CASE(1, 0, 1, 1, 1, 0);
        LAUNCH_CASE(1, 1, 1, 1, 1, 0);
        LAUNCH_CASE(1, 0, 1, 1, 1, 1);
        LAUNCH_CASE(1, 1, 1, 1, 1, 1);
        default:
            return -1;
    }
#undef LAUNCH_CASE
}

template <int WORLD, int RAILS>
int dispatch_streams(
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
    uint64_t is_padding_ptr) {
    if (streams_is_bf16) {
        return dispatch_flags<WORLD, RAILS, true>(
            flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_base, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
            is_padding_ptr);
    }
    return dispatch_flags<WORLD, RAILS, false>(
        flags, grid_x, stream, update_base, num_tokens, rank,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
        epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
        streams_base, extra_update_base, write_logit, retention_logit, max_forget,
        read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
        new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
        is_padding_ptr);
}

}  // namespace

extern "C" int roce_launch_fused_wide_residual_vr(
    int world_size,
    int rail_count,
    int streams_is_bf16,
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
    uint64_t is_padding_ptr) {

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    const float* read_logit2 = reinterpret_cast<const float*>(read_logit2_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);
    uint8_t* q2 = reinterpret_cast<uint8_t*>(q2_ptr);
    uint8_t* s2 = reinterpret_cast<uint8_t*>(scale2_ptr);

    if (world_size == 8 && rail_count == 2) {
        return dispatch_streams<8, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 8 && rail_count == 1) {
        return dispatch_streams<8, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 2) {
        return dispatch_streams<4, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 1) {
        return dispatch_streams<4, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 2) {
        return dispatch_streams<2, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 1) {
        return dispatch_streams<2, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    return -2;
}

extern "C" int roce_launch_fused_wide_residual(
    int world_size,
    int rail_count,
    int streams_is_bf16,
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
    uint64_t scale2_ptr) {
    return roce_launch_fused_wide_residual_vr(
        world_size, rail_count, streams_is_bf16, flags, grid_x, stream_ptr,
        update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,
        slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,
        poison_ptr, spin_limit, streams_ptr, extra_update_base, write_logit_ptr,
        retention_logit_ptr, max_forget, read_logit1_ptr, weight1_base, eps1,
        read_logit2_ptr, weight2_base, eps2, new_streams_ptr, out1_base, q1_ptr,
        scale1_ptr, out2_base, q2_ptr, scale2_ptr, 0ull);
}

namespace {

template <int WORLD, int RAILS, bool STREAMS_BF16>
int dispatch_flags_fp32(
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
    uint64_t is_padding_ptr) {

#define LAUNCH_CASE_F32(SN1, Q1, R2, SN2, Q2)                                                     \
    case (((0) << 0) | ((SN1) << 1) | ((Q1) << 2) | ((R2) << 3) | ((SN2) << 4) | ((Q2) << 5)):   \
        roce_fused_wide_residual_kernel<WORLD, RAILS, STREAMS_BF16, false, SN1, Q1, R2, SN2, Q2, true> \
            <<<grid_x, kPacks, 0, stream>>>(                                                      \
                update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,        \
                slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,          \
                poison_ptr, spin_limit, streams_base, extra_update_base, write_logit,             \
                retention_logit, max_forget, read_logit1, weight1_base, eps1, read_logit2,        \
                weight2_base, eps2, new_streams_base, out1_base, q1_ptr, scale1_ptr,              \
                out2_base, q2_ptr, scale2_ptr, 0, 0, 0, 0, is_padding_ptr);                       \
        return 0

    switch (flags) {
        // BF16 variants (no extra_update: routed + shared already summed in FP32)
        LAUNCH_CASE_F32(1, 0, 0, 0, 0);
        LAUNCH_CASE_F32(1, 0, 1, 1, 0);
        // MXFP8 variants
        LAUNCH_CASE_F32(0, 1, 0, 0, 0);
        LAUNCH_CASE_F32(1, 1, 0, 0, 0);
        LAUNCH_CASE_F32(0, 1, 1, 1, 0);
        LAUNCH_CASE_F32(1, 1, 1, 1, 0);
        LAUNCH_CASE_F32(0, 1, 1, 1, 1);
        LAUNCH_CASE_F32(1, 1, 1, 1, 1);
        default:
            return -1;
    }
#undef LAUNCH_CASE_F32
}

template <int WORLD, int RAILS>
int dispatch_streams_fp32(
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
    uint64_t is_padding_ptr) {
    if (streams_is_bf16) {
        return dispatch_flags_fp32<WORLD, RAILS, true>(
            flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_base, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
            is_padding_ptr);
    }
    return dispatch_flags_fp32<WORLD, RAILS, false>(
        flags, grid_x, stream, update_base, num_tokens, rank,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
        epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
        streams_base, extra_update_base, write_logit, retention_logit, max_forget,
        read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
        new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr,
        is_padding_ptr);
}

}  // namespace

extern "C" int roce_launch_fused_wide_residual_fp32_vr(
    int world_size,
    int rail_count,
    int streams_is_bf16,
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
    uint64_t is_padding_ptr) {

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    const float* read_logit2 = reinterpret_cast<const float*>(read_logit2_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);
    uint8_t* q2 = reinterpret_cast<uint8_t*>(q2_ptr);
    uint8_t* s2 = reinterpret_cast<uint8_t*>(scale2_ptr);

    if (world_size == 8 && rail_count == 2) {
        return dispatch_streams_fp32<8, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 8 && rail_count == 1) {
        return dispatch_streams_fp32<8, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 2) {
        return dispatch_streams_fp32<4, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 1) {
        return dispatch_streams_fp32<4, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 2) {
        return dispatch_streams_fp32<2, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 1) {
        return dispatch_streams_fp32<2, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2, is_padding_ptr);
    }
    return -2;
}

extern "C" int roce_launch_fused_wide_residual_fp32(
    int world_size,
    int rail_count,
    int streams_is_bf16,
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
    uint64_t scale2_ptr) {
    return roce_launch_fused_wide_residual_fp32_vr(
        world_size, rail_count, streams_is_bf16, flags, grid_x, stream_ptr,
        update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,
        slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,
        poison_ptr, spin_limit, streams_ptr, extra_update_base, write_logit_ptr,
        retention_logit_ptr, max_forget, read_logit1_ptr, weight1_base, eps1,
        read_logit2_ptr, weight2_base, eps2, new_streams_ptr, out1_base, q1_ptr,
        scale1_ptr, out2_base, q2_ptr, scale2_ptr, 0ull);
}

namespace {

template <int WORLD, int RAILS, bool STREAMS_BF16>
int dispatch_flags_gather(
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
    uint64_t streams_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr) {

#define LAUNCH_CASE_GATHER(SN1, Q1)                                                               \
    case (((0) << 0) | ((SN1) << 1) | ((Q1) << 2)):                                                \
        roce_fused_wide_residual_kernel<                                                          \
            WORLD, RAILS, STREAMS_BF16, false, SN1, Q1, false, false, false, false, true>         \
            <<<grid_x, kPacks, 0, stream>>>(                                                      \
                update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,        \
                slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,          \
                poison_ptr, spin_limit, streams_base, 0, write_logit,                             \
                retention_logit, max_forget, read_logit1, weight1_base, eps1, nullptr,            \
                0, 0.0f, new_streams_base, out1_base, q1_ptr, scale1_ptr,                         \
                0, nullptr, nullptr, down_in_base, gate_in_base, down_out_base, gate_out_base,    \
                is_padding_ptr);                                                                  \
        return 0

    switch (flags) {
        LAUNCH_CASE_GATHER(1, 0);
        LAUNCH_CASE_GATHER(0, 1);
        LAUNCH_CASE_GATHER(1, 1);
        default:
            return -1;
    }
#undef LAUNCH_CASE_GATHER
}

template <int WORLD, int RAILS>
int dispatch_streams_gather(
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
    uint64_t streams_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr) {
    if (streams_is_bf16) {
        return dispatch_flags_gather<WORLD, RAILS, true>(
            flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_base, out1_base, q1_ptr, scale1_ptr,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    return dispatch_flags_gather<WORLD, RAILS, false>(
        flags, grid_x, stream, update_base, num_tokens, rank,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
        epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
        streams_base, write_logit, retention_logit, max_forget,
        read_logit1, weight1_base, eps1, new_streams_base, out1_base, q1_ptr, scale1_ptr,
        down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
}

}  // namespace

extern "C" int roce_launch_fused_wide_residual_gather_vr(
    int world_size,
    int rail_count,
    int streams_is_bf16,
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
    uint64_t streams_ptr,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t is_padding_ptr) {

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);

    if (world_size == 8 && rail_count == 2) {
        return dispatch_streams_gather<8, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    if (world_size == 8 && rail_count == 1) {
        return dispatch_streams_gather<8, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 2) {
        return dispatch_streams_gather<4, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 1) {
        return dispatch_streams_gather<4, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 2) {
        return dispatch_streams_gather<2, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 1) {
        return dispatch_streams_gather<2, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            down_in_base, gate_in_base, down_out_base, gate_out_base, is_padding_ptr);
    }
    return -2;
}

extern "C" int roce_launch_fused_wide_residual_gather(
    int world_size,
    int rail_count,
    int streams_is_bf16,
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
    uint64_t streams_ptr,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t down_out_base,
    uint64_t gate_out_base) {
    return roce_launch_fused_wide_residual_gather_vr(
        world_size, rail_count, streams_is_bf16, flags, grid_x, stream_ptr,
        update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,
        slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,
        poison_ptr, spin_limit, streams_ptr, write_logit_ptr, retention_logit_ptr,
        max_forget, read_logit1_ptr, weight1_base, eps1, new_streams_ptr,
        out1_base, q1_ptr, scale1_ptr, down_in_base, gate_in_base, down_out_base,
        gate_out_base, 0ull);
}

// ============================================================================
// Split-phase non-blocking RoCEnante collectives for single-stream DECODE
// network/weight-read overlap (VLLM_MISTRAL5_ROCE_SPLIT_OVERLAP=1,
// VLLM_MISTRAL5_MIXER_WR_SPLIT_OVERLAP=1).
//
// Protocol contract (100% compatible with blocking RoCEnante ops):
//   - *_start: stages local payload into send[seq & 1], fences sys, rings
//     proxy doorbell (ctrl[0] = seq) via stage_counter. Does NOT modify epoch.
//   - [Overlap window: pure local weight reads on the SAME CUDA stream at full
//     48 SMs with ZERO spinning CTAs and ZERO other RoCE collectives.]
//   - *_finish: waits for peer stripe flags (already arrived), reduces in
//     strict rank order 0..WORLD-1 reading own rank from send[seq & 1],
//     optionally performs wide-residual write/read/RMSNorm/MXFP8 quant, and
//     advances epoch = seq via tail_counter.
// ============================================================================

namespace {

static constexpr int kArThreads = 512;

__global__ void __launch_bounds__(kArThreads, 1) roce_ar_bf16_start_kernel(
    const uint64_t src_base,
    const int size_packs,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const uint64_t epoch_ptr,
    const uint64_t stage_counter_ptr,
    const uint64_t poison_ptr,
    const int num_tokens = 1,
    const int row_packs = 0,
    const uint64_t is_padding_ptr = 0) {
    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }
    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;

    int active_packs = size_packs;
    if (is_padding_ptr != 0ull && num_tokens > 0 && row_packs > 0) {
        int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);
        int vr_packs = valid_rows * row_packs;
        if (vr_packs > 0 && vr_packs < active_packs) {
            active_packs = vr_packs;
        }
    }

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq = epoch + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint64_t send_slot = send_base + slot * slot_bytes;
    const uint32_t nbytes = static_cast<uint32_t>(active_packs * kPackBytes);

    for (int p = bidx * kArThreads + tidx; p < active_packs; p += gdim * kArThreads) {
        int64_t byte_off = static_cast<int64_t>(p) * kPackBytes;
        uint4 v = ld_global_v4_u32(src_base + byte_off);
        st_global_v4_u32(send_slot + byte_off, v);
    }
    __syncthreads();

    if (tidx == 0) {
        fence_sc_sys();
        uint32_t prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_relaxed_sys_u32(ctrl_base + 4, nbytes);
            st_relaxed_sys_u32(ctrl_base + 16 + slot * 4, nbytes);
            fence_sc_sys();
            st_relaxed_sys_u32(ctrl_base, seq);
        }
    }
}

template <int WORLD, int RAILS>
__global__ void __launch_bounds__(kArThreads, 1) roce_ar_bf16_finish_kernel(
    const uint64_t dst_base,
    const int size_packs,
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
    const int num_tokens = 1,
    const int row_packs = 0,
    const uint64_t is_padding_ptr = 0) {
    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }
    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;

    int active_packs = size_packs;
    if (is_padding_ptr != 0ull && num_tokens > 0 && row_packs > 0) {
        int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);
        int vr_packs = valid_rows * row_packs;
        if (vr_packs > 0 && vr_packs < active_packs) {
            active_packs = vr_packs;
        }
    }

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq = epoch + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint64_t send_slot = send_base + slot * slot_bytes;

    if (tidx < WORLD * RAILS) {
        int peer = tidx / RAILS;
        int rail = tidx - peer * RAILS;
        if (peer != rank) {
            uint64_t flag_addr = flag_base
                + (((int64_t)peer * 2 + slot) * RAILS + rail) * (int64_t)flag_stride;
            const uint32_t arrival = seq ^ uint32_t(active_packs * kPackBytes);
            uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, arrival, spin_limit);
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

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        for (int p = bidx * kArThreads + tidx; p < active_packs; p += gdim * kArThreads) {
            int64_t byte_off = static_cast<int64_t>(p) * kPackBytes;
            float acc[8];
#pragma unroll
            for (int src = 0; src < WORLD; ++src) {
                uint4 words;
                if (src == rank) {
                    words = ld_global_v4_u32(send_slot + byte_off);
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
            st_global_v4_u32(dst_base + byte_off, pack_bf16x8(acc));
        }
        if (active_packs < size_packs) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int p = active_packs + bidx * kArThreads + tidx;
                 p < size_packs;
                 p += gdim * kArThreads) {
                st_global_v4_u32(dst_base + static_cast<int64_t>(p) * kPackBytes, z4);
            }
        }
    }

    fence_sc_gpu();
    __syncthreads();
    if (tidx == 0) {
        uint32_t prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys_u32(ctrl_base + 8) == 0u) {
                st_release_gpu_u32(epoch_ptr, seq);
            }
        }
    }
}

__global__ void __launch_bounds__(kPacks, 1) roce_fused_wide_residual_start_kernel(
    const uint64_t update_base,
    const int num_tokens,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const uint64_t epoch_ptr,
    const uint64_t stage_counter_ptr,
    const uint64_t poison_ptr,
    const uint64_t is_padding_ptr = 0) {
    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }
    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;
    const int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq = epoch + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint64_t send_slot = send_base + slot * slot_bytes;
    const uint32_t nbytes = static_cast<uint32_t>(
        static_cast<int64_t>(valid_rows) * (kHidden * 2));

    for (int row = bidx; row < valid_rows; row += gdim) {
        int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
        uint4 u = ld_global_v4_u32(update_base + byte_off);
        st_global_v4_u32(send_slot + byte_off, u);
    }
    __syncthreads();

    if (tidx == 0) {
        fence_sc_sys();
        uint32_t prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_relaxed_sys_u32(ctrl_base + 4, nbytes);
            st_relaxed_sys_u32(ctrl_base + 16 + slot * 4, nbytes);
            fence_sc_sys();
            st_relaxed_sys_u32(ctrl_base, seq);
        }
    }
}

template <
    int WORLD,
    int RAILS,
    bool STREAMS_BF16,
    bool STORE_NORMED1,
    bool QUANTIZE1>
__global__ void __launch_bounds__(kPacks, 1) roce_fused_wide_residual_finish_kernel(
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
    const uint64_t streams_base,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float max_forget,
    const float* __restrict__ read_logit1,
    const uint64_t weight1_base,
    const float eps1,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* __restrict__ q1_ptr,
    uint8_t* __restrict__ scale1_ptr,
    const uint64_t is_padding_ptr = 0) {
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

    float w_s[kStreams];
    float ret_s[kStreams];
    float r1_s[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        w_s[s] = (1.0f / (1.0f + expf(-write_logit[s]))) * 2.0f;
        ret_s[s] = fmaf(1.0f / (1.0f + expf(retention_logit[s])), -max_forget, 1.0f);
        float f1 = 1.0f / (1.0f + expf(-read_logit1[s]));
        if constexpr (STREAMS_BF16) {
            f1 = __bfloat162float(__float2bfloat16_rn(f1));
        }
        r1_s[s] = f1;
    }
    uint4 g1_raw = ld_global_v4_u32(weight1_base + (int64_t)tidx * kPackBytes);
    StreamPrefetch<STREAMS_BF16> s0;
    if (bidx < valid_rows) {
        s0.load(streams_base, bidx, tidx);
    }

    if (tidx < WORLD * RAILS) {
        int peer = tidx / RAILS;
        int rail = tidx - peer * RAILS;
        if (peer != rank) {
            uint64_t flag_addr = flag_base
                + (((int64_t)peer * 2 + slot) * RAILS + rail) * (int64_t)flag_stride;
            const uint32_t arrival = seq ^ uint32_t(valid_rows * kHidden * 2);
            uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, arrival, spin_limit);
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

    __shared__ float smem1[kWarps];

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        for (int row = bidx; row < valid_rows; row += gdim) {
            int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
            float acc[8];
#pragma unroll
            for (int src = 0; src < WORLD; ++src) {
                uint4 words;
                if (src == rank) {
                    words = ld_global_v4_u32(send_slot + byte_off);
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

            float mix1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (STREAMS_BF16) {
                uint64_t row_in = streams_base + (int64_t)row * (kStreams * kHidden * 2);
                uint64_t row_out = new_streams_base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    uint4 raw = (row == bidx)
                        ? s0.v[s]
                        : ld_global_v4_u32(row_in + ((int64_t)s * kPacks + tidx) * kPackBytes);
                    float xv[8];
                    unpack_bf16x8(raw, xv);
                    const float ws = w_s[s];
                    const float rs = ret_s[s];
                    const float f1 = r1_s[s];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float xn = fmaf(acc[i], ws, xv[i] * rs);
                        xn = __bfloat162float(__float2bfloat16_rn(xn));
                        xv[i] = xn;
                        mix1[i] = fmaf(f1, xn, mix1[i]);
                    }
                    st_global_v4_u32(
                        row_out + ((int64_t)s * kPacks + tidx) * kPackBytes,
                        pack_bf16x8(xv));
                }
            } else {
                const float* row_in = reinterpret_cast<const float*>(streams_base) + (int64_t)row * (kStreams * kHidden);
                float* row_out = reinterpret_cast<float*>(new_streams_base) + (int64_t)row * (kStreams * kHidden);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    float4 lo, hi;
                    if (row == bidx) {
                        lo = s0.lo[s];
                        hi = s0.hi[s];
                    } else {
                        const float* sp = row_in + (int64_t)s * kHidden + (int64_t)tidx * 8;
                        lo = *reinterpret_cast<const float4*>(sp);
                        hi = *reinterpret_cast<const float4*>(sp + 4);
                    }
                    float xv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    const float ws = w_s[s];
                    const float rs = ret_s[s];
                    const float f1 = r1_s[s];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float xn = fmaf(acc[i], ws, xv[i] * rs);
                        xv[i] = xn;
                        mix1[i] = fmaf(f1, xn, mix1[i]);
                    }
                    float* dp = row_out + (int64_t)s * kHidden + (int64_t)tidx * 8;
                    *reinterpret_cast<float4*>(dp) = make_float4(xv[0], xv[1], xv[2], xv[3]);
                    *reinterpret_cast<float4*>(dp + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
                }
            }

            float ss1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(__float2bfloat16_rn(mix1[i]));
                mix1[i] = v;
                ss1 += v * v;
            }
            ss1 = warp_sum(ss1);
            if (lane == 0) {
                smem1[warp] = ss1;
            }
            __syncthreads();

            if (warp == 0) {
                float bsum1 = (lane < kWarps) ? smem1[lane] : 0.0f;
                bsum1 = warp_sum(bsum1);
                if (lane == 0) {
                    smem1[0] = rsqrtf(__fdiv_rn(bsum1, static_cast<float>(kHidden)) + eps1);
                }
            }
            __syncthreads();

            {
                const float inv1 = smem1[0];
                float gamma1[8];
                unpack_bf16x8(g1_raw, gamma1);
                float out1_f[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out1_f[i] = __bfloat162float(__float2bfloat16_rn(mix1[i] * inv1 * gamma1[i]));
                }
                if constexpr (STORE_NORMED1) {
                    st_global_v4_u32(out1_base + byte_off, pack_bf16x8(out1_f));
                }
                if constexpr (QUANTIZE1) {
                    store_mxfp8_pack(out1_f, q1_ptr, scale1_ptr, row, tidx, lane);
                }
            }

            if (row + gdim < valid_rows) {
                __syncthreads();
            }
        }

        if (valid_rows < num_tokens) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            const float4 zf4 = make_float4(0.f, 0.f, 0.f, 0.f);
            const uint2 z2 = make_uint2(0u, 0u);
            for (int row = valid_rows + bidx; row < num_tokens; row += gdim) {
                const int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
                if constexpr (STREAMS_BF16) {
                    uint64_t row_out = new_streams_base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
                    for (int s = 0; s < kStreams; ++s) {
                        st_global_v4_u32(
                            row_out + ((int64_t)s * kPacks + tidx) * kPackBytes, z4);
                    }
                } else {
                    float* row_out = reinterpret_cast<float*>(new_streams_base)
                        + (int64_t)row * (kStreams * kHidden);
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
                    *reinterpret_cast<uint2*>(
                        q1_ptr + (int64_t)row * kHidden + (int64_t)tidx * 8) = z2;
                }
            }
        }

        if constexpr (QUANTIZE1) {
            const int padded_rows = ((num_tokens + 127) / 128) * 128;
            const int group = tidx >> 2;
            const int sub = tidx & 3;
            for (int row = valid_rows + (bidx << 2) + sub; row < padded_rows; row += (gdim << 2)) {
                int64_t sf_offs = (int64_t)(group & 3)
                    + (int64_t)(group >> 2) * 512
                    + (int64_t)(row & 31) * 16
                    + (int64_t)((row & 127) >> 5) * 4
                    + (int64_t)(row >> 7) * 128 * (kHidden / 32);
                scale1_ptr[sf_offs] = 0;
            }
        }
    }

    fence_sc_gpu();
    __syncthreads();
    if (tidx == 0) {
        uint32_t prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys_u32(ctrl_base + 8) == 0u) {
                st_release_gpu_u32(epoch_ptr, seq);
            }
        }
    }
}

template <int WORLD, int RAILS, bool STREAMS_BF16>
int dispatch_flags_finish(
    int flags,
    int grid_x,
    cudaStream_t stream,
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
    uint64_t streams_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t is_padding_ptr) {

#define LAUNCH_CASE_FINISH(SN1, Q1)                                                               \
    case (((0) << 0) | ((SN1) << 1) | ((Q1) << 2)):                                                \
        roce_fused_wide_residual_finish_kernel<WORLD, RAILS, STREAMS_BF16, SN1, Q1>               \
            <<<grid_x, kPacks, 0, stream>>>(                                                      \
                num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,                     \
                slot_bytes, flag_stride, epoch_ptr, tail_counter_ptr,                             \
                poison_ptr, spin_limit, streams_base, write_logit,                                \
                retention_logit, max_forget, read_logit1, weight1_base, eps1,                     \
                new_streams_base, out1_base, q1_ptr, scale1_ptr, is_padding_ptr);                 \
        return 0

    switch (flags) {
        LAUNCH_CASE_FINISH(1, 0);
        LAUNCH_CASE_FINISH(0, 1);
        LAUNCH_CASE_FINISH(1, 1);
        default:
            return -1;
    }
#undef LAUNCH_CASE_FINISH
}

template <int WORLD, int RAILS>
int dispatch_streams_finish(
    int streams_is_bf16,
    int flags,
    int grid_x,
    cudaStream_t stream,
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
    uint64_t streams_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t is_padding_ptr) {
    if (streams_is_bf16) {
        return dispatch_flags_finish<WORLD, RAILS, true>(
            flags, grid_x, stream, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_base, out1_base, q1_ptr, scale1_ptr,
            is_padding_ptr);
    }
    return dispatch_flags_finish<WORLD, RAILS, false>(
        flags, grid_x, stream, num_tokens, rank,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
        epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
        streams_base, write_logit, retention_logit, max_forget,
        read_logit1, weight1_base, eps1, new_streams_base, out1_base, q1_ptr, scale1_ptr,
        is_padding_ptr);
}

}  // namespace

extern "C" int roce_launch_ar_bf16_start_vr(
    int grid_x,
    void* stream_ptr,
    uint64_t src_base,
    int size_packs,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t poison_ptr,
    int num_tokens,
    int row_packs,
    uint64_t is_padding_ptr) {
    if (grid_x <= 0 || size_packs <= 0) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    roce_ar_bf16_start_kernel<<<grid_x, kArThreads, 0, stream>>>(
        src_base, size_packs, send_base, ctrl_base, slot_bytes,
        epoch_ptr, stage_counter_ptr, poison_ptr,
        num_tokens, row_packs, is_padding_ptr);
    return 0;
}

extern "C" int roce_launch_ar_bf16_start(
    int grid_x,
    void* stream_ptr,
    uint64_t src_base,
    int size_packs,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t poison_ptr) {
    return roce_launch_ar_bf16_start_vr(
        grid_x, stream_ptr, src_base, size_packs, send_base, ctrl_base,
        slot_bytes, epoch_ptr, stage_counter_ptr, poison_ptr,
        1, size_packs, 0ull);
}

extern "C" int roce_launch_ar_bf16_finish_vr(
    int world_size,
    int rail_count,
    int grid_x,
    void* stream_ptr,
    uint64_t dst_base,
    int size_packs,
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
    int num_tokens,
    int row_packs,
    uint64_t is_padding_ptr) {
    if (grid_x <= 0 || size_packs <= 0) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#define LAUNCH_AR_FINISH(W, R)                                                                    \
    if (world_size == (W) && rail_count == (R)) {                                                 \
        roce_ar_bf16_finish_kernel<W, R><<<grid_x, kArThreads, 0, stream>>>(                      \
            dst_base, size_packs, rank, recv_base, flag_base, send_base, ctrl_base,               \
            slot_bytes, flag_stride, epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,         \
            num_tokens, row_packs, is_padding_ptr);                                               \
        return 0;                                                                                 \
    }
    LAUNCH_AR_FINISH(8, 2);
    LAUNCH_AR_FINISH(8, 1);
    LAUNCH_AR_FINISH(4, 2);
    LAUNCH_AR_FINISH(4, 1);
    LAUNCH_AR_FINISH(2, 2);
    LAUNCH_AR_FINISH(2, 1);
#undef LAUNCH_AR_FINISH
    return -2;
}

extern "C" int roce_launch_ar_bf16_finish(
    int world_size,
    int rail_count,
    int grid_x,
    void* stream_ptr,
    uint64_t dst_base,
    int size_packs,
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
    uint32_t spin_limit) {
    return roce_launch_ar_bf16_finish_vr(
        world_size, rail_count, grid_x, stream_ptr, dst_base, size_packs, rank,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
        epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
        1, size_packs, 0ull);
}

extern "C" int roce_launch_fused_wide_residual_start_vr(
    int grid_x,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t poison_ptr,
    uint64_t is_padding_ptr) {
    if (grid_x <= 0 || num_tokens <= 0) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    roce_fused_wide_residual_start_kernel<<<grid_x, kPacks, 0, stream>>>(
        update_base, num_tokens, send_base, ctrl_base, slot_bytes,
        epoch_ptr, stage_counter_ptr, poison_ptr, is_padding_ptr);
    return 0;
}

extern "C" int roce_launch_fused_wide_residual_start(
    int grid_x,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t poison_ptr) {
    return roce_launch_fused_wide_residual_start_vr(
        grid_x, stream_ptr, update_base, num_tokens, send_base, ctrl_base,
        slot_bytes, epoch_ptr, stage_counter_ptr, poison_ptr, 0ull);
}

extern "C" int roce_launch_fused_wide_residual_finish_vr(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int flags,
    int grid_x,
    void* stream_ptr,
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
    uint64_t streams_ptr,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t is_padding_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);

    if (world_size == 8 && rail_count == 2) {
        return dispatch_streams_finish<8, 2>(
            streams_is_bf16, flags, grid_x, stream, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            is_padding_ptr);
    }
    if (world_size == 8 && rail_count == 1) {
        return dispatch_streams_finish<8, 1>(
            streams_is_bf16, flags, grid_x, stream, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 2) {
        return dispatch_streams_finish<4, 2>(
            streams_is_bf16, flags, grid_x, stream, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            is_padding_ptr);
    }
    if (world_size == 4 && rail_count == 1) {
        return dispatch_streams_finish<4, 1>(
            streams_is_bf16, flags, grid_x, stream, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 2) {
        return dispatch_streams_finish<2, 2>(
            streams_is_bf16, flags, grid_x, stream, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            is_padding_ptr);
    }
    if (world_size == 2 && rail_count == 1) {
        return dispatch_streams_finish<2, 1>(
            streams_is_bf16, flags, grid_x, stream, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, new_streams_ptr, out1_base, q1, s1,
            is_padding_ptr);
    }
    return -2;
}

extern "C" int roce_launch_fused_wide_residual_finish(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int flags,
    int grid_x,
    void* stream_ptr,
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
    uint64_t streams_ptr,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr) {
    return roce_launch_fused_wide_residual_finish_vr(
        world_size, rail_count, streams_is_bf16, flags, grid_x, stream_ptr,
        num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,
        slot_bytes, flag_stride, epoch_ptr, tail_counter_ptr, poison_ptr,
        spin_limit, streams_ptr, write_logit_ptr, retention_logit_ptr,
        max_forget, read_logit1_ptr, weight1_base, eps1, new_streams_ptr,
        out1_base, q1_ptr, scale1_ptr, 0ull);
}

// ============================================================================
// Split-phase non-blocking packed 2- or 3-tensor RoCEnante All-Gather for
// pre-mixer DECODE overlap (VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP=1).
//
// Packs [down_slice | gate_slice | optional wqb_slice] per token directly into
// send[seq & 1] and rings the proxy doorbell (~2us). Overlaps with self_attn
// (GDP 190us) or qkv_proj (DSA 63us), then scatters peer slices directly into
// [M, WORLD * slice_cols] outputs (~2.5us, zero wait) and advances epoch.
// ============================================================================

namespace {

__global__ void __launch_bounds__(kArThreads, 1) roce_ag_packed3_start_kernel(
    const uint64_t down_in_base,
    const uint64_t gate_in_base,
    const uint64_t wqb_in_base,
    const int num_tokens,
    const int down_packs,
    const int gate_packs,
    const int wqb_packs,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const uint64_t epoch_ptr,
    const uint64_t poison_ptr,
    const uint64_t is_padding_ptr = 0) {
    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }
    const int tidx = threadIdx.x;
    const int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);
    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq = epoch + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint64_t send_slot = send_base + slot * slot_bytes;

    const int row_packs = down_packs + gate_packs + wqb_packs;
    const int total_packs = valid_rows * row_packs;
    const uint32_t nbytes = static_cast<uint32_t>(total_packs * kPackBytes);
    const int dg_packs = down_packs + gate_packs;

    for (int p = tidx; p < total_packs; p += kArThreads) {
        int row = p / row_packs;
        int col = p - row * row_packs;
        uint4 v;
        if (col < down_packs) {
            v = ld_global_v4_u32(
                down_in_base + ((int64_t)row * down_packs + col) * kPackBytes);
        } else if (col < dg_packs) {
            int gc = col - down_packs;
            v = ld_global_v4_u32(
                gate_in_base + ((int64_t)row * gate_packs + gc) * kPackBytes);
        } else {
            int wc = col - dg_packs;
            v = ld_global_v4_u32(
                wqb_in_base + ((int64_t)row * wqb_packs + wc) * kPackBytes);
        }
        st_global_v4_u32(send_slot + (int64_t)p * kPackBytes, v);
    }
    __syncthreads();

    if (tidx == 0) {
        fence_sc_sys();
        st_relaxed_sys_u32(ctrl_base + 4, nbytes);
        st_relaxed_sys_u32(ctrl_base + 16 + slot * 4, nbytes);
        fence_sc_sys();
        st_relaxed_sys_u32(ctrl_base, seq);
    }
}

template <int WORLD, int RAILS>
__global__ void __launch_bounds__(kArThreads, 1) roce_ag_packed3_finish_kernel(
    const uint64_t down_out_base,
    const uint64_t gate_out_base,
    const uint64_t wqb_out_base,
    const int num_tokens,
    const int down_packs,
    const int gate_packs,
    const int wqb_packs,
    const int rank,
    const uint64_t recv_base,
    const uint64_t flag_base,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const int flag_stride,
    const uint64_t epoch_ptr,
    const uint64_t poison_ptr,
    const uint32_t spin_limit,
    const uint64_t is_padding_ptr = 0) {
    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }
    const int tidx = threadIdx.x;
    const int valid_rows = compute_valid_rows(is_padding_ptr, num_tokens);
    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq = epoch + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint64_t send_slot = send_base + slot * slot_bytes;

    if (tidx < WORLD * RAILS) {
        int peer = tidx / RAILS;
        int rail = tidx - peer * RAILS;
        if (peer != rank) {
            uint64_t flag_addr = flag_base
                + (((int64_t)peer * 2 + slot) * RAILS + rail) * (int64_t)flag_stride;
            const uint32_t arrival = seq ^ uint32_t(valid_rows * (down_packs + gate_packs + wqb_packs) * kPackBytes);
            uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, arrival, spin_limit);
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

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        const int row_packs = down_packs + gate_packs + wqb_packs;
        const int total_packs = valid_rows * row_packs;
        const int dg_packs = down_packs + gate_packs;
        const int64_t total_out_packs = (int64_t)WORLD * total_packs;

        for (int64_t idx = tidx; idx < total_out_packs; idx += kArThreads) {
            int src = static_cast<int>(idx / total_packs);
            int p   = static_cast<int>(idx - (int64_t)src * total_packs);
            int row = p / row_packs;
            int col = p - row * row_packs;
            uint4 v;
            if (src == rank) {
                v = ld_global_v4_u32(send_slot + (int64_t)p * kPackBytes);
            } else {
                uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot) * slot_bytes;
                v = ld_recv_v4_u32(peer_slot + (int64_t)p * kPackBytes);
            }
            if (col < down_packs) {
                int64_t dst_p = ((int64_t)row * WORLD + src) * down_packs + col;
                st_global_v4_u32(down_out_base + dst_p * kPackBytes, v);
            } else if (col < dg_packs) {
                int gc = col - down_packs;
                int64_t dst_p = ((int64_t)row * WORLD + src) * gate_packs + gc;
                st_global_v4_u32(gate_out_base + dst_p * kPackBytes, v);
            } else {
                int wc = col - dg_packs;
                int64_t dst_p = ((int64_t)row * WORLD + src) * wqb_packs + wc;
                st_global_v4_u32(wqb_out_base + dst_p * kPackBytes, v);
            }
        }

        if (valid_rows < num_tokens) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            const int dead_rows = num_tokens - valid_rows;
            const int64_t base_down = (int64_t)valid_rows * WORLD * down_packs;
            const int64_t dead_down = (int64_t)dead_rows * WORLD * down_packs;
            for (int64_t i = tidx; i < dead_down; i += kArThreads) {
                st_global_v4_u32(down_out_base + (base_down + i) * kPackBytes, z4);
            }
            if (gate_packs > 0) {
                const int64_t base_gate = (int64_t)valid_rows * WORLD * gate_packs;
                const int64_t dead_gate = (int64_t)dead_rows * WORLD * gate_packs;
                for (int64_t i = tidx; i < dead_gate; i += kArThreads) {
                    st_global_v4_u32(gate_out_base + (base_gate + i) * kPackBytes, z4);
                }
            }
            if (wqb_packs > 0) {
                const int64_t base_wqb = (int64_t)valid_rows * WORLD * wqb_packs;
                const int64_t dead_wqb = (int64_t)dead_rows * WORLD * wqb_packs;
                for (int64_t i = tidx; i < dead_wqb; i += kArThreads) {
                    st_global_v4_u32(wqb_out_base + (base_wqb + i) * kPackBytes, z4);
                }
            }
        }
    }

    fence_sc_gpu();
    __syncthreads();
    if (tidx == 0) {
        if (ld_relaxed_sys_u32(ctrl_base + 8) == 0u) {
            st_release_gpu_u32(epoch_ptr, seq);
        }
    }
}

}  // namespace

extern "C" int roce_launch_ag_packed3_start_vr(
    void* stream_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t wqb_in_base,
    int num_tokens,
    int down_packs,
    int gate_packs,
    int wqb_packs,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t poison_ptr,
    uint64_t is_padding_ptr) {
    if (num_tokens <= 0 || down_packs <= 0 || gate_packs < 0 || wqb_packs < 0) {
        return -1;
    }
    if (down_in_base == 0 || (gate_packs > 0 && gate_in_base == 0) ||
        (wqb_packs > 0 && wqb_in_base == 0)) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    roce_ag_packed3_start_kernel<<<1, kArThreads, 0, stream>>>(
        down_in_base, gate_in_base, wqb_in_base,
        num_tokens, down_packs, gate_packs, wqb_packs,
        send_base, ctrl_base, slot_bytes, epoch_ptr, poison_ptr, is_padding_ptr);
    return 0;
}

extern "C" int roce_launch_ag_packed3_start(
    void* stream_ptr,
    uint64_t down_in_base,
    uint64_t gate_in_base,
    uint64_t wqb_in_base,
    int num_tokens,
    int down_packs,
    int gate_packs,
    int wqb_packs,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    uint64_t epoch_ptr,
    uint64_t poison_ptr) {
    return roce_launch_ag_packed3_start_vr(
        stream_ptr, down_in_base, gate_in_base, wqb_in_base,
        num_tokens, down_packs, gate_packs, wqb_packs,
        send_base, ctrl_base, slot_bytes, epoch_ptr, poison_ptr, 0ull);
}

extern "C" int roce_launch_ag_packed3_finish_vr(
    int world_size,
    int rail_count,
    void* stream_ptr,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t wqb_out_base,
    int num_tokens,
    int down_packs,
    int gate_packs,
    int wqb_packs,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t is_padding_ptr) {
    if (num_tokens <= 0 || down_packs <= 0 || gate_packs < 0 || wqb_packs < 0) {
        return -1;
    }
    if (down_out_base == 0 || (gate_packs > 0 && gate_out_base == 0) ||
        (wqb_packs > 0 && wqb_out_base == 0)) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#define LAUNCH_AG3_FINISH(W, R)                                                                   \
    if (world_size == (W) && rail_count == (R)) {                                                 \
        roce_ag_packed3_finish_kernel<W, R><<<1, kArThreads, 0, stream>>>(                        \
            down_out_base, gate_out_base, wqb_out_base,                                           \
            num_tokens, down_packs, gate_packs, wqb_packs, rank,                                  \
            recv_base, flag_base, send_base, ctrl_base,                                           \
            slot_bytes, flag_stride, epoch_ptr, poison_ptr, spin_limit, is_padding_ptr);          \
        return 0;                                                                                 \
    }
    LAUNCH_AG3_FINISH(8, 2);
    LAUNCH_AG3_FINISH(8, 1);
    LAUNCH_AG3_FINISH(4, 2);
    LAUNCH_AG3_FINISH(4, 1);
    LAUNCH_AG3_FINISH(2, 2);
    LAUNCH_AG3_FINISH(2, 1);
#undef LAUNCH_AG3_FINISH
    return -2;
}

extern "C" int roce_launch_ag_packed3_finish(
    int world_size,
    int rail_count,
    void* stream_ptr,
    uint64_t down_out_base,
    uint64_t gate_out_base,
    uint64_t wqb_out_base,
    int num_tokens,
    int down_packs,
    int gate_packs,
    int wqb_packs,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit) {
    return roce_launch_ag_packed3_finish_vr(
        world_size, rail_count, stream_ptr, down_out_base, gate_out_base, wqb_out_base,
        num_tokens, down_packs, gate_packs, wqb_packs, rank, recv_base, flag_base,
        send_base, ctrl_base, slot_bytes, flag_stride, epoch_ptr, poison_ptr, spin_limit,
        0ull);
}

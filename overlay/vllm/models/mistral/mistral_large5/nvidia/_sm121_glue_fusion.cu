// SPDX-License-Identifier: Apache-2.0
// Stream F Item 3: Custom SM121 (DGX Spark GB10) glue fusion kernels:
//   1. sm121_gdp_fused_decode_kernel: fused log_decay + beta.sigmoid + strided
//      Householder gated-delta-product recurrence + 1x/token state snapshot +
//      direct BF16 output (eliminates ~21 kernels/layer x 40 layers = ~840 launches/round).
//   2. sm121_layernorm_5632_bf16_kernel: 704-thread single-read FP32-accumulated
//      LayerNorm for H=5632 (replaces 10us ATen 128-thread LayerNorm in 15 indexers).
//   3. sm121_draft_local_max_lse_quad_kernel + sm121_draft_post_ag_reduce_kernel:
//      replaces 27 ATen kernels/draft-step in LogitsProcessor.get_top_tokens_and_confidence.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float4 load_bf16x4_as_f4(const __nv_bfloat16* ptr) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 a = __bfloat1622float2(b2[0]);
    float2 b = __bfloat1622float2(b2[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

// =========================================================================
// Kernel 3A: Fused GDP Householder Decode (K=128, V=64, 1 warp/CTA)
// Grid: (NV = 64 / BV, B * HV), Block: (32,)
// Each lane owns 4 contiguous K elements (lane*4 .. lane*4+3) via float4.
// LEAF (VLLM_MISTRAL5_DRAFT_LEAF): leaf_ctl[window][4] starts with (row L, parent row i) or -1. Row L
// continues from the state stored after row i, an exact FP32 copy of its registers.
// =========================================================================
template <int BV, bool LEAF>
__global__ void sm121_gdp_fused_decode_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    int64_t qkv_stride0,
    const __nv_bfloat16* __restrict__ decay,
    int64_t decay_stride0,
    const __nv_bfloat16* __restrict__ beta_logits,
    int64_t beta_stride0,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int has_lower_bound,
    float lower_bound,
    float* __restrict__ ssm_state,
    int64_t state_stride0,
    const int32_t* __restrict__ state_indices,
    int64_t idx_stride0,
    int64_t idx_stride1,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ num_accepted_tokens,
    __nv_bfloat16* __restrict__ output,
    int64_t out_stride0,
    int64_t out_stride1,
    int H,
    int HV,
    int num_hh,
    const int32_t* __restrict__ leaf_ctl
) {
    constexpr int K = 128;
    constexpr int V = 64;
    const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

    const int i_v = blockIdx.x;
    const int i_nh = blockIdx.y;
    const int i_n = i_nh / HV;
    const int i_hv = i_nh - i_n * HV;
    const int i_h = i_hv / (HV / H);
    const int lane = threadIdx.x;  // 0..31
    const int v_base = i_v * BV;
    const int k_off = lane << 2;   // 4 contiguous K elements per lane

    const int bos = query_start_loc[i_n];
    const int eos = query_start_loc[i_n + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int init_col = (num_accepted_tokens != nullptr) ? (num_accepted_tokens[i_n] - 1) : 0;
    const int64_t init_slot = (int64_t)state_indices[i_n * idx_stride0 + init_col * idx_stride1];

    if (init_slot <= 0) {
        // NULL_BLOCK_ID padding row: zero output cleanly and skip state updates.
        if (lane < BV) {
            for (int t = 0; t < T; ++t) {
                int tok = bos + t;
                output[tok * out_stride0 + i_hv * out_stride1 + v_base + lane] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    const int64_t q_dim = (int64_t)H * K;
    const int64_t k_dim = (int64_t)H * num_hh * K;

    // Load initial state tile [BV, 128] into registers (float4 per V row)
    float4 h[BV];
    const float* h0_head = ssm_state + init_slot * state_stride0 + (int64_t)i_hv * (V * K);
    #pragma unroll
    for (int r = 0; r < BV; ++r) {
        h[r] = *reinterpret_cast<const float4*>(h0_head + (int64_t)(v_base + r) * K + k_off);
    }

    const float neg_exp_a = -expf(__ldg(&a_log[i_hv]));
    const float dt_b = __ldg(&dt_bias[i_hv]);

    for (int t = 0; t < T; ++t) {
        const int tok = bos + t;
        const __nv_bfloat16* qkv_row = mixed_qkv + (int64_t)tok * qkv_stride0;

        if constexpr (LEAF) {
            const int32_t* leaf = leaf_ctl + (int64_t)i_n * 4;
            if (t == leaf[0]) {
                const int64_t slot = (int64_t)state_indices[
                    i_n * idx_stride0 + (int64_t)leaf[1] * idx_stride1];
                const float* hp = ssm_state + slot * state_stride0 + (int64_t)i_hv * (V * K);
                #pragma unroll
                for (int r = 0; r < BV; ++r) {
                    h[r] = *reinterpret_cast<const float4*>(
                        hp + (int64_t)(v_base + r) * K + k_off);
                }
            }
        }

        // 1. Decay once per token (Householder step 0 only; steps 1..num_hh-1 have g=0)
        float d_in = __bfloat162float(__ldg(&decay[(int64_t)tok * decay_stride0 + i_hv])) + dt_b;
        float sp = (d_in > 20.0f) ? d_in : log1pf(expf(d_in));
        float g = neg_exp_a * sp;
        if (has_lower_bound && g < lower_bound) {
            g = lower_bound;
        }
        float dec = expf(g);
        #pragma unroll
        for (int r = 0; r < BV; ++r) {
            h[r].x *= dec;
            h[r].y *= dec;
            h[r].z *= dec;
            h[r].w *= dec;
        }

        // 2. Apply num_hh Householder delta-rule updates in registers
        const __nv_bfloat16* k_head_base = qkv_row + q_dim + (int64_t)(i_h * num_hh) * K;
        const __nv_bfloat16* v_head_base = qkv_row + q_dim + k_dim + (int64_t)(i_hv * num_hh) * V;
        const __nv_bfloat16* beta_head_base = beta_logits + (int64_t)tok * beta_stride0 + (int64_t)i_hv * num_hh;

        for (int hh = 0; hh < num_hh; ++hh) {
            float4 kv = load_bf16x4_as_f4(k_head_base + (int64_t)hh * K + k_off);
            float k_sq = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float k_inv = 1.0f / sqrtf(k_sq + 1e-6f);
            kv.x *= k_inv;
            kv.y *= k_inv;
            kv.z *= k_inv;
            kv.w *= k_inv;

            float b_logit = __bfloat162float(__ldg(&beta_head_base[hh]));
            float beta = 1.0f / (1.0f + expf(-b_logit));

            const __nv_bfloat16* v_ptr = v_head_base + (int64_t)hh * V + v_base;
            #pragma unroll
            for (int r = 0; r < BV; ++r) {
                float hk = warp_sum(
                    h[r].x * kv.x + h[r].y * kv.y + h[r].z * kv.z + h[r].w * kv.w
                );
                float v_val = __bfloat162float(__ldg(&v_ptr[r]));
                float dv = (v_val - hk) * beta;
                h[r].x = fmaf(dv, kv.x, h[r].x);
                h[r].y = fmaf(dv, kv.y, h[r].y);
                h[r].z = fmaf(dv, kv.z, h[r].z);
                h[r].w = fmaf(dv, kv.w, h[r].w);
            }
        }

        // 3. Read output with normalized q * scale once per token
        float4 qv = load_bf16x4_as_f4(qkv_row + (int64_t)i_h * K + k_off);
        float q_sq = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float q_inv = (1.0f / sqrtf(q_sq + 1e-6f)) * q_scale;
        qv.x *= q_inv;
        qv.y *= q_inv;
        qv.z *= q_inv;
        qv.w *= q_inv;

        __nv_bfloat16* out_ptr = output + (int64_t)tok * out_stride0 + (int64_t)i_hv * out_stride1 + v_base;
        #pragma unroll
        for (int r = 0; r < BV; ++r) {
            float o_val = warp_sum(
                h[r].x * qv.x + h[r].y * qv.y + h[r].z * qv.z + h[r].w * qv.w
            );
            if (lane == 0) {
                out_ptr[r] = __float2bfloat16(o_val);
            }
        }

        // 4. Snapshot updated state ONCE per token (3x fewer DRAM writes than FLA!)
        const int64_t out_slot = (int64_t)state_indices[i_n * idx_stride0 + (int64_t)t * idx_stride1];
        if (out_slot > 0) {
            float* ht_head = ssm_state + out_slot * state_stride0 + (int64_t)i_hv * (V * K);
            #pragma unroll
            for (int r = 0; r < BV; ++r) {
                *reinterpret_cast<float4*>(ht_head + (int64_t)(v_base + r) * K + k_off) = h[r];
            }
        }
    }
}

// =========================================================================
// Kernel 3B: Fast 704-thread single-pass-read LayerNorm for H=5632 BF16
// Grid: (M,), Block: (704,) = 22 warps, 8 bf16 (uint4) per thread.
// =========================================================================
__global__ void sm121_layernorm_5632_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ Y,
    float eps
) {
    constexpr int H = 5632;
    constexpr int NWARPS = 22;
    __shared__ float s_reduce[NWARPS];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..703 (8 bf16 = 1x uint4 per thread)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (int64_t)row * H);
    uint4 x_raw = x_u4[tid];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
    float2 f0 = __bfloat1622float2(xb[0]);
    float2 f1 = __bfloat1622float2(xb[1]);
    float2 f2 = __bfloat1622float2(xb[2]);
    float2 f3 = __bfloat1622float2(xb[3]);
    float xv[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};

    float sum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) +
                ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    sum = warp_sum(sum);
    if (lane == 0) s_reduce[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < NWARPS) ? s_reduce[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_reduce[0] = wv * (1.0f / (float)H);
    }
    __syncthreads();
    const float mean = s_reduce[0];

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = xv[i] - mean;
        xv[i] = d;
        var_sum = fmaf(d, d, var_sum);
    }
    var_sum = warp_sum(var_sum);
    if (lane == 0) s_reduce[warp] = var_sum;
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < NWARPS) ? s_reduce[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_reduce[0] = 1.0f / sqrtf(wv * (1.0f / (float)H) + eps);
    }
    __syncthreads();
    const float rstd = s_reduce[0];

    const uint4* w_u4 = reinterpret_cast<const uint4*>(W);
    uint4 w_raw = w_u4[tid];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
    float2 w0 = __bfloat1622float2(wb[0]);
    float2 w1 = __bfloat1622float2(wb[1]);
    float2 w2 = __bfloat1622float2(wb[2]);
    float2 w3 = __bfloat1622float2(wb[3]);
    float wv[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};

    float bv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (B != nullptr) {
        const uint4* b_u4 = reinterpret_cast<const uint4*>(B);
        uint4 b_raw = b_u4[tid];
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&b_raw);
        float2 b0 = __bfloat1622float2(bb[0]);
        float2 b1 = __bfloat1622float2(bb[1]);
        float2 b2 = __bfloat1622float2(bb[2]);
        float2 b3 = __bfloat1622float2(bb[3]);
        bv[0] = b0.x; bv[1] = b0.y; bv[2] = b1.x; bv[3] = b1.y;
        bv[4] = b2.x; bv[5] = b2.y; bv[6] = b3.x; bv[7] = b3.y;
    }

    uint4 y_raw;
    __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&y_raw);
    yb[0] = __floats2bfloat162_rn(fmaf(xv[0] * rstd, wv[0], bv[0]), fmaf(xv[1] * rstd, wv[1], bv[1]));
    yb[1] = __floats2bfloat162_rn(fmaf(xv[2] * rstd, wv[2], bv[2]), fmaf(xv[3] * rstd, wv[3], bv[3]));
    yb[2] = __floats2bfloat162_rn(fmaf(xv[4] * rstd, wv[4], bv[4]), fmaf(xv[5] * rstd, wv[5], bv[5]));
    yb[3] = __floats2bfloat162_rn(fmaf(xv[6] * rstd, wv[6], bv[6]), fmaf(xv[7] * rstd, wv[7], bv[7]));
    uint4* y_u4 = reinterpret_cast<uint4*>(Y + (int64_t)row * H);
    y_u4[tid] = y_raw;
}

// =========================================================================
// Kernel 3C-1: Single-pass online safe softmax + argmax -> 4-float AG quad
// Grid: (M,), Block: (256,) = 8 warps.
// Reads logits[m, 0..valid_v-1] (FP32 or BF16), computes exact (max, global_id, lse, 0).
// =========================================================================
__device__ __forceinline__ void online_update(
    float val, int idx, float& m_val, int& m_idx, float& d_sum
) {
    if (val > m_val || (val == m_val && idx < m_idx)) {
        d_sum = (m_val == -INFINITY) ? 1.0f : (d_sum * expf(m_val - val) + 1.0f);
        m_val = val;
        m_idx = idx;
    } else if (m_val != -INFINITY) {
        d_sum += expf(val - m_val);
    }
}

__device__ __forceinline__ void online_merge(
    float other_m, int other_idx, float other_d,
    float& m_val, int& m_idx, float& d_sum
) {
    if (other_m == -INFINITY) return;
    if (m_val == -INFINITY) {
        m_val = other_m;
        m_idx = other_idx;
        d_sum = other_d;
        return;
    }
    if (other_m > m_val || (other_m == m_val && other_idx < m_idx)) {
        d_sum = d_sum * expf(m_val - other_m) + other_d;
        m_val = other_m;
        m_idx = other_idx;
    } else {
        d_sum += other_d * expf(other_m - m_val);
    }
}

// SECOND (VLLM_MISTRAL5_DRAFT_LEAF_FUSED): also the best entry other than the winner,
// with the smaller index on a tie. The winner's own arithmetic stays as it is.
__device__ __forceinline__ bool ranks_before(float v, int i, float other, int other_i) {
    return v > other || (v == other && v != -INFINITY && i < other_i);
}

__device__ __forceinline__ void keep_second(float v, int i, float& s_val, int& s_idx) {
    if (ranks_before(v, i, s_val, s_idx)) {
        s_val = v;
        s_idx = i;
    }
}

template <bool SECOND>
__device__ __forceinline__ void draft_update(
    float val, int idx, float& m_val, int& m_idx, float& d_sum, float& s_val, int& s_idx
) {
    if constexpr (SECOND) {
        const bool wins = ranks_before(val, idx, m_val, m_idx);
        keep_second(wins ? m_val : val, wins ? m_idx : idx, s_val, s_idx);
    }
    online_update(val, idx, m_val, m_idx, d_sum);
}

template <bool SECOND>
__device__ __forceinline__ void draft_merge(
    float om, int oi, float od, float& m_val, int& m_idx, float& d_sum, float& s_val, int& s_idx, int off
) {
    if constexpr (SECOND) {
        const float os = __shfl_xor_sync(0xffffffffu, s_val, off);
        const int osi = __shfl_xor_sync(0xffffffffu, s_idx, off);
        const bool wins = ranks_before(om, oi, m_val, m_idx);
        keep_second(wins ? m_val : om, wins ? m_idx : oi, s_val, s_idx);
        keep_second(os, osi, s_val, s_idx);
    }
    online_merge(om, oi, od, m_val, m_idx, d_sum);
}

template <bool IS_FP32, bool SECOND>
__global__ void sm121_draft_local_max_lse_quad_kernel(
    const void* __restrict__ logits,
    int64_t logits_stride0,
    int valid_v,
    const int64_t* __restrict__ frspec_ids,
    int64_t vocab_start,
    float* __restrict__ out_quad,
    int64_t* __restrict__ out_tokens_tp1,
    float* __restrict__ out_probs_tp1
) {
    constexpr int BLOCK = 1024;
    constexpr int NWARPS = 32;
    __shared__ float s_m[NWARPS];
    __shared__ int s_idx[NWARPS];
    __shared__ float s_d[NWARPS];
    __shared__ float s_m2[NWARPS];
    __shared__ int s_idx2[NWARPS];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_val = -INFINITY;
    int m_idx = 0;
    float d_sum = 0.0f;
    float m2_val = -INFINITY;
    int m2_idx = 0;

    if constexpr (IS_FP32) {
        const float* row_ptr = reinterpret_cast<const float*>(logits) + (int64_t)row * logits_stride0;
        const int vec_v = valid_v & ~3;
        for (int i = tid * 4; i < vec_v; i += BLOCK * 4) {
            float4 v = *reinterpret_cast<const float4*>(row_ptr + i);
            draft_update<SECOND>(v.x, i + 0, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(v.y, i + 1, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(v.z, i + 2, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(v.w, i + 3, m_val, m_idx, d_sum, m2_val, m2_idx);
        }
        for (int i = vec_v + tid; i < valid_v; i += BLOCK) {
            draft_update<SECOND>(row_ptr[i], i, m_val, m_idx, d_sum, m2_val, m2_idx);
        }
    } else {
        const __nv_bfloat16* row_ptr = reinterpret_cast<const __nv_bfloat16*>(logits) + (int64_t)row * logits_stride0;
        const int vec_v = valid_v & ~7;
        for (int i = tid * 8; i < vec_v; i += BLOCK * 8) {
            uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 a0 = __bfloat1622float2(b2[0]);
            float2 a1 = __bfloat1622float2(b2[1]);
            float2 a2 = __bfloat1622float2(b2[2]);
            float2 a3 = __bfloat1622float2(b2[3]);
            draft_update<SECOND>(a0.x, i + 0, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(a0.y, i + 1, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(a1.x, i + 2, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(a1.y, i + 3, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(a2.x, i + 4, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(a2.y, i + 5, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(a3.x, i + 6, m_val, m_idx, d_sum, m2_val, m2_idx);
            draft_update<SECOND>(a3.y, i + 7, m_val, m_idx, d_sum, m2_val, m2_idx);
        }
        for (int i = vec_v + tid; i < valid_v; i += BLOCK) {
            draft_update<SECOND>(__bfloat162float(row_ptr[i]), i, m_val, m_idx, d_sum, m2_val, m2_idx);
        }
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m_val, off);
        int oi = __shfl_xor_sync(0xffffffffu, m_idx, off);
        float od = __shfl_xor_sync(0xffffffffu, d_sum, off);
        draft_merge<SECOND>(om, oi, od, m_val, m_idx, d_sum, m2_val, m2_idx, off);
    }
    if (lane == 0) {
        s_m[warp] = m_val;
        s_idx[warp] = m_idx;
        s_d[warp] = d_sum;
        if constexpr (SECOND) {
            s_m2[warp] = m2_val;
            s_idx2[warp] = m2_idx;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float fm = s_m[lane];
        int fi = s_idx[lane];
        float fd = s_d[lane];
        float fm2 = SECOND ? s_m2[lane] : -INFINITY;
        int fi2 = SECOND ? s_idx2[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, fm, off);
            int oi = __shfl_xor_sync(0xffffffffu, fi, off);
            float od = __shfl_xor_sync(0xffffffffu, fd, off);
            draft_merge<SECOND>(om, oi, od, fm, fi, fd, fm2, fi2, off);
        }
        if (lane == 0) {
            float lse = fm + logf(fd);
            int64_t gid = (frspec_ids != nullptr) ? frspec_ids[fi] : ((int64_t)fi + vocab_start);
            if (out_quad != nullptr) {
                float* dst = out_quad + (int64_t)row * (SECOND ? 8 : 4);
                dst[0] = fm;
                dst[1] = static_cast<float>(gid);
                dst[2] = lse;
                dst[3] = 0.0f;
                if constexpr (SECOND) {
                    const bool found = fm2 != -INFINITY;
                    const int64_t gid2 = !found ? -1
                        : (frspec_ids != nullptr) ? frspec_ids[fi2] : ((int64_t)fi2 + vocab_start);
                    dst[4] = fm2;
                    dst[5] = static_cast<float>(gid2);
                    dst[6] = 0.0f;
                    dst[7] = 0.0f;
                }
            }
            if (out_tokens_tp1 != nullptr) {
                out_tokens_tp1[row] = gid;
                out_probs_tp1[row] = expf(fm - lse);
            }
        }
    }
}

// =========================================================================
// Kernel 3C-2: Deterministic post-AllGather reduction across TP ranks
// Input:  gathered [M, tp_size, 4] float32 (max_val, global_id_f32, local_lse, 0)
// Output: top_tokens [M] int64, top_probs [M] float32
// =========================================================================
// SECOND: 8 floats per rank (lanes 4 and 5: the rank's second value and id). For draft step
// `*draft_step` it also stores the best token other than the winner, how far its logit
// lies below the winner's, and the winner's probability.
template <bool SECOND>
__global__ void sm121_draft_post_ag_reduce_kernel(
    const float* __restrict__ gathered,
    int M,
    int tp_size,
    int64_t* __restrict__ top_tokens,
    float* __restrict__ top_probs,
    const int64_t* __restrict__ draft_step,
    int num_steps,
    int64_t* __restrict__ second_ids,
    float* __restrict__ second_gaps,
    float* __restrict__ step_probs
) {
    constexpr int STRIDE = SECOND ? 8 : 4;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const float* base = gathered + (int64_t)row * tp_size * STRIDE;
    float best_val = base[0];
    float best_id_f = base[1];
    float max_lse = base[2];

    for (int r = 1; r < tp_size; ++r) {
        float v = base[r * STRIDE + 0];
        float id_f = base[r * STRIDE + 1];
        float lse = base[r * STRIDE + 2];
        if (v > best_val) {
            best_val = v;
            best_id_f = id_f;
        }
        if (lse > max_lse) {
            max_lse = lse;
        }
    }

    float sum_exp = 0.0f;
    for (int r = 0; r < tp_size; ++r) {
        sum_exp += expf(base[r * STRIDE + 2] - max_lse);
    }
    float global_lse = max_lse + logf(sum_exp);
    top_tokens[row] = static_cast<int64_t>(best_id_f);
    top_probs[row] = expf(best_val - global_lse);

    if constexpr (SECOND) {
        float second_val = -INFINITY;
        float second_id = -1.0f;
        for (int r = 0; r < tp_size; ++r) {
            #pragma unroll
            for (int lane = 0; lane < 8; lane += 4) {
                const float v = base[r * STRIDE + lane];
                const float id_f = base[r * STRIDE + lane + 1];
                if (id_f != best_id_f && v > second_val) {
                    second_val = v;
                    second_id = id_f;
                }
            }
        }
        const int64_t cell = (int64_t)row * num_steps + *draft_step;
        second_ids[cell] = static_cast<int64_t>(second_id);
        second_gaps[cell] = second_val - best_val;
        step_probs[cell] = top_probs[row];
    }
}

template <int BV, typename... Args>
void launch_gdp_fused_decode(
    int B, int HV, const int32_t* leaf_ctl, cudaStream_t stream, Args... args
) {
    dim3 grid(64 / BV, B * HV);
    if (leaf_ctl != nullptr) {
        sm121_gdp_fused_decode_kernel<BV, true><<<grid, 32, 0, stream>>>(args..., leaf_ctl);
    } else {
        sm121_gdp_fused_decode_kernel<BV, false><<<grid, 32, 0, stream>>>(args..., leaf_ctl);
    }
}

}  // namespace

extern "C" int sm121_launch_gdp_fused_decode(
    int B,
    int H,
    int HV,
    int num_hh,
    int bv,
    uint64_t mixed_qkv_ptr,
    int64_t qkv_stride0,
    uint64_t decay_ptr,
    int64_t decay_stride0,
    uint64_t beta_ptr,
    int64_t beta_stride0,
    uint64_t a_log_ptr,
    uint64_t dt_bias_ptr,
    int has_lower_bound,
    float lower_bound,
    uint64_t ssm_state_ptr,
    int64_t state_stride0,
    uint64_t state_indices_ptr,
    int64_t idx_stride0,
    int64_t idx_stride1,
    uint64_t qsl_ptr,
    uint64_t num_acc_ptr,
    uint64_t output_ptr,
    int64_t out_stride0,
    int64_t out_stride1,
    uint64_t leaf_ctl_ptr,
    uint64_t stream_raw
) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* qkv = reinterpret_cast<const __nv_bfloat16*>(mixed_qkv_ptr);
    const auto* dec = reinterpret_cast<const __nv_bfloat16*>(decay_ptr);
    const auto* beta = reinterpret_cast<const __nv_bfloat16*>(beta_ptr);
    const auto* alog = reinterpret_cast<const float*>(a_log_ptr);
    const auto* dtb = reinterpret_cast<const float*>(dt_bias_ptr);
    auto* state = reinterpret_cast<float*>(ssm_state_ptr);
    const auto* sidx = reinterpret_cast<const int32_t*>(state_indices_ptr);
    const auto* qsl = reinterpret_cast<const int32_t*>(qsl_ptr);
    const auto* nacc = reinterpret_cast<const int32_t*>(num_acc_ptr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(output_ptr);

    const auto* leaf = reinterpret_cast<const int32_t*>(leaf_ctl_ptr);
    auto launch = [&](auto tiles) {
        launch_gdp_fused_decode<decltype(tiles)::value>(
            B, HV, leaf, stream,
            qkv, qkv_stride0, dec, decay_stride0, beta, beta_stride0,
            alog, dtb, has_lower_bound, lower_bound, state, state_stride0,
            sidx, idx_stride0, idx_stride1, qsl, nacc, out, out_stride0, out_stride1,
            H, HV, num_hh
        );
    };
    switch (bv) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return -1;
    }
    return (int)cudaGetLastError();
}

extern "C" int sm121_launch_layernorm_5632_bf16(
    int M,
    uint64_t x_ptr,
    uint64_t w_ptr,
    uint64_t b_ptr,
    uint64_t y_ptr,
    float eps,
    uint64_t stream_raw
) {
    if (M <= 0) return 0;
    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    sm121_layernorm_5632_bf16_kernel<<<M, 704, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(b_ptr),
        reinterpret_cast<__nv_bfloat16*>(y_ptr),
        eps
    );
    return (int)cudaGetLastError();
}

extern "C" int sm121_launch_draft_local_max_lse_quad(
    int M,
    int valid_v,
    int is_fp32,
    uint64_t logits_ptr,
    int64_t logits_stride0,
    uint64_t frspec_ids_ptr,
    int64_t vocab_start,
    uint64_t out_quad_ptr,
    uint64_t out_tokens_tp1_ptr,
    uint64_t out_probs_tp1_ptr,
    int second,
    uint64_t stream_raw
) {
    if (M <= 0) return 0;
    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const void* logits = reinterpret_cast<const void*>(logits_ptr);
    const auto* fids = reinterpret_cast<const int64_t*>(frspec_ids_ptr);
    auto* quad = reinterpret_cast<float*>(out_quad_ptr);
    auto* tok1 = reinterpret_cast<int64_t*>(out_tokens_tp1_ptr);
    auto* prob1 = reinterpret_cast<float*>(out_probs_tp1_ptr);
    if (is_fp32 && second) {
        sm121_draft_local_max_lse_quad_kernel<true, true><<<M, 1024, 0, stream>>>(
            logits, logits_stride0, valid_v, fids, vocab_start, quad, tok1, prob1
        );
    } else if (is_fp32) {
        sm121_draft_local_max_lse_quad_kernel<true, false><<<M, 1024, 0, stream>>>(
            logits, logits_stride0, valid_v, fids, vocab_start, quad, tok1, prob1
        );
    } else if (second) {
        sm121_draft_local_max_lse_quad_kernel<false, true><<<M, 1024, 0, stream>>>(
            logits, logits_stride0, valid_v, fids, vocab_start, quad, tok1, prob1
        );
    } else {
        sm121_draft_local_max_lse_quad_kernel<false, false><<<M, 1024, 0, stream>>>(
            logits, logits_stride0, valid_v, fids, vocab_start, quad, tok1, prob1
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int sm121_launch_draft_post_ag_reduce(
    int M,
    int tp_size,
    uint64_t gathered_ptr,
    uint64_t top_tokens_ptr,
    uint64_t top_probs_ptr,
    uint64_t draft_step_ptr,
    int num_steps,
    uint64_t second_ids_ptr,
    uint64_t second_gaps_ptr,
    uint64_t step_probs_ptr,
    uint64_t stream_raw
) {
    if (M <= 0) return 0;
    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    int grid = (M + 31) / 32;
    if (second_ids_ptr != 0) {
        sm121_draft_post_ag_reduce_kernel<true><<<grid, 32, 0, stream>>>(
            reinterpret_cast<const float*>(gathered_ptr),
            M,
            tp_size,
            reinterpret_cast<int64_t*>(top_tokens_ptr),
            reinterpret_cast<float*>(top_probs_ptr),
            reinterpret_cast<const int64_t*>(draft_step_ptr),
            num_steps,
            reinterpret_cast<int64_t*>(second_ids_ptr),
            reinterpret_cast<float*>(second_gaps_ptr),
            reinterpret_cast<float*>(step_probs_ptr)
        );
    } else {
        sm121_draft_post_ag_reduce_kernel<false><<<grid, 32, 0, stream>>>(
            reinterpret_cast<const float*>(gathered_ptr),
            M,
            tp_size,
            reinterpret_cast<int64_t*>(top_tokens_ptr),
            reinterpret_cast<float*>(top_probs_ptr),
            reinterpret_cast<const int64_t*>(draft_step_ptr),
            num_steps,
            reinterpret_cast<int64_t*>(second_ids_ptr),
            reinterpret_cast<float*>(second_gaps_ptr),
            reinterpret_cast<float*>(step_probs_ptr)
        );
    }
    return (int)cudaGetLastError();
}

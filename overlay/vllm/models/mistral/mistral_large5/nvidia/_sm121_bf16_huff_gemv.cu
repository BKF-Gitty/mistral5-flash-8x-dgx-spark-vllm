// SPDX-License-Identifier: Apache-2.0
// Separate on-demand CUDA unit for Lossless BF16 Canonical Huffman (EXP_HUFF).
// Compiled lazily ONLY when VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK=huff is
// explicitly chosen, keeping _sm121_bf16_packed_gemv.cu (MMA/EXP4/EXP3/auto)
// fast to compile on first start (~300s saved).
//
// Properties:
//   - Per-16-row-tile length-limited (<=8-bit) canonical Huffman exponent code
//     with inline 8-bit raw escape in the SAME 32-lane word-striped bitstream:
//     ZERO separate escape buffer, ZERO __ballot_sync, ZERO __popc, ZERO L2
//     pollution (100% streaming ld.global.cs loads), and ~36-40 registers.
//   - 256-entry (512B) decode LUT loaded into SMEM unioned with smem_out
//     (zero extra SMEM), 100% bit-exact for all 65,536 BF16 bit patterns.
//   - Layout:
//       sm            : [n_tiles, k_tiles, 2, 32] uint4     (32 B/lane)
//       dec_lut       : [n_tiles, 256] uint16_t             (512 B/tile)
//       warp_word_off : [n_tiles * WARPS_K] int32_t
//       huff_stream   : [total_word_steps + 4, 32] uint32_t (word-striped!)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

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

__device__ __forceinline__ void mma_tile16x64_coord(
    int lane, int j, int& r_in_tile, int& c_in_tile
) {
    int group = lane >> 2;  // 0..7
    int tid   = lane & 3;   // 0..3
    int kk    = j >> 3;     // 0..3
    int sub   = j & 7;      // 0..7
    int a_idx = sub >> 1;   // 0:a0, 1:a1, 2:a2, 3:a3
    int half  = sub & 1;    // 0:low16, 1:high16
    r_in_tile = group + ((a_idx & 1) ? 8 : 0);
    c_in_tile = (kk << 4) + ((a_idx & 2) ? 8 : 0) + (tid << 1) + half;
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

template <int WARPS_K, bool OUT_FP32>
__device__ __forceinline__ void mma_epilogue_reduce_store(
    float c0, float c1, float c2, float c3,
    int warp, int lane, int row_base, int M, int N,
    void* __restrict__ Y_raw,
    float smem_out[WARPS_K][16][8]
) {
    const int group = lane >> 2;
    const int tid   = lane & 3;
    smem_out[warp][group][tid * 2]         = c0;
    smem_out[warp][group][tid * 2 + 1]     = c1;
    smem_out[warp][group + 8][tid * 2]     = c2;
    smem_out[warp][group + 8][tid * 2 + 1] = c3;
    __syncthreads();

    if (warp == 0) {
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

template <int WARPS_K, bool OUT_FP32>
__global__ void __launch_bounds__(128)
sm121_bf16_huff_splitk_reduce_kernel(
    const float* __restrict__ partial_in,
    void* __restrict__ Y_raw,
    int M,
    int N
) {
    const int n_tile = blockIdx.x;
    const int flat   = threadIdx.x;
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

static inline int pick_warps_k(int K) {
    if (K >= 5120) return 8;
    if (K >= 1024) return 4;
    if (K >= 128)  return 2;
    return 1;
}

__device__ __forceinline__ uint32_t bit_reverse_len(uint32_t code, int len) {
    uint32_t rev = 0u;
    for (int b = 0; b < len; ++b) {
        rev = (rev << 1) | ((code >> b) & 1u);
    }
    return rev;
}

__global__ void build_bf16_huff_tables_kernel(
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ enc_table_out,  // [n_tiles, 256] (rev_code << 8) | len, 0 = escape
    uint16_t* __restrict__ esc_meta_out,   // [n_tiles]      (rev_esc << 8) | esc_len, 0 = none
    uint16_t* __restrict__ dec_lut_out,    // [n_tiles, 256] (exp << 8) | len, bit7=escape flag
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

    if (tid != 0) return;

    uint16_t* enc = enc_table_out + (int64_t)n_tile * 256;
    uint16_t* lut = dec_lut_out   + (int64_t)n_tile * 256;
    for (int e = 0; e < 256; ++e) {
        enc[e] = 0u;
        lut[e] = 0u;
    }
    esc_meta_out[n_tile] = 0u;

    // Extract top <= 24 non-zero exponents sorted descending by frequency.
    constexpr int MAX_KEEP = 24;
    int top_syms[MAX_KEEP];
    uint32_t top_freqs[MAX_KEEP];
    bool used[256];
    int num_unique = 0;
    for (int e = 0; e < 256; ++e) {
        used[e] = false;
        if (hist[e] > 0u) num_unique++;
    }
    int n_top = (num_unique < MAX_KEEP) ? num_unique : MAX_KEEP;
    for (int c = 0; c < n_top; ++c) {
        uint32_t best_f = 0u;
        int best_e = -1;
        for (int e = 0; e < 256; ++e) {
            if (!used[e] && hist[e] > best_f) {
                best_f = hist[e];
                best_e = e;
            }
        }
        used[best_e] = true;
        top_syms[c] = best_e;
        top_freqs[c] = best_f;
    }
    const uint64_t total_u64 = (uint64_t)total;

    // Trivial case: only 1 unique exponent in the tile.
    if (num_unique == 1) {
        uint32_t s0 = (uint32_t)top_syms[0];
        enc[s0] = 1u;  // rev_code = 0, len = 1
        uint16_t entry = (uint16_t)((s0 << 8) | 1u);
        for (int i = 0; i < 256; ++i) lut[i] = entry;
        return;
    }

    // Guaranteed-valid fallback: flat 4-bit code for top-15 (+ ESC if >15).
    int best_k = (num_unique <= 16) ? num_unique : 15;
    bool best_has_esc = (num_unique > 16);
    int best_n = best_k + (best_has_esc ? 1 : 0);
    int best_lens[MAX_KEEP + 1];
    uint64_t best_cost = 0;
    {
        uint64_t kept_sum = 0;
        for (int i = 0; i < best_k; ++i) {
            best_lens[i] = 4;
            kept_sum += top_freqs[i];
        }
        uint64_t esc_f = total_u64 - kept_sum;
        if (best_has_esc) {
            best_lens[best_k] = 4;
        }
        best_cost = kept_sum * 4ULL + esc_f * 12ULL;
    }

    // Search optimal K_keep in [1..n_top] whose exact Huffman tree has max_depth <= 8.
    uint64_t prefix_sum = 0;
    for (int k = 1; k <= n_top; ++k) {
        prefix_sum += top_freqs[k - 1];
        uint64_t esc_f = total_u64 - prefix_sum;
        bool has_esc = (k < num_unique);
        int n_leaves = k + (has_esc ? 1 : 0);
        if (n_leaves < 2) continue;

        uint64_t nf[64];
        int parent[64];
        bool avail[64];
        for (int i = 0; i < k; ++i) {
            nf[i] = (uint64_t)top_freqs[i];
            parent[i] = -1;
            avail[i] = true;
        }
        if (has_esc) {
            nf[k] = (esc_f > 0) ? esc_f : 1ULL;
            parent[k] = -1;
            avail[k] = true;
        }
        int n_nodes = n_leaves;
        for (int step = 0; step < n_leaves - 1; ++step) {
            int a = -1, b = -1;
            for (int i = 0; i < n_nodes; ++i) {
                if (!avail[i]) continue;
                if (a < 0 || nf[i] < nf[a]) {
                    b = a;
                    a = i;
                } else if (b < 0 || nf[i] < nf[b]) {
                    b = i;
                }
            }
            avail[a] = false;
            avail[b] = false;
            nf[n_nodes] = nf[a] + nf[b];
            parent[a] = n_nodes;
            parent[b] = n_nodes;
            parent[n_nodes] = -1;
            avail[n_nodes] = true;
            n_nodes++;
        }

        int lens[MAX_KEEP + 1];
        int max_d = 0;
        for (int i = 0; i < n_leaves; ++i) {
            int d = 0;
            int cur = i;
            while (parent[cur] >= 0) {
                cur = parent[cur];
                d++;
            }
            lens[i] = d;
            if (d > max_d) max_d = d;
        }
        if (max_d <= 8) {
            uint64_t cost = 0;
            for (int i = 0; i < k; ++i) {
                cost += (uint64_t)top_freqs[i] * (uint64_t)lens[i];
            }
            if (has_esc) {
                cost += esc_f * (uint64_t)(lens[k] + 8);
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_k = k;
                best_has_esc = has_esc;
                best_n = n_leaves;
                for (int i = 0; i < n_leaves; ++i) best_lens[i] = lens[i];
            }
        }
    }

    // Assign canonical codes sorted by (len, leaf_idx) and expand into 256-entry LUT.
    int order[MAX_KEEP + 1];
    for (int i = 0; i < best_n; ++i) order[i] = i;
    for (int i = 1; i < best_n; ++i) {
        int key = order[i];
        int j = i - 1;
        while (j >= 0 && (best_lens[order[j]] > best_lens[key] ||
                          (best_lens[order[j]] == best_lens[key] && order[j] > key))) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }

    uint32_t code = 0u;
    int prev_len = 0;
    for (int idx = 0; idx < best_n; ++idx) {
        int leaf = order[idx];
        int L = best_lens[leaf];
        if (idx > 0) {
            code = (code + 1u) << (L - prev_len);
        }
        prev_len = L;
        uint32_t rev = bit_reverse_len(code, L);
        int fill_cnt = 1 << (8 - L);
        if (best_has_esc && leaf == best_k) {
            esc_meta_out[n_tile] = (uint16_t)((rev << 8) | (uint32_t)L);
            uint16_t entry = (uint16_t)((0xFFu << 8) | (uint32_t)(L | 0x80u));
            for (int hi = 0; hi < fill_cnt; ++hi) {
                lut[rev | ((uint32_t)hi << L)] = entry;
            }
        } else {
            uint32_t sym = (uint32_t)top_syms[leaf];
            enc[sym] = (uint16_t)((rev << 8) | (uint32_t)L);
            uint16_t entry = (uint16_t)((sym << 8) | (uint32_t)L);
            for (int hi = 0; hi < fill_cnt; ++hi) {
                lut[rev | ((uint32_t)hi << L)] = entry;
            }
        }
    }
}

template <int WARPS_K>
__global__ void count_huff_words_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ enc_table,  // [n_tiles, 256]
    const uint16_t* __restrict__ esc_meta,   // [n_tiles]
    int32_t* __restrict__ warp_word_counts,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int k_tiles  = K >> 6;
    const int row_base = n_tile * 16;
    const uint16_t* enc = enc_table + (int64_t)n_tile * 256;
    const uint32_t esc_bits = (uint32_t)(esc_meta[n_tile] & 0xFFu) + 8u;

    uint32_t lane_bits = 0u;
    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int r_in, c_in;
            mma_tile16x64_coord(lane, j, r_in, c_in);
            uint16_t b = W[(int64_t)(row_base + r_in) * K + k_base + c_in];
            uint32_t exp_raw = (b >> 7) & 0xFFu;
            uint32_t len = (uint32_t)(enc[exp_raw] & 0xFFu);
            lane_bits += (len != 0u) ? len : esc_bits;
        }
    }
    uint32_t words = (lane_bits + 31u) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_xor_sync(0xffffffffu, words, off);
        if (other > words) words = other;
    }
    if (lane == 0) {
        warp_word_counts[(int64_t)n_tile * WARPS_K + warp] = (int32_t)words;
    }
}

template <int WARPS_K>
__global__ void pack_bf16_huff_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ enc_table,      // [n_tiles, 256]
    const uint16_t* __restrict__ esc_meta,       // [n_tiles]
    uint4* __restrict__ sm_out,
    const int32_t* __restrict__ warp_word_off,
    uint32_t* __restrict__ huff_stream_out,      // [total_word_steps + 4, 32]
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int k_tiles  = K >> 6;
    const int row_base = n_tile * 16;
    const uint16_t* enc = enc_table + (int64_t)n_tile * 256;
    const uint16_t em = esc_meta[n_tile];
    const uint32_t esc_code = (uint32_t)(em >> 8);
    const int esc_len       = (int)(em & 0xFFu);

    int64_t wpos = (int64_t)warp_word_off[(int64_t)n_tile * WARPS_K + warp];
    uint64_t bb = 0ULL;
    int nbits = 0;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        alignas(16) uint8_t sm_bytes[32];

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int r_in, c_in;
            mma_tile16x64_coord(lane, j, r_in, c_in);
            uint16_t b = W[(int64_t)(row_base + r_in) * K + k_base + c_in];
            uint32_t exp_raw = (b >> 7) & 0xFFu;
            sm_bytes[j] = (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));

            uint16_t ec = enc[exp_raw];
            if (ec != 0u) {
                uint32_t rcode = (uint32_t)(ec >> 8);
                int len = (int)(ec & 0xFFu);
                bb |= ((uint64_t)rcode) << nbits;
                nbits += len;
            } else {
                bb |= ((uint64_t)esc_code) << nbits;
                nbits += esc_len;
                bb |= ((uint64_t)exp_raw) << nbits;
                nbits += 8;
            }
            if (nbits >= 32) {
                huff_stream_out[wpos * 32 + lane] = (uint32_t)(bb & 0xFFFFFFFFULL);
                bb >>= 32;
                nbits -= 32;
                wpos++;
            }
        }

        const int64_t tile_idx = (int64_t)n_tile * k_tiles + kt;
        sm_out[(tile_idx * 2 + 0) * 32 + lane] = *reinterpret_cast<const uint4*>(&sm_bytes[0]);
        sm_out[(tile_idx * 2 + 1) * 32 + lane] = *reinterpret_cast<const uint4*>(&sm_bytes[16]);
    }
    if (nbits > 0) {
        huff_stream_out[wpos * 32 + lane] = (uint32_t)(bb & 0xFFFFFFFFULL);
    }
}

__device__ __forceinline__ uint32_t decode_1_bf16_huff(
    uint32_t sm_byte,
    const uint16_t* __restrict__ s_lut,
    uint64_t& bb,
    int& nbits
) {
    uint32_t ent = (uint32_t)s_lut[bb & 0xFFu];
    uint32_t len = ent & 0x7Fu;
    uint32_t exp = ent >> 8;
    bb >>= len;
    nbits -= (int)len;
    if (__builtin_expect((ent & 0x80u) != 0u, 0)) {
        exp = (uint32_t)(bb & 0xFFu);
        bb >>= 8;
        nbits -= 8;
    }
    return rebuild_bf16_from_sm_exp(sm_byte, exp);
}

__device__ __forceinline__ uint32_t decode_bf16x2_huff(
    uint32_t sm2,
    const uint16_t* __restrict__ s_lut,
    const uint32_t* __restrict__ stream,
    int64_t& wpos,
    int lane,
    uint64_t& bb,
    int& nbits
) {
    if (nbits <= 32) {
        uint32_t nw = ld_cs_u32(stream + wpos * 32 + lane);
        wpos++;
        bb |= ((uint64_t)nw) << nbits;
        nbits += 32;
    }
    uint32_t b0 = decode_1_bf16_huff(sm2 & 0xFFu, s_lut, bb, nbits);
    uint32_t b1 = decode_1_bf16_huff((sm2 >> 8) & 0xFFu, s_lut, bb, nbits);
    return b0 | (b1 << 16);
}

template <int WARPS_K>
__global__ void unpack_bf16_huff_kernel(
    const uint4* __restrict__ sm_in,
    const uint16_t* __restrict__ dec_lut,
    const int32_t* __restrict__ warp_word_off,
    const uint32_t* __restrict__ huff_stream,
    uint16_t* __restrict__ W_out,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int k_tiles  = K >> 6;
    const int row_base = n_tile * 16;

    __shared__ uint16_t s_lut[256];
    const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(dec_lut + (int64_t)n_tile * 256);
    uint32_t* s_lut_u32 = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        s_lut_u32[i] = lut_u32[i];
    }
    __syncthreads();

    int64_t wpos = (int64_t)warp_word_off[(int64_t)n_tile * WARPS_K + warp];
    uint32_t w0 = huff_stream[wpos * 32 + lane];
    uint32_t w1 = huff_stream[(wpos + 1) * 32 + lane];
    wpos += 2;
    uint64_t bb = ((uint64_t)w1 << 32) | (uint64_t)w0;
    int nbits = 64;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int k_base = kt << 6;
        const int64_t tile_idx = (int64_t)n_tile * k_tiles + kt;
        uint4 sm_lo = sm_in[(tile_idx * 2 + 0) * 32 + lane];
        uint4 sm_hi = sm_in[(tile_idx * 2 + 1) * 32 + lane];
        const uint32_t sm_w[8] = {
            sm_lo.x, sm_lo.y, sm_lo.z, sm_lo.w,
            sm_hi.x, sm_hi.y, sm_hi.z, sm_hi.w
        };
        #pragma unroll
        for (int j = 0; j < 32; j += 2) {
            if (nbits <= 32) {
                uint32_t nw = huff_stream[wpos * 32 + lane];
                wpos++;
                bb |= ((uint64_t)nw) << nbits;
                nbits += 32;
            }
            uint32_t sm0 = (sm_w[j >> 2] >> ((j & 3) << 3)) & 0xFFu;
            uint32_t sm1 = (sm_w[(j + 1) >> 2] >> (((j + 1) & 3) << 3)) & 0xFFu;
            uint16_t b0 = (uint16_t)decode_1_bf16_huff(sm0, s_lut, bb, nbits);
            uint16_t b1 = (uint16_t)decode_1_bf16_huff(sm1, s_lut, bb, nbits);
            int r0, c0, r1, c1;
            mma_tile16x64_coord(lane, j, r0, c0);
            mma_tile16x64_coord(lane, j + 1, r1, c1);
            W_out[(int64_t)(row_base + r0) * K + k_base + c0] = b0;
            W_out[(int64_t)(row_base + r1) * K + k_base + c1] = b1;
        }
    }
}

template <int WARPS_K>
__device__ __forceinline__ void huff_warp_kloop(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint16_t* __restrict__ s_lut,
    const int32_t* __restrict__ warp_word_off,
    const uint32_t* __restrict__ huff_stream,
    int M,
    int K,
    int n_tile,
    int warp,
    int lane,
    float& c0, float& c1, float& c2, float& c3
) {
    const int group = lane >> 2;
    const int tid   = lane & 3;

    int64_t wpos = (int64_t)__ldg(warp_word_off + (int64_t)n_tile * WARPS_K + warp);
    uint32_t w0 = ld_cs_u32(huff_stream + wpos * 32 + lane);
    uint32_t w1 = ld_cs_u32(huff_stream + (wpos + 1) * 32 + lane);
    wpos += 2;
    uint64_t bb = ((uint64_t)w1 << 32) | (uint64_t)w0;
    int nbits = 64;

    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
    const int k_tiles = K >> 6;
    const int64_t row_tile_base = (int64_t)n_tile * k_tiles;

    for (int kt = warp; kt < k_tiles; kt += WARPS_K) {
        const int64_t tile_idx = row_tile_base + kt;
        const int k_base = kt << 6;

        uint4 sm_lo = ld_cs_u4(&sm_in[(tile_idx * 2 + 0) * 32 + lane]);
        uint4 sm_hi = ld_cs_u4(&sm_in[(tile_idx * 2 + 1) * 32 + lane]);
        const uint32_t sm_w[8] = {
            sm_lo.x, sm_lo.y, sm_lo.z, sm_lo.w,
            sm_hi.x, sm_hi.y, sm_hi.z, sm_hi.w
        };

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t sw0 = sm_w[kk * 2 + 0];
            uint32_t sw1 = sm_w[kk * 2 + 1];

            uint32_t a0 = decode_bf16x2_huff(sw0 & 0xFFFFu, s_lut, huff_stream, wpos, lane, bb, nbits);
            uint32_t a1 = decode_bf16x2_huff(sw0 >> 16,     s_lut, huff_stream, wpos, lane, bb, nbits);
            uint32_t a2 = decode_bf16x2_huff(sw1 & 0xFFFFu, s_lut, huff_stream, wpos, lane, bb, nbits);
            uint32_t a3 = decode_bf16x2_huff(sw1 >> 16,     s_lut, huff_stream, wpos, lane, bb, nbits);

            int c0_off = k_base + (kk << 4) + (tid << 1);
            uint32_t b0 = load_x_pair_u32(X, M, K, group, c0_off);
            uint32_t b1 = load_x_pair_u32(X, M, K, group, c0_off + 8);
            mma_m16n8k16_bf16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
    }
}

template <bool OUT_FP32>
__global__ void __launch_bounds__(32)
sm121_bf16_huff_mma_gemv_wk1_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint16_t* __restrict__ dec_lut,
    const int32_t* __restrict__ warp_word_off,
    const uint32_t* __restrict__ huff_stream,
    void* __restrict__ Y_raw,
    int M,
    int N,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int lane = threadIdx.x;

    __shared__ uint16_t s_lut[256];
    const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(dec_lut + (int64_t)n_tile * 256);
    uint32_t* s_lut_u32 = reinterpret_cast<uint32_t*>(s_lut);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_lut_u32[i * 32 + lane] = __ldg(lut_u32 + i * 32 + lane);
    }
    __syncwarp();

    float c0, c1, c2, c3;
    huff_warp_kloop<1>(
        X, sm_in, s_lut, warp_word_off, huff_stream,
        M, K, n_tile, 0, lane, c0, c1, c2, c3
    );
    mma_epilogue_wk1_direct_store<OUT_FP32>(
        c0, c1, c2, c3, lane, row_base, M, N, Y_raw
    );
}

template <int WARPS_K, bool OUT_FP32>
__global__ void __launch_bounds__(WARPS_K * 32)
sm121_bf16_huff_mma_gemv_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint16_t* __restrict__ dec_lut,
    const int32_t* __restrict__ warp_word_off,
    const uint32_t* __restrict__ huff_stream,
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

    __shared__ alignas(16) union {
        uint16_t lut[256];
        float out[WARPS_K][16][8];
    } smem;

    const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(dec_lut + (int64_t)n_tile * 256);
    uint32_t* s_lut_u32 = reinterpret_cast<uint32_t*>(smem.lut);
    for (int i = threadIdx.x; i < 128; i += WARPS_K * 32) {
        s_lut_u32[i] = __ldg(lut_u32 + i);
    }
    __syncthreads();

    float c0, c1, c2, c3;
    huff_warp_kloop<WARPS_K>(
        X, sm_in, smem.lut, warp_word_off, huff_stream,
        M, K, n_tile, warp, lane, c0, c1, c2, c3
    );
    __syncthreads();

    mma_epilogue_reduce_store<WARPS_K, OUT_FP32>(
        c0, c1, c2, c3, warp, lane, row_base, M, N, Y_raw, smem.out
    );
}

template <int WARPS_K>
__global__ void __launch_bounds__(32)
sm121_bf16_huff_mma_splitk_kernel(
    const uint16_t* __restrict__ X,
    const uint4* __restrict__ sm_in,
    const uint16_t* __restrict__ dec_lut,
    const int32_t* __restrict__ warp_word_off,
    const uint32_t* __restrict__ huff_stream,
    float* __restrict__ partial_out,
    int M,
    int N,
    int K
) {
    const int n_tile   = blockIdx.x;
    const int warp     = blockIdx.y;
    const int row_base = n_tile * 16;
    if (row_base >= N) return;
    const int lane = threadIdx.x;

    __shared__ uint16_t s_lut[256];
    const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(dec_lut + (int64_t)n_tile * 256);
    uint32_t* s_lut_u32 = reinterpret_cast<uint32_t*>(s_lut);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_lut_u32[i * 32 + lane] = __ldg(lut_u32 + i * 32 + lane);
    }
    __syncwarp();

    float c0, c1, c2, c3;
    huff_warp_kloop<WARPS_K>(
        X, sm_in, s_lut, warp_word_off, huff_stream,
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

}  // namespace

extern "C" int sm121_bf16_huff_warps_k(int K) {
    return pick_warps_k(K);
}

extern "C" int sm121_build_bf16_huff_tables(
    int N, int K,
    uint64_t w_ptr, uint64_t enc_table_ptr, uint64_t esc_meta_ptr, uint64_t dec_lut_ptr,
    uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    build_bf16_huff_tables_kernel<<<N >> 4, 256, 0, s>>>(
        reinterpret_cast<const uint16_t*>(w_ptr),
        reinterpret_cast<uint16_t*>(enc_table_ptr),
        reinterpret_cast<uint16_t*>(esc_meta_ptr),
        reinterpret_cast<uint16_t*>(dec_lut_ptr),
        K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_count_bf16_huff_words(
    int N, int K,
    uint64_t w_ptr, uint64_t enc_table_ptr, uint64_t esc_meta_ptr, uint64_t counts_ptr,
    uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    const auto* W = reinterpret_cast<const uint16_t*>(w_ptr);
    const auto* enc = reinterpret_cast<const uint16_t*>(enc_table_ptr);
    const auto* esc = reinterpret_cast<const uint16_t*>(esc_meta_ptr);
    auto* cnt = reinterpret_cast<int32_t*>(counts_ptr);
    if (wk == 8)      count_huff_words_kernel<8><<<grid, 256, 0, s>>>(W, enc, esc, cnt, K);
    else if (wk == 4) count_huff_words_kernel<4><<<grid, 128, 0, s>>>(W, enc, esc, cnt, K);
    else if (wk == 2) count_huff_words_kernel<2><<<grid,  64, 0, s>>>(W, enc, esc, cnt, K);
    else              count_huff_words_kernel<1><<<grid,  32, 0, s>>>(W, enc, esc, cnt, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_pack_bf16_huff(
    int N, int K,
    uint64_t w_ptr, uint64_t enc_table_ptr, uint64_t esc_meta_ptr,
    uint64_t sm_ptr, uint64_t warp_off_ptr, uint64_t huff_stream_ptr,
    uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    const auto* W = reinterpret_cast<const uint16_t*>(w_ptr);
    const auto* enc = reinterpret_cast<const uint16_t*>(enc_table_ptr);
    const auto* esc = reinterpret_cast<const uint16_t*>(esc_meta_ptr);
    auto* sm = reinterpret_cast<uint4*>(sm_ptr);
    const auto* woff = reinterpret_cast<const int32_t*>(warp_off_ptr);
    auto* hstr = reinterpret_cast<uint32_t*>(huff_stream_ptr);
    if (wk == 8)      pack_bf16_huff_kernel<8><<<grid, 256, 0, s>>>(W, enc, esc, sm, woff, hstr, K);
    else if (wk == 4) pack_bf16_huff_kernel<4><<<grid, 128, 0, s>>>(W, enc, esc, sm, woff, hstr, K);
    else if (wk == 2) pack_bf16_huff_kernel<2><<<grid,  64, 0, s>>>(W, enc, esc, sm, woff, hstr, K);
    else              pack_bf16_huff_kernel<1><<<grid,  32, 0, s>>>(W, enc, esc, sm, woff, hstr, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_unpack_bf16_huff(
    int N, int K,
    uint64_t sm_ptr, uint64_t dec_lut_ptr, uint64_t warp_off_ptr, uint64_t huff_stream_ptr,
    uint64_t w_out_ptr, uint64_t stream_raw
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return -1;
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* dlut = reinterpret_cast<const uint16_t*>(dec_lut_ptr);
    const auto* woff = reinterpret_cast<const int32_t*>(warp_off_ptr);
    const auto* hstr = reinterpret_cast<const uint32_t*>(huff_stream_ptr);
    auto* wout = reinterpret_cast<uint16_t*>(w_out_ptr);
    if (wk == 8)      unpack_bf16_huff_kernel<8><<<grid, 256, 0, s>>>(sm, dlut, woff, hstr, wout, K);
    else if (wk == 4) unpack_bf16_huff_kernel<4><<<grid, 128, 0, s>>>(sm, dlut, woff, hstr, wout, K);
    else if (wk == 2) unpack_bf16_huff_kernel<2><<<grid,  64, 0, s>>>(sm, dlut, woff, hstr, wout, K);
    else              unpack_bf16_huff_kernel<1><<<grid,  32, 0, s>>>(sm, dlut, woff, hstr, wout, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_launch_bf16_huff_gemv(
    int M, int N, int K, int out_fp32,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t dec_lut_ptr, uint64_t warp_off_ptr, uint64_t huff_stream_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* dlut = reinterpret_cast<const uint16_t*>(dec_lut_ptr);
    const auto* woff = reinterpret_cast<const int32_t*>(warp_off_ptr);
    const auto* hstr = reinterpret_cast<const uint32_t*>(huff_stream_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int grid = N >> 4;
    int wk = pick_warps_k(K);
    if (out_fp32) {
        if (wk == 8)      sm121_bf16_huff_mma_gemv_kernel<8, true><<<grid, 256, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
        else if (wk == 4) sm121_bf16_huff_mma_gemv_kernel<4, true><<<grid, 128, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
        else if (wk == 2) sm121_bf16_huff_mma_gemv_kernel<2, true><<<grid,  64, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
        else              sm121_bf16_huff_mma_gemv_wk1_kernel<true><<<grid, 32, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
    } else {
        if (wk == 8)      sm121_bf16_huff_mma_gemv_kernel<8, false><<<grid, 256, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
        else if (wk == 4) sm121_bf16_huff_mma_gemv_kernel<4, false><<<grid, 128, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
        else if (wk == 2) sm121_bf16_huff_mma_gemv_kernel<2, false><<<grid,  64, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
        else              sm121_bf16_huff_mma_gemv_wk1_kernel<false><<<grid, 32, 0, s>>>(X, sm, dlut, woff, hstr, Y, M, N, K);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int sm121_launch_bf16_huff_gemv_splitk(
    int M, int N, int K, int out_fp32,
    uint64_t x_ptr,
    uint64_t sm_ptr, uint64_t dec_lut_ptr, uint64_t warp_off_ptr, uint64_t huff_stream_ptr,
    uint64_t partial_ptr,
    uint64_t y_ptr, uint64_t stream_raw
) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) {
        return -1;
    }
    int wk = pick_warps_k(K);
    if (wk <= 1) {
        return sm121_launch_bf16_huff_gemv(
            M, N, K, out_fp32, x_ptr, sm_ptr, dec_lut_ptr, warp_off_ptr,
            huff_stream_ptr, y_ptr, stream_raw
        );
    }
    auto s = reinterpret_cast<cudaStream_t>(stream_raw);
    const auto* X = reinterpret_cast<const uint16_t*>(x_ptr);
    const auto* sm = reinterpret_cast<const uint4*>(sm_ptr);
    const auto* dlut = reinterpret_cast<const uint16_t*>(dec_lut_ptr);
    const auto* woff = reinterpret_cast<const int32_t*>(warp_off_ptr);
    const auto* hstr = reinterpret_cast<const uint32_t*>(huff_stream_ptr);
    auto* partial = reinterpret_cast<float*>(partial_ptr);
    auto* Y = reinterpret_cast<void*>(y_ptr);
    int n_tiles = N >> 4;
    dim3 grid(n_tiles, wk);
    if (wk == 8) {
        sm121_bf16_huff_mma_splitk_kernel<8><<<grid, 32, 0, s>>>(X, sm, dlut, woff, hstr, partial, M, N, K);
        if (out_fp32) sm121_bf16_huff_splitk_reduce_kernel<8, true><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
        else          sm121_bf16_huff_splitk_reduce_kernel<8, false><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
    } else if (wk == 4) {
        sm121_bf16_huff_mma_splitk_kernel<4><<<grid, 32, 0, s>>>(X, sm, dlut, woff, hstr, partial, M, N, K);
        if (out_fp32) sm121_bf16_huff_splitk_reduce_kernel<4, true><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
        else          sm121_bf16_huff_splitk_reduce_kernel<4, false><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
    } else {
        sm121_bf16_huff_mma_splitk_kernel<2><<<grid, 32, 0, s>>>(X, sm, dlut, woff, hstr, partial, M, N, K);
        if (out_fp32) sm121_bf16_huff_splitk_reduce_kernel<2, true><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
        else          sm121_bf16_huff_splitk_reduce_kernel<2, false><<<n_tiles, 128, 0, s>>>(partial, Y, M, N);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

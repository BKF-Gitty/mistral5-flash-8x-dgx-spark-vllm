# SPDX-License-Identifier: Apache-2.0
"""Custom SM12x (DGX Spark GB10 / sm_121) W8A16 MXFP8 decode kernels.

Targets M=1..8 (decode / MTP verify) on bandwidth-bound Blackwell SM12x GPUs,
reading b12x's row-major MXFP8 storage (`values` [N, K] E4M3 + `scale_rows`
[N, K/32] E8M0) directly with zero extra weight memory and zero activation
quantization error.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

SM121_DECODE_MAX_M = 8

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ldcs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldcs_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldcs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ldcs_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ldg_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldg_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldg_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void cvt_fp8x2_to_f2(
    uint16_t packed, float& f0, float& f1
) {
    __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)packed, __NV_E4M3);
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    f0 = a.x; f1 = a.y;
}

__device__ __forceinline__ void cvt_fp8x4_to_f4(
    uint32_t packed, float& f0, float& f1, float& f2, float& f3
) {
    __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)(packed & 0xFFFFu), __NV_E4M3);
    __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2(
        (__nv_fp8x2_storage_t)(packed >> 16), __NV_E4M3);
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// =========================================================================
// MXFP8 Block-32 W8A16 (SMEM-cached X, best for K > 1024)
// W:  [N, K_pad] float8_e4m3fn row-major (K % 32 == 0, K_pad >= K, K_pad % 32 == 0)
// SF: [N, K_pad/32] uint8 E8M0 row-major
// X:  [M, K] bfloat16
// =========================================================================
template <int M, int RN, int WARPS, bool OUT_FP32, bool FAST_TAIL = false>
__global__ void mxfp8_smem_w8a16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ SF,
    void* __restrict__ Out,
    int N,
    int K,
    int K_pad
) {
    __shared__ __nv_bfloat16 x_smem[M][512];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (blockIdx.x * WARPS + warp) * RN;
    const int K32_pad = K_pad >> 5;

    float acc[M][RN];
    #pragma unroll
    for (int m = 0; m < M; ++m)
        #pragma unroll
        for (int r = 0; r < RN; ++r) acc[m][r] = 0.0f;

    const int k_main = K & ~511;
    for (int k = 0; k < k_main; k += 512) {
        constexpr int NTHREADS = WARPS * 32;
        constexpr int TOTAL_U4 = M * 64;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_U4; idx += NTHREADS) {
            int m = idx >> 6;
            int c = (idx & 63) << 3;
            *reinterpret_cast<uint4*>(&x_smem[m][c]) =
                *reinterpret_cast<const uint4*>(&X[(int64_t)m * K + k + c]);
        }
        __syncthreads();

        if (row_base < N) {
            uint4 wv[RN];
            float sf[RN];
            int sf_col = (k >> 5) + (lane >> 1);
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                int row = row_base + r;
                if (row < N) {
                    wv[r] = ldcs_u4(reinterpret_cast<const uint4*>(
                        W + (int64_t)row * K_pad + k + lane * 16));
                    sf[r] = __uint_as_float(
                        (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                } else {
                    wv[r] = make_uint4(0u, 0u, 0u, 0u);
                    sf[r] = 0.0f;
                }
            }

            const uint32_t* wp[RN];
            #pragma unroll
            for (int r = 0; r < RN; ++r)
                wp[r] = reinterpret_cast<const uint32_t*>(&wv[r]);

            float dot[M][RN];
            #pragma unroll
            for (int m = 0; m < M; ++m)
                #pragma unroll
                for (int r = 0; r < RN; ++r) dot[m][r] = 0.0f;

            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float wf[RN][4];
                #pragma unroll
                for (int r = 0; r < RN; ++r) {
                    cvt_fp8x4_to_f4(
                        wp[r][u], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                }
                int xoff = lane * 16 + u * 4;
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    uint2 xv = *reinterpret_cast<const uint2*>(&x_smem[m][xoff]);
                    float2 xf0 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    float2 xf1 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        dot[m][r] = fmaf(wf[r][0], xf0.x, dot[m][r]);
                        dot[m][r] = fmaf(wf[r][1], xf0.y, dot[m][r]);
                        dot[m][r] = fmaf(wf[r][2], xf1.x, dot[m][r]);
                        dot[m][r] = fmaf(wf[r][3], xf1.y, dot[m][r]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M; ++m)
                #pragma unroll
                for (int r = 0; r < RN; ++r)
                    acc[m][r] = fmaf(dot[m][r], sf[r], acc[m][r]);
        }
        __syncthreads();
    }

    if constexpr (FAST_TAIL) {
        // Opt-in TP8 fast tail: k_tail = K - k_main < 512 always fits in
        // x_smem[M][512], so load it once with a single __syncthreads() and
        // consume 256 (ldcs_u2) + 128 (ldcs_u32) + 64 (ldcs_u16) + 32 blocks.
        const int k_tail = K - k_main;
        if (k_tail > 0) {
            constexpr int NTHREADS = WARPS * 32;
            const int u4_per_row = k_tail >> 3;
            const int total_u4 = M * u4_per_row;
            for (int idx = tid; idx < total_u4; idx += NTHREADS) {
                int m = idx / u4_per_row;
                int c = (idx - m * u4_per_row) << 3;
                *reinterpret_cast<uint4*>(&x_smem[m][c]) =
                    *reinterpret_cast<const uint4*>(&X[(int64_t)m * K + k_main + c]);
            }
            __syncthreads();

            if (row_base < N) {
                int off = 0;
                if (k_tail - off >= 256) {
                    const int k = k_main + off;
                    uint2 w2[RN];
                    float sf[RN];
                    int sf_col = (k >> 5) + (lane >> 2);
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        int row = row_base + r;
                        if (row < N) {
                            w2[r] = ldcs_u2(reinterpret_cast<const uint2*>(
                                W + (int64_t)row * K_pad + k + lane * 8));
                            sf[r] = __uint_as_float(
                                (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                        } else {
                            w2[r] = make_uint2(0u, 0u);
                            sf[r] = 0.0f;
                        }
                    }
                    float wf[RN][8];
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        cvt_fp8x4_to_f4(w2[r].x, wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                        cvt_fp8x4_to_f4(w2[r].y, wf[r][4], wf[r][5], wf[r][6], wf[r][7]);
                    }
                    int xoff = off + lane * 8;
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint4 xv = *reinterpret_cast<const uint4*>(&x_smem[m][xoff]);
                        float2 x01 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        float2 x23 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        float2 x45 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        float2 x67 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        #pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            float d = fmaf(wf[r][0], x01.x, 0.0f);
                            d = fmaf(wf[r][1], x01.y, d);
                            d = fmaf(wf[r][2], x23.x, d);
                            d = fmaf(wf[r][3], x23.y, d);
                            d = fmaf(wf[r][4], x45.x, d);
                            d = fmaf(wf[r][5], x45.y, d);
                            d = fmaf(wf[r][6], x67.x, d);
                            d = fmaf(wf[r][7], x67.y, d);
                            acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                        }
                    }
                    off += 256;
                }

                if (k_tail - off >= 128) {
                    const int k = k_main + off;
                    uint32_t w32[RN];
                    float sf[RN];
                    int sf_col = (k >> 5) + (lane >> 3);
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        int row = row_base + r;
                        if (row < N) {
                            w32[r] = ldcs_u32(reinterpret_cast<const uint32_t*>(
                                W + (int64_t)row * K_pad + k + lane * 4));
                            sf[r] = __uint_as_float(
                                (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                        } else {
                            w32[r] = 0u;
                            sf[r] = 0.0f;
                        }
                    }
                    float wf[RN][4];
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        cvt_fp8x4_to_f4(w32[r], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                    }
                    int xoff = off + lane * 4;
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint2 xv = *reinterpret_cast<const uint2*>(&x_smem[m][xoff]);
                        float2 xf0 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        float2 xf1 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        #pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            float d = fmaf(wf[r][0], xf0.x, 0.0f);
                            d = fmaf(wf[r][1], xf0.y, d);
                            d = fmaf(wf[r][2], xf1.x, d);
                            d = fmaf(wf[r][3], xf1.y, d);
                            acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                        }
                    }
                    off += 128;
                }

                if (k_tail - off >= 64) {
                    const int k = k_main + off;
                    uint16_t w16[RN];
                    float sf[RN];
                    int sf_col = (k >> 5) + (lane >> 4);
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        int row = row_base + r;
                        if (row < N) {
                            w16[r] = ldcs_u16(reinterpret_cast<const uint16_t*>(
                                W + (int64_t)row * K_pad + k + lane * 2));
                            sf[r] = __uint_as_float(
                                (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                        } else {
                            w16[r] = 0u;
                            sf[r] = 0.0f;
                        }
                    }
                    float wf[RN][2];
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        cvt_fp8x2_to_f2(w16[r], wf[r][0], wf[r][1]);
                    }
                    int xoff = off + lane * 2;
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint32_t xv = *reinterpret_cast<const uint32_t*>(&x_smem[m][xoff]);
                        float2 xf0 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv));
                        #pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            float d = fmaf(wf[r][0], xf0.x, 0.0f);
                            d = fmaf(wf[r][1], xf0.y, d);
                            acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                        }
                    }
                    off += 64;
                }

                if (off < k_tail && lane < 8) {
                    const int k = k_main + off;
                    uint32_t w32[RN];
                    float sf[RN];
                    int sf_col = k >> 5;
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        int row = row_base + r;
                        if (row < N) {
                            w32[r] = ldcs_u32(reinterpret_cast<const uint32_t*>(
                                W + (int64_t)row * K_pad + k + lane * 4));
                            sf[r] = __uint_as_float(
                                (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                        } else {
                            w32[r] = 0u;
                            sf[r] = 0.0f;
                        }
                    }
                    float wf[RN][4];
                    #pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        cvt_fp8x4_to_f4(w32[r], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                    }
                    int xoff = off + lane * 4;
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint2 xv = *reinterpret_cast<const uint2*>(&x_smem[m][xoff]);
                        float2 xf0 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        float2 xf1 = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        #pragma unroll
                        for (int r = 0; r < RN; ++r) {
                            float d = fmaf(wf[r][0], xf0.x, 0.0f);
                            d = fmaf(wf[r][1], xf0.y, d);
                            d = fmaf(wf[r][2], xf1.x, d);
                            d = fmaf(wf[r][3], xf1.y, d);
                            acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                        }
                    }
                }
            }
        }
    } else {
    const int k_128 = K & ~127;
    for (int k = k_main; k < k_128; k += 128) {
        constexpr int NTHREADS = WARPS * 32;
        constexpr int TOTAL_U2 = M * 32;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_U2; idx += NTHREADS) {
            int m = idx >> 5;
            int c = (idx & 31) << 2;
            *reinterpret_cast<uint2*>(&x_smem[m][c]) =
                *reinterpret_cast<const uint2*>(&X[(int64_t)m * K + k + c]);
        }
        __syncthreads();

        if (row_base < N) {
            uint32_t w32[RN];
            float sf[RN];
            int sf_col = (k >> 5) + (lane >> 3);
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                int row = row_base + r;
                if (row < N) {
                    w32[r] = ldcs_u32(reinterpret_cast<const uint32_t*>(
                        W + (int64_t)row * K_pad + k + lane * 4));
                    sf[r] = __uint_as_float(
                        (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                } else {
                    w32[r] = 0u;
                    sf[r] = 0.0f;
                }
            }
            float wf[RN][4];
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                cvt_fp8x4_to_f4(w32[r], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
            }
            int xoff = lane * 4;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint2 xv = *reinterpret_cast<const uint2*>(&x_smem[m][xoff]);
                float2 xf0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 xf1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                #pragma unroll
                for (int r = 0; r < RN; ++r) {
                    float d = fmaf(wf[r][0], xf0.x, 0.0f);
                    d = fmaf(wf[r][1], xf0.y, d);
                    d = fmaf(wf[r][2], xf1.x, d);
                    d = fmaf(wf[r][3], xf1.y, d);
                    acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                }
            }
        }
        __syncthreads();
    }

    int k_rem = k_128;
    if (K - k_rem >= 64) {
        constexpr int NTHREADS = WARPS * 32;
        constexpr int TOTAL_U2 = M * 16;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_U2; idx += NTHREADS) {
            int m = idx >> 4;
            int c = (idx & 15) << 2;
            *reinterpret_cast<uint2*>(&x_smem[m][c]) =
                *reinterpret_cast<const uint2*>(&X[(int64_t)m * K + k_rem + c]);
        }
        __syncthreads();

        if (row_base < N) {
            uint16_t w16[RN];
            float sf[RN];
            int sf_col = (k_rem >> 5) + (lane >> 4);
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                int row = row_base + r;
                if (row < N) {
                    w16[r] = ldcs_u16(reinterpret_cast<const uint16_t*>(
                        W + (int64_t)row * K_pad + k_rem + lane * 2));
                    sf[r] = __uint_as_float(
                        (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                } else {
                    w16[r] = 0u;
                    sf[r] = 0.0f;
                }
            }
            float wf[RN][2];
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                cvt_fp8x2_to_f2(w16[r], wf[r][0], wf[r][1]);
            }
            int xoff = lane * 2;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint32_t xv = *reinterpret_cast<const uint32_t*>(&x_smem[m][xoff]);
                float2 xf0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv));
                #pragma unroll
                for (int r = 0; r < RN; ++r) {
                    float d = fmaf(wf[r][0], xf0.x, 0.0f);
                    d = fmaf(wf[r][1], xf0.y, d);
                    acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                }
            }
        }
        __syncthreads();
        k_rem += 64;
    }

    if (k_rem < K) {
        constexpr int NTHREADS = WARPS * 32;
        constexpr int TOTAL_U2 = M * 8;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_U2; idx += NTHREADS) {
            int m = idx >> 3;
            int c = (idx & 7) << 2;
            *reinterpret_cast<uint2*>(&x_smem[m][c]) =
                *reinterpret_cast<const uint2*>(&X[(int64_t)m * K + k_rem + c]);
        }
        __syncthreads();

        if (row_base < N && lane < 8) {
            uint32_t w32[RN];
            float sf[RN];
            int sf_col = k_rem >> 5;
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                int row = row_base + r;
                if (row < N) {
                    w32[r] = ldcs_u32(reinterpret_cast<const uint32_t*>(
                        W + (int64_t)row * K_pad + k_rem + lane * 4));
                    sf[r] = __uint_as_float(
                        (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                } else {
                    w32[r] = 0u;
                    sf[r] = 0.0f;
                }
            }
            float wf[RN][4];
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                cvt_fp8x4_to_f4(w32[r], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
            }
            int xoff = lane * 4;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint2 xv = *reinterpret_cast<const uint2*>(&x_smem[m][xoff]);
                float2 xf0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 xf1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                #pragma unroll
                for (int r = 0; r < RN; ++r) {
                    float d = fmaf(wf[r][0], xf0.x, 0.0f);
                    d = fmaf(wf[r][1], xf0.y, d);
                    d = fmaf(wf[r][2], xf1.x, d);
                    d = fmaf(wf[r][3], xf1.y, d);
                    acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                }
            }
        }
        __syncthreads();
    }
    }

    if (row_base < N) {
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            int row = row_base + r;
            if (row < N) {
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    float sum = warp_sum(acc[m][r]);
                    if (lane == 0) {
                        if constexpr (OUT_FP32) {
                            reinterpret_cast<float*>(Out)[(int64_t)m * N + row] = sum;
                        } else {
                            reinterpret_cast<__nv_bfloat16*>(Out)[(int64_t)m * N + row] =
                                __float2bfloat16(sum);
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// MXFP8 Block-32 W8A16 (Zero-SMEM __ldg X, best for short K <= 1024)
// =========================================================================
template <int M, int RN, bool OUT_FP32, bool USE_256_TAIL = false>
__global__ void mxfp8_nosmem_w8a16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ SF,
    void* __restrict__ Out,
    int N,
    int K,
    int K_pad
) {
    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row_base = warp_global * RN;
    if (row_base >= N) return;
    const int K32_pad = K_pad >> 5;

    float acc[M][RN];
    #pragma unroll
    for (int m = 0; m < M; ++m)
        #pragma unroll
        for (int r = 0; r < RN; ++r) acc[m][r] = 0.0f;

    const int k_main = K & ~511;
    for (int k = 0; k < k_main; k += 512) {
        uint4 wv[RN];
        float sf[RN];
        int sf_col = (k >> 5) + (lane >> 1);
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            int row = row_base + r;
            if (row < N) {
                wv[r] = ldcs_u4(reinterpret_cast<const uint4*>(
                    W + (int64_t)row * K_pad + k + lane * 16));
                sf[r] = __uint_as_float(
                    (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
            } else {
                wv[r] = make_uint4(0u, 0u, 0u, 0u);
                sf[r] = 0.0f;
            }
        }
        const uint32_t* wp[RN];
        #pragma unroll
        for (int r = 0; r < RN; ++r)
            wp[r] = reinterpret_cast<const uint32_t*>(&wv[r]);

        float dot[M][RN];
        #pragma unroll
        for (int m = 0; m < M; ++m)
            #pragma unroll
            for (int r = 0; r < RN; ++r) dot[m][r] = 0.0f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float wf[RN][8];
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                cvt_fp8x4_to_f4(
                    wp[r][half * 2 + 0], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                cvt_fp8x4_to_f4(
                    wp[r][half * 2 + 1], wf[r][4], wf[r][5], wf[r][6], wf[r][7]);
            }
            int xcol = k + lane * 16 + half * 8;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint4 xv = ldg_u4(reinterpret_cast<const uint4*>(
                    X + (int64_t)m * K + xcol));
                float2 x01 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x23 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 x45 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 x67 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                #pragma unroll
                for (int r = 0; r < RN; ++r) {
                    dot[m][r] = fmaf(wf[r][0], x01.x, dot[m][r]);
                    dot[m][r] = fmaf(wf[r][1], x01.y, dot[m][r]);
                    dot[m][r] = fmaf(wf[r][2], x23.x, dot[m][r]);
                    dot[m][r] = fmaf(wf[r][3], x23.y, dot[m][r]);
                    dot[m][r] = fmaf(wf[r][4], x45.x, dot[m][r]);
                    dot[m][r] = fmaf(wf[r][5], x45.y, dot[m][r]);
                    dot[m][r] = fmaf(wf[r][6], x67.x, dot[m][r]);
                    dot[m][r] = fmaf(wf[r][7], x67.y, dot[m][r]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m)
            #pragma unroll
            for (int r = 0; r < RN; ++r)
                acc[m][r] = fmaf(dot[m][r], sf[r], acc[m][r]);
    }

    int k_cur = k_main;
    if constexpr (USE_256_TAIL) {
        if (K - k_cur >= 256) {
            uint2 w2[RN];
            float sf[RN];
            int sf_col = (k_cur >> 5) + (lane >> 2);
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                int row = row_base + r;
                if (row < N) {
                    w2[r] = ldcs_u2(reinterpret_cast<const uint2*>(
                        W + (int64_t)row * K_pad + k_cur + lane * 8));
                    sf[r] = __uint_as_float(
                        (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
                } else {
                    w2[r] = make_uint2(0u, 0u);
                    sf[r] = 0.0f;
                }
            }
            float wf[RN][8];
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                cvt_fp8x4_to_f4(w2[r].x, wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                cvt_fp8x4_to_f4(w2[r].y, wf[r][4], wf[r][5], wf[r][6], wf[r][7]);
            }
            int xcol = k_cur + lane * 8;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint4 xv = ldg_u4(reinterpret_cast<const uint4*>(
                    X + (int64_t)m * K + xcol));
                float2 x01 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x23 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 x45 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 x67 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                #pragma unroll
                for (int r = 0; r < RN; ++r) {
                    float d = fmaf(wf[r][0], x01.x, 0.0f);
                    d = fmaf(wf[r][1], x01.y, d);
                    d = fmaf(wf[r][2], x23.x, d);
                    d = fmaf(wf[r][3], x23.y, d);
                    d = fmaf(wf[r][4], x45.x, d);
                    d = fmaf(wf[r][5], x45.y, d);
                    d = fmaf(wf[r][6], x67.x, d);
                    d = fmaf(wf[r][7], x67.y, d);
                    acc[m][r] = fmaf(d, sf[r], acc[m][r]);
                }
            }
            k_cur += 256;
        }
    }

    const int k_128 = K & ~127;
    for (int k = k_cur; k < k_128; k += 128) {
        uint32_t w32[RN];
        float sf[RN];
        int sf_col = (k >> 5) + (lane >> 3);
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            int row = row_base + r;
            if (row < N) {
                w32[r] = ldcs_u32(reinterpret_cast<const uint32_t*>(
                    W + (int64_t)row * K_pad + k + lane * 4));
                sf[r] = __uint_as_float(
                    (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
            } else {
                w32[r] = 0u;
                sf[r] = 0.0f;
            }
        }
        float wf[RN][4];
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            cvt_fp8x4_to_f4(w32[r], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
        }
        int xcol = k + lane * 4;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            uint2 xv = ldg_u2(reinterpret_cast<const uint2*>(
                X + (int64_t)m * K + xcol));
            float2 x01 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 x23 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                float d = fmaf(wf[r][0], x01.x, 0.0f);
                d = fmaf(wf[r][1], x01.y, d);
                d = fmaf(wf[r][2], x23.x, d);
                d = fmaf(wf[r][3], x23.y, d);
                acc[m][r] = fmaf(d, sf[r], acc[m][r]);
            }
        }
    }

    int k_rem = k_128;
    if (K - k_rem >= 64) {
        uint16_t w16[RN];
        float sf[RN];
        int sf_col = (k_rem >> 5) + (lane >> 4);
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            int row = row_base + r;
            if (row < N) {
                w16[r] = ldcs_u16(reinterpret_cast<const uint16_t*>(
                    W + (int64_t)row * K_pad + k_rem + lane * 2));
                sf[r] = __uint_as_float(
                    (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
            } else {
                w16[r] = 0u;
                sf[r] = 0.0f;
            }
        }
        float wf[RN][2];
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            cvt_fp8x2_to_f2(w16[r], wf[r][0], wf[r][1]);
        }
        int xcol = k_rem + lane * 2;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            uint32_t xv = ldg_u32(reinterpret_cast<const uint32_t*>(
                X + (int64_t)m * K + xcol));
            float2 x01 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&xv));
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                float d = fmaf(wf[r][0], x01.x, 0.0f);
                d = fmaf(wf[r][1], x01.y, d);
                acc[m][r] = fmaf(d, sf[r], acc[m][r]);
            }
        }
        k_rem += 64;
    }

    if (k_rem < K && lane < 8) {
        uint32_t w32[RN];
        float sf[RN];
        int sf_col = k_rem >> 5;
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            int row = row_base + r;
            if (row < N) {
                w32[r] = ldcs_u32(reinterpret_cast<const uint32_t*>(
                    W + (int64_t)row * K_pad + k_rem + lane * 4));
                sf[r] = __uint_as_float(
                    (uint32_t)SF[(int64_t)row * K32_pad + sf_col] << 23);
            } else {
                w32[r] = 0u;
                sf[r] = 0.0f;
            }
        }
        float wf[RN][4];
        #pragma unroll
        for (int r = 0; r < RN; ++r) {
            cvt_fp8x4_to_f4(w32[r], wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
        }
        int xcol = k_rem + lane * 4;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            uint2 xv = ldg_u2(reinterpret_cast<const uint2*>(
                X + (int64_t)m * K + xcol));
            float2 x01 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 x23 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            #pragma unroll
            for (int r = 0; r < RN; ++r) {
                float d = fmaf(wf[r][0], x01.x, 0.0f);
                d = fmaf(wf[r][1], x01.y, d);
                d = fmaf(wf[r][2], x23.x, d);
                d = fmaf(wf[r][3], x23.y, d);
                acc[m][r] = fmaf(d, sf[r], acc[m][r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RN; ++r) {
        int row = row_base + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float sum = warp_sum(acc[m][r]);
                if (lane == 0) {
                    if constexpr (OUT_FP32) {
                        reinterpret_cast<float*>(Out)[(int64_t)m * N + row] = sum;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(Out)[(int64_t)m * N + row] =
                            __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

template <int M, bool OUT_FP32>
void dispatch_mxfp8_m(
    const __nv_bfloat16* xp, const uint8_t* wp, const uint8_t* sp,
    void* optr, int N, int K, int K_pad, bool tp8_tune, cudaStream_t stream
) {
    if (tp8_tune) {
        if (K <= 1024) {
            constexpr int RN = (M <= 4) ? 1 : 2;
            constexpr int WARPS = 4;
            dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
            mxfp8_nosmem_w8a16_kernel<M, RN, OUT_FP32, true>
                <<<grid, WARPS * 32, 0, stream>>>(xp, wp, sp, optr, N, K, K_pad);
        } else if (N < 1536) {
            // TP8 sh_w1 (N=896, K=5632): 224 CTAs (WARPS=4) instead of 112 CTAs
            // (WARPS=8) cuts worst-SM wave imbalance from 28.6% to 7.1%.
            constexpr int RN = 1;
            constexpr int WARPS = 4;
            dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
            mxfp8_smem_w8a16_kernel<M, RN, WARPS, OUT_FP32, true>
                <<<grid, WARPS * 32, 0, stream>>>(xp, wp, sp, optr, N, K, K_pad);
        } else if (M == 1) {
            constexpr int RN = 1;
            constexpr int WARPS = 8;
            dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
            mxfp8_smem_w8a16_kernel<M, RN, WARPS, OUT_FP32, true>
                <<<grid, WARPS * 32, 0, stream>>>(xp, wp, sp, optr, N, K, K_pad);
        } else if (K <= 2048 && N >= 4096) {
            constexpr int RN = 1;
            constexpr int WARPS = 4;
            dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
            mxfp8_smem_w8a16_kernel<M, RN, WARPS, OUT_FP32, true>
                <<<grid, WARPS * 32, 0, stream>>>(xp, wp, sp, optr, N, K, K_pad);
        } else {
            constexpr int RN = 2;
            constexpr int WARPS = 8;
            dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
            mxfp8_smem_w8a16_kernel<M, RN, WARPS, OUT_FP32, true>
                <<<grid, WARPS * 32, 0, stream>>>(xp, wp, sp, optr, N, K, K_pad);
        }
        return;
    }

    if (K <= 1024) {
        constexpr int RN = (M <= 4) ? 1 : 2;
        constexpr int WARPS = 4;
        dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
        mxfp8_nosmem_w8a16_kernel<M, RN, OUT_FP32, false><<<grid, WARPS * 32, 0, stream>>>(
            xp, wp, sp, optr, N, K, K_pad);
    } else if (M == 1 || N < 1536) {
        constexpr int RN = 1;
        constexpr int WARPS = 8;
        dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
        mxfp8_smem_w8a16_kernel<M, RN, WARPS, OUT_FP32, false><<<grid, WARPS * 32, 0, stream>>>(
            xp, wp, sp, optr, N, K, K_pad);
    } else if (K <= 2048 && N >= 4096) {
        constexpr int RN = 1;
        constexpr int WARPS = 4;
        dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
        mxfp8_smem_w8a16_kernel<M, RN, WARPS, OUT_FP32, false><<<grid, WARPS * 32, 0, stream>>>(
            xp, wp, sp, optr, N, K, K_pad);
    } else {
        constexpr int RN = 2;
        constexpr int WARPS = 8;
        dim3 grid((N + RN * WARPS - 1) / (RN * WARPS));
        mxfp8_smem_w8a16_kernel<M, RN, WARPS, OUT_FP32, false><<<grid, WARPS * 32, 0, stream>>>(
            xp, wp, sp, optr, N, K, K_pad);
    }
}

torch::Tensor mxfp8_w8a16_forward_v2(
    torch::Tensor x, torch::Tensor w, torch::Tensor sf, bool out_fp32, bool tp8_tune
) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && sf.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(x.dtype() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && sf.is_contiguous(),
                "x, w, sf must be contiguous");
    int M = (int)x.size(0);
    int K = (int)x.size(1);
    int N = (int)w.size(0);
    int K_pad = (int)w.size(1);
    TORCH_CHECK(K > 0 && (K % 32 == 0), "K must be positive multiple of 32, got ", K);
    TORCH_CHECK(K_pad >= K && (K_pad % 32 == 0),
                "w.size(1) (", K_pad, ") must be >= K (", K, ") and multiple of 32");
    TORCH_CHECK(sf.numel() == (int64_t)N * (K_pad >> 5), "sf size mismatch");
    auto out = torch::empty(
        {M, N}, x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
    auto sp = reinterpret_cast<const uint8_t*>(sf.data_ptr());
    void* optr = out.data_ptr();
    #define CASE_MX(mval) \
        case mval: \
            if (out_fp32) dispatch_mxfp8_m<mval, true>(xp, wp, sp, optr, N, K, K_pad, tp8_tune, stream); \
            else dispatch_mxfp8_m<mval, false>(xp, wp, sp, optr, N, K, K_pad, tp8_tune, stream); \
            return out;
    switch (M) {
        CASE_MX(1) CASE_MX(2) CASE_MX(3) CASE_MX(4)
        CASE_MX(5) CASE_MX(6) CASE_MX(7) CASE_MX(8)
        default: TORCH_CHECK(false, "mxfp8_w8a16 supports M in 1..8, got ", M);
    }
    #undef CASE_MX
}

torch::Tensor mxfp8_w8a16_forward(
    torch::Tensor x, torch::Tensor w, torch::Tensor sf, bool out_fp32
) {
    return mxfp8_w8a16_forward_v2(x, w, sf, out_fp32, false);
}
"""

_CPP_SRC = """
torch::Tensor mxfp8_w8a16_forward(
    torch::Tensor x, torch::Tensor w, torch::Tensor sf, bool out_fp32);
torch::Tensor mxfp8_w8a16_forward_v2(
    torch::Tensor x, torch::Tensor w, torch::Tensor sf, bool out_fp32, bool tp8_tune);
"""

_EXT: Any = None
_EXT_FAILED = False
ENV_SM121_MXFP8_TP8_TUNE = "VLLM_MISTRAL5_SM121_MXFP8_TP8_TUNE"
_FALSY = frozenset(("", "0", "false", "no", "off"))


def is_sm121_fp8_decode_enabled() -> bool:
    draft_mxfp8 = os.environ.get(
        "VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8", "0"
    ).strip().lower() not in _FALSY
    draft_lm_head_mxfp8 = (
        os.environ.get("VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT", "").strip().lower()
        == "mxfp8"
    )
    if (
        os.environ.get("VLLM_MISTRAL5_SM121_MXFP8_DECODE", "0") != "1"
        and not draft_mxfp8
        and not draft_lm_head_mxfp8
    ):
        return False
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def is_sm121_fp8_tp8_tune_enabled() -> bool:
    raw = os.environ.get(ENV_SM121_MXFP8_TP8_TUNE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


@functools.cache
def _load_extension() -> Any | None:
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        cache_root = os.environ.get("VLLM_CACHE_ROOT", "/tmp")
        src_hash = hashlib.sha256((_CPP_SRC + _CUDA_SRC).encode("utf-8")).hexdigest()[
            :12
        ]
        ext_name = f"ml5_sm121_fp8_decode_v2_{src_hash}_sm{major}{minor}"
        build_dir = Path(cache_root) / ext_name
        build_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Loading SM%d%d W8A16 MXFP8 decode extension (cache=%s)",
            major,
            minor,
            build_dir,
        )
        _EXT = load_inline(
            name=ext_name,
            cpp_sources=[_CPP_SRC],
            cuda_sources=[_CUDA_SRC],
            functions=["mxfp8_w8a16_forward", "mxfp8_w8a16_forward_v2"],
            build_directory=str(build_dir),
            extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{major}{minor}a"],
            verbose=False,
        )
        return _EXT
    except Exception as exc:
        _EXT_FAILED = True
        logger.warning(
            "Failed to build SM121 W8A16 MXFP8 decode extension; falling back: %s",
            exc,
        )
        return None


def warmup_sm121_fp8_decode() -> bool:
    """Compile/load the CUDA extension eagerly before CUDA graph capture."""
    if not is_sm121_fp8_decode_enabled():
        return False
    return _load_extension() is not None


def _ml5_sm121_mxfp8_w8a16_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_rows: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    ext = _load_extension()
    assert ext is not None, "SM121 W8A16 MXFP8 extension unavailable"
    return ext.mxfp8_w8a16_forward_v2(
        x, weight, scale_rows, out_fp32, is_sm121_fp8_tp8_tune_enabled()
    )


def _ml5_sm121_mxfp8_w8a16_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_rows: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    del scale_rows
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=torch.float32 if out_fp32 else torch.bfloat16,
    )


def _ml5_sm121_mxfp8_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    m = int(x.shape[0])
    if m == 0:
        return x.new_empty(
            (0, weight.shape[0]),
            dtype=torch.float32 if out_fp32 else torch.bfloat16,
        )
    if m <= SM121_DECODE_MAX_M:
        ext = _load_extension()
        assert ext is not None, "SM121 W8A16 MXFP8 extension unavailable"
        return ext.mxfp8_w8a16_forward_v2(
            x, weight, scale_rows, out_fp32, is_sm121_fp8_tp8_tune_enabled()
        )
    if not hasattr(torch.ops, "b12x") or not hasattr(
        torch.ops.b12x, "blockscaled_bf16"
    ):
        import b12x.gemm.blockscaled._ops  # noqa: F401
    k_in = int(x.shape[1])
    k_pad = int(weight.shape[1])
    if k_in < k_pad:
        x = torch.nn.functional.pad(x, (0, k_pad - k_in))
    out = torch.ops.b12x.blockscaled_bf16(
        x,
        weight,
        scale_mma,
        None,
        None,
        "none",
        None,
        0,
        "any",
        m,
    )
    if out_fp32 and out.dtype != torch.float32:
        out = out.float()
    return out


def _ml5_sm121_mxfp8_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    del scale_rows, scale_mma
    return x.new_empty(
        (x.shape[0], weight.shape[0]),
        dtype=torch.float32 if out_fp32 else torch.bfloat16,
    )


direct_register_custom_op(
    op_name="ml5_sm121_mxfp8_w8a16",
    op_func=_ml5_sm121_mxfp8_w8a16_impl,
    fake_impl=_ml5_sm121_mxfp8_w8a16_fake,
)

direct_register_custom_op(
    op_name="ml5_sm121_mxfp8_dispatch",
    op_func=_ml5_sm121_mxfp8_dispatch_impl,
    fake_impl=_ml5_sm121_mxfp8_dispatch_fake,
)


def sm121_mxfp8_w8a16(
    x_2d: torch.Tensor,
    weight_nk: torch.Tensor,
    scale_rows: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_fp32: bool = False,
) -> torch.Tensor:
    out = torch.ops.vllm.ml5_sm121_mxfp8_w8a16(x_2d, weight_nk, scale_rows, out_fp32)
    if bias is not None:
        out = out + (bias.to(out.dtype) if bias.dtype != out.dtype else bias)
    return out


def sm121_mxfp8_dispatch(
    x_2d: torch.Tensor,
    weight_nk: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_fp32: bool = False,
) -> torch.Tensor:
    out = torch.ops.vllm.ml5_sm121_mxfp8_dispatch(
        x_2d, weight_nk, scale_rows, scale_mma, out_fp32
    )
    if bias is not None:
        out = out + (bias.to(out.dtype) if bias.dtype != out.dtype else bias)
    return out

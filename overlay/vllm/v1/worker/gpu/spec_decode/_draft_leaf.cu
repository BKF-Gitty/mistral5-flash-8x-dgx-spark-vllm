// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// VLLM_MISTRAL5_DRAFT_LEAF=1: after a leaf hit, copy everything verify row L wrote
// to row i+1, over all target layers in one launch. `draft_leaf.py` builds the tables.

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kMaxGroups = 16;
constexpr int kJobFields = 8;
constexpr int kKv = 0, kState = 1, kConv = 2;

struct Groups {
    const void* rows[kMaxGroups];  // per row: KV slot, or recurrent-state slot
    int layout[kMaxGroups];        // row stride in bytes * 16 + bytes per entry
    int64_t window[kMaxGroups];    // bytes from one request's rows to the next one's
};

__device__ __forceinline__ int64_t load_slot(const Groups& groups, int group, int window, int row) {
    const int entry = groups.layout[group] & 15;
    const int64_t stride = groups.layout[group] >> 4;
    const uint8_t* cell = reinterpret_cast<const uint8_t*>(groups.rows[group])
        + window * groups.window[group] + row * stride;
    return entry == 8 ? *reinterpret_cast<const int64_t*>(cell)
                      : (int64_t)*reinterpret_cast<const int32_t*>(cell);
}

// Address of what `row` keeps in this job's storage, or null for a padding slot.
__device__ __forceinline__ uint8_t* locate(const int64_t* job, const Groups& groups, int window, int row) {
    uint8_t* base = reinterpret_cast<uint8_t*>(job[0]);
    const int64_t block_stride = job[1], row_stride = job[2], page = job[4];
    const int group = (int)job[5], kind = (int)job[6];
    if (kind == kKv) {
        const int64_t slot = load_slot(groups, group, window, row);
        if (slot < 0) return nullptr;
        return base + (slot / page) * block_stride + (slot % page) * row_stride;
    }
    // A window's convolution inputs all live in the slot of its row 0.
    const int64_t slot = load_slot(groups, group, window, kind == kConv ? 0 : row);
    if (slot <= 0) return nullptr;
    return base + slot * block_stride + (kind == kConv ? (int64_t)(row + 2) * row_stride : 0);
}

template <typename T>
__device__ __forceinline__ void copy_elems(
    uint8_t* dst, const uint8_t* src, int64_t stride, int first, int count, int tid, int step
) {
    for (int64_t e = first + tid; e < (int64_t)first + count; e += step) {
        *reinterpret_cast<T*>(dst + e * stride) = *reinterpret_cast<const T*>(src + e * stride);
    }
}

__global__ void draft_leaf_move_kernel(
    const int64_t* __restrict__ jobs,
    const int32_t* __restrict__ chunks,
    const int32_t* ctl,
    Groups groups
) {
    const int window = blockIdx.y;  // request
    ctl += window * 4;
    if (ctl[0] < 0 || ctl[2] <= 0) return;  // no leaf, or no hit
    const int32_t* chunk = chunks + (int64_t)blockIdx.x * 4;
    const int64_t* job = jobs + (int64_t)chunk[0] * kJobFields;
    const uint8_t* src = locate(job, groups, window, ctl[0]);
    uint8_t* dst = locate(job, groups, window, ctl[3]);
    if (src == nullptr || dst == nullptr) return;
    const int64_t stride = job[3];
    const int tid = threadIdx.x, step = blockDim.x;
    switch ((int)job[7]) {
        case 16: copy_elems<float4>(dst, src, stride, chunk[1], chunk[2], tid, step); break;
        case 4: copy_elems<uint32_t>(dst, src, stride, chunk[1], chunk[2], tid, step); break;
        default: copy_elems<uint16_t>(dst, src, stride, chunk[1], chunk[2], tid, step); break;
    }
}

}  // namespace

extern "C" int draft_leaf_launch_move(
    uint64_t jobs_ptr,
    uint64_t chunks_ptr,
    int num_chunks,
    uint64_t ctl_ptr,
    int num_groups,
    const uint64_t* group_ptrs,
    const int* group_layouts,
    const int64_t* group_windows,
    int num_requests,
    uint64_t stream_raw
) {
    if (num_chunks <= 0 || num_requests <= 0 || num_groups > kMaxGroups) return -1;
    Groups groups = {};
    for (int g = 0; g < num_groups; ++g) {
        groups.rows[g] = reinterpret_cast<const void*>(group_ptrs[g]);
        groups.layout[g] = group_layouts[g];
        groups.window[g] = group_windows[g];
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_raw);
    draft_leaf_move_kernel<<<dim3(num_chunks, num_requests), 256, 0, stream>>>(
        reinterpret_cast<const int64_t*>(jobs_ptr),
        reinterpret_cast<const int32_t*>(chunks_ptr),
        reinterpret_cast<const int32_t*>(ctl_ptr),
        groups
    );
    return (int)cudaGetLastError();
}

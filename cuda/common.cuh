#pragma once

using NnIndex = unsigned long long;

struct NnLayout
{
    unsigned rank, reserved;
    long long size[8], stride[8];
};
static_assert(sizeof(NnLayout) == 136, "layout ABI");

struct NnActParams
{
    float inline_values[8];
    const float *values;
    unsigned count, reserved;

    __device__ const float *data() const { return values ? values : inline_values; }
};
static_assert(sizeof(NnActParams) == 48, "activation parameter ABI");

__device__ __forceinline__ NnIndex nn_thread_index()
{
    return NnIndex(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ NnIndex nn_thread_stride()
{
    return NnIndex(gridDim.x) * blockDim.x;
}

__device__ __forceinline__ long long nn_offset(NnIndex index, const NnLayout &layout)
{
    long long offset = 0;
    for (unsigned axis = layout.rank; axis-- > 0;)
    {
        const NnIndex extent = layout.size[axis];
        offset += static_cast<long long>(index % extent) * layout.stride[axis];
        index /= extent;
    }
    return offset;
}

template <typename T>
__device__ __forceinline__ T nn_min(T a, T b) { return b < a ? b : a; }

template <typename T>
__device__ __forceinline__ T nn_max(T a, T b) { return a < b ? b : a; }

template <typename T>
__device__ __forceinline__ T nn_clamp(T value, T lo, T hi) { return nn_min(nn_max(value, lo), hi); }

template <typename T>
__device__ __forceinline__ T nn_warp_sum(T value)
{
    for (unsigned offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

template <typename T>
__device__ __forceinline__ T nn_block_sum(T value, T *warps)
{
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = nn_warp_sum(value);
    if (lane == 0)
        warps[warp] = value;
    __syncthreads();
    if (warp == 0)
    {
        value = lane < blockDim.x / 32 ? warps[lane] : T(0);
        value = nn_warp_sum(value);
        if (lane == 0)
            warps[0] = value;
    }
    __syncthreads();
    const T result = warps[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ double nn_sigmoid_probability(double x)
{
    const double e = exp(-fabs(x));
    return x >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

__device__ __forceinline__ float nn_sign(float x) { return float((x > 0.0f) - (x < 0.0f)); }

// Philox4x32-10. Each counter produces four independent 32-bit outputs.
__device__ __forceinline__ uint4 nn_philox(NnIndex counter, NnIndex key)
{
    uint4 c{unsigned(counter), unsigned(counter >> 32), 0u, 0u};
    unsigned k0 = unsigned(key), k1 = unsigned(key >> 32);
    for (unsigned round = 0; round < 10; ++round)
    {
        const unsigned a = 0xd2511f53u, b = 0xcd9e8d57u;
        c = {__umulhi(b, c.z) ^ c.y ^ k0, b * c.z, __umulhi(a, c.x) ^ c.w ^ k1, a * c.x};
        k0 += 0x9e3779b9u;
        k1 += 0xbb67ae85u;
    }
    return c;
}

#include "common.cuh"

extern "C" __global__ void nn_dot_partials_f32(const float *a, const float *b, NnIndex n, double *partials)
{
    __shared__ double warps[8];
    double total = 0.0;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        total += static_cast<double>(a[i]) * b[i];
    total = nn_block_sum(total, warps);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = total;
}

extern "C" __global__ void nn_sum_partials_f64(const double *input, NnIndex n, double *result)
{
    double sum = 0.0;
    for (NnIndex i = 0; i < n; ++i)
        sum += input[i];
    *result = sum;
}

extern "C" __global__ void nn_sum_f64(const double *input, NnIndex n, double *partials)
{
    __shared__ double warps[8];
    double total = 0.0;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        total += input[i];
    total = nn_block_sum(total, warps);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = total;
}

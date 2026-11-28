#include "common.cuh"

extern "C" __global__ void nn_axpy_f32(float alpha, const float *x, float *y, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        y[i] = fmaf(alpha, x[i], y[i]);
}

extern "C" __global__ void nn_scale_f32(float alpha, float *y, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        y[i] *= alpha;
}

extern "C" __global__ void nn_copy_f32(float *dst, const float *src, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        dst[i] = src[i];
}

extern "C" __global__ void nn_copy_strided_f32(NnLayout dl, float *dst, NnLayout sl, const float *src, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        dst[nn_offset(i, dl)] = src[nn_offset(i, sl)];
}

extern "C" __global__ void nn_fill_strided_f32(NnLayout layout, float *dst, float value, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        dst[nn_offset(i, layout)] = value;
}

__device__ __forceinline__ float nn_binary(unsigned op, float a, float b)
{
    switch (op)
    {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    case 3: return a / b;
    case 4: return a >= b ? a : b;
    case 5: return a <= b ? a : b;
    case 6: return a >= b ? 1.0f : 0.0f;
    case 7: return a * (1.0f - b);
    case 8: return a <= b ? 1.0f : 0.0f;
    default: return nanf("");
    }
}

extern "C" __global__ void nn_binary_contig_f32(unsigned op, const float *a, const float *b, float *out, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        out[i] = nn_binary(op, a[i], b[i]);
}

extern "C" __global__ void nn_binary_f32(unsigned op, NnLayout al, const float *a, NnLayout bl, const float *b, float *out, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        out[i] = nn_binary(op, a[nn_offset(i, al)], b[nn_offset(i, bl)]);
}

__device__ __forceinline__ float nn_unary(unsigned op, float x, float p0, float p1)
{
    switch (op)
    {
    case 0: return x + p0;
    case 1: return x * p0;
    case 2: return powf(x, p0);
    case 3: return logf(x);
    case 4: return sqrtf(x);
    case 5: return 1.0f / x;
    case 6: return nn_clamp(x, p0, p1);
    case 7: return x == 0.0f ? 1.0f : 0.0f;
    default: return nanf("");
    }
}

__device__ __forceinline__ float nn_unary_derivative(unsigned op, float x, float y, float p0, float p1)
{
    switch (op)
    {
    case 0: return 1.0f;
    case 1: return p0;
    case 2: return p0 * powf(x, p0 - 1.0f);
    case 3: return 1.0f / x;
    case 4: return 0.5f / y;
    case 5: return -y * y;
    case 6: return x > p0 && x < p1 ? 1.0f : 0.0f;
    case 7: return 0.0f;
    default: return nanf("");
    }
}

extern "C" __global__ void nn_unary_f32(unsigned op, NnLayout xl, const float *x, float *out, float p0, float p1, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        out[i] = nn_unary(op, x[nn_offset(i, xl)], p0, p1);
}

extern "C" __global__ void nn_unary_backward_f32(unsigned op, NnLayout xl, const float *x, NnLayout yl, const float *y,
                                                  NnLayout gl, const float *g, float *gx, float p0, float p1, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        gx[i] = g[nn_offset(i, gl)] * nn_unary_derivative(op, x[nn_offset(i, xl)], y[nn_offset(i, yl)], p0, p1);
}

extern "C" __global__ void nn_sum_to_f32(NnLayout gl, const float *g, NnLayout ol, float *out, NnIndex n)
{
    const unsigned leading = gl.rank - ol.rank;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        NnIndex index = i, count = 1;
        long long base = 0;
        unsigned axes[8], axis_count = 0;
        for (unsigned axis = gl.rank; axis-- > 0;)
        {
            if (axis >= leading && ol.size[axis - leading] != 1)
            {
                const NnIndex width = ol.size[axis - leading];
                base += static_cast<long long>(index % width) * gl.stride[axis];
                index /= width;
            }
            else if (gl.size[axis] != 1)
            {
                axes[axis_count++] = axis;
                count *= gl.size[axis];
            }
        }
        double sum = 0.0;
        for (NnIndex j = 0; j < count; ++j)
        {
            NnIndex remaining = j;
            long long offset = base;
            for (unsigned a = 0; a < axis_count; ++a)
            {
                const unsigned axis = axes[a];
                const NnIndex width = gl.size[axis];
                offset += static_cast<long long>(remaining % width) * gl.stride[axis];
                remaining /= width;
            }
            sum += g[offset];
        }
        out[nn_offset(i, ol)] = static_cast<float>(sum);
    }
}

extern "C" __global__ void nn_add_into_f32(NnLayout dl, float *dst, NnLayout sl, const float *src, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        dst[nn_offset(i, dl)] += src[nn_offset(i, sl)];
}

extern "C" __global__ void nn_write_broadcast_f32(NnLayout dl, float *dst, NnLayout sl, const float *src, NnIndex n,
                                                   unsigned add)
{
    for (NnIndex i = 0; i < n; ++i)
    {
        float &value = dst[nn_offset(i, dl)];
        const float input = src[nn_offset(i, sl)];
        value = add ? value + input : input;
    }
}

extern "C" __global__ void nn_masked_fill_f32(NnLayout xl, const float *x, NnLayout ml, const float *mask,
                                               float value, float *out, NnIndex n)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        out[i] = mask[nn_offset(i, ml)] != 0.0f ? value : x[nn_offset(i, xl)];
}

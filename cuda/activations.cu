#include "activations.cuh"

extern "C" __global__ void nn_activation_forward_f32(unsigned id, const float *x, float *y, NnIndex n, NnActParams params)
{
    const float *p = params.data();
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        y[i] = nn_activation_forward(id, x[i], p, params.count);
}

extern "C" __global__ void nn_activation_backward_f32(unsigned id, const float *x, const float *y, const float *gy,
                                                       float *gx, NnIndex n, NnActParams params)
{
    const float *p = params.data();
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        gx[i] = gy[i] * nn_activation_derivative(id, x[i], y[i], p, params.count);
}

template <typename T>
__device__ void nn_parameter_backward(unsigned id, const float *x, const float *y, const float *gy, NnIndex n,
                                     NnActParams params, T *gp, unsigned trainable, bool accumulate)
{
    __shared__ double warps[8];
    const float *p = params.data();
    for (unsigned j = blockIdx.x; j < trainable; j += gridDim.x)
    {
        double total = 0.0;
        for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
            total += double(gy[i]) * nn_activation_parameter_derivative(id, x[i], y[i], p, j);
        total = nn_block_sum(total, warps);
        if (threadIdx.x == 0)
            gp[j] = static_cast<T>(accumulate ? gp[j] + total : total);
    }
}

extern "C" __global__ void nn_activation_parameter_backward_f64(unsigned id, const float *x, const float *y,
                                                                const float *gy, NnIndex n, NnActParams params,
                                                                double *gp, unsigned trainable)
{
    nn_parameter_backward(id, x, y, gy, n, params, gp, trainable, true);
}

extern "C" __global__ void nn_activation_parameter_backward_f32(unsigned id, const float *x, const float *y,
                                                                const float *gy, NnIndex n, NnActParams params, float *gp)
{
    nn_parameter_backward(id, x, y, gy, n, params, gp, params.count, false);
}

extern "C" __global__ void nn_step_forward_f32(const float *x, float *y, NnIndex n, float threshold, unsigned sign)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        y[i] = sign ? nn_sign(x[i] - threshold) : (x[i] > threshold ? 1.0f : 0.0f);
}

extern "C" __global__ void nn_step_backward_f32(const float *x, const float *g, float *gx, NnIndex n,
                                                 float threshold, unsigned surrogate, float k, unsigned sign)
{
    const float scale = sign ? 2.0f : 1.0f;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const float u = x[i] - threshold;
        float derivative = 0.0f;
        switch (surrogate)
        {
        case 1: derivative = fabsf(u) <= 1.0f ? scale : 0.0f; break;
        case 2:
        {
            const float s = nn_stable_sigmoid(k * u);
            derivative = scale * k * s * (1.0f - s);
            break;
        }
        case 3:
        {
            const float d = 1.0f + k * fabsf(u);
            derivative = scale / (d * d);
            break;
        }
        }
        gx[i] = derivative * g[i];
    }
}

__device__ float nn_row_max(const float *x, NnIndex n, float *warps)
{
    float value = -__int_as_float(0x7f800000);
    for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
        value = nn_max(value, x[i]);
    for (unsigned offset = 16; offset; offset /= 2)
        value = nn_max(value, __shfl_down_sync(0xffffffffu, value, offset));
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0)
        warps[warp] = value;
    __syncthreads();
    if (warp == 0)
    {
        value = lane < blockDim.x / 32 ? warps[lane] : -__int_as_float(0x7f800000);
        for (unsigned offset = 16; offset; offset /= 2)
            value = nn_max(value, __shfl_down_sync(0xffffffffu, value, offset));
        if (lane == 0)
            warps[0] = isnan(x[0]) ? x[0] : value;
    }
    __syncthreads();
    const float result = warps[0];
    __syncthreads();
    return result;
}

extern "C" __global__ void nn_layer_activation_forward_f32(unsigned id, const float *x, float *y, NnIndex rows, NnIndex n)
{
    __shared__ float maxima[8];
    __shared__ double sums[8];
    for (NnIndex row = blockIdx.x; row < rows; row += gridDim.x)
    {
        const float *in = x + row * n;
        float *out = y + row * n;
        const float top = nn_row_max(in, n, maxima);
        if (id == nn_activation_id::softmax || id == nn_activation_id::log_softmax)
        {
            double total = 0.0;
            for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
                total += expf(in[i] - top);
            total = nn_block_sum(total, sums);
            const float inv = static_cast<float>(1.0 / total);
            const double log_total = log(total);
            for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
                out[i] = id == nn_activation_id::softmax ? expf(in[i] - top) * inv : static_cast<float>(double(in[i]) - top - log_total);
        }
        else
        {
            // The projected probabilities have sum one. Centering puts the
            // threshold in [-1, 0] for both the linear and squared projections.
            const bool squared = id == nn_activation_id::entmax15;
            const double scale = squared ? 0.5 : 1.0;
            double lo = -1.0, hi = 0.0;
            for (unsigned iteration = 0; iteration < 52; ++iteration)
            {
                const double tau = (lo + hi) * 0.5;
                double total = 0.0;
                for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
                {
                    const double d = nn_max(0.0, (double(in[i]) - top) * scale - tau);
                    total += squared ? d * d : d;
                }
                total = nn_block_sum(total, sums);
                if (total > 1.0)
                    lo = tau;
                else
                    hi = tau;
            }
            for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
            {
                const double residual = (double(in[i]) - top) * scale - hi;
                const double d = residual > 1e-15 ? residual : 0.0;
                out[i] = static_cast<float>(squared ? d * d : d);
            }
        }
    }
}

extern "C" __global__ void nn_layer_activation_backward_f32(unsigned id, const float *y, float *g, NnIndex rows, NnIndex n)
{
    __shared__ double sums[8];
    for (NnIndex row = blockIdx.x; row < rows; row += gridDim.x)
    {
        const float *values = y + row * n;
        float *grad = g + row * n;
        double total = 0.0, divisor = 0.0;
        for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
        {
            if (id == nn_activation_id::softmax)
                total += double(grad[i]) * values[i];
            else if (id == nn_activation_id::log_softmax)
                total += grad[i];
            else if (id == nn_activation_id::entmax15)
            {
                const double w = sqrt(double(values[i]));
                total += w * grad[i];
                divisor += w;
            }
            else if (values[i] > 0.0f)
            {
                total += grad[i];
                divisor += 1.0;
            }
        }
        total = nn_block_sum(total, sums);
        if (id == nn_activation_id::sparsemax || id == nn_activation_id::entmax15)
        {
            divisor = nn_block_sum(divisor, sums);
            total = divisor > 0.0 ? total / divisor : 0.0;
        }
        for (NnIndex i = threadIdx.x; i < n; i += blockDim.x)
        {
            double value;
            if (id == nn_activation_id::softmax)
                value = values[i] * (grad[i] - total);
            else if (id == nn_activation_id::log_softmax)
                value = grad[i] - exp(double(values[i])) * total;
            else if (id == nn_activation_id::entmax15)
                value = sqrt(double(values[i])) * (grad[i] - total);
            else
                value = values[i] > 0.0f ? grad[i] - total : 0.0;
            grad[i] = static_cast<float>(value);
        }
    }
}

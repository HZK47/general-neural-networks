#include "activations.cuh"

struct NnNetworkLayer
{
    unsigned long long params_offset, shared_offset, activation_offset;
    unsigned in, out, stride, shared_stride, activation, activation_count, bias, reserved;
};

extern "C" __global__ void nn_bias_activation_f32(const float *parameters, unsigned long long parameter_count,
                                                    NnNetworkLayer layer, const float *activation_parameters,
                                                    const float *z, float *saved_z, float *output,
                                                    unsigned long long batch, unsigned long long count)
{
    const auto width = static_cast<unsigned long long>(layer.out);
    const auto elements_per_network = batch * width;
    const auto step = static_cast<unsigned long long>(blockDim.x) * gridDim.x;
    const float *activation = layer.activation_count ? activation_parameters + layer.activation_offset : nullptr;
    for (auto i = static_cast<unsigned long long>(blockDim.x) * blockIdx.x + threadIdx.x;
         i < count * elements_per_network; i += step)
    {
        const auto network = i / elements_per_network;
        const auto col = i % width;
        float value = z[i];
        if (layer.bias)
            value += parameters[network * parameter_count + layer.params_offset + col * layer.stride + layer.in];
        if (saved_z)
            saved_z[i] = value;
        output[i] = nn_activation_forward(layer.activation, value, activation, layer.activation_count);
    }
}

extern "C" __global__ void nn_network_signed_sqrt_forward(const float *parameters, NnIndex parameter_count,
                                                          NnNetworkLayer layer, const float *inputs, float *saved_z,
                                                          float *outputs, NnIndex batch, NnIndex count, bool shared_inputs)
{
    const NnIndex per_network = batch * layer.out;
    for (NnIndex i = nn_thread_index(); i < count * per_network; i += nn_thread_stride())
    {
        const NnIndex network = i / per_network;
        const NnIndex col = i % layer.out;
        const NnIndex row = i / layer.out % batch;
        const NnIndex input_row = shared_inputs ? row : network * batch + row;
        const float *x = inputs + input_row * layer.in;
        const float *w = parameters + network * parameter_count + layer.params_offset + col * layer.stride;
        float value = 0.0f;
        for (NnIndex start = 0; start < layer.in; start += 256)
        {
            float partial = 0.0f;
            for (NnIndex k = start; k < layer.in && k < start + 256; ++k)
                partial = fmaf(w[k], x[k], partial);
            value += partial;
        }
        if (layer.bias)
            value += w[layer.in];
        if (saved_z)
            saved_z[i] = value;
        outputs[i] = nn_activation_forward(layer.activation, value, nullptr, 0);
    }
}

__device__ void nn_fused_network(const NnNetworkLayer *layers, unsigned layer_count,
                                unsigned long long padded_count, const float *weights, const float *activation_parameters,
                                const float *inputs, unsigned long long batch, float *outputs, float *shared)
{
    constexpr unsigned width_limit = 128;
    constexpr unsigned warps = 8;
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;

    for (unsigned l = 0; l < layer_count; ++l)
    {
        const auto layer = layers[l];
        const auto stride = static_cast<unsigned long long>(layer.stride);
        const auto count = stride * layer.out;
        for (unsigned long long i = threadIdx.x; i < count; i += blockDim.x)
            shared[layer.shared_offset + i / stride * layer.shared_stride + i % stride] = weights[layer.params_offset + i];
    }
    __syncthreads();

    float *first = shared + padded_count + warp * 2 * width_limit;
    float *second = first + width_limit;
    const unsigned in_width = layers[0].in;
    const unsigned out_width = layers[layer_count - 1].out;
    const auto batch_stride = static_cast<unsigned long long>(gridDim.x) * warps;
    for (auto row = static_cast<unsigned long long>(blockIdx.x) * warps + warp; row < batch; row += batch_stride)
    {
        for (unsigned i = lane; i < in_width; i += 32)
            first[i] = inputs[row * in_width + i];
        __syncwarp();
        float *x = first;
        float *y = second;
        for (unsigned l = 0; l < layer_count; ++l)
        {
            const auto layer = layers[l];
            const float *activation = layer.activation_count ? activation_parameters + layer.activation_offset : nullptr;
            for (unsigned j = lane; j < layer.out; j += 32)
            {
                const float *w = shared + layer.shared_offset + static_cast<unsigned long long>(j) * layer.shared_stride;
                float value = layer.bias ? w[layer.in] : 0.0f;
                for (unsigned i = 0; i < layer.in; ++i)
                    value = fmaf(w[i], x[i], value);
                y[j] = nn_activation_forward(layer.activation, value, activation, layer.activation_count);
            }
            __syncwarp();
            float *prev = x;
            x = y;
            y = prev;
        }
        for (unsigned i = lane; i < out_width; i += 32)
            outputs[row * out_width + i] = x[i];
        __syncwarp();
    }
}

extern "C" __global__ void nn_fused_mlp_forward_f32(const NnNetworkLayer *layers, unsigned layer_count,
                                                      unsigned long long padded_count, const float *weights,
                                                      const float *activation_parameters, const float *inputs,
                                                      unsigned long long batch, float *outputs)
{
    extern __shared__ float shared[];
    nn_fused_network(layers, layer_count, padded_count, weights, activation_parameters, inputs, batch, outputs, shared);
}

extern "C" __global__ void nn_fused_population_forward_f32(const NnNetworkLayer *layers, unsigned layer_count,
                                                             unsigned long long padded_count, const float *weights,
                                                             unsigned long long parameter_count,
                                                             const float *activation_parameters, const float *inputs,
                                                             unsigned long long batch, float *outputs, bool shared_inputs)
{
    extern __shared__ float shared[];
    const auto network = static_cast<unsigned long long>(blockIdx.y);
    const auto input_offset = shared_inputs ? 0ull : network * batch * layers[0].in;
    const auto output_offset = network * batch * layers[layer_count - 1].out;
    nn_fused_network(layers, layer_count, padded_count, weights + network * parameter_count, activation_parameters,
                     inputs + input_offset, batch, outputs + output_offset, shared);
}

struct NnNetworkReport
{
    double loss;
    int error;
    int reserved;
};

extern "C" __global__ void nn_network_reset_report(NnNetworkReport *report)
{
    *report = {};
}

extern "C" __global__ void nn_network_check_finite(const float *x, NnIndex n, const double *y, NnIndex ny,
                                                  int code, NnNetworkReport *report)
{
    for (NnIndex i = nn_thread_index(); i < n || i < ny; i += nn_thread_stride())
        if ((i < n && !isfinite(x[i])) || (i < ny && !isfinite(y[i])))
        {
            atomicMax(&report->error, code);
            return;
        }
}

extern "C" __global__ void nn_network_activation_backward(NnNetworkLayer layer, const float *activation_parameters,
                                                           const float *z, const float *y, float *g, NnIndex n,
                                                           NnNetworkReport *report)
{
    const float *activation = layer.activation_count ? activation_parameters + layer.activation_offset : nullptr;
    bool finite = true;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        g[i] *= nn_activation_derivative(layer.activation, z[i], y[i], activation, layer.activation_count);
        finite = finite && isfinite(g[i]);
    }
    if (!finite)
        atomicMax(&report->error, 3);
}

extern "C" __global__ void nn_network_bias_backward(NnNetworkLayer layer, const float *g, NnIndex batch, float *gw)
{
    for (NnIndex col = nn_thread_index(); col < layer.out; col += nn_thread_stride())
    {
        double sum = 0.0;
        for (NnIndex row = 0; row < batch; ++row)
            sum += g[row * layer.out + col];
        gw[col * layer.stride + layer.in] = static_cast<float>(sum);
    }
}

extern "C" __global__ void nn_network_sgd_step(const float *w, const float *g, float *next, NnIndex n, double lr,
                                               NnNetworkReport *report)
{
    bool finite = true;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const double value = w[i] - lr * g[i];
        finite = finite && isfinite(value) && fabs(value) <= 0x1.fffffep127;
        next[i] = static_cast<float>(value);
    }
    if (!finite)
        atomicMax(&report->error, 2);
}

extern "C" __global__ void nn_network_commit_step(float *w, const float *next, NnIndex n, double decay,
                                                  const unsigned char *mask, const NnNetworkReport *report)
{
    if (report->error)
        return;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const double value = next[i];
        w[i] = decay > 0.0 && (!mask || mask[i]) ? static_cast<float>(value - decay * value) : next[i];
    }
}

extern "C" __global__ void nn_network_finish_step(NnNetworkReport *report, const double *sum, const double *penalty,
                                                  NnIndex rows, NnNetworkReport *last, NnNetworkReport *epoch)
{
    report->loss = *sum / static_cast<double>(rows) + (penalty ? *penalty : 0.0);
    if (last)
    {
        last->loss = report->loss;
        if (!last->error)
            last->error = report->error;
    }
    if (epoch)
    {
        epoch->loss += report->loss * static_cast<double>(rows);
        if (!epoch->error)
            epoch->error = report->error;
    }
}

extern "C" __global__ void nn_network_gather(const float *inputs, const float *targets, const NnIndex *order,
                                             NnIndex rows, NnIndex in, NnIndex out, float *x, float *t)
{
    for (NnIndex i = nn_thread_index(); i < rows * (in + out); i += nn_thread_stride())
    {
        if (i < rows * in)
            x[i] = inputs[order[i / in] * in + i % in];
        else
        {
            const auto j = i - rows * in;
            t[j] = targets[order[j / out] * out + j % out];
        }
    }
}

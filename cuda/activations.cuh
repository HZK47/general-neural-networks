#pragma once
#include "common.cuh"

namespace nn_activation_id
{
    enum : unsigned
    {
        linear, relu, sigmoid, softmax, leaky_relu, tanh, elu, gelu, swish, softplus,
        log_softmax, prelu, rrelu, relu6, clipped_relu, selu, celu, gelu_tanh, hard_sigmoid,
        log_sigmoid, hard_tanh, tanh_shrink, hard_swish, mish, hard_mish, softsign, softshrink,
        hardshrink, threshold, sparsemax, entmax15, gaussian, rbf, sine, cosine, exponential,
        symlog, power, absolute, square, signed_sqrt, step, sign, snake, polynomial, piecewise_linear
    };
}

constexpr float nn_selu_alpha = 1.6732632423543772f;
constexpr float nn_selu_scale = 1.0507009873554805f;
constexpr float nn_sqrt_two_over_pi = 0.7978845608028654f;
constexpr float nn_inverse_sqrt_two_pi = 0.3989422804014327f;

__device__ float nn_piecewise(float x, const float *p, unsigned np, float *slope)
{
    unsigned s = 0;
    while (s + 2 < np / 2 && x > p[2 * (s + 1)])
        ++s;
    const float x0 = p[2 * s], y0 = p[2 * s + 1], x1 = p[2 * s + 2], y1 = p[2 * s + 3];
    const float m = (y1 - y0) / (x1 - x0);
    if (slope)
        *slope = m;
    return y0 + m * (x - x0);
}

__device__ float nn_stable_softplus(float x) { return nn_max(x, 0.0f) + log1pf(expf(-fabsf(x))); }

__device__ float nn_stable_sigmoid(float x)
{
    const float e = expf(-fabsf(x));
    return (x < 0 ? e : 1.0f) / (1.0f + e);
}

__device__ float nn_activation_forward(unsigned id, float x, const float *p, unsigned np)
{
    using namespace nn_activation_id;
    switch (id)
    {
    case linear: return x;
    case relu: return x > 0.0f ? x : 0.0f;
    case sigmoid: return 1.0f / (1.0f + expf(-p[0] * (x - p[1])));
    case leaky_relu:
    case prelu: return x < 0.0f ? p[0] * x : x;
    case rrelu: return x < 0.0f ? 0.5f * (p[0] + p[1]) * x : x;
    case nn_activation_id::tanh:
    {
        const float a = fabsf(x), a2 = a * a, e = expf(-2.0f * a);
        const float v = a < 0.03125f ? a * (1.0f - a2 * (1.0f / 3.0f - a2 * (2.0f / 15.0f))) : (1.0f - e) / (1.0f + e);
        return copysignf(v, x);
    }
    case elu: return x < 0.0f ? p[0] * (expf(x) - 1.0f) : x;
    case gelu: return x * (0.5f * (1.0f + erff(0.70710678118654752f * x)));
    case swish: return x / (1.0f + expf(-p[0] * x));
    case softplus: return static_cast<float>(nn_max(double(x), 0.0) + log1p(exp(-fabs(double(x) * p[0]))) / p[0]);
    case relu6: return nn_clamp(x, 0.0f, 6.0f);
    case clipped_relu: return nn_clamp(x, 0.0f, p[0]);
    case selu: return nn_selu_scale * (x < 0.0f ? nn_selu_alpha * expm1f(x) : x);
    case celu: return x < 0.0f ? p[0] * expm1f(x / p[0]) : x;
    case gelu_tanh: return 0.5f * x * (1.0f + tanhf(nn_sqrt_two_over_pi * (x + 0.044715f * x * x * x)));
    case hard_sigmoid: return nn_clamp(x + 3.0f, 0.0f, 6.0f) / 6.0f;
    case log_sigmoid: return -nn_stable_softplus(-x);
    case hard_tanh: return nn_clamp(x, p[0], p[1]);
    case tanh_shrink: return x - tanhf(x);
    case hard_swish: return x * nn_clamp(x + 3.0f, 0.0f, 6.0f) / 6.0f;
    case mish: return x * tanhf(nn_stable_softplus(x));
    case hard_mish: return 0.5f * x * nn_clamp(x + 2.0f, 0.0f, 2.0f);
    case softsign: return x / (1.0f + fabsf(x));
    case softshrink: return x > p[0] ? x - p[0] : x < -p[0] ? x + p[0] : 0.0f;
    case hardshrink: return fabsf(x) > p[0] ? x : 0.0f;
    case threshold: return x > p[0] ? x : p[1];
    case gaussian: return expf(-x * x);
    case rbf: return expf(-p[0] * (x - p[1]) * (x - p[1]));
    case sine: return sinf(x);
    case cosine: return cosf(x);
    case exponential: return expf(x);
    case symlog: return nn_sign(x) * log1pf(fabsf(x));
    case power: return nn_sign(x) * powf(fabsf(x), p[0]);
    case absolute: return fabsf(x);
    case square: return x * x;
    case signed_sqrt: return nn_sign(x) * sqrtf(fabsf(x));
    case step: return x > p[0] ? 1.0f : 0.0f;
    case sign: return nn_sign(x);
    case snake:
    {
        const float s = sinf(p[0] * x);
        return x + s * s / p[0];
    }
    case polynomial:
    {
        float result = 0.0f;
        for (unsigned j = np; j-- > 0;)
            result = result * x + p[j];
        return result;
    }
    case piecewise_linear: return nn_piecewise(x, p, np, nullptr);
    default: return nanf("");
    }
}

__device__ float nn_activation_derivative(unsigned id, float x, float y, const float *p, unsigned np)
{
    using namespace nn_activation_id;
    switch (id)
    {
    case linear: return 1.0f;
    case relu: return x > 0.0f ? 1.0f : 0.0f;
    case sigmoid: return p[0] * y * (1.0f - y);
    case leaky_relu:
    case prelu: return x < 0.0f ? p[0] : 1.0f;
    case rrelu: return x < 0.0f ? 0.5f * (p[0] + p[1]) : 1.0f;
    case nn_activation_id::tanh: return 1.0f - y * y;
    case elu: return x < 0.0f ? y + p[0] : 1.0f;
    case gelu: return 0.5f * (1.0f + erff(0.70710678118654752f * x)) + x * expf(-0.5f * x * x) * nn_inverse_sqrt_two_pi;
    case swish:
    {
        const float s = 1.0f / (1.0f + expf(-p[0] * x));
        return s + p[0] * x * s * (1.0f - s);
    }
    case softplus: return static_cast<float>(nn_sigmoid_probability(double(x) * p[0]));
    case relu6: return x > 0.0f && x < 6.0f ? 1.0f : 0.0f;
    case clipped_relu: return x > 0.0f && x < p[0] ? 1.0f : 0.0f;
    case selu: return nn_selu_scale * (x < 0.0f ? nn_selu_alpha * expf(x) : 1.0f);
    case celu: return x < 0.0f ? expf(x / p[0]) : 1.0f;
    case gelu_tanh:
    {
        const float t = tanhf(nn_sqrt_two_over_pi * (x + 0.044715f * x * x * x));
        return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * nn_sqrt_two_over_pi * (1.0f + 3.0f * 0.044715f * x * x);
    }
    case hard_sigmoid: return x > -3.0f && x < 3.0f ? 1.0f / 6.0f : 0.0f;
    case log_sigmoid: return nn_stable_sigmoid(-x);
    case hard_tanh: return x > p[0] && x < p[1] ? 1.0f : 0.0f;
    case tanh_shrink:
    {
        const float t = tanhf(x);
        return t * t;
    }
    case hard_swish: return x <= -3.0f ? 0.0f : x >= 3.0f ? 1.0f : (2.0f * x + 3.0f) / 6.0f;
    case mish:
    {
        const float t = tanhf(nn_stable_softplus(x));
        return t + x * (1.0f - t * t) * nn_stable_sigmoid(x);
    }
    case hard_mish: return x <= -2.0f ? 0.0f : x >= 0.0f ? 1.0f : x + 1.0f;
    case softsign:
    {
        const float d = 1.0f + fabsf(x);
        return 1.0f / (d * d);
    }
    case softshrink:
    case hardshrink: return fabsf(x) > p[0] ? 1.0f : 0.0f;
    case threshold: return x > p[0] ? 1.0f : 0.0f;
    case gaussian: return -2.0f * x * y;
    case rbf: return -2.0f * p[0] * (x - p[1]) * y;
    case sine: return cosf(x);
    case cosine: return -sinf(x);
    case exponential: return y;
    case symlog: return 1.0f / (1.0f + fabsf(x));
    case power: return x == 0.0f ? (p[0] == 1.0f ? 1.0f : 0.0f) : p[0] * powf(fabsf(x), p[0] - 1.0f);
    case absolute: return nn_sign(x);
    case square: return 2.0f * x;
    case signed_sqrt: return x == 0.0f ? 0.0f : 0.5f / sqrtf(fabsf(x));
    case step:
    case sign: return 0.0f;
    case snake: return 1.0f + sinf(2.0f * p[0] * x);
    case polynomial:
    {
        float result = 0.0f;
        for (unsigned j = np; j-- > 1;)
            result = result * x + float(j) * p[j];
        return result;
    }
    case piecewise_linear:
    {
        float slope;
        nn_piecewise(x, p, np, &slope);
        return slope;
    }
    default: return nanf("");
    }
}

__device__ double nn_activation_parameter_derivative(unsigned id, double x, double y, const float *p, unsigned j)
{
    using namespace nn_activation_id;
    switch (id)
    {
    case sigmoid: return y * (1.0 - y) * (j == 0 ? x - p[1] : -p[0]);
    case leaky_relu:
    case prelu: return x < 0.0 ? x : 0.0;
    case elu: return x < 0.0 ? expm1(x) : 0.0;
    case swish:
    {
        const double sig = nn_sigmoid_probability(x * p[0]);
        return x * x * sig * (1.0 - sig);
    }
    case softplus: return (x * nn_sigmoid_probability(x * p[0]) - y) / p[0];
    case clipped_relu: return x >= p[0] ? 1.0 : 0.0;
    case celu:
    {
        const double scaled = x / p[0], e = exp(scaled);
        return x < 0.0 ? e - 1.0 - scaled * e : 0.0;
    }
    case hard_tanh: return j == 0 ? x <= p[0] : x >= p[1];
    case softshrink: return x > p[0] ? -1.0 : x < -p[0] ? 1.0 : 0.0;
    case threshold: return j == 1 && !(x > p[0]) ? 1.0 : 0.0;
    case rbf:
    {
        const double d = x - p[1];
        return y * (j == 0 ? -(d * d) : 2.0 * p[0] * d);
    }
    case power: return x == 0.0 ? 0.0 : y * log(fabs(x));
    case snake:
    {
        const double a = p[0], s = sin(a * x);
        return (2.0 * s * cos(a * x) * x / a - s * s / (a * a));
    }
    case polynomial:
    {
        double power_of_x = 1.0;
        for (unsigned k = 0; k < j; ++k)
            power_of_x *= x;
        return power_of_x;
    }
    default: return 0.0;
    }
}

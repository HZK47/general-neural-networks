#include "common.cuh"

struct NnOptimizer
{
    unsigned kind, flags;
    double momentum, beta1, beta2, rho, epsilon, weight_decay, c1, c2;
};
static_assert(sizeof(NnOptimizer) == 72, "optimizer ABI");

extern "C" __global__ void nn_optimizer_update_f32(NnOptimizer settings, float *w, const float *g,
                                                    float *m, float *v, float *extra, NnIndex n, double lr)
{
    const NnOptimizer s = settings;
    const double wd = s.weight_decay;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        switch (s.kind)
        {
        case 0: // SGD
        {
            double grad = double(g[i]) + wd * w[i];
            if (s.momentum != 0.0)
            {
                const double buf = s.momentum * m[i] + grad;
                m[i] = static_cast<float>(buf);
                grad = (s.flags & 1) ? grad + s.momentum * buf : buf;
            }
            w[i] = static_cast<float>(w[i] - lr * grad);
            break;
        }
        case 1: // Adagrad
        {
            const double grad = double(g[i]) + wd * w[i];
            v[i] = static_cast<float>(v[i] + grad * grad);
            w[i] = static_cast<float>(w[i] - lr * grad / (sqrt(double(v[i])) + s.epsilon));
            break;
        }
        case 2: // RMSProp
        {
            const double alpha = s.rho == 0.9 ? 0.99 : s.rho;
            const double grad = double(g[i]) + wd * w[i];
            v[i] = static_cast<float>(alpha * v[i] + (1.0 - alpha) * grad * grad);
            double step = grad / (sqrt(double(v[i])) + s.epsilon);
            if (s.momentum != 0.0)
            {
                m[i] = static_cast<float>(s.momentum * m[i] + step);
                step = m[i];
            }
            w[i] = static_cast<float>(w[i] - lr * step);
            break;
        }
        case 3: // Adadelta
        {
            const double grad = double(g[i]) + wd * w[i];
            v[i] = static_cast<float>(s.rho * v[i] + (1.0 - s.rho) * grad * grad);
            const double delta = sqrt(double(m[i]) + s.epsilon) / sqrt(double(v[i]) + s.epsilon) * grad;
            m[i] = static_cast<float>(s.rho * m[i] + (1.0 - s.rho) * delta * delta);
            w[i] = static_cast<float>(w[i] - lr * delta);
            break;
        }
        case 4: // Adam
        case 5: // AdamW
        {
            const bool decoupled = s.kind == 5;
            const double grad = double(g[i]) + (decoupled ? 0.0 : wd * w[i]);
            m[i] = static_cast<float>(s.beta1 * m[i] + (1.0 - s.beta1) * grad);
            v[i] = static_cast<float>(s.beta2 * v[i] + (1.0 - s.beta2) * grad * grad);
            double moment = v[i];
            if (s.flags & 2)
            {
                extra[i] = nn_max(extra[i], v[i]);
                moment = extra[i];
            }
            double value = w[i];
            if (decoupled)
                value -= lr * wd * value;
            value -= lr * (m[i] / s.c1) / (sqrt(moment / s.c2) + s.epsilon);
            w[i] = static_cast<float>(value);
            break;
        }
        case 6: // Lion
        {
            const double b2 = s.beta2 == 0.999 ? 0.99 : s.beta2;
            const double grad = g[i];
            const double c = s.beta1 * m[i] + (1.0 - s.beta1) * grad;
            const double value = w[i] - lr * (nn_sign(float(c)) + wd * w[i]);
            m[i] = static_cast<float>(b2 * m[i] + (1.0 - b2) * grad);
            w[i] = static_cast<float>(value);
            break;
        }
        }
    }
}

extern "C" __global__ void nn_add_penalty_f32(const float *w, float *g, NnIndex n, double l1, double l2,
                                                const unsigned char *mask, double *partials)
{
    __shared__ double warps[8];
    double sum = 0.0;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        if (mask && !mask[i])
            continue;
        sum += l1 * fabsf(w[i]) + 0.5 * l2 * double(w[i]) * w[i];
        g[i] = static_cast<float>(g[i] + l1 * nn_sign(w[i]) + l2 * w[i]);
    }
    if (partials)
    {
        sum = nn_block_sum(sum, warps);
        if (threadIdx.x == 0)
            partials[blockIdx.x] = sum;
    }
}

extern "C" __global__ void nn_clip_value_f32(float *g, NnIndex n, double limit)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        g[i] = static_cast<float>(nn_clamp(double(g[i]), -limit, limit));
}

extern "C" __global__ void nn_clip_norm_f32(float *g, NnIndex n, double limit, const double *squared)
{
    const double norm = sqrt(*squared);
    if (norm > limit && norm > 0.0)
    {
        const double factor = limit / norm;
        for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
            g[i] = static_cast<float>(g[i] * factor);
    }
}

extern "C" __global__ void nn_finite_partials_f32(const float *src, NnIndex n, unsigned *partials)
{
    __shared__ unsigned warps[8];
    unsigned bad = 0;
    for (NnIndex i = nn_thread_index(); i < n && !bad; i += nn_thread_stride())
        bad = static_cast<unsigned>(!isfinite(src[i]));
    bad = nn_block_sum(bad, warps);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = bad == 0 ? 0u : 1u;
}

extern "C" __global__ void nn_commit_if_finite_f32(float *dst, const float *src, NnIndex n,
                                                     const unsigned *partials, unsigned partial_count, int *flag)
{
    __shared__ unsigned bad_partials[8];
    unsigned bad = 0;
    for (unsigned i = threadIdx.x; i < partial_count; i += blockDim.x)
        bad += partials[i];
    bad = nn_block_sum(bad, bad_partials);
    if (flag && nn_thread_index() == 0)
        *flag = bad ? 1 : 0;
    if (!bad)
        for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
            dst[i] = src[i];
}

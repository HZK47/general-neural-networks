#include "common.cuh"

enum class NnLoss : unsigned
{
    mse, mae, huber, smooth_l1, bce, bce_logits, cross_entropy, cross_entropy_logits, nll, kl_div, hinge, focal, cosine
};

__device__ double nn_loss(unsigned kind, const float *y, const float *t, NnIndex n, float *grad, float param, float grad_scale)
{
    constexpr double eps = 1e-7;
    const double inv_n = 1.0 / double(n);
    double loss = 0.0;
    const auto set = [&](NnIndex i, double g) {
        if (grad)
            grad[i] = static_cast<float>(g) * grad_scale;
    };
    switch (static_cast<NnLoss>(kind))
    {
    case NnLoss::mse:
        for (NnIndex i = 0; i < n; ++i)
        {
            const double d = double(y[i]) - t[i];
            loss += d * d * inv_n;
            set(i, 2.0 * d * inv_n);
        }
        return loss;
    case NnLoss::mae:
        for (NnIndex i = 0; i < n; ++i)
        {
            const double d = double(y[i]) - t[i];
            loss += fabs(d) * inv_n;
            set(i, nn_sign(float(d)) * inv_n);
        }
        return loss;
    case NnLoss::huber:
    case NnLoss::smooth_l1:
    {
        const double k = param > 0.0f ? param : 1.0;
        for (NnIndex i = 0; i < n; ++i)
        {
            const double d = double(y[i]) - t[i], a = fabs(d);
            const bool quadratic = a <= k;
            if (kind == unsigned(NnLoss::huber))
            {
                loss += (quadratic ? 0.5 * d * d : k * (a - 0.5 * k)) * inv_n;
                set(i, (quadratic ? d : k * nn_sign(float(d))) * inv_n);
            }
            else
            {
                loss += (quadratic ? 0.5 * d * d / k : a - 0.5 * k) * inv_n;
                set(i, (quadratic ? d / k : nn_sign(float(d))) * inv_n);
            }
        }
        return loss;
    }
    case NnLoss::bce:
        for (NnIndex i = 0; i < n; ++i)
        {
            const double p = nn_clamp(double(y[i]), eps, 1.0 - eps);
            loss -= (t[i] * log(p) + (1.0 - t[i]) * log(1.0 - p)) * inv_n;
            set(i, (p - t[i]) / (p * (1.0 - p)) * inv_n);
        }
        return loss;
    case NnLoss::bce_logits:
        for (NnIndex i = 0; i < n; ++i)
        {
            const double z = y[i];
            loss += (nn_max(z, 0.0) - z * t[i] + log1p(exp(-fabs(z)))) * inv_n;
            set(i, (nn_sigmoid_probability(z) - t[i]) * inv_n);
        }
        return loss;
    case NnLoss::cross_entropy:
        for (NnIndex i = 0; i < n; ++i)
        {
            const double p = nn_max(double(y[i]), eps);
            loss -= t[i] * log(p);
            set(i, -t[i] / p);
        }
        return loss;
    case NnLoss::cross_entropy_logits:
    {
        const double smooth = param;
        double top = y[0];
        for (NnIndex i = 1; i < n; ++i)
            top = nn_max(top, double(y[i]));
        double z = 0.0, total_t = 0.0;
        for (NnIndex i = 0; i < n; ++i)
            z += exp(y[i] - top), total_t += t[i];
        const double log_z = top + log(z);
        for (NnIndex i = 0; i < n; ++i)
        {
            const double target = (1.0 - smooth) * t[i] + smooth * total_t * inv_n;
            loss += target * (log_z - y[i]);
            set(i, exp(y[i] - log_z) * total_t - target);
        }
        return loss;
    }
    case NnLoss::nll:
        for (NnIndex i = 0; i < n; ++i)
        {
            loss -= double(t[i]) * y[i];
            set(i, -t[i]);
        }
        return loss;
    case NnLoss::kl_div:
        for (NnIndex i = 0; i < n; ++i)
        {
            if (t[i] > 0.0f)
                loss += t[i] * (log(double(t[i])) - y[i]);
            set(i, -t[i]);
        }
        return loss;
    case NnLoss::hinge:
        for (NnIndex i = 0; i < n; ++i)
        {
            const double margin = 1.0 - double(t[i]) * y[i];
            loss += nn_max(margin, 0.0) * inv_n;
            set(i, margin > 0.0 ? -t[i] * inv_n : 0.0);
        }
        return loss;
    case NnLoss::focal:
    {
        const double gamma = param > 0.0f ? param : 2.0;
        for (NnIndex i = 0; i < n; ++i)
        {
            const double p = nn_sigmoid_probability(y[i]);
            const double pt = nn_clamp(t[i] * p + (1.0 - t[i]) * (1.0 - p), eps, 1.0);
            const double w = pow(1.0 - pt, gamma), log_pt = log(pt);
            loss -= w * log_pt * inv_n;
            // dL/dpt = gamma (1-pt)^(gamma-1) log pt - (1-pt)^gamma / pt;  dpt/dz = (2t - 1) p (1 - p)
            const double dpt = gamma * pow(1.0 - pt, gamma - 1.0) * log_pt - w / pt;
            set(i, dpt * (2.0 * t[i] - 1.0) * p * (1.0 - p) * inv_n);
        }
        return loss;
    }
    case NnLoss::cosine:
    {
        double dot = 0.0, yy = 0.0, tt = 0.0;
        for (NnIndex i = 0; i < n; ++i)
            dot += double(y[i]) * t[i], yy += double(y[i]) * y[i], tt += double(t[i]) * t[i];
        const double ny = sqrt(nn_max(yy, 1e-24)), nt = sqrt(nn_max(tt, 1e-24)), cos = dot / (ny * nt);
        for (NnIndex i = 0; i < n; ++i)
            set(i, -(t[i] / (ny * nt) - cos * y[i] / (ny * ny)));
        return 1.0 - cos;
    }
    }
    return nan("");
}

extern "C" __global__ void nn_loss_rows_f32(unsigned kind, float param, const float *y, const float *t,
                                           NnIndex rows, NnIndex n, double *row_loss, float *grad, float grad_scale)
{
    for (NnIndex row = nn_thread_index(); row < rows; row += nn_thread_stride())
        row_loss[row] = nn_loss(kind, y + row * n, t + row * n, n, grad ? grad + row * n : nullptr, param, grad_scale);
}

#include "common.cuh"

extern "C" __global__ void nn_sum_axis_f32(const float *x, float *out, NnIndex outputs, NnIndex width, NnIndex inner)
{
    for (NnIndex i = nn_thread_index(); i < outputs; i += nn_thread_stride())
    {
        const NnIndex base = i / inner * width * inner + i % inner;
        double sum = 0.0;
        for (NnIndex j = 0; j < width; ++j)
            sum += x[base + j * inner];
        out[i] = float(sum);
    }
}

extern "C" __global__ void nn_sum_all_f32(const float *x, float *out, NnIndex size)
{
    __shared__ double warp_sums[32];
    double sum = 0.0;
    for (NnIndex i = nn_thread_index(); i < size; i += nn_thread_stride())
        sum += x[i];
    sum = nn_block_sum(sum, warp_sums);
    if (!threadIdx.x)
        *out = float(sum);
}

extern "C" __global__ void nn_extreme_f32(const float *x, float *out, NnIndex *indices,
                                        NnIndex outputs, NnIndex width, NnIndex inner, bool minimum)
{
    for (NnIndex i = nn_thread_index(); i < outputs; i += nn_thread_stride())
    {
        const NnIndex base = i / inner * width * inner + i % inner;
        float best = x[base];
        NnIndex at = 0;
        for (NnIndex j = 1; j < width; ++j)
        {
            const float value = x[base + j * inner];
            if (minimum ? value < best : value > best)
                best = value, at = j;
        }
        if (out)
            out[i] = best;
        indices[i] = at;
    }
}

extern "C" __global__ void nn_extreme_backward_f32(const NnIndex *indices, const float *grad, float *dx,
                                                 NnIndex outputs, NnIndex width, NnIndex inner)
{
    for (NnIndex i = nn_thread_index(); i < outputs; i += nn_thread_stride())
        dx[(i / inner * width + indices[i]) * inner + i % inner] = grad[i];
}

extern "C" __global__ void nn_gather_rows_f32(const float *x, const NnIndex *indices, float *out, NnIndex n, NnIndex width)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
        out[i] = x[indices[i / width] * width + i % width];
}

extern "C" __global__ void nn_scatter_add_rows_f32(const float *x, const NnIndex *offsets, const NnIndex *indices,
                                                 float *out, NnIndex n, NnIndex width)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const NnIndex row = i / width, column = i % width;
        float sum = 0.0f;
        for (NnIndex j = offsets[row]; j < offsets[row + 1]; ++j)
            sum += x[indices[j] * width + column];
        out[i] = sum;
    }
}

extern "C" __global__ void nn_dropout_mask_f32(float *mask, NnIndex n, NnIndex key, NnIndex threshold, float keep)
{
    for (NnIndex i = nn_thread_index(); i < (n + 3) / 4; i += nn_thread_stride())
    {
        const uint4 r = nn_philox(i, key);
        const unsigned bits[] = {r.x, r.y, r.z, r.w};
        for (unsigned j = 0; j < 4 && 4 * i + j < n; ++j)
            mask[4 * i + j] = bits[j] < threshold ? 0.0f : keep;
    }
}

extern "C" __global__ void nn_philox_kat(unsigned *out)
{
    if (nn_thread_index() == 0)
    {
        const uint4 result = nn_philox(0, 0);
        out[0] = result.x;
        out[1] = result.y;
        out[2] = result.z;
        out[3] = result.w;
    }
}

extern "C" __global__ void nn_rope_f32(const float *x, float *out, NnIndex pairs, NnIndex width,
                                     NnIndex positions, NnIndex start, float base, bool inverse)
{
    for (NnIndex i = nn_thread_index(); i < pairs; i += nn_thread_stride())
    {
        const NnIndex position = (2 * i / width) % positions, component = i % (width / 2);
        const double angle = double(position + start) * pow(double(base), -2.0 * double(component) / double(width));
        const float co = float(cos(angle)), si = float(sin(angle)) * (inverse ? -1.0f : 1.0f);
        const float a = x[2 * i], b = x[2 * i + 1];
        out[2 * i] = a * co - b * si;
        out[2 * i + 1] = a * si + b * co;
    }
}

extern "C" __global__ void nn_causal_mask_f32(float *out, NnIndex tq, NnIndex tk)
{
    for (NnIndex i = nn_thread_index(); i < tq * tk; i += nn_thread_stride())
        out[i] = i % tk + tq > tk + i / tk ? 1.0f : 0.0f;
}

extern "C" __global__ void nn_class_loss_f32(const float *x, const NnIndex *targets, double *losses, float *grad,
                                           NnIndex rows, NnIndex width, float smoothing, NnIndex ignored,
                                           double denom, bool nll)
{
    for (NnIndex row = nn_thread_index(); row < rows; row += nn_thread_stride())
    {
        const NnIndex target = targets[row], start = row * width;
        if (nll)
        {
            double loss = 0.0;
            for (NnIndex i = 0; i < width; ++i)
            {
                const double one_hot = i == target ? 1.0 : 0.0;
                loss -= one_hot * x[start + i];
                if (grad)
                    grad[start + i] = float(-one_hot / denom);
            }
            losses[row] = loss;
            continue;
        }
        if (target == ignored)
        {
            losses[row] = 0.0;
            if (grad)
                for (NnIndex i = 0; i < width; ++i)
                    grad[start + i] = 0.0f;
            continue;
        }

        float maximum = x[start];
        for (NnIndex i = 1; i < width; ++i)
            maximum = nn_max(maximum, x[start + i]);
        double sum = 0.0;
        for (NnIndex i = 0; i < width; ++i)
            sum += exp(double(x[start + i]) - maximum);
        const double logz = maximum + log(sum);
        double loss = 0.0;
        for (NnIndex i = 0; i < width; ++i)
        {
            const double t = (i == target ? 1.0 - smoothing : 0.0) + smoothing / double(width);
            loss += t * (logz - x[start + i]);
            if (grad)
                grad[start + i] = float((exp(double(x[start + i]) - logz) - t) / denom);
        }
        losses[row] = loss;
    }
}

extern "C" __global__ void nn_mean_loss_f32(const double *losses, float *out, NnIndex rows, double denom)
{
    __shared__ double warp_sums[32];
    double sum = 0.0;
    for (NnIndex i = nn_thread_index(); i < rows; i += nn_thread_stride())
        sum += losses[i];
    sum = nn_block_sum(sum, warp_sums);
    if (!threadIdx.x)
        *out = float(sum / denom);
}

extern "C" __global__ void nn_scale_to_norm_f32(float *grad, NnIndex size, const double *squared, NnIndex count, double limit)
{
    double sum = 0.0;
    for (NnIndex i = 0; i < count; ++i)
        sum += squared[i];
    const double norm = sqrt(sum);
    if (norm > limit)
        for (NnIndex i = nn_thread_index(); i < size; i += nn_thread_stride())
            grad[i] *= float(limit / norm);
}

extern "C" __global__ void nn_normalize_f32(const float *x, const float *gamma, const float *beta, float *out,
                                           float *normalized, float *rstd, NnIndex rows, NnIndex width, float eps, bool rms)
{
    for (NnIndex row = nn_thread_index(); row < rows; row += nn_thread_stride())
    {
        const float *p = x + row * width;
        double mean = 0.0;
        if (!rms)
        {
            for (NnIndex i = 0; i < width; ++i)
                mean += p[i];
            mean /= double(width);
        }
        double variance = 0.0;
        for (NnIndex i = 0; i < width; ++i)
        {
            const double centered = double(p[i]) - mean;
            variance += centered * centered;
        }
        // The CPU's RMS sum of squares is returned as a float by dot().
        const double squares = rms ? double(float(variance)) : variance;
        const double inv = 1.0 / sqrt(squares / double(width) + eps);
        rstd[row] = float(inv);
        for (NnIndex i = 0; i < width; ++i)
        {
            const float value = float((p[i] - mean) * inv);
            normalized[row * width + i] = value;
            out[row * width + i] = value * (gamma ? gamma[i] : 1.0f) + (beta ? beta[i] : 0.0f);
        }
    }
}

extern "C" __global__ void nn_normalize_backward_f32(const float *x, const float *normalized, const float *rstd, const float *gamma,
                                                    const float *grad, float *dx, NnIndex rows, NnIndex width, bool rms)
{
    for (NnIndex row = nn_thread_index(); row < rows; row += nn_thread_stride())
    {
        const NnIndex offset = row * width;
        double total = 0.0, dot = 0.0;
        for (NnIndex i = 0; i < width; ++i)
        {
            const double d = double(grad[offset + i]) * (gamma ? gamma[i] : 1.0f);
            total += d;
            dot += d * (rms ? x[offset + i] : normalized[offset + i]);
        }
        const double inv = rstd[row], mean = total / double(width), projected = dot / double(width);
        for (NnIndex i = 0; i < width; ++i)
        {
            const double d = double(grad[offset + i]) * (gamma ? gamma[i] : 1.0f);
            dx[offset + i] = rms ? float(inv * d - x[offset + i] * inv * inv * inv * projected)
                                 : float(inv * (d - mean - normalized[offset + i] * projected));
        }
    }
}

extern "C" __global__ void nn_normalize_affine_backward_f32(const float *normalized, const float *g, float *gamma_grad,
                                                           float *beta_grad, NnIndex rows, NnIndex width)
{
    for (NnIndex i = nn_thread_index(); i < width; i += nn_thread_stride())
    {
        double gg = 0.0, gb = 0.0;
        for (NnIndex row = 0; row < rows; ++row)
        {
            const NnIndex at = row * width + i;
            gg += double(g[at]) * normalized[at];
            gb += g[at];
        }
        if (gamma_grad)
            gamma_grad[i] = float(gg);
        if (beta_grad)
            beta_grad[i] = float(gb);
    }
}

struct NnConvGeometry
{
    NnIndex channels, height, width, kh, kw, oh, ow, stride, padding, dilation;
};

extern "C" __global__ void nn_im2col_f32(const float *image, float *cols, NnConvGeometry c)
{
    const NnIndex positions = c.oh * c.ow, n = c.channels * c.kh * c.kw * positions;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const NnIndex row = i / positions, y = i / c.ow % c.oh, x = i % c.ow;
        const NnIndex ky = row / c.kw % c.kh, kx = row % c.kw, ch = row / (c.kh * c.kw);
        const NnIndex iy = y * c.stride + ky * c.dilation - c.padding;
        const NnIndex ix = x * c.stride + kx * c.dilation - c.padding;
        cols[i] = iy < c.height && ix < c.width ? image[(ch * c.height + iy) * c.width + ix] : 0.0f;
    }
}

extern "C" __global__ void nn_col2im_f32(const float *cols, float *image, NnConvGeometry c)
{
    const NnIndex positions = c.oh * c.ow, n = c.channels * c.height * c.width;
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const NnIndex ch = i / (c.height * c.width), iy = i / c.width % c.height, ix = i % c.width;
        float sum = 0.0f;
        for (NnIndex ky = 0; ky < c.kh; ++ky)
            for (NnIndex kx = 0; kx < c.kw; ++kx)
            {
                const NnIndex y = iy + c.padding - ky * c.dilation, x = ix + c.padding - kx * c.dilation;
                if (y / c.stride < c.oh && x / c.stride < c.ow && y % c.stride == 0 && x % c.stride == 0)
                    sum += cols[((ch * c.kh + ky) * c.kw + kx) * positions + y / c.stride * c.ow + x / c.stride];
            }
        image[i] = sum;
    }
}

struct NnPoolWindow
{
    NnIndex top, bottom, left, right;
};

__device__ NnPoolWindow nn_pool_bounds(NnIndex y, NnIndex x, NnConvGeometry c)
{
    const NnIndex row = y * c.stride, col = x * c.stride;
    return {nn_max(row, c.padding) - c.padding, nn_min(nn_max(row + c.kh, c.padding) - c.padding, c.height),
            nn_max(col, c.padding) - c.padding, nn_min(nn_max(col + c.kw, c.padding) - c.padding, c.width)};
}

extern "C" __global__ void nn_pool_f32(const float *x, float *out, NnIndex *indices, NnIndex n, NnConvGeometry c, bool average)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const NnIndex plane = i / (c.oh * c.ow);
        const auto window = nn_pool_bounds(i / c.ow % c.oh, i % c.ow, c);
        double total = 0.0;
        NnIndex count = 0, best_at = ~NnIndex{0};
        float best = -__int_as_float(0x7f800000);
        for (NnIndex y = window.top; y < window.bottom; ++y)
            for (NnIndex z = window.left; z < window.right; ++z)
            {
                const NnIndex at = (plane * c.height + y) * c.width + z;
                const float value = x[at];
                total += value;
                ++count;
                if (value > best || (best_at == ~NnIndex{0} && value == best))
                    best = value, best_at = at;
            }
        out[i] = average ? float(total / double(nn_max(count, NnIndex{1}))) : best;
        if (indices)
            indices[i] = best_at;
    }
}

extern "C" __global__ void nn_pool_backward_f32(const float *g, const NnIndex *indices, float *dx, NnIndex n,
                                               NnConvGeometry c, bool average)
{
    for (NnIndex i = nn_thread_index(); i < n; i += nn_thread_stride())
    {
        const NnIndex plane = i / (c.height * c.width), iy = i / c.width % c.height, ix = i % c.width;
        const NnIndex y = iy + c.padding, x = ix + c.padding;
        const NnIndex min_y = y >= c.kh ? (y - c.kh) / c.stride + 1 : 0;
        const NnIndex min_x = x >= c.kw ? (x - c.kw) / c.stride + 1 : 0;
        const NnIndex max_y = nn_min(y / c.stride + 1, c.oh);
        const NnIndex max_x = nn_min(x / c.stride + 1, c.ow);
        float sum = 0.0f;
        for (NnIndex oy = min_y; oy < max_y; ++oy)
            for (NnIndex ox = min_x; ox < max_x; ++ox)
            {
                const NnIndex at = (plane * c.oh + oy) * c.ow + ox;
                if (average)
                {
                    const auto window = nn_pool_bounds(oy, ox, c);
                    sum += g[at] / float((window.bottom - window.top) * (window.right - window.left));
                }
                else if (indices[at] == i)
                    sum += g[at];
            }
        dx[i] = sum;
    }
}

#include "common.cuh"

struct NnMatrix
{
    const float *data;
    long long row_stride, col_stride;

    __device__ __forceinline__ const float *at(NnIndex row, NnIndex col) const
    {
        return data + static_cast<long long>(row) * row_stride + static_cast<long long>(col) * col_stride;
    }
};
static_assert(sizeof(NnMatrix) == 24, "matrix ABI");

__device__ __forceinline__ float4 nn_load4(NnMatrix mat, NnIndex row, NnIndex col, NnIndex rows, NnIndex cols)
{
    if (row >= rows || col >= cols)
        return {0, 0, 0, 0};
    const float *ptr = mat.at(row, col);
    if (mat.col_stride == 1 && cols - col >= 4 && reinterpret_cast<NnIndex>(ptr) % 16 == 0)
        return *reinterpret_cast<const float4 *>(ptr);
    return {ptr[0], col + 1 < cols ? ptr[mat.col_stride] : 0.0f,
            col + 2 < cols ? ptr[2 * mat.col_stride] : 0.0f, col + 3 < cols ? ptr[3 * mat.col_stride] : 0.0f};
}

template <unsigned Tile>
__device__ __forceinline__ void nn_store_tiles(float (&sa)[8][Tile], float (&sb)[8][Tile],
                                               const float4 (&a)[Tile / 128 + 1], const float4 (&b)[Tile / 128 + 1])
{
    for (unsigned i = threadIdx.x, slot = 0; i < Tile * 2; i += 256, ++slot)
    {
        const unsigned row = i / 2, k = (i % 2) * 4;
        sa[k][row] = a[slot].x;
        sa[k + 1][row] = a[slot].y;
        sa[k + 2][row] = a[slot].z;
        sa[k + 3][row] = a[slot].w;
    }
    for (unsigned i = threadIdx.x, slot = 0; i < Tile * 2; i += 256, ++slot)
    {
        const unsigned k = i / (Tile / 4), col = (i % (Tile / 4)) * 4;
        sb[k][col] = b[slot].x;
        sb[k][col + 1] = b[slot].y;
        sb[k][col + 2] = b[slot].z;
        sb[k][col + 3] = b[slot].w;
    }
}

template <unsigned Tile>
__device__ __forceinline__ void nn_load_tiles(float4 (&a)[Tile / 128 + 1], float4 (&b)[Tile / 128 + 1],
                                              NnMatrix av, NnMatrix bv, NnIndex row, NnIndex col, NnIndex kk,
                                              NnIndex m, NnIndex n, NnIndex k)
{
    for (unsigned i = threadIdx.x, slot = 0; i < Tile * 2; i += 256, ++slot)
        a[slot] = nn_load4(av, row + i / 2, kk + (i % 2) * 4, m, k);
    for (unsigned i = threadIdx.x, slot = 0; i < Tile * 2; i += 256, ++slot)
        b[slot] = nn_load4(bv, kk + i / (Tile / 4), col + (i % (Tile / 4)) * 4, k, n);
}

template <unsigned Tile>
__device__ void nn_gemm(NnIndex batches, NnIndex m, NnIndex n, NnIndex k,
                        NnMatrix a, long long stride_a, NnMatrix b, long long stride_b,
                        float *c, NnIndex ldc, long long stride_c, float beta)
{
    __shared__ float sa[2][8][Tile];
    __shared__ float sb[2][8][Tile];
    constexpr unsigned items = Tile / 16;
    const unsigned tr = threadIdx.x / 16, tc = threadIdx.x % 16;
    for (NnIndex batch = blockIdx.z; batch < batches; batch += gridDim.z)
        for (NnIndex row = NnIndex(blockIdx.y) * Tile; row < m; row += NnIndex(gridDim.y) * Tile)
            for (NnIndex col = NnIndex(blockIdx.x) * Tile; col < n; col += NnIndex(gridDim.x) * Tile)
            {
                float result[items][items] = {};
                if (k != 0)
                {
                    const NnMatrix av{a.data + static_cast<long long>(batch) * stride_a, a.row_stride, a.col_stride};
                    const NnMatrix bv{b.data + static_cast<long long>(batch) * stride_b, b.row_stride, b.col_stride};
                    float4 ap[Tile / 128 + 1], bp[Tile / 128 + 1];
                    nn_load_tiles<Tile>(ap, bp, av, bv, row, col, 0, m, n, k);
                    nn_store_tiles<Tile>(sa[0], sb[0], ap, bp);
                    __syncthreads();
                    unsigned buffer = 0;
                    for (NnIndex kk = 0; kk < k; kk += 8)
                    {
                        const bool next = kk + 8 < k;
                        if (next)
                            nn_load_tiles<Tile>(ap, bp, av, bv, row, col, kk + 8, m, n, k);
                        #pragma unroll
                        for (unsigned t = 0; t < 8; ++t)
                        {
                            float ar[items], br[items];
                            #pragma unroll
                            for (unsigned i = 0; i < items; ++i)
                            {
                                ar[i] = sa[buffer][t][tr + 16 * i];
                                br[i] = sb[buffer][t][tc + 16 * i];
                            }
                            #pragma unroll
                            for (unsigned i = 0; i < items; ++i)
                                #pragma unroll
                                for (unsigned j = 0; j < items; ++j)
                                    result[i][j] = fmaf(ar[i], br[j], result[i][j]);
                        }
                        buffer ^= 1;
                        if (next)
                            nn_store_tiles<Tile>(sa[buffer], sb[buffer], ap, bp);
                        __syncthreads();
                    }
                }
                float *output = c + static_cast<long long>(batch) * stride_c;
                #pragma unroll
                for (unsigned i = 0; i < items; ++i)
                {
                    const NnIndex r = row + tr + 16 * i;
                    if (r < m)
                        #pragma unroll
                        for (unsigned j = 0; j < items; ++j)
                        {
                            const NnIndex s = col + tc + 16 * j;
                            if (s < n)
                            {
                                float &value = output[r * ldc + s];
                                value = beta == 0.0f ? result[i][j] : fmaf(beta, value, result[i][j]);
                            }
                        }
                }
            }
}

extern "C" __global__ __launch_bounds__(256) void nn_gemm_128_f32(NnIndex batch, NnIndex m, NnIndex n, NnIndex k,
                                                                 NnMatrix a, long long stride_a, NnMatrix b, long long stride_b,
                                                                 float *c, NnIndex ldc, long long stride_c, float beta)
{
    nn_gemm<128>(batch, m, n, k, a, stride_a, b, stride_b, c, ldc, stride_c, beta);
}

extern "C" __global__ __launch_bounds__(256) void nn_gemm_64_f32(NnIndex batch, NnIndex m, NnIndex n, NnIndex k,
                                                                NnMatrix a, long long stride_a, NnMatrix b, long long stride_b,
                                                                float *c, NnIndex ldc, long long stride_c, float beta)
{
    nn_gemm<64>(batch, m, n, k, a, stride_a, b, stride_b, c, ldc, stride_c, beta);
}

template <unsigned Tile>
__device__ __forceinline__ unsigned nn_register_layout(unsigned i)
{
    return (i / 64) * 64 + (i % 16) * 4 + (i % 64) / 16;
}

template <unsigned Tile>
__device__ __forceinline__ void nn_store_packed(float (&a)[8][Tile], float (&b)[8][Tile], float4 av, float4 bv)
{
    const unsigned t = threadIdx.x;
    if (t < Tile * 2)
    {
        const unsigned row = nn_register_layout<Tile>(t / 2), kk = (t % 2) * 4;
        a[kk][row] = av.x;
        a[kk + 1][row] = av.y;
        a[kk + 2][row] = av.z;
        a[kk + 3][row] = av.w;
        const unsigned k = t / (Tile / 4), col = (t % (Tile / 4)) * 4;
        b[k][nn_register_layout<Tile>(col)] = bv.x;
        b[k][nn_register_layout<Tile>(col + 1)] = bv.y;
        b[k][nn_register_layout<Tile>(col + 2)] = bv.z;
        b[k][nn_register_layout<Tile>(col + 3)] = bv.w;
    }
}

template <unsigned Tile>
__device__ void nn_gemm_packed(NnIndex batches, NnIndex m, NnIndex n, NnIndex k,
                               NnMatrix a, long long stride_a, NnMatrix b, long long stride_b,
                               float *c, NnIndex ldc, long long stride_c, float beta)
{
    __shared__ __align__(16) float sa[2][8][Tile];
    __shared__ __align__(16) float sb[2][8][Tile];
    constexpr unsigned items = Tile / 16;
    const unsigned t = threadIdx.x, tr = t / 16, tc = t % 16;
    for (NnIndex batch = blockIdx.z; batch < batches; batch += gridDim.z)
        for (NnIndex row = NnIndex(blockIdx.y) * Tile; row < m; row += NnIndex(gridDim.y) * Tile)
            for (NnIndex col = NnIndex(blockIdx.x) * Tile; col < n; col += NnIndex(gridDim.x) * Tile)
            {
                const unsigned load_thread = t % (Tile * 2);
                const float *ap = a.data + static_cast<long long>(batch) * stride_a + (row + load_thread / 2) * a.row_stride + (load_thread % 2) * 4;
                const float *bp = b.data + static_cast<long long>(batch) * stride_b + (load_thread / (Tile / 4)) * b.row_stride + col + (load_thread % (Tile / 4)) * 4;
                float result[items][items] = {};
                float4 av{}, bv{};
                if (t < Tile * 2)
                {
                    av = *reinterpret_cast<const float4 *>(ap);
                    bv = *reinterpret_cast<const float4 *>(bp);
                }
                nn_store_packed<Tile>(sa[0], sb[0], av, bv);
                __syncthreads();
                unsigned buffer = 0;
                for (NnIndex kk = 0; kk < k; kk += 8)
                {
                    const bool next = kk + 8 < k;
                    if (t < Tile * 2 && next)
                    {
                        av = *reinterpret_cast<const float4 *>(ap + kk + 8);
                        bv = *reinterpret_cast<const float4 *>(bp + (kk + 8) * b.row_stride);
                    }
                    #pragma unroll
                    for (unsigned p = 0; p < 8; ++p)
                    {
                        float ar[items], br[items];
                        #pragma unroll
                        for (unsigned i = 0; i < items / 4; ++i)
                        {
                            const auto av4 = *reinterpret_cast<const float4 *>(&sa[buffer][p][tr * 4 + 64 * i]);
                            const auto bv4 = *reinterpret_cast<const float4 *>(&sb[buffer][p][tc * 4 + 64 * i]);
                            ar[4 * i] = av4.x;
                            ar[4 * i + 1] = av4.y;
                            ar[4 * i + 2] = av4.z;
                            ar[4 * i + 3] = av4.w;
                            br[4 * i] = bv4.x;
                            br[4 * i + 1] = bv4.y;
                            br[4 * i + 2] = bv4.z;
                            br[4 * i + 3] = bv4.w;
                        }
                        #pragma unroll
                        for (unsigned i = 0; i < items; ++i)
                            #pragma unroll
                            for (unsigned j = 0; j < items; ++j)
                                result[i][j] = fmaf(ar[i], br[j], result[i][j]);
                    }
                    buffer ^= 1;
                    if (next)
                        nn_store_packed<Tile>(sa[buffer], sb[buffer], av, bv);
                    __syncthreads();
                }
                float *output = c + static_cast<long long>(batch) * stride_c + (row + tr) * ldc + col + tc;
                #pragma unroll
                for (unsigned i = 0; i < items; ++i)
                    #pragma unroll
                    for (unsigned j = 0; j < items; ++j)
                    {
                        float &value = output[16 * i * ldc + 16 * j];
                        value = beta == 0.0f ? result[i][j] : fmaf(beta, value, result[i][j]);
                    }
            }
}

extern "C" __global__ __launch_bounds__(256, 2) void nn_gemm_packed_128_f32(NnIndex batch, NnIndex m, NnIndex n, NnIndex k,
                                                                           NnMatrix a, long long stride_a, NnMatrix b, long long stride_b,
                                                                           float *c, NnIndex ldc, long long stride_c, float beta)
{
    nn_gemm_packed<128>(batch, m, n, k, a, stride_a, b, stride_b, c, ldc, stride_c, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nn_gemm_packed_64_f32(NnIndex batch, NnIndex m, NnIndex n, NnIndex k,
                                                                          NnMatrix a, long long stride_a, NnMatrix b, long long stride_b,
                                                                          float *c, NnIndex ldc, long long stride_c, float beta)
{
    nn_gemm_packed<64>(batch, m, n, k, a, stride_a, b, stride_b, c, ldc, stride_c, beta);
}

extern "C" __global__ void nn_gemv_f32(NnIndex rows, NnIndex cols, const float *w, NnIndex ldw,
                                       const float *x, float *y, const float *bias, NnIndex bias_stride)
{
    const unsigned lane = threadIdx.x % 32;
    for (NnIndex row = nn_thread_index() / 32; row < rows; row += nn_thread_stride() / 32)
    {
        float sum = 0.0f;
        for (NnIndex col = lane; col < cols; col += 32)
            sum = fmaf(w[row * ldw + col], x[col], sum);
        sum = nn_warp_sum(sum);
        if (lane == 0)
            y[row] = bias ? sum + bias[row * bias_stride] : sum;
    }
}

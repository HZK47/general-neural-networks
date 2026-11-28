extern "C" __global__ void nn_fill_f32(float *y, float value, long long n)
{
    const long long step = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long i = static_cast<long long>(blockDim.x) * blockIdx.x + threadIdx.x; i < n; i += step)
        y[i] = value;
}

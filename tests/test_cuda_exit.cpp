#include "cuda_test_util.hpp"

namespace
{
    nn::cuda::Buffer global_buffer;
    nn::Tensor global_tensor;

    nn::cuda::Buffer &static_buffer()
    {
        static nn::cuda::Buffer local(1024);
        return local;
    }
}

int main()
{
    if (!cudatest::gpu_ready()) return cudatest::skip_or_fail("test_cuda_exit");
    global_buffer = nn::cuda::Buffer(1024);
    global_buffer.upload(cudatest::random(1024, 1));
    static_buffer().upload(cudatest::random(1024, 2));
    global_tensor = nn::Tensor::ones({32, 32}, nn::cuda::device());
    std::thread worker([] {
        auto &s = nn::cuda::Stream::current();
        nn::cuda::Buffer buffer(1024, s);
        buffer.upload(cudatest::random(1024, 3), s);
    });
    worker.join();
    return 0;
}

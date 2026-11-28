#include "cuda_test_util.hpp"

bool cuda_available_in_second_tu();

int main()
{
    if (!cudatest::gpu_ready()) return cudatest::skip_or_fail("test_cuda_multi_tu");
    return test::run({{"CUDA discovery across translation units", [] { CHECK(cuda_available_in_second_tu()); }}});
}

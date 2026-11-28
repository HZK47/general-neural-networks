#include "../nn_cuda.hpp"

bool cuda_available_in_second_tu() { return nn::cuda::available(); }

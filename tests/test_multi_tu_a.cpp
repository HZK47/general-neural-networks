// Multi-translation-unit check, part A: nn.hpp is included in two .cpp files that are
// linked together. Any non-inline definition in the header would fail to link.
#include "../nn.hpp"

float run_in_second_unit(); // defined in test_multi_tu_b.cpp

int main()
{
    nn::NeuralNetwork network({2u, 3u, 1u}, nn::activation_id::relu);
    const float here = network.forward({0.0f, 0.0f})[0];
    const float there = run_in_second_unit();
    const bool ok = here == 0.0f && there == 0.0f;
    std::printf("%s multi-translation-unit build\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Multi-translation-unit check, part B (see test_multi_tu_a.cpp).
#include "../nn.hpp"

float run_in_second_unit()
{
    nn::NeuralNetwork network({2u, 4u, 1u}, nn::activation_id::tanh);
    nn::Workspace workspace;
    std::vector<float> in{0.0f, 0.0f}, out(1);
    network.forward(in, out, workspace);
    return out[0];
}

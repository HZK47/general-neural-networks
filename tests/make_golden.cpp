// Generates NNMODEL v1 golden files and their expected outputs with the frozen
// baseline header. Run once; test_compat.cpp checks the current library against them.
#include "reference/network_v1.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>

namespace
{
    nn::NetworkConfig attribute_config()
    {
        namespace ids = nn::attribute_id;
        using nn::AttributePhase;
        nn::InitializationOptions init;
        init.seed = 7;
        auto config = nn::NeuralNetwork({3u, 4u, 3u}, nn::activation_id::tanh, init).get_network();
        auto &hidden = config.layers[1];
        hidden.neurons[0].special_attributes = {{true, ids::clamp_neuron, {-0.5f, 0.5f}},
                                                {true, ids::scale_neuron, {1.5f}, AttributePhase::after_activation}};
        hidden.neurons[1].special_attributes = {{true, ids::scale_input, {2, -2.0f}}};
        hidden.neurons[2].special_attributes = {{true, ids::ignore_inputs, {0}, AttributePhase::before_sum, nn::NeuronSum::unweighted}};
        hidden.neurons[3].activation.index = nn::activation_id::gelu;
        hidden.special_attributes = {{true, ids::scale_layer, {0.5f}},
                                     {true, ids::center_layer, {}, AttributePhase::after_activation}};
        auto &out = config.layers[2];
        out.activation = nn::ActivationConfig{};
        out.activation->index = nn::activation_id::softmax;
        for (auto &n : out.neurons)
            n.activation.index = nn::activation_id::linear;
        out.special_attributes = {{true, ids::normalize_layer_l2, {0.1f}}};
        config.outputs_normalization = 1;
        return config;
    }

    void emit(const char *name, const nn::NeuralNetwork &network, std::ofstream &expected)
    {
        std::ofstream file(std::string("data/") + name + ".nnmodel", std::ios::binary);
        network.save(file);
        const auto config = network.get_network();
        std::vector<std::vector<float>> inputs;
        for (int s = 0; s < 3; ++s)
        {
            std::vector<float> in(config.n_inputs);
            for (std::size_t i = 0; i < in.size(); ++i)
                in[i] = 0.37f * static_cast<float>(i + 1) - 0.5f * static_cast<float>(s) + 0.1f;
            inputs.push_back(in);
        }
        expected << name << ' ' << inputs.size() << '\n';
        std::vector<nn::TrainingSample> batch;
        for (const auto &in : inputs)
        {
            const auto out = network.forward(in);
            expected << in.size();
            for (float v : in)
                expected << ' ' << v;
            expected << ' ' << out.size();
            for (float v : out)
                expected << ' ' << v;
            expected << '\n';
            batch.push_back({in, std::vector<float>(out.size(), 0.25f)});
        }
        const auto gradient = network.differentiate(batch);
        expected << gradient.loss << ' ' << gradient.parameters.size();
        for (double g : gradient.parameters)
            expected << ' ' << g;
        expected << '\n';
    }
}

int main()
{
    std::ofstream expected("data/golden_v1.txt");
    expected << std::setprecision(9);
    nn::InitializationOptions init;
    init.seed = 1234;
    for (unsigned id = 0; id <= nn::activation_id::log_softmax; ++id)
    {
        std::vector<nn::ActivationConfig> acts(2);
        acts[0].index = id == nn::activation_id::softmax || id == nn::activation_id::log_softmax ? nn::activation_id::tanh : id;
        acts[1].index = id;
        if (id == nn::activation_id::sigmoid)
            acts[0].extra_parameters = acts[1].extra_parameters = {1.3f, 0.1f};
        if (id == nn::activation_id::leaky_relu || id == nn::activation_id::elu || id == nn::activation_id::swish || id == nn::activation_id::softplus)
            acts[0].extra_parameters = acts[1].extra_parameters = {0.3f};
        emit(("act" + std::to_string(id)).c_str(), nn::NeuralNetwork({5u, 6u, 4u}, acts, init), expected);
    }
    emit("game_9_16_16_9", nn::NeuralNetwork({9u, 16u, 16u, 9u}, nn::activation_id::relu, init), expected);
    emit("attributes", nn::NeuralNetwork(attribute_config()), expected);
    std::cout << "golden files written\n";
}

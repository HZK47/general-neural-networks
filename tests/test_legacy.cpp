#include "../nn.hpp"

#include <any>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace
{
    void check(bool condition, const char *message)
    {
        if (!condition)
            throw std::runtime_error(message);
    }

    void expect_output(const std::vector<float> &actual, std::initializer_list<float> expected)
    {
        check(actual.size() == expected.size(), "Unexpected output size");
        std::size_t i = 0;
        for (float value : expected)
        {
            if (!(std::abs(actual[i] - value) <= 1e-5f))
            {
                std::cerr << "Output[" << i << "] expected " << value << ", got " << actual[i] << '\n';
                throw std::runtime_error("Unexpected output value");
            }
            ++i;
        }
    }

    template <typename Exception = std::invalid_argument, typename Test>
    void expect_exception(Test test)
    {
        try
        {
            test();
        }
        catch (const Exception &)
        {
            return;
        }
        throw std::runtime_error("Expected an exception");
    }

    nn::NetworkConfig two_input_config(std::initializer_list<nn::Neuron> neurons)
    {
        nn::NetworkConfig config;
        config.inputs_normalization = config.outputs_normalization = 0;
        config.n_inputs = 2;
        config.n_outputs = static_cast<unsigned int>(neurons.size());
        config.layers.resize(2);
        config.layers[0].neuron_count = config.n_inputs;
        config.layers[1].neuron_count = config.n_outputs;
        config.layers[1].neurons = neurons;
        return config;
    }

    void test_full_config()
    {
        nn::Neuron weighted;
        weighted.weights = {2.0f, -1.0f};
        weighted.bias = 0.5f;
        nn::Neuron unweighted;
        unweighted.has_weights = false;
        unweighted.has_bias = false;
        unweighted.bias = 10.0f;
        auto config = two_input_config({weighted, unweighted});

        nn::NeuralNetwork direct(config);
        nn::NeuralNetwork numbered(std::vector<std::any>{config}, 0u);
        expect_output(direct.foward({3.0f, 4.0f}), {2.5f, 7.0f});
        expect_output(numbered.foward({3.0f, 4.0f}), {2.5f, 7.0f});
        check(direct.get_network().n_outputs == 2, "Full config lost its output count");

        config.layers[1].has_weights = false;
        config.layers[1].has_bias = false;
        nn::NeuralNetwork unweighted_layer(config);
        expect_output(unweighted_layer.foward({3.0f, 4.0f}), {7.0f, 7.0f});
    }

    void check_generated_structure(const nn::NeuralNetwork &network, const std::vector<unsigned int> &widths)
    {
        const auto config = network.get_network();
        check(config.n_inputs == widths.front() && config.n_outputs == widths.back(), "Wrong input or output count");
        check(config.layers.size() == widths.size(), "Wrong number of layers");
        check(config.layers.front().neuron_count == widths.front(), "Wrong input layer width");
        for (std::size_t i = 1; i < widths.size(); ++i)
        {
            const auto &layer = config.layers[i];
            check(layer.neuron_count == widths[i] && layer.neurons.size() == widths[i], "Wrong generated layer width");
            for (const auto &neuron : layer.neurons)
            {
                check(neuron.weights.size() == widths[i - 1], "Wrong number of incoming weights");
                check(neuron.bias == 0.0f, "Generated bias should start at zero");
                for (float weight : neuron.weights)
                    check(weight >= -1.0f && weight <= 1.0f, "Generated weight outside [-1, 1]");
            }
        }
    }

    void test_shared_activation()
    {
        const std::vector<unsigned int> widths{2u, 3u};
        nn::NeuralNetwork from_vector(widths, 2u);
        nn::NeuralNetwork from_list({2u, 3u}, 2u);
        nn::NeuralNetwork numbered(std::vector<std::any>{widths, 2u}, 1u);
        for (auto *network : {&from_vector, &from_list, &numbered})
        {
            check_generated_structure(*network, widths);
            // Zero input gives a zero sum regardless of the generated weights.
            expect_output(network->foward({0.0f, 0.0f}), {0.5f, 0.5f, 0.5f});
        }
    }

    void test_per_layer_activations()
    {
        const std::vector<unsigned int> widths{2u, 4u, 3u};
        unsigned int activation_calls = 0;
        nn::ActivationConfig hidden;
        hidden.is_native = false;
        hidden.extra_parameters = {0.0f};
        hidden.external_function = nn::ExternalActivationFunction(
            [&activation_calls](float, std::vector<float> parameters)
            {
                ++activation_calls;
                return parameters.at(0);
            });
        nn::ActivationConfig output;
        output.index = 3; // Softmax uses the entire layer.
        const std::vector<nn::ActivationConfig> activations{hidden, output};

        nn::NeuralNetwork direct(widths, activations);
        nn::NeuralNetwork numbered(std::vector<std::any>{widths, activations}, 2u);
        for (auto *network : {&direct, &numbered})
        {
            check_generated_structure(*network, widths);
            activation_calls = 0;
            expect_output(network->foward({4.0f, -2.0f}), {1.0f / 3, 1.0f / 3, 1.0f / 3});
            check(activation_calls == widths[1], "Hidden activation should run once per hidden neuron");
        }
    }

    void test_repeated_hidden_layers()
    {
        const std::vector<unsigned int> widths{2u, 4u, 4u, 3u};
        nn::NeuralNetwork direct(2u, 2u, 4u, 3u, 0u);
        nn::NeuralNetwork numbered(std::vector<std::any>{2u, 2u, 4u, 3u, 0u}, 3u);
        for (auto *network : {&direct, &numbered})
        {
            check_generated_structure(*network, widths);
            expect_output(network->foward({0.0f, 0.0f}), {0.0f, 0.0f, 0.0f});
        }

        nn::NeuralNetwork no_hidden(2u, 0u, 0u, 3u, 0u);
        check_generated_structure(no_hidden, {2u, 3u});
    }

    void test_activations_and_normalization()
    {
        nn::Neuron first;
        first.weights = {1.0f, 0.0f};
        first.activation.index = 1; // ReLU
        nn::Neuron second = first;
        second.weights = {0.0f, 1.0f};
        auto config = two_input_config({first, second});
        nn::NeuralNetwork relu(config);
        expect_output(relu.foward({-4.0f, 3.0f}), {0.0f, 3.0f});

        nn::ActivationConfig external;
        external.is_native = false;
        external.extra_parameters = {2.0f};
        external.external_function = nn::ExternalLayerActivationFunction(
            [](std::vector<float> values, std::vector<float> parameters)
            {
                values[0] += parameters.at(0);
                return values;
            });
        config.layers[1].activation = external;
        config.inputs_normalization = 1;
        nn::NeuralNetwork normalized_inputs(config);
        expect_output(normalized_inputs.foward({4.0f, 8.0f}), {2.0f, 1.0f});

        config.outputs_normalization = 1;
        nn::NeuralNetwork normalized_outputs(config);
        expect_output(normalized_outputs.foward({4.0f, 8.0f}), {1.0f, 0.0f});
        std::vector<float> constant{5.0f, 5.0f};
        nn::minmax(&constant, {});
        expect_output(constant, {0.0f, 0.0f});
        expect_output(nn::softmax({1000.0f, 1000.0f}), {0.5f, 0.5f});
    }

    void test_special_attributes()
    {
        using nn::AttributePhase;
        using nn::NeuronSum;
        nn::Neuron masked;
        masked.weights = {2.0f, 1.0f};
        masked.has_weights = false;
        masked.activation.index = 1;
        masked.special_attributes = {
            {true, 0, {1}, AttributePhase::before_sum, NeuronSum::weighted},
            {true, 1, {-5.0f}, AttributePhase::after_sum},
            {true, 1, {2.0f}, AttributePhase::after_activation},
        };
        nn::Neuron unweighted = masked;
        unweighted.has_weights = true;
        unweighted.activation.index = 0;
        unweighted.special_attributes = {{true, 1, {0}, AttributePhase::before_sum, NeuronSum::unweighted}};
        nn::Neuron skipped;
        skipped.bias = 3.0f;
        skipped.special_attributes = {{true, 1, {1}, AttributePhase::before_sum, NeuronSum::skip}};

        auto config = two_input_config({masked, unweighted, skipped});
        config.layers[1].special_attributes = {
            {true, 2, {2.0f}, AttributePhase::before_sum},
            {true, 2, {0.5f}, AttributePhase::after_activation},
        };
        nn::NeuralNetwork network(config);
        // Scale inputs to [4, 8]. Before scaling the outputs, the three sums are 5, 12, and 4.
        expect_output(network.foward({2.0f, 4.0f}), {2.5f, 6.0f, 2.0f});
        // Here ReLU clips the negative sum before the final offset is applied.
        expect_output(network.foward({1.0f, 4.0f}), {1.0f, 5.0f, 2.0f});
    }

    void test_invalid_arguments()
    {
        expect_exception([]
                                { nn::NeuralNetwork({2u, 0u}, 0u); });
        expect_exception([]
                                { nn::NeuralNetwork({2u, 3u}, 99u); });
        expect_exception([]
                                { nn::NeuralNetwork({2u, 3u}, std::vector<nn::ActivationConfig>{}); });
        expect_exception([]
                                { nn::NeuralNetwork(std::vector<std::any>{2u, 0u}, 1u); });
        expect_exception([]
                                { nn::NeuralNetwork(std::vector<std::any>{}, 99u); });

        nn::Neuron neuron;
        neuron.weights = {1.0f};
        auto config = two_input_config({neuron});
        expect_exception([&]
                                { nn::NeuralNetwork bad_weights(config); });

        config.layers[1].neurons[0].weights = {1.0f, 0.0f};
        nn::NeuralNetwork valid(config);
        expect_exception([&] { valid.forward({1.0f}); });
        config.n_inputs = 3;
        expect_exception([&] { nn::NeuralNetwork mismatched_count(config); });
        config.n_inputs = 0;
        config.layers[1].neuron_count = 0;
        nn::NeuralNetwork inferred(config);
        check(inferred.get_network().n_inputs == 2 && inferred.get_network().n_outputs == 1, "Counts were not inferred");

        nn::ActivationConfig bad_layer_activation;
        bad_layer_activation.index = 1;
        config.layers[1].activation = bad_layer_activation;
        expect_exception([&] { nn::NeuralNetwork wrong_slot(config); });
        bad_layer_activation.is_native = false;
        bad_layer_activation.external_function = nn::ExternalLayerActivationFunction(
            [](std::vector<float>, std::vector<float>)
            { return std::vector<float>{}; });
        config.layers[1].activation = bad_layer_activation;
        nn::NeuralNetwork bad_output_size(config);
        expect_exception([&]
                                { bad_output_size.foward({1.0f, 2.0f}); });

        config.layers[1].activation.reset();
        config.layers[1].neurons[0].special_attributes = {
            {true, 1, {0}, nn::AttributePhase::before_sum, nn::NeuronSum::weighted},
            {true, 1, {0}, nn::AttributePhase::before_sum, nn::NeuronSum::skip},
        };
        expect_exception([&]
                                { nn::NeuralNetwork conflicting_sum_modes(config); });
    }
    void test_initialization()
    {
        nn::InitializationOptions init;
        init.seed = 42;
        init.weight_limits = {-0.25f, 0.25f};
        init.bias = 0.5f;
        const std::vector<unsigned int> widths{2, 3};
        const auto first = nn::NeuralNetwork(widths, 0, init).get_network();
        const auto second = nn::NeuralNetwork(widths, 0, init).get_network();
        for (std::size_t i = 0; i < first.layers.back().neurons.size(); ++i)
        {
            const auto &neuron = first.layers.back().neurons[i];
            check(neuron.weights == second.layers.back().neurons[i].weights, "Seed did not reproduce weights");
            check(neuron.bias == 0.5f, "Initial bias was ignored");
            for (float weight : neuron.weights)
                check(std::abs(weight) <= 0.25f, "Custom weight limits were ignored");
        }

        init.weight_initializer = [](std::mt19937 &, unsigned int fan_in, unsigned int fan_out)
        { return static_cast<float>(fan_in) / fan_out; };
        nn::NeuralNetwork custom(widths, 0, init);
        expect_output(custom.forward({3.0f, 6.0f}), {6.5f, 6.5f, 6.5f});
    }

    void test_training()
    {
        // Fit y = 2*x0 - x1 + 0.5 starting from zero weights.
        nn::Neuron neuron;
        neuron.weights = {0.0f, 0.0f};
        nn::NeuralNetwork network(two_input_config({neuron}));
        const std::vector<nn::TrainingSample> batch{
            {{0, 0}, {0.5f}}, {{1, 0}, {2.5f}}, {{0, 1}, {-0.5f}}, {{1, 1}, {1.5f}},
        };
        const auto initial = network.differentiate(batch);
        check(initial.parameters == std::vector<double>{-2.0, -0.5, -2.0}, "Wrong mean batch gradient");

        nn::TrainingOptions options;
        options.learning_rate = 0.4;
        for (int epoch = 0; epoch < 300; ++epoch)
            network.train_batch(batch, options);
        const auto final = network.differentiate(batch);
        check(final.loss < 1e-10, "Regression failed to converge");
        expect_output(network.forward({2.0f, 3.0f}), {1.5f});
        std::cout << "  Regression MSE " << initial.loss << " -> " << final.loss << '\n';
    }

    void test_training_callbacks()
    {
        nn::Neuron neuron;
        neuron.weights = {0.0f, 0.0f};
        nn::NeuralNetwork network(two_input_config({neuron}));
        const std::vector<nn::TrainingSample> batch{{{1, 2}, {1}}};
        nn::TrainingOptions options;
        options.learning_rate = 0.1;
        options.loss = [](const auto &prediction, const auto &target)
        {
            const double error = static_cast<double>(prediction[0]) - target[0];
            return nn::LossResult{std::abs(error), {error < 0.0 ? -1.0 : 1.0}};
        };
        bool optimizer_called = false;
        options.optimizer = [&](auto &parameters, const auto &gradient, double rate)
        {
            optimizer_called = true;
            check(gradient == std::vector<double>{-1.0, -2.0, -1.0}, "Custom loss gradient was ignored");
            nn::stochastic_gradient_descent(parameters, gradient, rate * 0.5);
        };
        check(network.train_batch(batch, options) == 1.0 && optimizer_called, "Training callbacks did not run");
        expect_output(network.forward({1, 2}), {0.3f});

        options.optimizer = [](auto &parameters, const auto &, double) { parameters.pop_back(); };
        expect_exception([&] { network.train_batch(batch, options); });
        expect_output(network.forward({1, 2}), {0.3f});
        expect_exception([&] { network.train_batch({}); });
        expect_exception([&] { network.train_batch({{{1, 2}, {}}}); });

        std::vector<float> parameters{1.0f, 2.0f};
        expect_exception<std::overflow_error>([&]
        {
            nn::stochastic_gradient_descent(parameters, {1.0, std::numeric_limits<double>::max()}, 2.0);
        });
        check(parameters == std::vector<float>{1.0f, 2.0f}, "Rejected SGD update changed parameter values");
    }

    void test_nonlinear_training()
    {
        nn::Neuron hidden;
        hidden.weights = {2.0f, 2.0f};
        hidden.bias = -1.0f;
        hidden.activation.index = 2;
        hidden.activation.extra_parameters = {1.0f, 0.0f};
        auto and_unit = hidden;
        and_unit.bias = -3.0f;
        auto config = two_input_config({hidden, and_unit});
        auto output = hidden;
        output.weights = {2.0f, -2.0f};
        output.bias = -0.5f;
        auto &last_layer = config.layers.emplace_back();
        last_layer.neurons.push_back(output);
        config.n_outputs = 1;

        nn::NeuralNetwork network(std::move(config));
        const std::vector<nn::TrainingSample> xor_table{
            {{0, 0}, {0}}, {{0, 1}, {1}}, {{1, 0}, {1}}, {{1, 1}, {0}},
        };
        const double initial = network.differentiate(xor_table).loss;
        nn::TrainingOptions options;
        options.learning_rate = 1.0;
        for (int epoch = 0; epoch < 1500; ++epoch)
            network.train_batch(xor_table, options);

        const double final = network.differentiate(xor_table).loss;
        check(final < 0.01 && final < initial / 10.0, "XOR loss did not converge");
        for (const auto &sample : xor_table)
            check(std::abs(network.forward(sample.inputs).front() - sample.targets.front()) < 0.1f,
                  "XOR prediction is off target");
        std::cout << "  XOR MSE " << initial << " -> " << final << '\n';
    }

    nn::NetworkConfig gradient_test_config()
    {
        nn::Neuron sigmoid;
        sigmoid.weights = {0.4f, -0.7f};
        sigmoid.bias = 0.1f;
        sigmoid.activation.index = 2;
        sigmoid.activation.extra_parameters = {1.2f, 0.2f};

        nn::Neuron square;
        square.weights = {0.3f, -0.4f};
        square.bias = 0.2f;
        square.activation.is_native = false;
        square.activation.external_name = "square";
        square.activation.external_function = nn::ExternalActivationFunction(
            [](float input, std::vector<float>) { return input * input; });
        square.activation.external_backward = nn::ScalarActivationBackward(
            [](float input, float, double upstream, const std::vector<float> &) { return 2.0 * input * upstream; });

        auto config = two_input_config({sigmoid, square});
        auto &hidden = config.layers.back();
        auto &swap = hidden.activation.emplace();
        swap.is_native = false;
        swap.external_name = "swap";
        swap.external_function = nn::ExternalLayerActivationFunction(
            [](std::vector<float> values, std::vector<float>)
            {
                std::swap(values[0], values[1]);
                return values;
            });
        swap.external_backward = nn::LayerActivationBackward(
            [](const std::vector<float> &, const std::vector<float> &, std::vector<double> &gradient, const std::vector<float> &)
            { std::swap(gradient[0], gradient[1]); });

        auto &out = config.layers.emplace_back();
        out.neuron_count = 3;
        out.neurons.resize(3);
        out.neurons[0].weights = {0.6f, -0.4f};
        out.neurons[0].bias = -0.4f;
        out.neurons[0].special_attributes = {{true, 0, {1}}};
        out.neurons[1].weights = {-0.2f, 0.5f};
        out.neurons[2].weights = {0.7f, 0.2f};
        out.neurons[2].bias = 0.5f;
        out.special_attributes = {{true, 2, {1.25}, nn::AttributePhase::before_sum},
                                  {true, 2, {0.75f}, nn::AttributePhase::after_activation}};
        out.activation.emplace().index = 3;
        config.outputs_normalization = 1;
        config.n_outputs = 3;
        return config;
    }

    void check_finite_difference_gradients(nn::NetworkConfig config, const std::vector<nn::TrainingSample> &batch)
    {
        nn::NeuralNetwork network(config);
        const auto analytical = network.differentiate(batch).parameters;
        const auto loss = [&]
        {
            nn::NeuralNetwork perturbed(config);
            double total = 0.0;
            for (const auto &sample : batch)
                total += nn::mean_squared_error(perturbed.forward(sample.inputs), sample.targets).loss;
            return total / static_cast<double>(batch.size());
        };
        std::size_t index = 0;
        const auto compare = [&](float &parameter)
        {
            const float original = parameter;
            parameter = original + 0.001f;
            const float high = parameter;
            const double upper = loss();
            parameter = original - 0.001f;
            const double lower = loss();
            const double numerical = (upper - lower) / (high - parameter);
            parameter = original;
            check(std::abs(analytical.at(index++) - numerical) < 0.0003, "Backpropagation disagrees with finite differences");
        };
        for (std::size_t i = 1; i < config.layers.size(); ++i)
        {
            for (auto &neuron : config.layers[i].neurons)
            {
                for (auto &weight : neuron.weights)
                    compare(weight);
                compare(neuron.bias);
            }
        }
        check(index == analytical.size(), "Unexpected gradient count");
    }

    void test_backpropagation()
    {
        auto config = gradient_test_config();
        const nn::TrainingSample sample{{0.8f, -0.3f}, {0.1f, 0.25f, 0.9f}};
        check_finite_difference_gradients(config, {sample});
        config.layers[1].neurons[1].activation.external_backward.reset();
        nn::NeuralNetwork inference_only(config);
        expect_exception([&] { inference_only.differentiate({sample}); });
    }

    void test_extended_activations()
    {
        namespace ids = nn::activation_id;
        expect_output({nn::leaky_relu(-2.0f), nn::leaky_relu(-2.0f, {0.25f})}, {-0.02f, -0.5f});
        expect_output({nn::tanh_activation(0.0f), nn::gelu(0.0f), nn::swish(0.0f)}, {0.0f, 0.0f, 0.0f});
        expect_output({nn::elu(-1.0f, {2.0f}), nn::softplus(0.0f)}, {2.0f * std::expm1(-1.0f), std::log(2.0f)});
        expect_output({nn::softplus(1000.0f), nn::softplus(-1000.0f)}, {1000.0f, 0.0f});
        const float max_float = std::numeric_limits<float>::max();
        check(nn::softplus(max_float, {0.35f}) == max_float, "Softplus overflowed on large positive input");
        const float log_third = -std::log(3.0f);
        expect_output(nn::log_softmax({10000.0f, 10000.0f, 10000.0f}), {log_third, log_third, log_third});
        expect_output(nn::log_softmax({1000.0f}), {0.0f});

        const unsigned int scalar_ids[]{ids::leaky_relu, ids::tanh, ids::elu, ids::gelu, ids::swish, ids::softplus};
        for (const auto id : scalar_ids)
        {
            nn::Neuron neuron;
            neuron.weights = {0.5f, -0.3f};
            neuron.bias = 0.1f;
            neuron.activation.index = id;
            if (id == ids::leaky_relu || id == ids::elu || id == ids::swish || id == ids::softplus)
                neuron.activation.extra_parameters = {0.35f};
            check_finite_difference_gradients(two_input_config({neuron}),
                {{{0.8f, -0.3f}, {0.1f}}, {{-1.0f, 0.5f}, {-0.5f}}});
        }
        nn::NeuralNetwork log_probs({2u, 3u}, ids::log_softmax);
        expect_output(log_probs.forward({0.0f, 0.0f}), {log_third, log_third, log_third});
        expect_exception([] { nn::softplus(0.0f, {0.0f}); });
    }

    void test_extended_attributes()
    {
        namespace ids = nn::attribute_id;
        using nn::AttributePhase;

        nn::Neuron neuron;
        neuron.weights = {2.0f, 1.0f};
        neuron.bias = 0.25f;
        neuron.special_attributes = {
            {true, ids::clamp_neuron, {-0.2f, 0.2f}},
            {true, ids::scale_neuron, {2.0f}},
            {true, ids::scale_input, {0, -2.0f}},
            {true, ids::clamp_neuron, {0.0f, 2.0f}, AttributePhase::after_sum},
            {true, ids::scale_neuron, {0.5f}, AttributePhase::after_activation},
        };
        nn::Neuron zero;
        zero.weights = {0.0f, 0.0f};
        auto config = two_input_config({neuron, zero});
        config.layers[1].special_attributes = {
            {true, ids::offset_layer, {1.0f}},
            {true, ids::center_layer, {}},
            {true, ids::normalize_layer_l2, {1.0f}},
            {true, ids::clamp_layer, {-0.5f, 1.0f}},
            {true, ids::offset_layer, {0.25f}, AttributePhase::after_activation},
            {true, ids::clamp_layer, {-1.0f, 1.1f}, AttributePhase::after_activation},
        };
        nn::NeuralNetwork network(config);
        expect_output(network.forward({2.0f, 4.0f}), {1.1f, 0.25f});
        const auto saturated = network.differentiate({{{2.0f, 4.0f}, {0.0f, 0.25f}}}).parameters;
        check(saturated == std::vector<double>(6, 0.0), "Saturated clamps should block gradients");
        config.layers[1].neurons[0].special_attributes[2].parameters[0] = 2;
        expect_exception([&] { nn::NeuralNetwork invalid_input_index(config); });
        config.layers[1].neurons[0].special_attributes[2].parameters[0] = 0;
        config.layers[1].neurons[0].special_attributes[2].phase = AttributePhase::after_sum;
        expect_exception([&] { nn::NeuralNetwork invalid_phase(config); });
        config.layers[1].neurons[0].special_attributes[2].phase = AttributePhase::before_sum;
        config.layers[1].special_attributes[2].parameters = {0.0f};
        expect_exception([&] { nn::NeuralNetwork invalid_epsilon(config); });
    }

    void test_extended_behavior_gradients()
    {
        namespace ids = nn::attribute_id;
        using nn::AttributePhase;
        auto config = gradient_test_config();
        auto &hidden = config.layers[1];
        hidden.activation.reset();
        hidden.neurons[0].activation = {};
        hidden.neurons[0].activation.index = nn::activation_id::gelu;
        hidden.neurons[0].special_attributes = {
            {true, ids::clamp_neuron, {-0.2f, 0.2f}},
            {true, ids::scale_neuron, {1.5f}},
            {true, ids::scale_input, {0, -0.5f}},
            {true, ids::clamp_neuron, {-0.4f, 0.4f}, AttributePhase::after_sum},
            {true, ids::clamp_neuron, {-0.5f, 0.5f}, AttributePhase::after_activation},
            {true, ids::scale_neuron, {0.75f}, AttributePhase::after_activation},
        };
        hidden.neurons[1].activation = {};
        hidden.neurons[1].activation.index = nn::activation_id::softplus;
        hidden.neurons[1].activation.extra_parameters = {0.9f};
        hidden.neurons[1].special_attributes = {{true, ids::clamp_neuron, {-0.15f, 0.15f}}};
        hidden.special_attributes = {
            {true, ids::clamp_layer, {-1.0f, 1.0f}},
            {true, ids::center_layer, {}, AttributePhase::after_activation},
            {true, ids::normalize_layer_l2, {0.4f}, AttributePhase::after_activation},
            {true, ids::clamp_layer, {-0.6f, 0.7f}, AttributePhase::after_activation},
        };
        auto &output = config.layers.back();
        output.activation->index = nn::activation_id::log_softmax;
        output.special_attributes = {
            {true, ids::normalize_layer_l2, {0.6f}},
            {true, ids::clamp_layer, {-1.0f, 1.0f}},
            {true, ids::offset_layer, {0.15f}, AttributePhase::after_activation},
            {true, ids::clamp_layer, {-3.0f, -0.1f}, AttributePhase::after_activation},
        };
        config.outputs_normalization = 0;
        const std::vector<nn::TrainingSample> batch{
            {{0.8f, -0.3f}, {-0.1f, -0.25f, -0.9f}},
            {{-0.5f, 0.6f}, {-1.0f, -0.25f, -0.6f}},
        };
        check_finite_difference_gradients(config, batch);

        nn::NeuralNetwork original(config);
        std::stringstream file;
        original.save(file);
        const auto restored = nn::NeuralNetwork::load(file);
        check(original.forward(batch[0].inputs) == restored.forward(batch[0].inputs),
            "Saving new attributes and activations changed predictions");
        check(original.differentiate(batch).parameters == restored.differentiate(batch).parameters,
            "Saving new attributes and activations changed gradients");
    }

    void test_model_io()
    {
        const auto config = gradient_test_config();
        const auto &square = config.layers[1].neurons[1].activation;
        const auto &swap = *config.layers[1].activation;
        const nn::ActivationRegistry registry{
            {"square", {square.external_function, square.external_backward}},
            {"swap", {swap.external_function, swap.external_backward}},
        };
        nn::NeuralNetwork original(config);
        const std::vector<nn::TrainingSample> batch{{{0.8f, -0.3f}, {0.1f, 0.25f, 0.9f}}};
        original.train_batch(batch);
        std::ostringstream output;
        original.save(output);
        const auto bytes = output.str();

        std::istringstream input(bytes);
        auto restored = nn::NeuralNetwork::load(input, registry);
        check(original.forward(batch[0].inputs) == restored.forward(batch[0].inputs), "Round trip changed predictions");
        check(original.differentiate(batch).parameters == restored.differentiate(batch).parameters,
              "Round trip changed gradients");
        std::ostringstream repeated;
        restored.save(repeated);
        check(bytes == repeated.str(), "Round trip changed serialized configuration");

        std::istringstream no_registry(bytes);
        expect_exception([&] { nn::NeuralNetwork::load(no_registry); });
        std::istringstream truncated(bytes.substr(0, bytes.size() - 1));
        expect_exception<std::runtime_error>([&] { nn::NeuralNetwork::load(truncated, registry); });
        std::istringstream bad_header("invalid");
        expect_exception<std::runtime_error>([&] { nn::NeuralNetwork::load(bad_header); });

        const nn::NeuralNetwork native({2u, 1u}, 0u);
        std::stringstream native_model;
        native.save(native_model);
        const auto native_restored = nn::NeuralNetwork::load(native_model);
        check(native.forward({1, -1}) == native_restored.forward({1, -1}), "Native round trip changed predictions");
    }
}

int main()
{
    struct TestCase
    {
        const char *name;
        void (*run)();
    };
    const TestCase tests[] = {
        {"Full configuration", test_full_config},
        {"Widths with a shared activation", test_shared_activation},
        {"Per-layer activations", test_per_layer_activations},
        {"Repeated hidden layers", test_repeated_hidden_layers},
        {"Activations and normalization", test_activations_and_normalization},
        {"Special attributes and sum modes", test_special_attributes},
        {"Invalid arguments", test_invalid_arguments},
        {"Custom and seeded initialization", test_initialization},
        {"Training a regression model", test_training},
        {"Custom loss and optimizer", test_training_callbacks},
        {"Training a nonlinear XOR model", test_nonlinear_training},
        {"Backpropagation against finite differences", test_backpropagation},
        {"Extended activation methods", test_extended_activations},
        {"Extended special attributes", test_extended_attributes},
        {"Extended behavior gradients and persistence", test_extended_behavior_gradients},
        {"Model save and load", test_model_io},
    };

    int failures = 0;
    for (const auto &test : tests)
    {
        try
        {
            test.run();
            std::cout << "PASS " << test.name << '\n';
        }
        catch (const std::exception &error)
        {
            ++failures;
            std::cerr << "FAIL " << test.name << " - " << error.what() << '\n';
        }
    }
    return failures == 0 ? 0 : 1;
}

// Level-1 engine tests for features added in version 2: new activations, attributes,
// aggregations and normalizations (checked with finite differences), fast/general path
// agreement, batching, thread safety and training options.
#include "../nn.hpp"
#include "test_util.hpp"

#include <sstream>

namespace
{
    using nn::AttributePhase;
    using nn::NeuronSum;
    namespace aid = nn::attribute_id;

    nn::NetworkConfig base_config(unsigned seed, unsigned activation = nn::activation_id::tanh)
    {
        nn::InitializationOptions init;
        init.seed = seed;
        init.weight_limits = {-0.8f, 0.8f};
        init.bias = 0.1f;
        return nn::NeuralNetwork({4u, 5u, 3u}, activation, init).get_network();
    }

    // Compares engine gradients with central differences of the loss.
    void check_gradients(const char *what, nn::NetworkConfig config, double tol = 3e-3)
    {
        const std::vector<nn::TrainingSample> batch{{{0.3f, -0.6f, 0.9f, 0.2f}, {0.1f, -0.2f, 0.3f}},
                                                    {{-0.7f, 0.4f, 0.1f, -0.5f}, {0.4f, 0.0f, -0.3f}}};
        nn::NeuralNetwork network(config);
        const auto analytic = network.differentiate(batch).parameters;
        auto params = std::vector<float>(network.parameters().begin(), network.parameters().end());
        const auto loss = [&] {
            nn::NeuralNetwork n(config);
            n.set_parameters(params);
            double total = 0.0;
            for (const auto &s : batch)
                total += nn::mean_squared_error(n.forward(s.inputs), s.targets).loss;
            return total / double(batch.size());
        };
        for (std::size_t i = 0; i < params.size(); ++i)
        {
            const float original = params[i];
            const float h = 1e-3f;
            params[i] = original + h;
            const double up = loss();
            params[i] = original - h;
            const double down = loss();
            params[i] = original;
            const double numeric = (up - down) / (2.0 * h);
            if (!(std::abs(numeric - analytic[i]) <= tol * (1.0 + std::abs(numeric))))
                throw test::Failure(std::string(what) + ": parameter " + std::to_string(i) + " analytic " + std::to_string(analytic[i]) +
                                    " numeric " + std::to_string(numeric));
        }
    }

    void test_new_activations_in_engine()
    {
        for (unsigned id = 11; id < nn::activation_id::count; ++id)
        {
            const auto &info = nn::activations::info(id);
            if (!info.differentiable)
                continue;
            auto config = base_config(id);
            for (auto &n : config.layers[1].neurons)
            {
                n.activation.index = info.layer ? nn::activation_id::tanh : id;
                if (id == nn::activation_id::polynomial)
                    n.activation.extra_parameters = {0.1f, 0.9f, 0.2f};
            }
            if (info.layer)
            {
                config.layers[2].activation = nn::ActivationConfig{};
                config.layers[2].activation->index = id;
            }
            check_gradients(info.name, config, 5e-3);
        }
    }

    void test_new_attributes_in_engine()
    {
        struct Case
        {
            const char *name;
            bool layer;
            nn::SpecialAttribute attribute;
        };
        const Case cases[] = {
            {"offset_input", false, {true, aid::offset_input, {1, 0.5f}}},
            {"clip_inputs", false, {true, aid::clip_inputs, {-0.5f, 0.5f}}},
            {"permute_inputs", false, {true, aid::permute_inputs, {3, 1, 0, 2}}},
            {"keep_inputs", false, {true, aid::keep_inputs, {0, 2}}},
            {"power_inputs", false, {true, aid::power_inputs, {1.5f}}},
            {"gate_inputs", false, {true, aid::gate_inputs, {0.5f, -1.0f, 2.0f, 0.25f}}},
            {"normalize_inputs", false, {true, aid::normalize_inputs, {}}},
            {"abs_neuron", false, {true, aid::abs_neuron, {}, AttributePhase::after_sum}},
            {"power_neuron", false, {true, aid::power_neuron, {1.5f}, AttributePhase::after_sum}},
            {"threshold_neuron", false, {true, aid::threshold_neuron, {-5.0f, 0.0f}, AttributePhase::after_activation}},
            {"gate_neuron", false, {true, aid::gate_neuron, {2.0f, 0.1f}, AttributePhase::after_sum}},
            {"saturate_neuron", false, {true, aid::saturate_neuron, {0.7f}, AttributePhase::after_activation}},
            {"math_neuron", false, {true, aid::math_neuron, {int(nn::activation_id::softsign)}, AttributePhase::after_activation}},
            {"conditional_scale_neuron", false, {true, aid::conditional_scale_neuron, {0.0f, 2.0f, 0.5f}, AttributePhase::after_sum}},
            {"math_layer", true, {true, aid::math_layer, {int(nn::activation_id::swish), 1.5f}, AttributePhase::after_activation}},
            {"mask_layer", true, {true, aid::mask_layer, {1}, AttributePhase::before_sum}},
            {"gate_layer", true, {true, aid::gate_layer, {1.0f, -0.5f, 2.0f}, AttributePhase::after_activation}},
            {"permute_layer", true, {true, aid::permute_layer, {2, 0, 1}, AttributePhase::after_activation}},
            {"standardize_layer", true, {true, aid::standardize_layer, {}, AttributePhase::after_activation}},
            {"normalize_layer_l1", true, {true, aid::normalize_layer_l1, {}, AttributePhase::after_activation}},
            {"sparsify_layer", true, {true, aid::sparsify_layer, {2}, AttributePhase::after_activation}},
            {"minmax_layer", true, {true, aid::minmax_layer, {}, AttributePhase::after_activation}},
        };
        for (const auto &c : cases)
        {
            auto config = base_config(7);
            if (c.layer)
                config.layers[2].special_attributes = {c.attribute};
            else
                for (auto &n : config.layers[1].neurons)
                    n.special_attributes = {c.attribute};
            check_gradients(c.name, config, 5e-3);
        }
        // Residual connection across a square layer.
        nn::InitializationOptions init;
        init.seed = 3;
        auto config = nn::NeuralNetwork({4u, 4u, 3u}, nn::activation_id::tanh, init).get_network();
        config.layers[1].special_attributes = {{true, aid::scale_layer, {1.5f}}, {true, aid::residual_layer, {}, AttributePhase::after_activation}};
        check_gradients("residual_layer", config);
        auto bad = base_config(1); // 4 inputs, 5 outputs: a residual cannot be added
        bad.layers[1].special_attributes = {{true, aid::residual_layer, {}, AttributePhase::after_activation}};
        CHECK_THROWS(std::invalid_argument, nn::NeuralNetwork{bad});
    }

    void test_aggregations_in_engine()
    {
        const std::pair<NeuronSum, const char *> modes[] = {
            {NeuronSum::mean, "mean"}, {NeuronSum::weighted_mean, "weighted_mean"}, {NeuronSum::product, "product"},
            {NeuronSum::minimum, "minimum"}, {NeuronSum::maximum, "maximum"}, {NeuronSum::median, "median"},
            {NeuronSum::geometric_mean, "geometric_mean"}, {NeuronSum::harmonic_mean, "harmonic_mean"},
            {NeuronSum::power_mean, "power_mean"}, {NeuronSum::logsumexp, "logsumexp"}, {NeuronSum::lp_norm, "lp_norm"},
            {NeuronSum::attention, "attention"}};
        for (const auto &[mode, name] : modes)
        {
            auto config = base_config(11);
            for (auto &n : config.layers[1].neurons)
                n.special_attributes = {{true, aid::aggregation_parameter, {mode == NeuronSum::logsumexp ? 0.7f : 3.0f}, AttributePhase::before_sum, mode}};
            check_gradients(name, config, 5e-3);
        }
        // Reference values on one neuron with inputs (1, 2, 4), unit weights, zero bias.
        const auto single = [](NeuronSum mode, float p) {
            nn::NetworkConfig c;
            c.inputs_normalization = c.outputs_normalization = 0;
            c.layers.resize(2);
            c.layers[0].neuron_count = 3;
            nn::Neuron n;
            n.weights = {1, 1, 1};
            n.bias = 0;
            n.special_attributes = {{true, aid::aggregation_parameter, {p}, AttributePhase::before_sum, mode}};
            c.layers[1].neurons = {n};
            return nn::NeuralNetwork(c).forward({1, 2, 4})[0];
        };
        CHECK_NEAR(single(NeuronSum::mean, 0), 7.0 / 3, 1e-6);
        CHECK_NEAR(single(NeuronSum::product, 0), 8.0, 1e-6);
        CHECK_NEAR(single(NeuronSum::median, 0), 2.0, 1e-6);
        CHECK_NEAR(single(NeuronSum::geometric_mean, 0), 2.0, 1e-5);
        CHECK_NEAR(single(NeuronSum::harmonic_mean, 0), 3.0 / (1 + 0.5 + 0.25), 1e-5);
        CHECK_NEAR(single(NeuronSum::lp_norm, 2), std::sqrt(21.0), 1e-5);
        CHECK_NEAR(single(NeuronSum::logsumexp, 1), std::log(std::exp(1.0) + std::exp(2.0) + std::exp(4.0)), 1e-5);
    }

    void test_normalizations_in_engine()
    {
        for (unsigned kind = 2; kind < nn::normalization_id::count; ++kind)
        {
            auto config = base_config(5);
            config.outputs_normalization = kind;
            config.inputs_normalization = kind;
            if (kind == nn::normalization_id::robust || kind == nn::normalization_id::decimal)
                continue; // statistics-as-constants: piecewise, checked below by value
            check_gradients(("normalization " + std::to_string(kind)).c_str(), config, 5e-3);
        }
        std::vector<float> v{1, 2, 3, 4, 100};
        nn::normalize[nn::normalization_id::robust](&v, {});
        CHECK_NEAR(v[2], 0.0, 1e-6); // median maps to 0
        std::vector<float> d{123.0f, -45.0f};
        nn::normalize[nn::normalization_id::decimal](&d, {});
        CHECK_NEAR(d[0], 0.123, 1e-6);
        std::vector<float> z{1, 2, 3};
        nn::normalize[nn::normalization_id::zscore](&z, {});
        CHECK_NEAR(z[0] + z[1] + z[2], 0.0, 1e-6);
    }

    void test_fast_and_general_paths_agree()
    {
        auto config = base_config(21, nn::activation_id::gelu);
        nn::NeuralNetwork fast(config);
        // An aggregation_parameter attribute with value 0 does nothing but forces the general path.
        for (auto &n : config.layers[1].neurons)
            n.special_attributes = {{true, aid::aggregation_parameter, {}}};
        for (auto &n : config.layers[2].neurons)
            n.special_attributes = {{true, aid::aggregation_parameter, {}}};
        nn::NeuralNetwork general(config);
        const std::vector<float> x{0.2f, -0.4f, 0.6f, 0.9f};
        const auto a = fast.forward(x), b = general.forward(x);
        for (std::size_t i = 0; i < a.size(); ++i)
            CHECK_NEAR(a[i], b[i], 1e-6);
        const std::vector<nn::TrainingSample> batch{{x, {0, 1, 0}}, {{1, 1, 1, 1}, {1, 0, 0}}};
        const auto ga = fast.differentiate(batch).parameters, gb = general.differentiate(batch).parameters;
        for (std::size_t i = 0; i < ga.size(); ++i)
            CHECK_NEAR(ga[i], gb[i], 1e-5);
    }

    void test_batching_and_threads()
    {
        nn::InitializationOptions init;
        init.seed = 9;
        nn::NeuralNetwork net({16u, 32u, 32u, 4u}, nn::activation_id::relu, init);
        std::mt19937 rng(1);
        std::uniform_real_distribution<float> d(-1, 1);
        const std::size_t rows = 3000;
        std::vector<float> xs(rows * 16), ys(rows * 4);
        for (auto &v : xs)
            v = d(rng);
        net.forward_batch(xs, rows, ys); // multithreaded for this size
        nn::Workspace ws;
        std::vector<float> y(4);
        for (std::size_t r = 0; r < rows; r += 97)
        {
            net.forward(nn::Span<const float>(xs.data() + r * 16, 16), y, ws);
            for (std::size_t i = 0; i < 4; ++i)
                CHECK_NEAR(ys[r * 4 + i], y[i], 1e-5);
        }
        // Concurrent forward() on one network from several threads.
        std::vector<std::thread> threads;
        std::atomic<int> mismatches{0};
        for (int t = 0; t < 8; ++t)
            threads.emplace_back([&, t] {
                for (std::size_t r = std::size_t(t); r < rows; r += 8)
                {
                    const auto out = net.forward(std::vector<float>(xs.begin() + std::ptrdiff_t(r * 16), xs.begin() + std::ptrdiff_t(r * 16 + 16)));
                    for (std::size_t i = 0; i < 4; ++i)
                        if (std::abs(out[i] - ys[r * 4 + i]) > 1e-5f)
                            ++mismatches;
                }
            });
        for (auto &t : threads)
            t.join();
        CHECK(mismatches == 0);
        // Copies share the compiled architecture but not the parameters.
        nn::NeuralNetwork copy = net;
        CHECK(copy.shares_architecture(net));
        copy.parameters()[0] += 1.0f;
        CHECK(copy.parameters()[0] != net.parameters()[0]);
    }

    void test_training_options()
    {
        nn::InitializationOptions init;
        init.seed = 4;
        std::vector<nn::TrainingSample> data;
        std::mt19937 rng(2);
        std::uniform_real_distribution<float> d(-1, 1);
        for (int i = 0; i < 64; ++i)
        {
            const float a = d(rng), b = d(rng);
            data.push_back({{a, b}, {std::sin(2 * a) * b}});
        }
        for (auto kind : {nn::optimizers::Kind::sgd, nn::optimizers::Kind::adam, nn::optimizers::Kind::adamw, nn::optimizers::Kind::rmsprop,
                          nn::optimizers::Kind::adagrad, nn::optimizers::Kind::lion, nn::optimizers::Kind::adadelta})
        {
            nn::NeuralNetwork net({2u, 16u, 1u}, nn::activation_id::tanh, init);
            nn::TrainingOptions o;
            nn::optimizers::Settings s;
            s.kind = kind;
            s.momentum = kind == nn::optimizers::Kind::sgd ? 0.9 : 0.0;
            o.optimizer = nn::optimizers::make(s);
            o.learning_rate = kind == nn::optimizers::Kind::adadelta ? 1.0 : kind == nn::optimizers::Kind::lion ? 0.003 : kind == nn::optimizers::Kind::sgd ? 0.05 : 0.01;
            const double before = net.differentiate(data).loss;
            net.fit(data, 60, 16, o, 7);
            const double after = net.differentiate(data).loss;
            if (!(after < 0.7 * before))
                throw test::Failure("optimizer " + std::to_string(int(kind)) + " did not reduce the loss: " + std::to_string(before) + " -> " + std::to_string(after));
        }
        // Regularization, clipping and constraints.
        nn::NeuralNetwork net({2u, 8u, 1u}, nn::activation_id::relu, init);
        nn::TrainingOptions o;
        o.clip_norm = 0.1;
        o.constraint = [](nn::Span<float> w) { nn::constraints::clip(w, -0.3f, 0.3f); };
        o.l2 = 0.01;
        net.train_batch(data, o);
        for (float w : net.parameters())
            CHECK(w >= -0.3f && w <= 0.3f);
        // Built-in losses through the fast path match the generic callback path.
        const auto builtin = nn::losses::make(nn::losses::Kind::huber, 0.5f);
        const nn::LossFunction wrapped = [&](const std::vector<float> &p, const std::vector<float> &t) { return builtin(p, t); };
        const auto a = net.differentiate(data, builtin), b = net.differentiate(data, wrapped);
        CHECK_NEAR(a.loss, b.loss, 1e-9);
        for (std::size_t i = 0; i < a.parameters.size(); ++i)
            CHECK_NEAR(a.parameters[i], b.parameters[i], 1e-9);
    }

    void test_stochastic_attributes()
    {
        auto config = base_config(13);
        config.layers[1].special_attributes = {{true, aid::dropout_layer, {0.5f}, AttributePhase::after_activation}};
        for (auto &n : config.layers[1].neurons)
            n.special_attributes = {{true, aid::noise_neuron, {0.1f}, AttributePhase::after_sum}};
        nn::NeuralNetwork net(config);
        // Inference is deterministic: dropout and noise are off.
        const std::vector<float> x{0.1f, 0.2f, 0.3f, 0.4f};
        CHECK(net.forward(x) == net.forward(x));
        // Training with a seed is reproducible.
        nn::TrainingOptions o;
        o.seed = 5;
        nn::NeuralNetwork a = net, b = net;
        a.train_batch({{x, {0, 0, 0}}}, o);
        b.train_batch({{x, {0, 0, 0}}}, o);
        CHECK(std::equal(a.parameters().begin(), a.parameters().end(), b.parameters().begin()));
        // Saving and loading keeps version-2 attributes.
        std::stringstream file;
        net.save(file);
        CHECK(file.str()[7] == '\x02');
        CHECK(nn::NeuralNetwork::load(file).forward(x) == net.forward(x));
    }

    void test_backend_hooks()
    {
        const auto optimizer = nn::optimizers::adam();
        const auto *stateful = optimizer.target<nn::optimizers::Stateful>();
        CHECK(stateful != nullptr);
        CHECK(stateful->settings.kind == nn::optimizers::Kind::adam);
        const nn::NeuralNetwork net({2u, 4u, 4u, 1u}, nn::activation_id::relu);
        CHECK(net.compiled_plan()->layers.size() == 3);
    }

    void test_initializers()
    {
        std::mt19937 rng(3);
        std::vector<float> w(64 * 32);
        nn::initializers::orthogonal()(rng, w.data(), 32, 64);
        for (int i = 0; i < 32; ++i)
            for (int j = 0; j < 32; ++j)
            {
                const double d = nn::backend::cpu::dot(w.data() + i * 64, w.data() + j * 64, 64);
                CHECK_NEAR(d, i == j ? 1.0 : 0.0, 1e-4);
            }
        nn::initializers::he_normal()(rng, w.data(), 32, 64);
        double var = 0;
        for (float v : w)
            var += double(v) * v;
        CHECK_NEAR(var / double(w.size()), 2.0 / 64.0, 0.006);
        nn::initializers::truncated_normal(0, 1, 2)(rng, w.data(), 32, 64);
        for (float v : w)
            CHECK(std::abs(v) <= 2.0f);
        nn::initializers::sparse(0.1f)(rng, w.data(), 32, 64);
        const auto nonzero = std::count_if(w.begin(), w.end(), [](float v) { return v != 0.0f; });
        CHECK(nonzero > 100 && nonzero < 330);
        nn::InitializationOptions init;
        init.seed = 1;
        init.matrix_initializer = nn::initializers::xavier_uniform();
        nn::NeuralNetwork net({4u, 3u}, nn::activation_id::linear, init);
        CHECK(net.parameter_count() == 15);
    }
}

int main()
{
    return test::run({
        {"new activations inside networks (gradients)", test_new_activations_in_engine},
        {"new attributes inside networks (gradients)", test_new_attributes_in_engine},
        {"aggregation modes (gradients and values)", test_aggregations_in_engine},
        {"input and output normalizations", test_normalizations_in_engine},
        {"fast and general execution paths agree", test_fast_and_general_paths_agree},
        {"batched, multithreaded and concurrent inference", test_batching_and_threads},
        {"optimizers, regularization, clipping, constraints", test_training_options},
        {"stochastic attributes and version-2 persistence", test_stochastic_attributes},
        {"Level-1 backend hooks", test_backend_hooks},
        {"initializers", test_initializers},
    });
}

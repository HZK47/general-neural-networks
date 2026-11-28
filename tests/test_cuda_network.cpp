#include "../nn_cuda.hpp"
#include "cuda_test_util.hpp"

namespace
{
    namespace gpu = nn::cuda;
    namespace aid = nn::activation_id;

    nn::InitializationOptions initialization()
    {
        nn::InitializationOptions options;
        options.seed = 5;
        options.weight_limits = {-0.3f, 0.3f};
        options.bias = 0.02f;
        return options;
    }

    void compare(const nn::NeuralNetwork &cpu, gpu::Network &network, std::size_t rows, const std::string &what = "Level-1 forward")
    {
        const auto x = cudatest::random(rows * cpu.input_size(), 3, -0.5f, 0.5f);
        std::vector<float> expected(rows * cpu.output_size()), actual(expected.size());
        cpu.forward_batch(x, rows, expected);
        network.forward_batch(x, rows, actual);
        cudatest::expect_close(actual, expected, 1e-5, 1e-6, what);
    }

    void test_layered()
    {
        const auto init = initialization();
        const nn::NeuralNetwork first({2, 32, 1}, aid::tanh, aid::linear, init);
        const nn::NeuralNetwork second({64, 256, 256, 10}, aid::relu, init);
        const nn::NeuralNetwork third({9, 16, 16, 9}, aid::relu, init);
        auto softmax = nn::NeuralNetwork({10, 20, 5}, aid::relu, init).get_network();
        softmax.layers.back().activation.emplace();
        softmax.layers.back().activation->index = aid::softmax;
        for (const auto &cpu : {first, second, third, nn::NeuralNetwork(softmax)})
        {
            gpu::Network network(cpu, {gpu::device(), false});
            for (const std::size_t rows : {1, 7, 1024})
                compare(cpu, network, rows);
        }
    }

    void test_fused()
    {
        for (const unsigned width : {1, 31, 32, 33, 64, 128})
        {
            const nn::NeuralNetwork cpu({9u, width, 9u}, aid::tanh, initialization());
            gpu::Network network(cpu);
            CHECK(network.fused());
            for (const std::size_t rows : {1, 8, 9, 1024})
                compare(cpu, network, rows);
        }

        const nn::NeuralNetwork cpu({9, 16, 16, 9}, aid::relu, initialization());
        gpu::Network network(cpu);
        gpu::Network layered(cpu, {gpu::device(), false});
        const nn::NeuralNetwork large_cpu({64, 256, 256, 10}, aid::relu, initialization());
        gpu::Network large(large_cpu);
        CHECK(network.fused());
        CHECK(!layered.fused());
        CHECK(!large.fused());
        compare(cpu, network, 65536);

        const nn::NeuralNetwork opt_in_cpu({75, 100, 50}, aid::tanh, initialization());
        const auto opt_in_size = opt_in_cpu.parameter_count() * sizeof(float) + 8 * 2 * 128 * sizeof(float);
        gpu::Network opt_in_gpu(opt_in_cpu);
        CHECK(opt_in_gpu.fused() == (opt_in_size <= gpu::properties().shared_memory_per_block_optin));
        compare(opt_in_cpu, opt_in_gpu, 9);

        auto x = cudatest::random(9 * 64, 17);
        gpu::Buffer input(x.size()), output(x.size());
        input.upload(x);
        std::vector<float> actual(x.size()), second(x.size());
        gpu::debug::reset_counters();
        network.forward_batch_device(input.data(), 64, output.data());
        CHECK(gpu::debug::synchronizations() == 0);
        CHECK(gpu::debug::launches() == 1);
        output.download(actual);
        network.forward_batch_device(input.data(), 64, output.data());
        output.download(second);
        CHECK(std::memcmp(actual.data(), second.data(), actual.size() * sizeof(float)) == 0);
        layered.forward_batch(x, 64, second);
        cudatest::expect_close(actual, second, 1e-5, 1e-6, "fused versus layered");
    }

    void test_scalar_activations()
    {
        for (unsigned id = 0; id < aid::count; ++id)
        {
            if (nn::activations::info(id).layer)
                continue;
            nn::ActivationConfig activation;
            activation.index = id;
            if (id == aid::polynomial)
                activation.extra_parameters = {0.1f, 0.3f, -0.2f, 0.4f, 0.02f, 0.03f, 0.05f, -0.2f, 0.03f};
            if (id == aid::piecewise_linear)
                activation.extra_parameters = {-2.0f, 2.0f, -1.0f, 0.5f, 0.0f, 1.0f, 1.0f, 0.1f, 2.0f, 1.0f};
            const nn::NeuralNetwork cpu({4, 8, 3}, std::vector<nn::ActivationConfig>{activation}, initialization());
            for (const bool fused : {false, true})
            {
                gpu::Network network(cpu, {gpu::device(), fused});
                compare(cpu, network, 64, std::string(nn::activations::info(id).name) + (fused ? " fused" : " layered"));
            }
        }
    }

    void test_network_contracts()
    {
        const nn::NeuralNetwork cpu({3, 16, 5}, aid::tanh, initialization());
        gpu::Network network(cpu, {gpu::device(), false});
        compare(cpu, network, 7);
        const auto allocations = gpu::memory::stats().allocations;
        compare(cpu, network, 7);
        CHECK(gpu::memory::stats().allocations == allocations);

        auto next = cpu;
        const auto values = cudatest::random(cpu.parameter_count(), 14);
        next.set_parameters(values);
        network.upload(next);
        auto roundtrip = network.to_network();
        CHECK(std::equal(values.begin(), values.end(), roundtrip.parameters().begin()));

        auto normalized = cpu.get_network();
        normalized.inputs_normalization = nn::normalization_id::zscore;
        normalized.outputs_normalization = nn::normalization_id::l1;
        const nn::NeuralNetwork norm_cpu(normalized);
        gpu::Network norm_gpu(norm_cpu);
        compare(norm_cpu, norm_gpu, 7);
        CHECK_THROWS(std::invalid_argument, norm_gpu.forward_batch_device(nullptr, 7, nullptr));

        normalized.layers[1].special_attributes = {{true, nn::attribute_id::scale_layer, {2}}};
        const nn::NeuralNetwork unsupported(normalized);
        std::string why;
        CHECK(!gpu::Network::supports(unsupported, &why));
        CHECK(why.find("layer attributes") != std::string::npos);
        CHECK_THROWS(std::invalid_argument, gpu::Network{unsupported});
        CHECK_THROWS(std::invalid_argument, network.upload(norm_cpu));
    }

    void test_network_streams()
    {
        const nn::NeuralNetwork cpu({4, 12, 3}, aid::relu, initialization());
        gpu::Network first(cpu, {gpu::device(), false});
        gpu::Network network(std::move(first));
        gpu::Stream source, destination;
        const auto x = cudatest::random(28, 19);
        std::vector<float> expected(21), actual(21);
        gpu::Buffer inputs(x.size(), source), outputs(actual.size(), destination);
        auto updated = cpu;
        updated.set_parameters(cudatest::random(cpu.parameter_count(), 31, -0.3f, 0.3f));
        {
            gpu::StreamGuard guard(source);
            inputs.upload(x, source);
            network.upload(updated);
        }
        gpu::debug::reset_counters();
        network.forward_batch_device(inputs.data(), 7, outputs.data(), destination);
        CHECK(gpu::debug::synchronizations() == 0);
        outputs.download(actual, destination);
        updated.forward_batch(x, 7, expected);
        cudatest::expect_close(actual, expected, 1e-5, 1e-6, "cross-stream network parameters");
    }

    void test_population()
    {
        constexpr std::size_t count = 64, rows = 7;
        const nn::NeuralNetwork cpu({3, 13, 5}, aid::tanh, initialization());
        std::vector<nn::NeuralNetwork> population(count, cpu);
        for (std::size_t i = 0; i < population.size(); ++i)
            population[i].set_parameters(cudatest::random(cpu.parameter_count(), static_cast<unsigned>(i), -0.4f, 0.4f));
        gpu::NetworkBatch batch(cpu, count);
        gpu::NetworkBatch layered(cpu, count, {gpu::device(), false});
        CHECK(batch.size() == count);
        batch.upload(population);
        layered.upload(population);
        const auto x = cudatest::random(count * rows * cpu.input_size(), 27);
        std::vector<float> expected(count * rows * cpu.output_size()), actual(expected.size());
        for (const bool shared : {false, true})
        {
            batch.forward({x.data(), shared ? rows * cpu.input_size() : x.size()}, rows, actual, shared);
            for (std::size_t i = 0; i < count; ++i)
                population[i].forward_batch({x.data() + (shared ? 0 : i * rows * cpu.input_size()), rows * cpu.input_size()}, rows,
                                            {expected.data() + i * rows * cpu.output_size(), rows * cpu.output_size()});
            cudatest::expect_close(actual, expected, 1e-5, 1e-6, "population forward");
            layered.forward({x.data(), shared ? rows * cpu.input_size() : x.size()}, rows, actual, shared);
            cudatest::expect_close(actual, expected, 1e-5, 1e-6, "layered population forward");
        }
        batch.upload(3, cpu.parameters());
        batch.forward({x.data(), rows * cpu.input_size()}, rows, actual, true);
        cpu.forward_batch({x.data(), rows * cpu.input_size()}, rows,
                          {expected.data() + 3 * rows * cpu.output_size(), rows * cpu.output_size()});
        cudatest::expect_close(actual, expected, 1e-5, 1e-6, "population single upload");
        population.front() = nn::NeuralNetwork({3, 12, 5}, aid::tanh, initialization());
        CHECK_THROWS(std::invalid_argument, batch.upload(population));

        constexpr std::size_t large_count = 4096, large_rows = 64;
        gpu::NetworkBatch large(cpu, large_count);
        gpu::Buffer inputs(large_rows * cpu.input_size()), outputs(large_count * large_rows * cpu.output_size());
        inputs.upload(cudatest::random(inputs.size(), 47));
        gpu::debug::reset_counters();
        large.forward_device(inputs.data(), large_rows, outputs.data(), true);
        CHECK(gpu::debug::launches() == 1);
        CHECK(gpu::debug::synchronizations() == 0);
        gpu::Stream::current().synchronize();
    }

    void test_population_fitness()
    {
        const nn::NeuralNetwork prototype({2, 8, 1}, aid::tanh, aid::sigmoid, initialization());
        nn::evolution::Options options;
        options.population = 17;
        options.threads = 1;
        nn::evolution::Population<> cpu(prototype, options), device(prototype, options);
        gpu::NetworkBatch network(prototype, options.population);
        const std::vector<float> inputs{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
        const auto score = [](const float *predictions) {
            constexpr float targets[] = {0, 1, 1, 0};
            double total = 0.0;
            for (std::size_t i = 0; i < 4; ++i)
            {
                const double error = double(predictions[i]) - targets[i];
                total -= error * error;
            }
            return total;
        };
        cpu.evaluate([&](const nn::NeuralNetwork &net) {
            float output[4];
            net.forward_batch(inputs, 4, {output, 4});
            return score(output);
        });
        device.evaluate_all([&](const std::vector<nn::NeuralNetwork> &nets, std::vector<double> &fitness) {
            network.upload(nets);
            std::vector<float> output(4 * nets.size());
            network.forward(inputs, 4, output, true);
            for (std::size_t i = 0; i < nets.size(); ++i)
                fitness[i] = score(output.data() + i * 4);
        });
        for (std::size_t i = 0; i < options.population; ++i)
            CHECK_NEAR(device.fitness()[i], cpu.fitness()[i], 1e-6);
    }

    void test_training()
    {
        constexpr std::size_t rows = 33;
        const nn::NeuralNetwork reference({4, 16, 8, 3}, aid::tanh, aid::sigmoid, initialization());
        gpu::Network network(reference);
        const auto x = cudatest::random(4 * rows, 99, -0.6f, 0.6f);
        const auto t = cudatest::random(3 * rows, 43, 0.0f, 1.0f);
        nn::Workspace workspace;
        std::vector<float> expected(reference.parameter_count()), actual(expected.size());
        for (const auto kind : {nn::losses::Kind::mse, nn::losses::Kind::bce, nn::losses::Kind::cross_entropy_logits})
        {
            const auto loss = nn::losses::make(kind);
            const double cpu_loss = reference.gradient(x.data(), t.data(), rows, expected.data(), loss, workspace);
            const double gpu_loss = network.gradient(x, t, rows, actual, loss);
            CHECK_NEAR(gpu_loss, cpu_loss, 1e-6 + 1e-5 * std::abs(cpu_loss));
            cudatest::expect_close(actual, expected, 1e-4, 1e-6, "Level-1 parameter gradient");
        }

        nn::TrainingOptions cpu_options, gpu_options;
        cpu_options.learning_rate = gpu_options.learning_rate = 0.01;
        cpu_options.optimizer = nn::optimizers::adam();
        gpu_options.optimizer = nn::optimizers::adam();
        auto cpu = reference;
        std::vector<nn::TrainingSample> samples(rows);
        for (std::size_t i = 0; i < rows; ++i)
        {
            samples[i].inputs.assign(x.data() + i * 4, x.data() + (i + 1) * 4);
            samples[i].targets.assign(t.data() + i * 3, t.data() + (i + 1) * 3);
        }
        for (unsigned step = 0; step < 50; ++step)
        {
            const auto cpu_loss = cpu.train_batch(samples, cpu_options);
            const auto gpu_loss = network.train_batch(x, t, rows, gpu_options);
            CHECK_NEAR(gpu_loss, cpu_loss, 1e-6 + 1e-3 * std::abs(cpu_loss));
        }

        gpu::Buffer gx(x.size()), gt(t.size());
        gx.upload(x);
        gt.upload(t);
        gpu::debug::reset_counters();
        for (unsigned step = 0; step < 10; ++step)
            network.train_batch_async(gx.data(), gt.data(), rows, gpu_options);
        CHECK(gpu::debug::synchronizations() == 0);
        CHECK(std::isfinite(network.last_loss()));
        CHECK(gpu::debug::synchronizations() == 1);

        nn::TrainingOptions custom;
        custom.constraint = [](nn::Span<float>) {};
        CHECK_THROWS(std::invalid_argument, network.train_batch(x, t, rows, custom));
        gpu::debug::reset_counters();
        CHECK(std::isfinite(network.fit(samples, 2, 8, gpu_options, 7)));
        CHECK(gpu::debug::synchronizations() == 2);
    }

    void test_training_options()
    {
        const nn::NeuralNetwork model({2, 5, 1}, aid::tanh, initialization());
        const std::vector<nn::TrainingSample> samples{{{0.1f, 0.2f}, {0.8f}}, {{-0.3f, -0.9f}, {0.3f}}, {{0.9f, -0.2f}, {0.7f}}};
        nn::TrainingOptions options;
        options.l1 = 0.02;
        options.l2 = 0.04;
        options.clip_value = 0.08;
        options.clip_norm = 0.1;
        options.weight_decay = 0.2;
        for (const bool biases : {false, true})
        {
            auto cpu = model;
            gpu::Network network(cpu);
            options.regularize_biases = biases;
            const double expected = cpu.train_batch(samples, options);
            const double actual = network.train_batch(samples, options);
            auto result = network.to_network();
            CHECK_NEAR(actual, expected, 1e-6 + 1e-5 * std::abs(expected));
            cudatest::expect_close({result.parameters().begin(), result.parameters().end()},
                                   {cpu.parameters().begin(), cpu.parameters().end()}, 1e-6, 1e-7, "regularized update");
        }

        nn::NeuralNetwork cpu({1, 1}, aid::linear, initialization());
        const std::vector<float> parameters{1.0f, 1.0f};
        const std::vector<nn::TrainingSample> overflow{{{20.0f}, {-100.0f}}};
        cpu.set_parameters(parameters);
        gpu::Network network(cpu);
        nn::TrainingOptions unusable;
        unusable.learning_rate = 1e38;
        CHECK_THROWS(std::overflow_error, cpu.train_batch(overflow, unusable));
        CHECK_THROWS(std::overflow_error, network.train_batch(overflow, unusable));
        auto unchanged = network.to_network();
        CHECK(std::equal(parameters.begin(), parameters.end(), unchanged.parameters().begin()));
    }

    void test_graphs()
    {
        const nn::NeuralNetwork cpu({3, 16, 4}, aid::tanh, initialization());
        constexpr std::size_t batch = 7;
        const auto inputs = cudatest::random(batch * cpu.input_size(), 83);
        for (const bool fused : {false, true})
        {
            gpu::Network network(cpu, {gpu::device(), fused});
            auto graph = network.capture_forward(batch);
            std::vector<float> expected(batch * cpu.output_size()), outputs(expected.size());
            network.forward_batch(inputs, batch, expected);
            gpu::Buffer input(inputs.size()), output(outputs.size());
            input.upload(inputs);
            const auto &s = gpu::Stream::current();
            gpu::detail::copy_device(reinterpret_cast<gpu::detail::CUdeviceptr>(graph.input),
                                     reinterpret_cast<gpu::detail::CUdeviceptr>(input.data()), inputs.size() * sizeof(float), s);
            gpu::debug::reset_counters();
            graph.graph.replay();
            CHECK(gpu::debug::launches() == 1);
            gpu::detail::copy_device(reinterpret_cast<gpu::detail::CUdeviceptr>(output.data()),
                                     reinterpret_cast<gpu::detail::CUdeviceptr>(graph.output), outputs.size() * sizeof(float), s);
            output.download(outputs);
            cudatest::expect_close(outputs, expected, 1e-5, 1e-6, "captured inference");

            gpu::NetworkBatch population(cpu, 2, {gpu::device(), fused});
            auto population_graph = population.capture_forward(batch, true);
            expected.resize(expected.size() * 2);
            outputs.resize(expected.size());
            output.resize(outputs.size());
            population.forward(inputs, batch, expected, true);
            gpu::detail::copy_device(reinterpret_cast<gpu::detail::CUdeviceptr>(population_graph.input),
                                     reinterpret_cast<gpu::detail::CUdeviceptr>(input.data()), inputs.size() * sizeof(float), s);
            gpu::debug::reset_counters();
            population_graph.graph.replay();
            CHECK(gpu::debug::launches() == 1);
            gpu::detail::copy_device(reinterpret_cast<gpu::detail::CUdeviceptr>(output.data()),
                                     reinterpret_cast<gpu::detail::CUdeviceptr>(population_graph.output), outputs.size() * sizeof(float), s);
            output.download(outputs);
            cudatest::expect_close(outputs, expected, 1e-5, 1e-6, "captured population inference");
        }
    }
}

int main()
{
    if (!cudatest::gpu_ready())
        return cudatest::skip_or_fail("test_cuda_network");
    return test::run({{"layered forward", test_layered}, {"fused forward", test_fused}, {"every scalar activation", test_scalar_activations},
                      {"network contracts", test_network_contracts}, {"cross-stream network", test_network_streams},
                      {"population forward", test_population}, {"population fitness", test_population_fitness},
                      {"training", test_training}, {"training options", test_training_options}, {"network graphs", test_graphs}});
}

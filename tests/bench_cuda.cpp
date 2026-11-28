#include "cuda_test_util.hpp"
#include "bench_util.hpp"

namespace
{
    namespace gpu = nn::cuda;
    namespace raw = nn::backend::cuda;

    template <typename Fn>
    bench::Result measure_gpu(long long iterations, Fn fn, const gpu::Stream &s = gpu::Stream::current())
    {
        fn();
        gpu::Event begin(s.device()), end(s.device());
        double samples[5];
        for (double &sample : samples)
        {
            begin.record(s);
            for (long long i = 0; i < iterations; ++i)
                fn();
            end.record(s);
            end.synchronize();
            sample = double(begin.elapsed_ms(end)) * 1.0e6 / double(iterations);
        }
        std::sort(samples, samples + 5);
        return {samples[2], 0.0};
    }

    void bench_gemm()
    {
        std::puts("\n-- GPU GEMM (C = A B, square n)");
        const bool have_blas = raw::cublas_available();
        for (const std::size_t n : {256u, 1024u, 4096u})
        {
            gpu::Buffer a(n * n), b(n * n), c(n * n);
            raw::fill(a.data(), 0.5625f, a.size());
            raw::fill(b.data(), -0.1875f, b.size());
            const auto run = [&] {
                raw::gemm(n, n, n, {a.data(), static_cast<std::ptrdiff_t>(n), 1},
                          {b.data(), static_cast<std::ptrdiff_t>(n), 1}, c.data(), n);
            };
            const auto iterations = n == 4096 ? 4 : 30;
            const double flops = 2.0 * double(n) * double(n) * double(n);
            raw::set_gemm(raw::Gemm::builtin);
            const auto builtin = measure_gpu(iterations, run);
            const std::string name = "GPU GEMM n=" + std::to_string(n);
            bench::report(name + " builtin FP32", builtin, flops, "GFLOP/s");
            if (have_blas)
            {
                raw::set_gemm(raw::Gemm::cublas);
                const auto blas = measure_gpu(iterations, run);
                bench::report(name + " cuBLAS FP32", blas, flops, "GFLOP/s");
                std::printf("  builtin/cuBLAS FP32 throughput %.1f%%\n", 100.0 * blas.ns_per_op / builtin.ns_per_op);
                raw::set_tf32(true);
                bench::report(name + " cuBLAS TF32", measure_gpu(iterations, run), flops, "GFLOP/s");
                raw::set_tf32(false);
            }
        }
        raw::set_gemm(raw::Gemm::automatic);
    }

    void bench_elementwise()
    {
        std::puts("\n-- GPU elementwise");
        constexpr std::size_t n = 16u << 20;
        gpu::Buffer x(n), y(n);
        raw::fill(x.data(), 0.1875f, n);
        namespace aid = nn::activation_id;
        for (const unsigned id : {aid::sigmoid, aid::tanh, aid::gelu, aid::swish})
        {
            const auto p = nn::activations::resolve(id, {}).params;
            const auto elapsed = measure_gpu(12, [&] { raw::activation_forward(id, x.data(), y.data(), n, p.data(), p.size()); });
            bench::report(std::string("GPU ") + nn::activations::info(id).name + " n=16M", {elapsed.ns_per_op / n, 0.0});
        }
        const auto flat = raw::layout_of({n}, {1});
        bench::report("GPU copy n=16M", measure_gpu(12, [&] { raw::copy_strided(flat, y.data(), flat, x.data()); }),
                      2.0 * n * sizeof(float), "GB/s");
    }

// Level-1 workloads from docs/cuda-plan.md. Included by bench_cuda.cpp.
namespace
{
    namespace level1_gpu = nn::cuda;

    template <typename Work>
    double network_wall_ms(unsigned iterations, const Work &work)
    {
        return bench::measure(iterations, work).ns_per_op * 1e-6;
    }

    template <typename Enqueue>
    double network_device_ms(unsigned iterations, const Enqueue &enqueue)
    {
        return measure_gpu(iterations, enqueue).ns_per_op * 1e-6;
    }

    void network_timing(const std::string &name, double cpu, double gpu)
    {
        std::printf("%-44s %11.6f ms CPU %11.6f ms GPU %8.2fx\n", name.c_str(), cpu, gpu, cpu / gpu);
        std::fflush(stdout);
    }

    void bench_level1_forward(const nn::NeuralNetwork &cpu, const char *name, std::size_t rows, const char *full_shape)
    {
        level1_gpu::Network gpu(cpu);
        const std::vector<float> inputs(cpu.input_size() * rows, 0.1f);
        std::vector<float> outputs(cpu.output_size() * rows);
        level1_gpu::Buffer gpu_inputs(inputs.size()), gpu_outputs(outputs.size());
        gpu_inputs.upload(inputs);
        const auto cpu_ms = network_wall_ms(5, [&] { cpu.forward_batch(inputs, rows, outputs, {32, 0}); });
        const auto gpu_ms = network_device_ms(10, [&] { gpu.forward_batch_device(gpu_inputs.data(), rows, gpu_outputs.data()); });
        network_timing(name, cpu_ms, gpu_ms);

        std::size_t crossover = 0;
        for (const std::size_t batch : {1, 32, 128, 512, 1024, 4096})
        {
            const nn::Span<const float> x(inputs.data(), batch * cpu.input_size());
            const nn::Span<float> y(outputs.data(), batch * cpu.output_size());
            const auto host_cpu = network_wall_ms(batch < 100 ? 30 : 5, [&] { cpu.forward_batch(x, batch, y, {32, 0}); });
            const auto host_gpu = network_wall_ms(5, [&] { gpu.forward_batch(x, batch, y); });
            network_timing(std::string(batch == 1 ? "B8 " : "Host forward ") + full_shape + " batch=" + std::to_string(batch), host_cpu, host_gpu);
            if (!crossover && host_gpu <= host_cpu)
                crossover = batch;
        }
        std::printf("Host forward %s crossover batch %s\n", full_shape,
                    crossover ? std::to_string(crossover).c_str() : "not observed through 4096");

        for (const std::size_t batch : {1, 256})
        {
            auto graph = gpu.capture_forward(batch);
            const auto &stream = level1_gpu::Stream::current();
            level1_gpu::detail::copy_device(reinterpret_cast<level1_gpu::detail::CUdeviceptr>(graph.input),
                                             reinterpret_cast<level1_gpu::detail::CUdeviceptr>(gpu_inputs.data()),
                                             batch * cpu.input_size() * sizeof(float), stream);
            const auto eager = network_device_ms(30, [&] { gpu.forward_batch_device(gpu_inputs.data(), batch, gpu_outputs.data()); });
            const auto captured = network_device_ms(30, [&] { graph.graph.replay(); });
            std::printf("Graph %s batch=%zu %.6f ms eager %.6f ms replay\n", full_shape, batch, eager, captured);
        }
    }

    void bench_level1_population(const nn::NeuralNetwork &game)
    {
        constexpr std::size_t count = 4096, batch = 64;
        nn::evolution::Options options;
        options.population = count;
        nn::evolution::Population<> pop(game, options);
        level1_gpu::NetworkBatch population(game, count);
        std::vector<float> inputs;
        std::vector<float> sample{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f};
        for (std::size_t row = 0; row < batch; ++row)
        {
            sample[row % sample.size()] += 0.01f;
            inputs.insert(inputs.end(), sample.begin(), sample.end());
        }
        std::vector<float> outputs(count * batch * game.output_size());
        level1_gpu::Buffer gpu_inputs(inputs.size()), gpu_outputs(outputs.size());
        gpu_inputs.upload(inputs);
        population.upload(pop.individuals());
        const auto resident = network_device_ms(5, [&] {
            population.forward_device(gpu_inputs.data(), batch, gpu_outputs.data(), true);
        });
        const unsigned previous_threads = nn::runtime::max_threads();
        nn::runtime::set_max_threads(32);
        const auto cpu = network_wall_ms(3, [&] {
            pop.evaluate([&](const nn::NeuralNetwork &net) {
                float out[9];
                double score = 0;
                auto &workspace = nn::runtime::thread_workspace();
                for (std::size_t row = 0; row < batch; ++row)
                {
                    net.forward({inputs.data() + row * 9, 9}, {out, 9}, workspace);
                    score += out[0];
                }
                return score;
            });
        });
        nn::runtime::set_max_threads(previous_threads);
        const auto elapsed = network_wall_ms(3, [&] {
            pop.evaluate_all([&](const std::vector<nn::NeuralNetwork> &networks, std::vector<double> &scores) {
                population.upload(networks);
                population.forward(inputs, batch, outputs, true);
                for (std::size_t n = 0; n < count; ++n)
                {
                    double score = 0;
                    for (std::size_t row = 0; row < batch; ++row)
                        score += outputs[(n * batch + row) * 9];
                    scores[n] = score;
                }
            });
        });
        network_timing("B4 population 4096 x 64 resident forward", cpu, resident);
        network_timing("B4 population 4096 x 64 with transfer/score", cpu, elapsed);
    }

    void bench_level1_training(const nn::InitializationOptions &initialization)
    {
        const nn::NeuralNetwork model({64, 128, 128, 10}, nn::activation_id::relu, nn::activation_id::linear, initialization);
        std::size_t crossover = 0;
        for (const std::size_t rows : {32, 128, 512, 1024, 4096})
        {
            auto cpu = model;
            level1_gpu::Network gpu(cpu);
            std::vector<nn::TrainingSample> samples(rows, {std::vector<float>(64, 0.1f), std::vector<float>(10, 0.2f)});
            nn::TrainingOptions cpu_options, gpu_options;
            cpu_options.learning_rate = gpu_options.learning_rate = 0.001;
            cpu_options.optimizer = nn::optimizers::adam();
            gpu_options.optimizer = nn::optimizers::adam();
            const auto cpu_ms = network_wall_ms(3, [&] { cpu.train_batch(samples, cpu_options); });
            const auto gpu_ms = network_wall_ms(3, [&] { gpu.train_batch(samples, gpu_options); });
            network_timing("B5 train_batch {64,128,128,10} batch=" + std::to_string(rows), cpu_ms, gpu_ms);
            if (!crossover && gpu_ms <= cpu_ms)
                crossover = rows;
        }
        std::printf("B5 training crossover batch %s\n", crossover ? std::to_string(crossover).c_str() : "not observed through 4096");
    }

    void bench_networks()
    {
        nn::InitializationOptions init;
        init.seed = 4;
        init.weight_limits = {-0.1f, 0.1f};
        const nn::NeuralNetwork wide({64, 256, 256, 10}, nn::activation_id::relu, init);
        const nn::NeuralNetwork game({9, 16, 16, 9}, nn::activation_id::relu, init);
        bench_level1_forward(wide, "B2 wide batch 4096 device-resident", 4096, "{64,256,256,10}");
        bench_level1_forward(game, "B3 small batch 65536 device-resident", 65536, "{9,16,16,9}");
        bench_level1_population(game);
        bench_level1_training(init);
    }
}
void bench_models()
    {
        std::puts("\n-- Model workloads, device-resident inputs");
        nn::models::LanguageModelOptions options;
        options.dim = 256;
        options.layers = 4;
        options.vocabulary = 512;
        options.block.attention.heads = 8;
        nn::Module::seed(42);
        nn::models::TransformerLM cpu(options);
        nn::Module::seed(42);
        nn::models::TransformerLM model(options);
        model.to(gpu::device());
        std::vector<std::size_t> ids(129);
        std::mt19937 rng(3);
        for (auto &token : ids)
            token = rng() % options.vocabulary;
        const std::vector<std::size_t> prompt(ids.begin(), ids.end() - 1);
        {
            nn::autograd::NoGradGuard no_grad;
            const auto host = bench::measure(5, [&] { bench::keep(cpu.logits(prompt, 1)); });
            const auto device = measure_gpu(5, [&] { bench::keep(model.logits(prompt, 1)); });
            bench::report("B6 Transformer LM CPU 128-token forward", host);
            bench::report("B6 Transformer LM CUDA 128-token forward", device);
            std::printf("  CUDA forward speed-up %.2fx\n", host.ns_per_op / device.ns_per_op);
        }
        auto opt = nn::optimizers::adam(model.trainable_parameters(), 1e-3);
        auto host_opt = nn::optimizers::adam(cpu.trainable_parameters(), 1e-3);
        const auto step = [&](nn::models::TransformerLM &m, nn::optimizers::TensorOptimizer &o) {
            o.zero_grad();
            auto loss = m.loss(ids, 1);
            loss.backward();
            o.step();
            bench::keep(loss.item());
        };
        const auto host_training = bench::measure(3, [&] { step(cpu, host_opt); });
        const auto train = measure_gpu(3, [&] { step(model, opt); });
        bench::report("B6 Transformer LM CPU training step", host_training);
        bench::report("B6 Transformer LM CUDA training step", train);
        std::printf("  CUDA training speed-up %.2fx\n", host_training.ns_per_op / train.ns_per_op);
        bench::report("CUDA Transformer LM KV-cache generation (64 tokens)", measure_gpu(1, [&] {
            bench::keep(nn::models::generate(model, {1, 2, 3, 4}, 64, {}, rng));
        }));
        for (const std::size_t batch : {32u, 512u})
        {
            const auto device = gpu::device();
            nn::layers::Sequential mlp, cnn;
            mlp.emplace<nn::layers::Linear>(64, 128);
            mlp.emplace<nn::layers::Activation>(nn::activation_id::relu);
            mlp.emplace<nn::layers::Linear>(128, 10);
            cnn.emplace<nn::layers::Conv2d>(1, 8, 3, nn::ops::Conv2dOptions{1, 1});
            cnn.emplace<nn::layers::BatchNorm>(8);
            cnn.emplace<nn::layers::Activation>(nn::activation_id::relu);
            cnn.emplace<nn::layers::MaxPool2d>(2);
            cnn.emplace<nn::layers::Flatten>();
            cnn.emplace<nn::layers::Linear>(8 * 4 * 4, 10);
            const auto input = nn::Tensor::full({batch, 64}, 0.125f, device);
            const std::vector<std::size_t> labels(batch, 2);
            const std::pair<const char *, nn::layers::Sequential *> networks[]{{"MLP", &mlp}, {"CNN", &cnn}};
            for (const auto &entry : networks)
            {
                auto &network = *entry.second;
                network.to(device);
                auto optimizer = nn::optimizers::adam(network.trainable_parameters(), 1e-3);
                const auto x = entry.second == &cnn ? input.reshape({batch, 1, 8, 8}) : input;
                const auto elapsed = measure_gpu(3, [&] {
                    optimizer.zero_grad();
                    const auto loss = nn::ops::cross_entropy(network(x), labels);
                    loss.backward();
                    optimizer.step();
                    bench::keep(loss.item());
                });
                bench::report(std::string("CUDA ") + entry.first + " training batch=" + std::to_string(batch), elapsed);
            }
        }
    }
}

int main()
{
    if (!cudatest::gpu_ready())
        return cudatest::skip_or_fail("bench_cuda");
    if (!raw::cublas_available() && cudatest::required())
        return cudatest::skip_or_fail("bench_cuda", "cuBLAS not found under CUDA_PATH");
    const auto p = gpu::properties();
    std::printf("CUDA GPU %s (compute %d.%d, %d SMs)\n", p.name.c_str(), p.major, p.minor, p.multiprocessors);
    bench_gemm();
    bench_elementwise();
    bench_networks();
    bench_models();
}

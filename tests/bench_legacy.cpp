// Level-1 engine benchmarks. Build twice to compare the frozen baseline with the current library:
//   g++ -std=c++17 -O2 -static -DNN_BASELINE bench_legacy.cpp -o bench_baseline.exe
//   g++ -std=c++17 -O2 -static bench_legacy.cpp -o bench_current.exe
#ifdef NN_BASELINE
#include "reference/network_v1.hpp"
#else
#include "../nn.hpp"
#endif
#include "bench_util.hpp"

#include <vector>

namespace
{
    nn::NeuralNetwork make(std::vector<unsigned> widths, unsigned activation, unsigned seed = 1)
    {
        nn::InitializationOptions init;
        init.seed = seed;
        init.weight_limits = {-0.3f, 0.3f};
        return nn::NeuralNetwork(widths, activation, init);
    }

    std::vector<float> input(std::size_t n, float phase = 0.0f)
    {
        std::vector<float> x(n);
        for (std::size_t i = 0; i < n; ++i)
            x[i] = 0.5f * static_cast<float>(((i * 7 + 3) % 11)) / 11.0f - 0.2f + phase;
        return x;
    }

    void bench_forward(const char *name, std::vector<unsigned> widths, long long iterations)
    {
        const auto net = make(widths, nn::activation_id::relu);
        const auto x = input(widths.front());
        double macs = 0;
        for (std::size_t i = 1; i < widths.size(); ++i)
            macs += double(widths[i - 1]) * widths[i];
        bench::report(std::string(name) + " forward(vector)", bench::measure(iterations, [&] {
            auto y = net.forward(x);
            bench::keep(y);
        }), 2 * macs, "GFLOP/s");
#ifdef NN_VERSION_MAJOR
        nn::Workspace ws;
        std::vector<float> y(widths.back());
        bench::report(std::string(name) + " forward(span, workspace)", bench::measure(iterations, [&] {
            net.forward(x, y, ws);
            bench::keep(y);
        }), 2 * macs, "GFLOP/s");
#endif
    }

    void bench_population()
    {
        constexpr int population = 4096, inputs = 64;
        std::vector<nn::NeuralNetwork> nets;
        for (int i = 0; i < population; ++i)
            nets.push_back(make({9, 16, 16, 9}, nn::activation_id::relu, static_cast<unsigned>(i + 1)));
        std::vector<std::vector<float>> xs;
        for (int i = 0; i < inputs; ++i)
            xs.push_back(input(9, 0.01f * static_cast<float>(i)));
        bench::report("population 4096x64 {9,16,16,9} forward(vector)", bench::measure(3, [&] {
            float total = 0;
            for (const auto &net : nets)
                for (const auto &x : xs)
                    total += net.forward(x)[0];
            bench::keep(total);
        }));
#ifdef NN_VERSION_MAJOR
        nn::Workspace ws;
        std::vector<float> y(9);
        bench::report("population 4096x64 forward(span, workspace)", bench::measure(3, [&] {
            float total = 0;
            for (const auto &net : nets)
                for (const auto &x : xs)
                {
                    net.forward(x, y, ws);
                    total += y[0];
                }
            bench::keep(total);
        }));
#endif
    }

    void bench_train()
    {
        auto net = make({64, 128, 128, 10}, nn::activation_id::tanh);
        std::vector<nn::TrainingSample> batch;
        for (int i = 0; i < 32; ++i)
            batch.push_back({input(64, 0.02f * static_cast<float>(i)), std::vector<float>(10, 0.1f)});
        nn::TrainingOptions options;
        options.learning_rate = 1e-3;
        bench::report("train_batch {64,128,128,10} batch 32", bench::measure(20, [&] {
            bench::keep(net.train_batch(batch, options));
        }), 6.0 * 32 * (64 * 128 + 128 * 128 + 128 * 10), "GFLOP/s");
    }
}

int main()
{
#ifdef NN_BASELINE
    std::printf("== baseline (tests/reference/network_v1.hpp)\n");
#else
    std::printf("== current nn.hpp\n");
#endif
    bench_forward("game {9,16,16,9}", {9, 16, 16, 9}, 200000);
    bench_forward("medium {256,512,512,10}", {256, 512, 512, 10}, 2000);
    bench_forward("wide {1024,2048,1024}", {1024, 2048, 1024}, 100);
    bench_population();
    bench_train();
}

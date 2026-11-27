// Benchmarks for kernels, threading, tensors, transformers, graphs, evolution and int8.
// Build: g++ -std=c++17 -O2 -static bench_models.cpp -o bench_models.exe
#include "../nn.hpp"
#include "bench_util.hpp"

using nn::Tensor;
namespace ops = nn::ops;
using nn::backend::cpu::Isa;

namespace
{
    std::mt19937 rng(5);

    std::vector<Isa> isas()
    {
        std::vector<Isa> v{Isa::scalar};
        if (nn::backend::cpu::supported_isa() >= Isa::avx2)
            v.push_back(Isa::avx2);
        if (nn::backend::cpu::supported_isa() >= Isa::avx512)
            v.push_back(Isa::avx512);
        return v;
    }

    void bench_gemm()
    {
        std::printf("\n-- GEMM (C = A B, square n)\n");
        const unsigned all = nn::runtime::default_pool().size();
        for (Isa isa : isas())
            for (unsigned threads : {1u, all})
                for (std::size_t n : {64, 256, 1024})
                {
                    nn::backend::cpu::set_isa(isa);
                    nn::runtime::set_max_threads(threads);
                    std::vector<float> a(n * n, 0.5f), b(n * n, 0.25f), c(n * n);
                    const long long reps = n == 1024 ? 4 : n == 256 ? 100 : 3000;
                    const auto r = bench::measure(reps, [&] { nn::backend::cpu::matmul(a.data(), b.data(), c.data(), n, n, n); });
                    bench::report(std::string(nn::backend::cpu::isa_name(isa)) + " threads=" + std::to_string(threads) + " n=" + std::to_string(n), r,
                                  2.0 * double(n) * n * n, "GFLOP/s");
                }
        nn::backend::cpu::reset_isa();
        nn::runtime::set_max_threads(all);
    }

    void bench_level1_isa()
    {
        std::printf("\n-- Level-1 forward by instruction set (workspace path)\n");
        nn::InitializationOptions init;
        init.seed = 1;
        for (auto widths : {std::vector<unsigned>{9, 16, 16, 9}, std::vector<unsigned>{256, 512, 512, 10}})
        {
            const nn::NeuralNetwork net(widths, nn::activation_id::relu, init);
            std::vector<float> x(widths.front(), 0.3f), y(widths.back());
            nn::Workspace ws;
            for (Isa isa : isas())
            {
                nn::backend::cpu::set_isa(isa);
                const auto r = bench::measure(widths[0] == 9 ? 200000 : 2000, [&] { net.forward(x, y, ws); });
                bench::report(std::string(widths[0] == 9 ? "game net " : "medium net ") + nn::backend::cpu::isa_name(isa), r);
            }
        }
        nn::backend::cpu::reset_isa();
    }

    void bench_batch_and_population()
    {
        std::printf("\n-- Batch inference and evolution, 1 thread vs all threads\n");
        const unsigned all = nn::runtime::default_pool().size();
        nn::InitializationOptions init;
        init.seed = 2;
        const nn::NeuralNetwork net({64, 256, 256, 10}, nn::activation_id::relu, init);
        const std::size_t rows = 4096;
        std::vector<float> xs(rows * 64, 0.1f), ys(rows * 10);
        for (unsigned threads : {1u, all})
        {
            nn::runtime::set_max_threads(threads);
            const auto r = bench::measure(5, [&] { net.forward_batch(xs, rows, ys); });
            bench::report("forward_batch 4096 x {64,256,256,10} threads=" + std::to_string(threads), r, double(rows), "Mrows/s x1e-3");
        }
        // Small game networks: one generation of fitness evaluation for 4096 individuals.
        const nn::NeuralNetwork game({9, 16, 16, 9}, nn::activation_id::relu, init);
        nn::evolution::Options o;
        o.population = 4096;
        nn::evolution::Population<> pop(game, o);
        const auto fitness = [](const nn::NeuralNetwork &n) {
            nn::Workspace &ws = nn::runtime::thread_workspace();
            float in[9] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}, out[9];
            double total = 0;
            for (int i = 0; i < 64; ++i)
            {
                in[i % 9] += 0.01f;
                n.forward(nn::Span<const float>(in, 9), nn::Span<float>(out, 9), ws);
                total += out[0];
            }
            return total;
        };
        for (unsigned threads : {1u, all})
        {
            nn::runtime::set_max_threads(threads);
            const auto r = bench::measure(3, [&] { pop.evaluate(fitness); });
            bench::report("population 4096 x 64 evals threads=" + std::to_string(threads), r);
        }
        nn::runtime::set_max_threads(all);
        bench::report("next_generation (4096, mutation + crossover)", bench::measure(5, [&] { pop.next_generation(); }));
    }

    void bench_quantization()
    {
        std::printf("\n-- int8 vs float32 inference (single vector)\n");
        nn::InitializationOptions init;
        init.seed = 3;
        const nn::NeuralNetwork net({1024, 2048, 1024}, nn::activation_id::relu, init);
        const nn::quantization::Network q(net);
        std::vector<float> x(1024, 0.2f), y(1024);
        nn::Workspace ws;
        bench::report("float32 {1024,2048,1024}", bench::measure(200, [&] { net.forward(x, y, ws); }), 2.0 * 2 * 1024 * 2048, "GFLOP/s");
        bench::report("int8    {1024,2048,1024}", bench::measure(200, [&] { q.forward(x, y, ws); }), 2.0 * 2 * 1024 * 2048, "GOP/s");
    }

    void bench_graph()
    {
        std::printf("\n-- Graph: compiled plan vs tensor path (batch 32, 3 linear layers + residual)\n");
        nn::Graph g;
        const auto x = g.input(256);
        Tensor w1 = Tensor::rand({256, 256}, rng, -0.06f, 0.06f), w2 = Tensor::rand({256, 256}, rng, -0.06f, 0.06f), w3 = Tensor::rand({10, 256}, rng);
        const auto h = g.activation(g.linear(x, w1), nn::activation_id::gelu);
        const auto r = g.add(g.activation(g.linear(h, w2), nn::activation_id::gelu), h);
        g.output(g.linear(g.layer_norm(r), w3));
        const auto plan = g.compile();
        const Tensor input = Tensor::rand({32, 256}, rng);
        std::vector<float> out(32 * 10);
        nn::Workspace ws;
        bench::report("plan.run (workspace)", bench::measure(2000, [&] { plan.run({input.data()}, 32, {out.data()}, ws); }));
        bench::report("graph.forward (tensors, no grad)", bench::measure(2000, [&] {
            nn::autograd::NoGradGuard guard;
            bench::keep(g.forward({input}));
        }));
    }

    void bench_transformer()
    {
        std::printf("\n-- Transformer LM (dim 256, 4 layers, 8 heads, vocab 512)\n");
        nn::models::LanguageModelOptions o;
        o.vocabulary = 512, o.dim = 256, o.layers = 4;
        o.block.attention.heads = 8;
        nn::models::TransformerLM lm(o);
        std::vector<std::size_t> ids(128);
        for (std::size_t i = 0; i < ids.size(); ++i)
            ids[i] = (i * 37) % 512;
        {
            nn::autograd::NoGradGuard guard;
            lm.eval();
            bench::report("forward 1 x 128 tokens", bench::measure(10, [&] { bench::keep(lm.logits(ids, 1)); }), 128.0, "tokens/us x1e-3");
        }
        lm.train();
        auto opt = nn::optimizers::adam(lm.trainable_parameters(), 1e-4);
        bench::report("train step 1 x 128 tokens", bench::measure(5, [&] {
            opt.zero_grad();
            Tensor l = lm.loss(ids, 1);
            l.backward();
            opt.step();
        }));
        // Generation: KV cache (one position per step) vs recomputing the whole prefix.
        std::mt19937 gen(1);
        const std::vector<std::size_t> prompt(ids.begin(), ids.begin() + 16);
        const auto cached = bench::measure(3, [&] { bench::keep(nn::models::generate(lm, prompt, 64, {0.0f}, gen)); });
        bench::report("generate 64 tokens with KV cache", cached, 64.0 * 1e-3, "tokens/ms x1e-3");
        const auto recompute = bench::measure(1, [&] {
            nn::autograd::NoGradGuard guard;
            std::vector<std::size_t> seq = prompt;
            for (int i = 0; i < 64; ++i)
            {
                const Tensor z = lm.logits(seq, 1).contiguous();
                seq.push_back(nn::models::sample(z.data() + z.numel() - 512, 512, {0.0f}, gen));
            }
            bench::keep(seq);
        });
        bench::report("generate 64 tokens recomputing the prefix", recompute);
        std::printf("   KV cache speed-up: %.1fx\n", recompute.ns_per_op / cached.ns_per_op);
    }
}

int main()
{
    std::printf("CPU kernels: %s, %u threads in the pool\n", nn::backend::cpu::isa_name(nn::backend::cpu::supported_isa()),
                nn::runtime::default_pool().size());
    bench_gemm();
    bench_level1_isa();
    bench_batch_and_population();
    bench_quantization();
    bench_graph();
    bench_transformer();
}

// Level 2-4 tests: modules and models, transformer and generation, graphs and execution
// plans, evolution and int8 quantization.
#include "../nn.hpp"
#include "test_util.hpp"

#include <sstream>

using nn::Tensor;
namespace ops = nn::ops;
namespace layers = nn::layers;

namespace
{
    std::mt19937 rng(77);

    // Finite-difference check of d loss / d parameters for a module.
    void check_module_gradients(const char *what, nn::Module &module, const std::function<Tensor()> &loss, std::size_t max_checks = 40,
                                double tol = 3e-2, float eps = 1e-2f)
    {
        module.zero_grad();
        loss().backward();
        std::size_t checked = 0;
        for (auto &p : module.parameters())
        {
            const Tensor g = p.value.grad();
            CHECK(g.defined());
            const std::size_t stride = std::max<std::size_t>(1, p.value.numel() / 6);
            for (std::size_t i = 0; i < p.value.numel() && checked < max_checks; i += stride, ++checked)
            {
                float &w = p.value.data()[i];
                const float original = w;
                double up, down;
                {
                    nn::autograd::NoGradGuard guard;
                    w = original + eps;
                    up = loss().item();
                    w = original - eps;
                    down = loss().item();
                }
                w = original;
                const double numeric = (up - down) / (2.0 * eps);
                if (!(std::abs(numeric - g.data()[i]) <= tol * (1 + std::abs(numeric))))
                    throw test::Failure(std::string(what) + ": " + p.name + "[" + std::to_string(i) + "] analytic " + std::to_string(g.data()[i]) +
                                        " numeric " + std::to_string(numeric));
            }
        }
    }

    void test_mlp_training()
    {
        nn::Module::seed(1);
        nn::models::MLP mlp({2, 16, 1}, nn::activation_id::tanh);
        const Tensor x = Tensor::from({4, 2}, {0, 0, 0, 1, 1, 0, 1, 1}), y = Tensor::from({4, 1}, {0, 1, 1, 0});
        auto opt = nn::optimizers::adam(mlp.trainable_parameters(), 0.05);
        double first = 0, last = 0;
        for (int step = 0; step < 400; ++step)
        {
            opt.zero_grad();
            Tensor loss = ops::mse(mlp(x), y);
            loss.backward();
            opt.step();
            (step == 0 ? first : last) = loss.item();
        }
        CHECK(last < 0.01 && last < first / 10);
        // Frozen parameters do not change.
        mlp.freeze();
        CHECK(mlp.trainable_parameters().empty());
    }

    void test_cnn_and_recurrent()
    {
        nn::Module::seed(2);
        layers::Sequential cnn;
        cnn.emplace<layers::Conv2d>(1, 3, 3, ops::Conv2dOptions{1, 1, 1});
        cnn.emplace<layers::BatchNorm>(3);
        cnn.emplace<layers::Activation>(nn::activation_id::relu);
        cnn.emplace<layers::MaxPool2d>(2);
        cnn.emplace<layers::Flatten>();
        cnn.emplace<layers::Linear>(3 * 3 * 3, 2);
        const Tensor images = Tensor::rand({2, 1, 6, 6}, rng);
        const auto loss = [&] { return ops::cross_entropy(cnn(images), {0, 1}); };
        check_module_gradients("cnn", cnn, loss);
        cnn.eval();
        CHECK(cnn(images).shape() == (nn::Shape{2, 2}));

        for (auto cell : {layers::Cell::rnn, layers::Cell::lstm, layers::Cell::gru})
        {
            layers::Recurrent rnn(cell, 3, 4);
            const Tensor seq = Tensor::rand({2, 5, 3}, rng);
            const Tensor target = Tensor::rand({2, 5, 4}, rng);
            check_module_gradients("recurrent", rnn, [&] { return ops::mse(rnn(seq), target); });
            CHECK(rnn.last_state()[0].shape() == (nn::Shape{2, 4}));
        }
    }

    nn::models::LanguageModelOptions small_lm(std::size_t kv_heads = 0, std::size_t experts = 0)
    {
        nn::models::LanguageModelOptions o;
        o.vocabulary = 11;
        o.dim = 16;
        o.layers = 2;
        o.block.attention.heads = 4;
        o.block.attention.kv_heads = kv_heads;
        o.block.experts = experts;
        o.block.ffn_hidden = 24;
        return o;
    }

    void test_transformer_gradients_and_cache()
    {
        for (auto [kv, experts] : {std::pair<std::size_t, std::size_t>{0, 0}, {2, 0}, {0, 3}})
        {
            nn::Module::seed(3);
            nn::models::TransformerLM lm(small_lm(kv, experts));
            const std::vector<std::size_t> ids{1, 5, 2, 7, 3, 9, 4, 0, 6, 8};
            // Embeddings start near 0.02 in size and RMSNorm rescales them, so use a small step.
            check_module_gradients("transformer", lm, [&] { return lm.loss(ids, 2); }, 60, 3e-2, 1e-3f);

            // KV-cached logits equal full recomputation at every position.
            nn::autograd::NoGradGuard guard;
            lm.eval();
            const std::vector<std::size_t> seq{3, 1, 4, 1, 5, 9};
            const Tensor full = lm.logits(seq, 1);
            layers::KVCache cache;
            Tensor step = lm.logits({seq[0], seq[1]}, 1, &cache);
            for (std::size_t t = 0; t < 2; ++t)
                for (std::size_t v = 0; v < 11; ++v)
                    CHECK_NEAR(step.at({0, t, v}), full.at({0, t, v}), 1e-4);
            for (std::size_t t = 2; t < seq.size(); ++t)
            {
                step = lm.logits({seq[t]}, 1, &cache);
                for (std::size_t v = 0; v < 11; ++v)
                    CHECK_NEAR(step.at({0, 0, v}), full.at({0, t, v}), 1e-4);
            }
            CHECK(cache.length() == seq.size());
        }
    }

    void test_language_model_training_and_generation()
    {
        nn::Module::seed(4);
        nn::models::ByteTokenizer tok;
        auto o = small_lm();
        o.vocabulary = tok.vocabulary();
        o.dim = 32;
        nn::models::TransformerLM lm(o);
        const std::string text = "abcabcabcabcabcabcabcabc";
        const auto ids = tok.encode(text);
        auto opt = nn::optimizers::adam(lm.trainable_parameters(), 3e-3);
        opt.set_schedule(nn::optimizers::warmup_cosine(10, 150, 0.1));
        opt.set_gradient_clipping(1.0);
        double first = 0, last = 0;
        for (int step = 0; step < 150; ++step)
        {
            opt.zero_grad();
            Tensor loss = lm.loss(ids, 1);
            loss.backward();
            opt.step();
            (step == 0 ? first : last) = loss.item();
        }
        CHECK(last < 0.2 && last < first / 10);
        std::mt19937 gen(1);
        const auto out = nn::models::generate(lm, tok.encode("abca"), 8, {0.0f}, gen); // greedy
        CHECK(tok.decode(out) == "abcabcabcabc");
        nn::models::SamplingOptions sampling;
        sampling.temperature = 0.8f, sampling.top_k = 5, sampling.top_p = 0.9f;
        CHECK(nn::models::generate(lm, tok.encode("ab"), 5, sampling, gen).size() == 7);

        // Save and load the trained state into a fresh model.
        std::stringstream file;
        nn::save_state(lm, file);
        nn::Module::seed(99);
        nn::models::TransformerLM copy(o);
        nn::load_state(copy, file);
        nn::autograd::NoGradGuard guard;
        lm.eval(), copy.eval();
        const auto a = lm.logits(ids, 1).to_vector(), b = copy.logits(ids, 1).to_vector();
        CHECK(a == b);
    }

    void test_shared_parameters()
    {
        // Two graph-level uses of one weight tensor accumulate both gradients.
        Tensor w = Tensor::rand({3, 3}, rng).requires_grad(true);
        const Tensor x = Tensor::rand({2, 3}, rng);
        ops::sum(ops::linear(ops::linear(x, w), w)).backward();
        const auto g = w.grad().to_vector();
        // Compare with two separate copies.
        Tensor w1 = w.clone().detach().requires_grad(true), w2 = w.clone().detach().requires_grad(true);
        ops::sum(ops::linear(ops::linear(x, w1), w2)).backward();
        for (std::size_t i = 0; i < g.size(); ++i)
            CHECK_NEAR(g[i], w1.grad().data()[i] + w2.grad().data()[i], 1e-5);
        // Tied embeddings are listed once.
        nn::models::TransformerLM lm(small_lm());
        std::size_t token_tables = 0;
        for (auto &p : lm.parameters())
            token_tables += p.name == "tokens.weight";
        CHECK(token_tables == 1);
    }

    void test_graph_and_plan()
    {
        // Two inputs, branches, a residual, shared weights, a custom op and a softmax output.
        nn::Graph g;
        const auto a = g.input(4), b = g.input(4);
        Tensor w1 = Tensor::rand({6, 4}, rng, -0.5f, 0.5f).requires_grad(true), b1 = Tensor::rand({6}, rng).requires_grad(true);
        Tensor w2 = Tensor::rand({4, 6}, rng, -0.5f, 0.5f).requires_grad(true);
        const auto h1 = g.activation(g.linear(a, w1, b1), nn::activation_id::gelu);
        const auto h2 = g.activation(g.linear(b, w1, b1), nn::activation_id::tanh); // shared weights
        const auto merged = g.add(g.linear(h1, w2), g.linear(h2, w2));
        const auto residual = g.add(merged, g.scale(a, 1.0f)); // identity scale is removed
        const auto normed = g.layer_norm(residual);
        const auto joined = g.concat({normed, g.slice(h1, 1, 3)});
        const auto squared = g.custom({joined}, 6, [](const std::vector<const float *> &in, float *out) {
            for (int i = 0; i < 6; ++i)
                out[i] = in[0][i] * in[0][i];
        }, [](const std::vector<Tensor> &in) { return ops::square(in[0]); });
        g.output(g.layer_activation(squared, nn::activation_id::softmax));
        g.output(h2);

        const auto plan = g.compile();
        CHECK(plan.describe().find("linear+gelu") != std::string::npos); // fusion happened
        CHECK(plan.slot_count() < g.nodes().size());                     // buffers were shared

        const std::size_t batch = 5;
        const Tensor xa = Tensor::rand({batch, 4}, rng), xb = Tensor::rand({batch, 4}, rng);
        const auto expected = g.forward({xa, xb});
        std::vector<float> out0(batch * 6), out1(batch * 6);
        nn::Workspace ws;
        plan.run({xa.data(), xb.data()}, batch, {out0.data(), out1.data()}, ws);
        for (std::size_t i = 0; i < out0.size(); ++i)
            CHECK_NEAR(out0[i], expected[0].contiguous().data()[i], 1e-5);
        for (std::size_t i = 0; i < out1.size(); ++i)
            CHECK_NEAR(out1[i], expected[1].contiguous().data()[i], 1e-5);
        std::vector<float> p0(batch * 6), p1(batch * 6);
        plan.run_parallel({xa.data(), xb.data()}, batch, {p0.data(), p1.data()});
        CHECK(p0 == out0);

        // The tensor path trains: gradients reach the shared weights.
        ops::sum(expected[0]).backward();
        CHECK(w1.grad().defined() && w2.grad().defined());

        // Regression: a narrow output stored in a reused, wider slot is copied by its own width.
        {
            nn::Graph n;
            const auto in = n.input(8);
            Tensor wa = Tensor::rand({8, 8}, rng), wb = Tensor::rand({8, 8}, rng), wc = Tensor::rand({2, 8}, rng);
            const auto first = n.activation(n.linear(in, wa), nn::activation_id::gelu);
            const auto second = n.add(n.activation(n.linear(first, wb), nn::activation_id::gelu), first);
            n.output(n.linear(n.layer_norm(second), wc));
            const auto p = n.compile();
            const Tensor xi = Tensor::rand({3, 8}, rng);
            std::vector<float> got(3 * 2 + 16, -7.0f); // guard values after the real output
            p.run({xi.data()}, 3, {got.data()}, ws);
            const auto want = n.forward({xi})[0].contiguous();
            for (std::size_t i = 0; i < 6; ++i)
                CHECK_NEAR(got[i], want.data()[i], 1e-5);
            for (std::size_t i = 6; i < got.size(); ++i)
                CHECK(got[i] == -7.0f);
        }

        // A recurrent graph: h' = tanh(W x + U h), run step by step through the plan.
        nn::Graph r;
        const auto x = r.input(2), h = r.state(3);
        Tensor wx = Tensor::rand({3, 2}, rng), wh = Tensor::rand({3, 3}, rng);
        const auto next = r.activation(r.add(r.linear(x, wx), r.linear(h, wh)), nn::activation_id::tanh);
        r.feedback(h, next);
        r.output(next);
        const auto rplan = r.compile();
        std::vector<std::vector<float>> steps{{0.1f, 0.2f}, {-0.3f, 0.5f}, {0.7f, -0.1f}};
        std::vector<std::vector<const float *>> inputs;
        for (auto &s : steps)
            inputs.push_back({s.data()});
        std::vector<std::vector<float>> states;
        const auto outs = rplan.run_sequence(inputs, 1, states, ws);
        Tensor state = Tensor::zeros({1, 3});
        for (std::size_t t = 0; t < steps.size(); ++t)
        {
            state = ops::tanh(ops::add(ops::linear(Tensor::from({1, 2}, steps[t]), wx), ops::linear(state, wh)));
            for (std::size_t i = 0; i < 3; ++i)
                CHECK_NEAR(outs[t][0][i], state.data()[i], 1e-6);
        }
    }

    double xor_fitness(const nn::NeuralNetwork &n)
    {
        const float table[4][3] = {{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
        nn::Workspace ws; // thread-safe: one per call
        std::vector<float> y(1);
        double error = 0;
        for (const auto &row : table)
        {
            n.forward(std::vector<float>{row[0], row[1]}, y, ws);
            error += (y[0] - row[2]) * (y[0] - row[2]);
        }
        return -error;
    }

    void test_evolution()
    {
        nn::InitializationOptions init;
        init.seed = 1;
        const nn::NeuralNetwork prototype({2u, 4u, 1u}, nn::activation_id::tanh, init);
        nn::evolution::Options o;
        o.population = 128, o.seed = 9, o.mutation_strength = 0.3f, o.elites = 4;
        nn::evolution::Population<> pop(prototype, o);
        pop.evolve(xor_fitness, 150);
        CHECK(pop.best_fitness() > -0.05);
        // Individuals share one compiled architecture.
        for (const auto &n : pop.individuals())
            CHECK(n.shares_architecture(prototype));
        // Same seed, same result (parallel evaluation does not change it).
        nn::evolution::Population<> again(prototype, o);
        again.evolve(xor_fitness, 150);
        CHECK(again.best_fitness() == pop.best_fitness());

        // Raw parameter vectors: minimize a shifted sphere function.
        nn::evolution::VectorGenome start{std::vector<float>(8, 0.0f)};
        nn::evolution::Options vo;
        vo.population = 64, vo.seed = 3, vo.selection = nn::evolution::Selection::rank, vo.crossover = nn::evolution::Crossover::arithmetic;
        nn::evolution::Population<nn::evolution::VectorGenome> vpop(start, vo);
        vpop.evolve([](const nn::evolution::VectorGenome &g) {
            double s = 0;
            for (float v : g.values)
                s += (v - 0.5) * (v - 0.5);
            return -s;
        }, 200);
        CHECK(vpop.best_fitness() > -0.01);

        // Architecture mutations: adding a neuron keeps the function.
        std::mt19937 r(5);
        nn::NeuralNetwork grown = prototype;
        for (int i = 0; i < 20 && grown.get_network().layers[1].neuron_count == 4; ++i)
            grown = nn::evolution::mutate_topology(prototype, r);
        if (grown.get_network().layers[1].neuron_count == 5)
            for (float a : {0.0f, 0.3f, 1.0f})
                CHECK_NEAR(grown.forward({a, 1 - a})[0], prototype.forward({a, 1 - a})[0], 1e-6);
        const auto mutated = nn::evolution::mutate_activation(prototype, {nn::activation_id::relu}, r);
        CHECK(mutated.parameter_count() == prototype.parameter_count());
        o.topology_mutation_rate = 0.2f, o.activation_mutation_rate = 0.2f, o.population = 32;
        nn::evolution::Population<> arch(prototype, o);
        arch.evolve(xor_fitness, 20);
        CHECK(std::isfinite(arch.best_fitness()));
    }

    void test_batched_fitness()
    {
        nn::evolution::Options options;
        options.population = 12;
        options.threads = 1;
        nn::NeuralNetwork prototype({2u, 3u, 1u}, nn::activation_id::relu);
        nn::evolution::Population<> serial(prototype, options), batch(prototype, options);
        const auto fitness = [](const nn::NeuralNetwork &net) { return double(net.parameters()[0]); };
        serial.evolve(fitness, 3);
        batch.evolve_all([&](const std::vector<nn::NeuralNetwork> &nets, std::vector<double> &out) {
            std::transform(nets.begin(), nets.end(), out.begin(), fitness);
        }, 3);
        CHECK(serial.fitness() == batch.fitness());
        const auto a = serial.best().parameters(), b = batch.best().parameters();
        CHECK(std::equal(a.begin(), a.end(), b.begin(), b.end()));
        CHECK_THROWS(std::invalid_argument, batch.evaluate_all([](const auto &, auto &out) { out.clear(); }));
    }

    void test_quantization()
    {
        nn::InitializationOptions init;
        init.seed = 2;
        init.matrix_initializer = nn::initializers::xavier_uniform();
        const nn::NeuralNetwork net({64u, 128u, 128u, 10u}, nn::activation_id::relu, init);
        const nn::quantization::Network q(net);
        CHECK(q.weight_bytes() * 3 < net.parameter_count() * 4); // about 4x smaller
        std::uniform_real_distribution<float> d(-1, 1);
        double worst = 0, scale = 0;
        for (int s = 0; s < 50; ++s)
        {
            std::vector<float> x(64);
            for (auto &v : x)
                v = d(rng);
            const auto a = net.forward(x), b = q.forward(x);
            for (std::size_t i = 0; i < a.size(); ++i)
                worst = std::max(worst, double(std::abs(a[i] - b[i]))), scale = std::max(scale, double(std::abs(a[i])));
        }
        CHECK(worst < 0.03 * std::max(scale, 1.0)); // int8 error stays within 3% of the output range
        nn::NetworkConfig with_attribute = net.get_network();
        with_attribute.layers[1].special_attributes = {{true, nn::attribute_id::scale_layer, {2.0f}}};
        CHECK_THROWS(std::invalid_argument, nn::quantization::Network{nn::NeuralNetwork(with_attribute)});
    }
}

int main()
{
    return test::run({
        {"MLP training with the tensor API, freezing", test_mlp_training},
        {"CNN, batch norm and recurrent cells (gradients)", test_cnn_and_recurrent},
        {"transformer gradients, GQA, MoE and KV cache", test_transformer_gradients_and_cache},
        {"language model training, generation and state files", test_language_model_training_and_generation},
        {"shared and tied parameters", test_shared_parameters},
        {"graphs: tensor path vs compiled plan, recurrent state", test_graph_and_plan},
        {"evolution: networks, vectors, architecture mutations", test_evolution},
        {"evolution: batched fitness", test_batched_fitness},
        {"int8 quantized inference", test_quantization},
    });
}

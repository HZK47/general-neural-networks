// Examples of the nn.hpp public API, from the simplest use to the most detailed control.
// Build: g++ -std=c++17 -O2 main.cpp -o demo   (MSVC: cl /std:c++17 /O2 /EHsc main.cpp)
#include "nn.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>

// ---- Level 1: networks for games, evolution and quick experiments ------------------------

void simple_network()
{
    std::printf("\n== Level 1: create, run, train, save\n");

    // A 9-16-16-9 network with ReLU activations and random weights.
    nn::NeuralNetwork model({9, 16, 16, 9}, nn::activation_id::relu);
    const std::vector<float> board{1, 0, 0, 0, -1, 0, 0, 0, 1};
    const std::vector<float> scores = model.forward(board);
    const auto best_move = std::max_element(scores.begin(), scores.end()) - scores.begin();
    std::printf("best move: square %d (score %.4f)\n", int(best_move), scores[std::size_t(best_move)]);

    // Allocation-free inference for hot loops: reuse a workspace and output buffer.
    nn::Workspace workspace;
    std::vector<float> out(9);
    model.forward(board, out, workspace);

    // Supervised training: learn y = sin(x0) * x1 with mini-batches and Adam.
    nn::InitializationOptions init;
    init.seed = 42;
    init.matrix_initializer = nn::initializers::xavier_uniform();
    // tanh hidden layer, linear output (targets reach beyond tanh's range of [-1, 1]).
    nn::NeuralNetwork regressor({2, 32, 1}, nn::activation_id::tanh, nn::activation_id::linear, init);
    std::vector<nn::TrainingSample> data;
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    for (int i = 0; i < 256; ++i)
    {
        const float a = uniform(rng), b = uniform(rng);
        data.push_back({{a, b}, {std::sin(a) * b}});
    }
    nn::TrainingOptions training;
    training.optimizer = nn::optimizers::adam();
    training.learning_rate = 0.01;
    const double before = regressor.differentiate(data).loss;
    const double after = regressor.fit(data, 300, 32, training);
    std::printf("regression MSE %.4f -> %.4f\n", before, after);

    // Saving and loading (NNMODEL format; files from the original library still load).
    std::stringstream file;
    regressor.save(file);
    const nn::NeuralNetwork restored = nn::NeuralNetwork::load(file);
    std::printf("restored prediction %.4f (target %.4f)\n", restored.forward({1.0f, 1.5f})[0], std::sin(1.0f) * 1.5f);
}

void evolution()
{
    std::printf("\n== Level 1: evolve a network without gradients\n");
    // Fitness: how well the network computes XOR (higher is better).
    const auto fitness = [](const nn::NeuralNetwork &n) {
        const float table[4][3] = {{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
        double error = 0.0;
        for (const auto &row : table)
        {
            const float y = n.forward({row[0], row[1]})[0];
            error += (y - row[2]) * (y - row[2]);
        }
        return -error;
    };
    nn::evolution::Options options;
    options.population = 128;
    options.seed = 7;                 // reproducible
    options.mutation_strength = 0.3f; // fitness runs in parallel on all cores
    nn::InitializationOptions init;
    init.seed = 7;
    nn::evolution::Population<> population(nn::NeuralNetwork({2, 4, 1}, nn::activation_id::tanh, init), options);
    population.evolve(fitness, 150, [](std::size_t generation, double best) {
        if (generation % 50 == 0)
            std::printf("generation %3zu  best fitness %.5f\n", generation, best);
    });
    const auto &best = population.best();
    std::printf("XOR: %.2f %.2f %.2f %.2f\n", best.forward({0, 0})[0], best.forward({0, 1})[0], best.forward({1, 0})[0], best.forward({1, 1})[0]);
}

void customization()
{
    std::printf("\n== Level 1/3: special attributes, aggregations and custom activations\n");
    nn::NeuralNetwork base({3, 4, 2}, nn::activation_id::gelu);
    nn::NetworkConfig config = base.get_network();

    // Neuron 0 aggregates by maximum instead of a weighted sum; neuron 1 ignores input 2
    // and clamps its output; the output layer is standardized after activation.
    auto &hidden = config.layers[1].neurons;
    hidden[0].special_attributes = {{true, nn::attribute_id::aggregation_parameter, {}, nn::AttributePhase::before_sum, nn::NeuronSum::maximum}};
    hidden[1].special_attributes = {{true, nn::attribute_id::ignore_inputs, {2}},
                                    {true, nn::attribute_id::clamp_neuron, {-0.5f, 0.5f}, nn::AttributePhase::after_activation}};
    config.layers[2].special_attributes = {{true, nn::attribute_id::standardize_layer, {}, nn::AttributePhase::after_activation}};

    // A custom activation with its derivative (needed for training), saved under a name.
    nn::ActivationConfig cube;
    cube.is_native = false;
    cube.external_name = "cube";
    cube.external_function = nn::ExternalActivationFunction([](float x, std::vector<float>) { return x * x * x; });
    cube.external_backward = nn::ScalarActivationBackward([](float x, float, double g, const std::vector<float> &) { return 3.0 * x * x * g; });
    hidden[2].activation = cube;

    const nn::NeuralNetwork custom(config);
    const auto y = custom.forward({0.5f, -1.0f, 2.0f});
    std::printf("custom network outputs %.4f %.4f\n", y[0], y[1]);
    const auto gradient = custom.differentiate({{{0.5f, -1.0f, 2.0f}, {1.0f, 0.0f}}});
    std::printf("loss %.4f, %zu parameter gradients\n", gradient.loss, gradient.parameters.size());
}

// ---- Level 2: models from layers ---------------------------------------------------------

void tensor_models()
{
    std::printf("\n== Level 2: tensor models (CNN classifier)\n");
    nn::Module::seed(3);
    nn::layers::Sequential cnn;
    cnn.emplace<nn::layers::Conv2d>(1, 8, 3, nn::ops::Conv2dOptions{1, 1});
    cnn.emplace<nn::layers::Activation>(nn::activation_id::relu);
    cnn.emplace<nn::layers::MaxPool2d>(2);
    cnn.emplace<nn::layers::Flatten>();
    cnn.emplace<nn::layers::Linear>(8 * 4 * 4, 2);

    // Two classes of 8x8 images: bright left half or bright right half.
    std::mt19937 rng(5);
    nn::Tensor images = nn::Tensor::rand({16, 1, 8, 8}, rng, 0.0f, 0.2f);
    std::vector<std::size_t> labels(16);
    for (std::size_t i = 0; i < 16; ++i)
    {
        labels[i] = i % 2;
        for (std::size_t r = 0; r < 8; ++r)
            for (std::size_t c = 0; c < 4; ++c)
                images.at({i, 0, r, labels[i] ? c + 4 : c}) += 1.0f;
    }
    auto optimizer = nn::optimizers::adam(cnn.trainable_parameters(), 0.01);
    for (int step = 0; step < 30; ++step)
    {
        optimizer.zero_grad();
        nn::Tensor loss = nn::ops::cross_entropy(cnn(images), labels);
        loss.backward();
        optimizer.step();
        if (step % 10 == 0)
            std::printf("step %2d  loss %.4f\n", step, loss.item());
    }
    cnn.eval();
    nn::autograd::NoGradGuard no_grad;
    const auto predicted = nn::ops::argmax(cnn(images));
    std::size_t correct = 0;
    for (std::size_t i = 0; i < 16; ++i)
        correct += predicted[i] == labels[i];
    std::printf("training accuracy %zu/16\n", correct);
}

void language_model()
{
    std::printf("\n== Level 2: a small transformer language model\n");
    nn::models::ByteTokenizer tokenizer;
    nn::models::LanguageModelOptions options;
    options.vocabulary = tokenizer.vocabulary();
    options.dim = 64;
    options.layers = 2;
    options.block.attention.heads = 4;
    options.block.attention.kv_heads = 2; // grouped-query attention
    nn::Module::seed(1);
    nn::models::TransformerLM model(options); // RoPE, RMSNorm, SwiGLU by default

    const auto ids = tokenizer.encode("the cat sat on the mat. the cat sat on the mat. ");
    auto optimizer = nn::optimizers::adam(model.trainable_parameters(), 3e-3);
    optimizer.set_schedule(nn::optimizers::warmup_cosine(20, 200));
    optimizer.set_gradient_clipping(1.0);
    for (int step = 0; step < 200; ++step)
    {
        optimizer.zero_grad();
        nn::Tensor loss = model.loss(ids, 1);
        loss.backward();
        optimizer.step();
        if (step % 50 == 0)
            std::printf("step %3d  loss %.4f\n", step, loss.item());
    }
    std::mt19937 rng(2);
    nn::models::SamplingOptions greedy;
    greedy.temperature = 0.0f;
    const auto text = nn::models::generate(model, tokenizer.encode("the cat"), 20, greedy, rng); // uses a KV cache
    std::printf("generated: \"%s\"\n", tokenizer.decode(text).c_str());
}

// ---- Level 3: custom differentiable operations -------------------------------------------

void custom_operation()
{
    std::printf("\n== Level 3: a custom operation and a trainable activation parameter\n");
    // softclip(x) = x / (1 + |x|^3)^(1/3), written with raw loops and an explicit backward.
    const auto softclip = [](const nn::Tensor &x) {
        nn::Tensor y = nn::Tensor::empty(x.shape());
        const nn::Tensor xc = x.contiguous();
        for (std::size_t i = 0; i < y.numel(); ++i)
            y.data()[i] = xc.data()[i] / std::cbrt(1.0f + std::pow(std::abs(xc.data()[i]), 3.0f));
        return nn::autograd::record(y, "softclip", {x}, [xc = xc.detach()](const nn::Tensor &g) {
            nn::Tensor dx = nn::Tensor::empty(xc.shape());
            const nn::Tensor gc = g.contiguous();
            for (std::size_t i = 0; i < dx.numel(); ++i)
            {
                const float a = std::abs(xc.data()[i]);
                dx.data()[i] = gc.data()[i] * std::pow(1.0f + a * a * a, -4.0f / 3.0f);
            }
            return std::vector<nn::Tensor>{dx};
        });
    };
    nn::Tensor x = nn::Tensor::from({3}, {-2.0f, 0.5f, 3.0f}).requires_grad(true);
    nn::Tensor slope = nn::Tensor::from({0.25f}).requires_grad(true); // a trainable PReLU slope
    nn::Tensor y = nn::ops::sum(softclip(nn::ops::activation(x, nn::activation_id::prelu, slope)));
    y.backward();
    std::printf("dy/dx = %.4f %.4f %.4f, dy/dslope = %.4f\n", x.grad().data()[0], x.grad().data()[1], x.grad().data()[2], slope.grad().item());
}

// ---- Level 4: execution plans and runtime control ----------------------------------------

void execution_plan()
{
    std::printf("\n== Level 4: compiled graph, threads and instruction sets\n");
    std::mt19937 rng(9);
    nn::Graph graph;
    const auto input = graph.input(32);
    const nn::Tensor w1 = nn::Tensor::rand({64, 32}, rng, -0.2f, 0.2f), w2 = nn::Tensor::rand({32, 64}, rng, -0.2f, 0.2f);
    const auto hidden = graph.activation(graph.linear(input, w1), nn::activation_id::gelu);
    const auto residual = graph.add(graph.linear(hidden, w2), input);
    graph.output(graph.layer_norm(residual));

    const nn::runtime::ExecutionPlan plan = graph.compile(); // fuses linear+gelu, reuses buffers
    std::printf("%s", plan.describe().c_str());
    std::vector<float> x(4 * 32, 0.1f), y(4 * 32);
    nn::Workspace workspace;
    plan.run({x.data()}, 4, {y.data()}, workspace); // no allocations after the first run
    std::printf("plan output[0] = %.4f\n", y[0]);

    std::printf("CPU kernels: %s, thread pool: %u threads\n", nn::backend::cpu::isa_name(nn::backend::cpu::active_isa()),
                nn::runtime::default_pool().size());
    nn::runtime::set_max_threads(4);                        // cap library threads
    nn::backend::cpu::set_isa(nn::backend::cpu::Isa::scalar); // force portable kernels (e.g. to compare)
    plan.run({x.data()}, 4, {y.data()}, workspace);
    std::printf("scalar kernels give output[0] = %.4f\n", y[0]);
    nn::backend::cpu::reset_isa();
    nn::runtime::set_max_threads(nn::runtime::default_pool().size());
}

int main()
{
    simple_network();
    evolution();
    customization();
    tensor_models();
    language_model();
    custom_operation();
    execution_plan();
}

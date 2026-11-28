#include "cuda_test_util.hpp"

#include <fstream>
#include <set>

namespace
{
    using nn::Shape;
    using nn::Tensor;
    namespace op = nn::ops;
    namespace gpu = nn::cuda;

    Tensor values(const Shape &shape, std::uint32_t seed = 11)
    {
        auto x = Tensor::from(shape, cudatest::random(nn::detail::numel(shape), seed, 0.2f, 0.8f));
        return x.requires_grad(true);
    }

    struct OpTest
    {
        std::string name;
        std::function<Tensor(const std::vector<Tensor> &)> call;
        std::vector<Tensor> inputs;
    };

    std::vector<OpTest> tensor_ops()
    {
        const Tensor a = values({3, 4}), b = values({3, 4}, 12), c = values({3, 4}, 13);
        const Tensor mask = Tensor::from({4}, {0.0f, 1.0f, 0.0f, 1.0f});
        const Tensor image = values({2, 1, 4, 5}), filter = values({3, 1, 2, 3}, 2);
        const Tensor q = values({1, 4, 3, 4}), k = values({1, 2, 3, 4}, 6), v = values({1, 2, 3, 4}, 9);
        const Tensor bias = values({4}, 7), zero = Tensor::zeros({4}), one = Tensor::ones({4});
        const Tensor target = Tensor::from({3}, {0, 1, 1});
        return {
            {"add", [](const auto &x) { return op::add(x[0], x[1]); }, {a, b}},
            {"sub", [](const auto &x) { return op::sub(x[0], x[1]); }, {a, b}},
            {"mul", [](const auto &x) { return op::mul(x[0], x[1]); }, {a, b}},
            {"div", [](const auto &x) { return op::div(x[0], x[1]); }, {a, b}},
            {"maximum", [](const auto &x) { return op::maximum(x[0], x[1]); }, {a, b}},
            {"minimum", [](const auto &x) { return op::minimum(x[0], x[1]); }, {a, b}},
            {"add", [](const auto &x) { return op::add(x[0], 2.0f); }, {a}},
            {"mul", [](const auto &x) { return op::mul(x[0], -2.0f); }, {a}},
            {"neg", [](const auto &x) { return op::neg(x[0]); }, {a}},
            {"pow", [](const auto &x) { return op::pow(x[0], 2.1f); }, {a}},
            {"log", [](const auto &x) { return op::log(x[0]); }, {a}},
            {"sqrt", [](const auto &x) { return op::sqrt(x[0]); }, {a}},
            {"reciprocal", [](const auto &x) { return op::reciprocal(x[0]); }, {a}},
            {"clamp", [](const auto &x) { return op::clamp(x[0], 0.35f, 0.7f); }, {a}},
            {"activation", [](const auto &x) { return op::activation(x[0], nn::activation_id::snake, std::vector<float>{2.0f}); }, {a}},
            {"activation", [](const auto &x) { return op::activation(x[0], nn::activation_id::prelu, x[1]); }, {op::neg(a).detach().requires_grad(true), values({1})}},
            {"relu", [](const auto &x) { return op::relu(x[0]); }, {a}},
            {"sigmoid", [](const auto &x) { return op::sigmoid(x[0]); }, {a}},
            {"tanh", [](const auto &x) { return op::tanh(x[0]); }, {a}},
            {"gelu", [](const auto &x) { return op::gelu(x[0]); }, {a}},
            {"silu", [](const auto &x) { return op::silu(x[0]); }, {a}},
            {"exp", [](const auto &x) { return op::exp(x[0]); }, {a}},
            {"abs", [](const auto &x) { return op::abs(x[0]); }, {a}},
            {"square", [](const auto &x) { return op::square(x[0]); }, {a}},
            {"sin", [](const auto &x) { return op::sin(x[0]); }, {a}},
            {"cos", [](const auto &x) { return op::cos(x[0]); }, {a}},
            {"step", [](const auto &x) { return op::step(x[0], 0.5f, op::Surrogate::sigmoid, 2.0f, true); }, {a}},
            {"sum", [](const auto &x) { return op::sum(x[0]); }, {a}},
            {"mean", [](const auto &x) { return op::mean(x[0]); }, {a}},
            {"sum", [](const auto &x) { return op::sum(x[0], 0); }, {a}},
            {"mean", [](const auto &x) { return op::mean(x[0], 1, true); }, {a}},
            {"max", [](const auto &x) { return op::max(x[0], 1); }, {a}},
            {"min", [](const auto &x) { return op::min(x[0], 0); }, {a}},
            {"var", [](const auto &x) { return op::var(x[0], 1); }, {a}},
            {"logsumexp", [](const auto &x) { return op::logsumexp(x[0], 1); }, {a}},
            {"matmul", [](const auto &x) { return op::matmul(x[0], x[1].transpose(0, 1)); }, {a, b}},
            {"linear", [](const auto &x) { return op::linear(x[0], x[1], x[2]); }, {a, b, values({3})}},
            {"layer_activation", [](const auto &x) { return op::layer_activation(x[0], nn::activation_id::softmax); }, {a}},
            {"softmax", [](const auto &x) { return op::softmax(x[0]); }, {a}},
            {"log_softmax", [](const auto &x) { return op::log_softmax(x[0]); }, {a}},
            {"sparsemax", [](const auto &x) { return op::sparsemax(x[0]); }, {a}},
            {"entmax15", [](const auto &x) { return op::entmax15(x[0]); }, {a}},
            {"concat", [](const auto &x) { return op::concat(x, 1); }, {a, b}},
            {"stack", [](const auto &x) { return op::stack(x, 1); }, {a, b}},
            {"index_select", [](const auto &x) { return op::index_select(x[0], {2, 0, 1, 2}); }, {a}},
            {"embedding", [](const auto &x) { return op::embedding(x[0], {2, 0, 1, 2}, {2, 2}); }, {a}},
            {"where", [](const auto &x) { return op::where(x[0], x[1], x[2]); }, {mask, a, b}},
            {"masked_fill", [](const auto &x) { return op::masked_fill(x[0], x[1], -1.0f); }, {a, mask}},
            {"dropout", [](const auto &x) { std::mt19937 rng(1); return op::dropout(x[0], 0.3f, false, rng); }, {a}},
            {"layer_norm", [](const auto &x) { return op::layer_norm(x[0], x[1], x[2]); }, {a, bias, values({4}, 17)}},
            {"rms_norm", [](const auto &x) { return op::rms_norm(x[0], x[1]); }, {a, bias}},
            {"group_norm", [](const auto &x) { return op::group_norm(x[0], 2); }, {values({3, 4, 5})}},
            {"batch_norm", [](const auto &x) { return op::batch_norm(x[0], x[1], x[2], x[3], x[4], true); }, {a, zero, one, bias, values({4}, 5)}},
            {"weight_norm", [](const auto &x) { return op::weight_norm(x[0], x[1]); }, {a, values({3})}},
            {"spectral_norm", [](const auto &x) { return op::spectral_norm(x[0], x[1].clone(), 3); }, {a, Tensor::ones({3})}},
            {"conv2d", [](const auto &x) { return op::conv2d(x[0], x[1], x[2], {2, 1, 1}); }, {image, filter, values({3})}},
            {"pool2d", [](const auto &x) { return op::pool2d(x[0], 2, 1, 1, false); }, {image}},
            {"max_pool2d", [](const auto &x) { return op::max_pool2d(x[0], 2); }, {image}},
            {"avg_pool2d", [](const auto &x) { return op::avg_pool2d(x[0], 2, 1, 1); }, {image}},
            {"global_avg_pool2d", [](const auto &x) { return op::global_avg_pool2d(x[0]); }, {image}},
            {"rope", [](const auto &x) { return op::rope(x[0], 5); }, {q}},
            {"attention", [](const auto &x) { return op::attention(x[0], x[1], x[2], true); }, {q, k, v}},
            {"loss", [](const auto &x) { return op::loss(nn::losses::Kind::mse, x[0], x[1]); }, {a, b}},
            {"mse", [](const auto &x) { return op::mse(x[0], x[1]); }, {a, b}},
            {"l1_loss", [](const auto &x) { return op::l1_loss(x[0], x[1]); }, {a, b}},
            {"huber", [](const auto &x) { return op::huber(x[0], x[1], 0.2f); }, {a, b}},
            {"smooth_l1", [](const auto &x) { return op::smooth_l1(x[0], x[1], 0.2f); }, {a, b}},
            {"binary_cross_entropy", [](const auto &x) { return op::binary_cross_entropy(x[0], x[1]); }, {a, b}},
            {"binary_cross_entropy_with_logits", [](const auto &x) { return op::binary_cross_entropy_with_logits(x[0], x[1]); }, {a, b}},
            {"kl_div", [](const auto &x) { return op::kl_div(op::log(x[0]), x[1]); }, {a, b}},
            {"hinge", [](const auto &x) { return op::hinge(x[0], x[1]); }, {a, mask.expand({3, 4})}},
            {"focal", [](const auto &x) { return op::focal(x[0], x[1]); }, {a, b}},
            {"cosine_loss", [](const auto &x) { return op::cosine_loss(x[0], x[1]); }, {a, b}},
            {"cross_entropy", [](const auto &x) { return op::cross_entropy(x[0], {2, 6, 1}, 0.1f, 6); }, {a}},
            {"nll_loss", [](const auto &x) { return op::nll_loss(op::log_softmax(x[0]), {2, 0, 1}); }, {a}},
            {"contrastive", [](const auto &x) { return op::contrastive(x[0], x[1], x[2]); }, {a, b, target}},
            {"triplet", [](const auto &x) { return op::triplet(x[0], x[1], x[2]); }, {a, b, c}},
            {"operator+", [](const auto &x) { return x[0] + x[1] + 1.0f; }, {a, b}},
            {"operator-", [](const auto &x) { return -x[0] - x[1] - 1.0f; }, {a, b}},
            {"operator*", [](const auto &x) { return 2.0f * (x[0] * x[1]) * 0.5f; }, {a, b}},
            {"operator/", [](const auto &x) { return x[0] / x[1] / 2.0f; }, {a, b}},
        };
    }

    void coverage_inventory()
    {
        std::ifstream header("../nn.hpp");
        if (!header)
            header.open("nn.hpp");
        CHECK(bool(header));
        std::multiset<std::string> declared;
        bool in_ops = false;
        for (std::string line; std::getline(header, line);)
        {
            if (line == "    // Operators for tensors.")
                break;
            in_ops = in_ops || line == "    namespace ops";
            const std::string prefix = "        inline Tensor ";
            if (in_ops && line.compare(0, prefix.size(), prefix) == 0)
                declared.insert(line.substr(prefix.size(), line.find('(') - prefix.size()));
        }
        std::multiset<std::string> tested;
        for (const auto &entry : tensor_ops())
            if (entry.name.compare(0, 8, "operator") != 0)
                tested.insert(entry.name);
        CHECK(declared == tested);
    }

    void test_every_op_runs_on_the_gpu()
    {
        unsigned failures = 0;
        for (const auto &entry : tensor_ops())
        {
            try
            {
                cudatest::compare_op(entry.name, entry.call, entry.inputs);
            }
            catch (const std::exception &e)
            {
                std::printf("  %s - %s\n", entry.name.c_str(), e.what());
                ++failures;
            }
        }
        CHECK(failures == 0);
        const auto x = values({2, 3, 5});
        CHECK(op::argmax(x) == op::argmax(x.to(gpu::device())));
        const float negative_infinity = -std::numeric_limits<float>::infinity();
        cudatest::compare_op("NLL with a non-target infinity", [](const auto &t) { return op::nll_loss(t[0], {0}); },
                            {Tensor::from({1, 2}, {0.0f, negative_infinity}).requires_grad(true)});
        cudatest::compare_op("pool with negative infinities", [](const auto &t) { return op::max_pool2d(t[0], 2, 1, 2); },
                            {Tensor::full({2, 1, 2, 2}, negative_infinity).requires_grad(true)});
    }

    void views_and_transfers()
    {
        const auto device = gpu::device();
        auto x = Tensor::arange(24).reshape({2, 3, 4});
        const auto transform = [](const Tensor &t) { return t.permute({2, 0, 1}).slice(0, 0, 4, 2).select(1, 1).unsqueeze(0).expand({3, 2, 3}); };
        auto view = transform(x.to(device));
        CHECK(view.to_vector() == transform(x).to_vector());
        CHECK(view.clone().is_contiguous());
        CHECK(view.contiguous().to_vector() == view.to_vector());
        CHECK(Tensor::scalar(4).to(device).item() == 4);
        CHECK(Tensor::empty({0, 3}, device).to_vector().empty());
        CHECK(op::group_norm(Tensor::empty({0, 4, 5}, device), 2).shape() == Shape({0, 4, 5}));
        auto y = Tensor::zeros({2, 3}, device);
        y.transpose(0, 1).copy_from(Tensor::arange(6));
        CHECK(y.to_vector() == std::vector<float>({0, 2, 4, 1, 3, 5}));
        y.select(0, 1).fill(6.0f);
        CHECK(y.to_vector() == std::vector<float>({0, 2, 4, 6, 6, 6}));
        CHECK_THROWS(std::logic_error, y.data());
        CHECK_THROWS(std::invalid_argument, Tensor::empty(Shape(9, 1), device));
        try
        {
            op::add(y, Tensor::zeros({2, 3}));
            CHECK(false);
        }
        catch (const std::invalid_argument &error)
        {
            const std::string message = error.what();
            CHECK(message.find("add") != std::string::npos);
            CHECK(message.find("cuda:0") != std::string::npos);
            CHECK(message.find("cpu") != std::string::npos);
        }
    }

    void active_dropout()
    {
        const auto &stream = gpu::Stream::current();
        gpu::Buffer result(4, stream);
        const auto kernel = gpu::detail::module("nn_ops", stream).kernel("nn_philox_kat");
        gpu::launch(kernel, {1}, {1}, 0, stream, result.data());
        std::array<std::uint32_t, 4> bits{};
        gpu::detail::copy_to_host(bits.data(), gpu::detail::device_address(result.data()), sizeof(bits), stream);
        // Random123 tests/kat_vectors, Philox4x32-10 with a zero key and counter.
        const std::array<std::uint32_t, 4> expected{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u};
        CHECK(bits == expected);

        auto x = Tensor::ones({1000000}, gpu::device()).requires_grad(true);
        std::mt19937 first(19), second(19);
        auto a = op::dropout(x, 0.3f, true, first), b = op::dropout(x, 0.3f, true, second);
        const auto observed = a.to_vector();
        CHECK(observed == b.to_vector());
        CHECK_NEAR(double(std::count(observed.begin(), observed.end(), 1.0f / 0.7f)) / 1e6, 0.7, 0.005);
        op::sum(a).backward();
        CHECK(x.grad().to_vector() == observed);
    }

    void autograd_and_strides()
    {
        auto x = values({4, 1, 5}), y = values({3, 1}, 5);
        cudatest::compare_op("broadcast", [](const auto &t) { return op::div(op::maximum(t[0], t[1]), t[1]); }, {x, y});
        cudatest::compare_op("strided", [](const auto &t) { return op::sqrt(op::mul(t[0], t[1])); },
                            {values({3, 4}).transpose(0, 1).detach().requires_grad(true), values({4, 3})});
        cudatest::compare_op("empty", [](const auto &t) { return op::sum(op::add(t[0], t[1])); }, {values({0, 3}), values({3})});
        cudatest::compare_op("scalar", [](const auto &t) { return op::add(t[0], t[1]); }, {values({}), values({2, 3})});
        const auto device = gpu::device();
        auto cpu = values({2, 3});
        auto graph = op::sum((cpu.to(device) * 2.0f).to(nn::Device::cpu()));
        graph.backward();
        graph.backward();
        CHECK(cpu.grad().to_vector() == std::vector<float>(6, 4.0f));

        auto leaf = Tensor::ones({}, device).requires_grad(true);
        auto invalid = nn::autograd::record(leaf.detach(), "bad_backward", {leaf}, [](const Tensor &) {
            return std::vector<Tensor>{Tensor::scalar(1.0f)};
        });
        CHECK_THROWS(std::invalid_argument, invalid.backward());
    }

    void optimizer_steps()
    {
        for (auto kind : {nn::optimizers::Kind::adam, nn::optimizers::Kind::adamw, nn::optimizers::Kind::sgd, nn::optimizers::Kind::lion})
        {
            auto x = values({1000}), y = x.detach().to(gpu::device()).requires_grad(true);
            nn::optimizers::Settings settings;
            settings.kind = kind;
            settings.momentum = 0.9;
            nn::optimizers::TensorOptimizer cpu({x}, settings, 0.01), device({y}, settings, 0.01);
            cpu.set_gradient_clipping(1.0);
            device.set_gradient_clipping(1.0);
            for (std::uint32_t step = 0; step < 20; ++step)
            {
                x.set_grad(values({1000}, step).detach());
                y.set_grad(x.grad().to(y.device()));
                gpu::debug::reset_counters();
                cpu.step();
                device.step();
                CHECK(gpu::debug::synchronizations() == 0);
            }
            cudatest::expect_close(y.to_vector(), x.to_vector(), 1e-6, 1e-7, "optimizer");
        }
    }

    void attention_transfers()
    {
        auto q = values({1, 8, 5, 4}).detach().to(gpu::device()).requires_grad(true);
        auto k = values({1, 2, 5, 4}).detach().to(gpu::device()).requires_grad(true);
        auto v = values({1, 2, 5, 4}).detach().to(gpu::device()).requires_grad(true);
        gpu::debug::reset_counters();
        op::sum(op::attention(q, k, v, true)).backward();
        CHECK(gpu::debug::transfers() == 0);
        CHECK(gpu::debug::synchronizations() == 0);
    }
}

int main()
{
    if (test::run({{"operation inventory matches nn.hpp", coverage_inventory}}))
        return 1;
    if (!cudatest::gpu_ready())
        return cudatest::skip_or_fail("test_cuda_tensor");
    const int result = test::run({
        {"views, empty tensors, scalar, transfers and placement", views_and_transfers},
        {"strided and broadcast autograd", autograd_and_strides},
        {"every tensor operation runs on the GPU", test_every_op_runs_on_the_gpu},
        {"deterministic Philox dropout", active_dropout},
        {"on-device optimizer updates and norm clipping", optimizer_steps},
        {"causal grouped-query attention has no transfers", attention_transfers},
    });
    // Drain queued work after the synchronization-budget assertions.
    if (result == 0) gpu::synchronize();
    return result;
}

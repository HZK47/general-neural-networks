#include "cuda_test_util.hpp"

#include <sstream>

namespace
{
    using nn::Tensor;
    namespace cuda = nn::cuda;
    namespace layers = nn::layers;
    namespace ops = nn::ops;

    auto cnn()
    {
        auto model = std::make_unique<layers::Sequential>();
        model->emplace<layers::Conv2d>(1, 3, 3, ops::Conv2dOptions{1, 1, 1});
        model->emplace<layers::BatchNorm>(3);
        model->emplace<layers::Activation>(nn::activation_id::relu);
        model->emplace<layers::MaxPool2d>(2);
        model->emplace<layers::Flatten>();
        model->emplace<layers::Linear>(27, 2);
        return model;
    }

    nn::models::LanguageModelOptions language_model_options(std::size_t kv_heads = 2)
    {
        nn::models::LanguageModelOptions options;
        options.vocabulary = 11;
        options.dim = 16;
        options.layers = 2;
        options.block.attention.heads = 4;
        options.block.attention.kv_heads = kv_heads;
        options.block.ffn_hidden = 24;
        return options;
    }

    constexpr double value_rtol = 1e-4, value_atol = 1e-5, grad_rtol = 1e-4, grad_atol = 1e-6;
    enum class Objective { seeded_adjoint, mse };

    void compare_parameters(const nn::Module &cpu, const nn::Module &gpu, const std::string &model)
    {
        const auto expected = cpu.parameters(), actual = gpu.parameters();
        CHECK(expected.size() == actual.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            const auto &e = expected[i];
            const auto &a = actual[i];
            CHECK(a.name == e.name);
            CHECK(a.value.device() == cuda::device());
            const auto reference = e.value.grad(), computed = a.value.grad();
            if (computed.defined() != reference.defined())
                throw test::Failure(model + " gradient definition mismatch for " + e.name);
            if (reference.defined())
                cudatest::expect_close(computed.to_vector(), reference.to_vector(), grad_rtol, grad_atol, model + " gradient " + e.name);
        }
    }

    void compare_forward_and_gradients(nn::Module &cpu, nn::Module &gpu, const Tensor &x, const std::string &model,
                                       Objective objective = Objective::seeded_adjoint)
    {
        const auto device = cuda::device();
        gpu.to(device);
        const Tensor reference = cpu.forward(x), actual = gpu.forward(x.to(device));
        CHECK(actual.shape() == reference.shape());
        CHECK(actual.device() == device);
        cudatest::expect_close(actual.to_vector(), reference.to_vector(), value_rtol, value_atol, model + " output");
        const auto seed = Tensor::from(reference.shape(), cudatest::random(reference.numel(), 735));
        if (objective == Objective::mse)
        {
            ops::mse(reference, seed).backward();
            ops::mse(actual, seed.to(device)).backward();
        }
        else
        {
            reference.backward(seed);
            actual.backward(seed.to(device));
        }
        compare_parameters(cpu, gpu, model);
    }

    void test_mlp()
    {
        nn::Module::seed(731);
        nn::models::MLP cpu({4, 11, 7, 3}, nn::activation_id::tanh);
        nn::Module::seed(731);
        nn::models::MLP gpu({4, 11, 7, 3}, nn::activation_id::tanh);
        compare_forward_and_gradients(cpu, gpu, Tensor::from({5, 4}, cudatest::random(20, 77)), "MLP");
    }

    void test_cnn()
    {
        nn::Module::seed(21);
        auto cpu = cnn();
        nn::Module::seed(21);
        auto gpu = cnn();
        const auto images = Tensor::from({2, 1, 6, 6}, cudatest::random(72, 77));
        compare_forward_and_gradients(*cpu, *gpu, images, "CNN");
        cpu->eval();
        gpu->eval();
        nn::autograd::NoGradGuard guard;
        cudatest::expect_close(gpu->forward(images.to(cuda::device())).to_vector(), cpu->forward(images).to_vector(), value_rtol, value_atol,
                               "CNN evaluation and running statistics");
    }

    void test_recurrent_models()
    {
        const auto input = Tensor::from({2, 5, 3}, cudatest::random(30, 331));
        const std::array<layers::Cell, 3> cells{layers::Cell::rnn, layers::Cell::lstm, layers::Cell::gru};
        const std::array<const char *, 3> names{"RNN", "LSTM", "GRU"};
        for (std::size_t i = 0; i < cells.size(); ++i)
        {
            nn::Module::seed(512);
            layers::Recurrent cpu(cells[i], 3, 4);
            nn::Module::seed(512);
            layers::Recurrent gpu(cells[i], 3, 4);
            compare_forward_and_gradients(cpu, gpu, input, names[i]);
            const auto cpu_state = cpu.last_state(), gpu_state = gpu.last_state();
            CHECK(cpu_state.size() == gpu_state.size());
            for (std::size_t j = 0; j < cpu_state.size(); ++j)
                cudatest::expect_close(gpu_state[j].to_vector(), cpu_state[j].to_vector(), value_rtol, value_atol, names[i]);
        }
    }

    void test_transformer_block(std::size_t kv_heads, std::size_t experts, const char *name, Objective objective)
    {
        const auto input = Tensor::from({2, 5, 16}, cudatest::random(160, 900, -0.5f, 0.5f));
        auto options = language_model_options(kv_heads).block;
        options.experts = experts;
        nn::Module::seed(83);
        layers::TransformerBlock cpu(16, options);
        nn::Module::seed(83);
        layers::TransformerBlock gpu(16, options);
        compare_forward_and_gradients(cpu, gpu, input, name, objective);
    }

    void test_transformer_builtin_gradients(Objective objective)
    {
        namespace kernels = nn::backend::cuda;
        struct RestoreGemm
        {
            kernels::Gemm previous = kernels::gemm_backend();
            ~RestoreGemm() { kernels::set_gemm(previous); }
        } restore;
        kernels::set_gemm(kernels::Gemm::builtin);
        test_transformer_block(0, 0, "standard TransformerBlock", objective);
        test_transformer_block(2, 0, "grouped-query TransformerBlock", objective);
        test_transformer_block(0, 3, "MoE TransformerBlock", objective);
    }

    void test_language_model_loss_and_device_ids()
    {
        auto options = language_model_options();
        options.learned_positions = true;
        nn::Module::seed(21);
        nn::models::TransformerLM cpu(options);
        nn::Module::seed(21);
        nn::models::TransformerLM gpu(options);
        gpu.to(cuda::device());
        const std::vector<std::size_t> ids{1, 5, 2, 7, 3, 9, 4, 0, 6, 8};
        const auto reference = cpu.loss(ids, 2), actual = gpu.loss(ids, 2);
        CHECK(actual.device() == cuda::device());
        cudatest::expect_close(actual.to_vector(), reference.to_vector(), 1e-5, 1e-6, "language model loss");
        reference.backward();
        actual.backward();
        compare_parameters(cpu, gpu, "language model");

        nn::autograd::NoGradGuard guard;
        std::vector<float> token_ids(ids.size());
        std::transform(ids.begin(), ids.end(), token_ids.begin(), [](std::size_t id) { return static_cast<float>(id); });
        const auto gpu_ids = Tensor::from({2, 5}, token_ids).to(cuda::device());
        cuda::debug::reset_counters();
        const auto actual_logits = gpu.forward(gpu_ids);
        CHECK(cuda::debug::synchronizations() == 1);
        cudatest::expect_close(actual_logits.to_vector(), cpu.logits(ids, 2).to_vector(), value_rtol, value_atol, "device token IDs");
    }

    void test_module_state_round_trip()
    {
        nn::Module::seed(81);
        auto model = cnn();
        std::stringstream first, second;
        nn::save_state(*model, first);
        const auto state = model->state();
        model->to(cuda::device());
        for (const auto &p : state) CHECK(p.value.device() == cuda::device());
        nn::save_state(*model, second);
        CHECK(first.str() == second.str());

        nn::Module::seed(52);
        auto restored = cnn();
        restored->to(cuda::device());
        nn::load_state(*restored, second);
        restored->to(nn::Device::cpu());
        std::stringstream third;
        nn::save_state(*restored, third);
        CHECK(first.str() == third.str());
        for (const auto &p : restored->state()) CHECK(p.value.device().is_cpu());
    }

    void test_training_reduces_loss()
    {
        nn::Module::seed(712);
        auto model = cnn();
        model->to(cuda::device());
        auto cnn_optimizer = nn::optimizers::adam(model->trainable_parameters(), 1e-2);
        const auto images = Tensor::from({2, 1, 6, 6}, cudatest::random(72, 712)).to(cuda::device());
        float first_cnn = 0.0f, last_cnn = 0.0f;
        for (int step = 0; step < 20; ++step)
        {
            cnn_optimizer.zero_grad();
            const auto loss = ops::cross_entropy(model->forward(images), {0, 1});
            loss.backward();
            cnn_optimizer.step();
            (step == 0 ? first_cnn : last_cnn) = loss.item();
        }
        CHECK(last_cnn < first_cnn);

        nn::Module::seed(671);
        nn::models::TransformerLM lm(language_model_options());
        lm.to(cuda::device());
        auto lm_optimizer = nn::optimizers::adam(lm.trainable_parameters(), 1e-2);
        lm_optimizer.set_gradient_clipping(1.0);
        const std::vector<std::size_t> ids{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3};
        float first_lm = 0.0f, last_lm = 0.0f;
        for (int step = 0; step < 20; ++step)
        {
            lm_optimizer.zero_grad();
            const auto loss = lm.loss(ids, 1);
            loss.backward();
            lm_optimizer.step();
            (step == 0 ? first_lm : last_lm) = loss.item();
        }
        CHECK(last_lm < first_lm);
    }

    void test_gpu_training_is_deterministic()
    {
        const auto train = [] {
            nn::Module::seed(771);
            auto options = language_model_options();
            options.block.dropout = 0.1f;
            nn::models::TransformerLM lm(options);
            lm.to(cuda::device());
            auto optimizer = nn::optimizers::adam(lm.trainable_parameters(), 1e-2);
            const std::vector<std::size_t> ids{1, 2, 3, 1, 2, 3, 1, 2};
            for (int step = 0; step < 3; ++step)
            {
                optimizer.zero_grad();
                lm.loss(ids, 1).backward();
                optimizer.step();
            }
            std::ostringstream state;
            nn::save_state(lm, state);
            return state.str();
        };
        const auto first = train();
        const auto second = train();
        CHECK(first == second);
    }

    void test_kv_cache_and_teacher_forced_logits()
    {
        const auto options = language_model_options();
        nn::Module::seed(893);
        nn::models::TransformerLM cpu(options);
        nn::Module::seed(893);
        nn::models::TransformerLM gpu(options);
        gpu.to(cuda::device());
        cpu.eval();
        gpu.eval();
        nn::autograd::NoGradGuard guard;
        const std::vector<std::size_t> ids{3, 1, 4, 1, 5, 9, 2, 6};
        const auto full = gpu.logits(ids, 1).to_vector();
        const auto width = options.vocabulary;
        layers::KVCache cpu_cache, gpu_cache;
        for (std::size_t i = 0; i < ids.size(); ++i)
        {
            const auto expected = cpu.logits({ids[i]}, 1, &cpu_cache).to_vector();
            const auto actual = gpu.logits({ids[i]}, 1, &gpu_cache).to_vector();
            const auto start = full.begin() + static_cast<std::ptrdiff_t>(i * width);
            cudatest::expect_close(actual, std::vector<float>(start, start + static_cast<std::ptrdiff_t>(width)), value_rtol, value_atol, "GPU KV cache");
            cudatest::expect_close(actual, expected, value_rtol, value_atol, "teacher-forced logits");
        }
        CHECK(gpu_cache.length() == ids.size());
    }

    void test_generate_on_gpu()
    {
        nn::Module::seed(731);
        nn::models::TransformerLM gpu(language_model_options());
        gpu.to(cuda::device());
        std::mt19937 rng(1);
        cuda::debug::reset_counters();
        const auto ids = nn::models::generate(gpu, {3, 1, 4}, 20, {0.0f}, rng);
        CHECK(ids.size() == 23);
        CHECK(ids[0] == 3 && ids[1] == 1 && ids[2] == 4);
        CHECK(cuda::debug::synchronizations() == 20);
    }

    void test_training_step_sync_budget()
    {
        nn::Module::seed(551);
        nn::models::TransformerLM gpu(language_model_options());
        gpu.to(cuda::device());
        auto optimizer = nn::optimizers::adam(gpu.trainable_parameters(), 1e-3);
        optimizer.set_gradient_clipping(1.0);
        cuda::debug::reset_counters();
        const auto loss = gpu.loss({0, 1, 2, 3, 4, 5}, 1);
        loss.backward();
        optimizer.step();
        CHECK(std::isfinite(loss.item()));
        CHECK(cuda::debug::synchronizations() == 1);
        CHECK(cuda::debug::transfers() == 0);
    }
}

int main()
{
    if (!cudatest::gpu_ready()) return cudatest::skip_or_fail("test_cuda_models");
    const int result = test::run({
        {"MLP outputs and gradients", test_mlp},
        {"CNN outputs, gradients and running statistics", test_cnn},
        {"RNN, LSTM and GRU outputs and gradients", test_recurrent_models},
        {"standard TransformerBlock", [] { test_transformer_block(0, 0, "standard TransformerBlock", Objective::mse); }},
        {"grouped-query TransformerBlock", [] { test_transformer_block(2, 0, "grouped-query TransformerBlock", Objective::mse); }},
        {"MoE TransformerBlock", [] { test_transformer_block(0, 3, "MoE TransformerBlock", Objective::mse); }},
        {"TransformerBlock MSE gradients with builtin GEMM", [] { test_transformer_builtin_gradients(Objective::mse); }},
        {"language model loss, gradients and device IDs", test_language_model_loss_and_device_ids},
        {"module CPU and GPU state round trip", test_module_state_round_trip},
        {"training reduces CNN and language model loss", test_training_reduces_loss},
        {"GPU training is bitwise deterministic", test_gpu_training_is_deterministic},
        {"GPU KV cache and teacher-forced logits", test_kv_cache_and_teacher_forced_logits},
        {"generate with one synchronization per token", test_generate_on_gpu},
        {"training step synchronization and transfer budget", test_training_step_sync_budget},
    });
    if (!cuda::detail::env_flag("NN_CUDA_STRESS_GRADIENTS")) return result;
    return result | test::run({
        {"TransformerBlock seeded gradients with builtin GEMM", [] { test_transformer_builtin_gradients(Objective::seeded_adjoint); }},
    });
}

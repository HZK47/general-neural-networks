#pragma once

#include "../nn_cuda.hpp"
#include "test_util.hpp"

namespace cudatest
{
    inline bool required() { return nn::cuda::detail::env_flag("NN_CUDA_REQUIRED"); }
    inline bool gpu_ready() { return nn::cuda::available(); }

    inline int skip_or_fail(const char *program, const std::string &reason = nn::cuda::unavailable_reason())
    {
        const bool must_run = required();
        std::printf("%s %s - %s\n", must_run ? "FAIL" : "SKIP", program, reason.c_str());
        return must_run ? 1 : 0;
    }

    inline std::vector<float> random(std::size_t n, std::uint32_t seed, float lo = -3.0f, float hi = 3.0f)
    {
        std::mt19937 engine(seed);
        std::uniform_real_distribution<float> distribution(lo, hi);
        std::vector<float> values(n);
        for (float &value : values) value = distribution(engine);
        return values;
    }

    inline const std::vector<float> &special_values()
    {
        constexpr float infinity = std::numeric_limits<float>::infinity();
        static const std::vector<float> values{0.0f, -0.0f, 1e-30f, -1e-30f, 0.5f, -0.5f, 1.0f, -1.0f, 20.0f, -20.0f,
                                             88.0f, -88.0f, 1e30f, -1e30f, infinity, -infinity, std::numeric_limits<float>::quiet_NaN()};
        return values;
    }

    inline void expect_close(const std::vector<float> &actual, const std::vector<float> &expected, double rtol, double atol,
                             const std::string &what)
    {
        if (actual.size() != expected.size())
            throw test::Failure(what + " mismatched sizes " + std::to_string(actual.size()) + " and " + std::to_string(expected.size()));

        double worst = 0.0;
        std::size_t index = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            const double a = actual[i], e = expected[i];
            if (a == e || (std::isnan(a) && std::isnan(e))) continue;
            double score = std::numeric_limits<double>::infinity();
            if (std::isfinite(a) && std::isfinite(e))
            {
                const double error = std::abs(a - e), tolerance = atol + rtol * std::abs(e);
                if (error <= tolerance) continue;
                if (tolerance > 0.0) score = error / tolerance;
            }
            if (score > worst)
            {
                worst = score;
                index = i;
            }
        }
        if (worst > 0.0)
        {
            char values[160];
            std::snprintf(values, sizeof(values), "got %.9g, expected %.9g (error/tolerance %.4g)", double(actual[index]), double(expected[index]), worst);
            throw test::Failure(what + " mismatch at index " + std::to_string(index) + ": " + values);
        }
    }
    inline void compare_op(const std::string &name,
                           const std::function<nn::Tensor(const std::vector<nn::Tensor> &)> &fn,
                           const std::vector<nn::Tensor> &inputs,
                           double rtol = 1e-5, double atol = 1e-6, double grad_rtol = 1e-4, double grad_atol = 1e-6)
    {
        const auto device = nn::cuda::device();
        std::vector<nn::Tensor> cpu, gpu;
        for (const auto &input : inputs)
        {
            cpu.push_back(input.detach());
            if (input.is_contiguous())
                gpu.push_back(input.detach().to(device));
            else
            {
                const auto &storage = *input.impl().storage;
                const auto base = nn::Tensor::borrow(storage.data, {storage.size}).to(device);
                gpu.push_back(base.make_view(input.shape(), input.strides(), input.offset()));
            }
            cpu.back().requires_grad(input.requires_grad());
            gpu.back().requires_grad(input.requires_grad());
        }
        auto expected = fn(cpu), actual = fn(gpu);
        CHECK(actual.device() == device);
        CHECK(actual.shape() == expected.shape());
        expect_close(actual.to_vector(), expected.to_vector(), rtol, atol, name);
        CHECK(expected.requires_grad() == actual.requires_grad());
        if (!expected.requires_grad())
            return;
        const auto seed = nn::Tensor::from(expected.shape(), random(expected.numel(), 15));
        expected.backward(seed);
        actual.backward(seed.to(device));
        for (std::size_t i = 0; i < cpu.size(); ++i)
        {
            const auto want = cpu[i].grad(), have = gpu[i].grad();
            CHECK(want.defined() == have.defined());
            if (want.defined())
                expect_close(have.to_vector(), want.to_vector(), grad_rtol, grad_atol, name + " gradient " + std::to_string(i));
        }
    }
}

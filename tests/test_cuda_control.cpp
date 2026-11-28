#include "cuda_test_util.hpp"

namespace
{
    namespace cuda = nn::cuda;

    void test_replay_equals_eager()
    {
        cuda::Stream stream;
        cuda::Buffer eager(777, stream), captured(777, stream);
        static const cuda::detail::KernelRef fill{"runtime", "nn_fill_f32"};
        const auto &kernel = fill.get(stream.device());
        cuda::launch(kernel, {4}, {256}, 0, stream, eager.data(), -4.0f, 777LL);
        auto graph = cuda::capture(stream, [&] {
            cuda::launch(kernel, {4}, {256}, 0, cuda::Stream::current(), captured.data(), -4.0f, 777LL);
        });
        cuda::debug::reset_counters();
        graph.replay(stream);
        CHECK(cuda::debug::launches() == 1);
        CHECK(cuda::debug::synchronizations() == 0);
        std::vector<float> a(777), b(777);
        eager.download(a, stream);
        captured.download(b, stream);
        cudatest::expect_close(a, b, 0, 0, "graph replay equals eager");
    }

    void test_sync_inside_capture_throws()
    {
        cuda::Stream stream;
        cuda::Buffer buffer(4, stream);
        std::vector<float> host(4);
        try
        {
            (void)cuda::capture(stream, [&] { buffer.download(host, stream); });
            CHECK(false);
        }
        catch (const cuda::Error &e)
        {
            CHECK(std::string(e.what()).find("synchronization inside graph capture: Buffer::download") != std::string::npos);
        }
        buffer.upload(std::vector<float>(4, 6.0f), stream);
        buffer.download(host, stream);
        CHECK(host == std::vector<float>(4, 6.0f));
    }

    void test_compiled_execution_plan()
    {
        nn::Graph graph;
        const auto a = graph.input(4), b = graph.input(4);
        std::mt19937 rng(731);
        const auto w1 = nn::Tensor::rand({6, 4}, rng, -0.5f, 0.5f);
        const auto b1 = nn::Tensor::rand({6}, rng);
        const auto w2 = nn::Tensor::rand({4, 6}, rng, -0.5f, 0.5f);
        const auto h1 = graph.activation(graph.linear(a, w1, b1), nn::activation_id::gelu);
        const auto h2 = graph.activation(graph.linear(b, w1, b1), nn::activation_id::tanh);
        const auto merged = graph.add(graph.linear(h1, w2), graph.linear(h2, w2));
        const auto residual = graph.add(merged, graph.scale(a, 0.75f, 0.2f));
        const auto normed = graph.rms_norm(graph.layer_norm(residual));
        const auto joined = graph.concat({normed, graph.slice(h1, 1, 3)});
        graph.output(graph.layer_activation(graph.mul(joined, joined), nn::activation_id::softmax));
        graph.output(h2);
        const auto cpu = graph.compile();
        cuda::ExecutionPlan gpu(cpu);
        nn::Workspace workspace;
        constexpr std::size_t batch = 5;
        const auto xa = cudatest::random(batch * 4, 51), xb = cudatest::random(batch * 4, 80);
        std::vector<float> expected_a(batch * 6), expected_b(batch * 6), actual_a(batch * 6), actual_b(batch * 6);
        cpu.run({xa.data(), xb.data()}, batch, {expected_a.data(), expected_b.data()}, workspace);
        cuda::Buffer ia(xa.size()), ib(xb.size()), oa(actual_a.size()), ob(actual_b.size());
        ia.upload(xa);
        ib.upload(xb);
        gpu.run({ia.data(), ib.data()}, batch, {oa.data(), ob.data()});
        const auto allocations = cuda::memory::stats().allocations;
        cuda::debug::reset_counters();
        const std::vector<const float *> inputs{ia.data(), ib.data()};
        const std::vector<float *> outputs{oa.data(), ob.data()};
        gpu.run(inputs, batch, outputs);
        CHECK(cuda::memory::stats().allocations == allocations);
        CHECK(cuda::debug::launches() == 1);
        CHECK(cuda::debug::synchronizations() == 0);
        CHECK(cuda::debug::transfers() == 0);
        oa.download(actual_a);
        ob.download(actual_b);
        cudatest::expect_close(actual_a, expected_a, 1e-4, 1e-5, "compiled plan output");
        cudatest::expect_close(actual_b, expected_b, 1e-4, 1e-5, "compiled plan second output");
    }

    void test_recurrent_execution_plan()
    {
        nn::Graph graph;
        const auto x = graph.input(2), h = graph.state(3);
        std::mt19937 rng(521);
        const auto wx = nn::Tensor::rand({3, 2}, rng), wh = nn::Tensor::rand({3, 3}, rng);
        const auto next = graph.activation(graph.add(graph.linear(x, wx), graph.linear(h, wh)), nn::activation_id::tanh);
        graph.feedback(h, next);
        graph.output(next);
        const auto cpu = graph.compile();
        cuda::ExecutionPlan gpu(cpu);
        cuda::Stream worker;
        cuda::Buffer in(2, worker), out(3, worker);
        const std::vector<std::vector<float>> values{{0.1f, 0.2f}, {-0.3f, 0.5f}, {0.7f, -0.1f}};
        std::vector<std::vector<const float *>> steps;
        for (const auto &input : values) steps.push_back({input.data()});
        nn::Workspace workspace;
        std::vector<std::vector<float>> states;
        const auto expected = cpu.run_sequence(steps, 1, states, workspace);
        std::vector<float> actual(3);
        for (int repeat = 0; repeat < 2; ++repeat)
        {
            for (std::size_t i = 0; i < steps.size(); ++i)
            {
                in.upload(values[i], worker);
                gpu.run({in.data()}, 1, {out.data()}, worker);
                out.download(actual, worker);
                cudatest::expect_close(actual, expected[i][0], 1e-4, 1e-5, "recurrent step");
            }
            gpu.reset_state();
        }
    }

    void test_custom_row_function_rejected()
    {
        nn::Graph graph;
        const auto input = graph.input(1);
        graph.output(graph.custom({input}, 1, [](const std::vector<const float *> &in, float *out) { out[0] = in[0][0]; }));
        CHECK_THROWS(std::invalid_argument, (void)cuda::ExecutionPlan(graph.compile()));
    }

    void test_custom_op_on_gpu()
    {
        const std::string source = R"(
extern "C" __global__ void softclip(const float *x, float *y, long long n)
{
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += blockDim.x * (long long)gridDim.x)
    {
        float t = fabsf(x[i]);
        y[i] = x[i] / cbrtf(1.0f + t * t * t);
    }
}
extern "C" __global__ void softclip_backward(const float *x, const float *g, float *gx, long long n)
{
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += blockDim.x * (long long)gridDim.x)
    {
        float t = fabsf(x[i]);
        float scale = cbrtf(1.0f + t * t * t);
        gx[i] = g[i] / (scale * scale * scale * scale);
    }
}
)";
        auto module = cuda::compile(source);
        const auto forward = module.kernel("softclip"), backward = module.kernel("softclip_backward");
        const auto values = cudatest::random(1027, 934), seed = cudatest::random(values.size(), 500);
        auto x = nn::Tensor::from(values).to(cuda::device()).requires_grad(true);
        auto y = nn::Tensor::empty_like(x);
        const auto n = static_cast<long long>(x.numel());
        const auto grid = cuda::detail::grid_for(x.numel());
        cuda::launch(forward, {grid}, {256}, 0, cuda::Stream::current(), x.device_ptr(), y.device_ptr(), n);
        y = nn::autograd::record(y, "softclip", {x}, [saved = x.detach(), backward, grid, n](const nn::Tensor &g) {
            auto gx = nn::Tensor::empty_like(saved);
            cuda::launch(backward, {grid}, {256}, 0, cuda::Stream::current(), saved.device_ptr(), g.device_ptr(), gx.device_ptr(), n);
            return std::vector<nn::Tensor>{gx};
        });
        y.backward(nn::Tensor::from(seed).to(cuda::device()));
        std::vector<float> expected(values.size()), expected_grad(values.size());
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            const float t = std::abs(values[i]);
            const float scale = std::cbrt(1.0f + t * t * t);
            expected[i] = values[i] / scale;
            expected_grad[i] = seed[i] / (scale * scale * scale * scale);
        }
        cudatest::expect_close(y.to_vector(), expected, 1e-5, 1e-6, "custom op forward");
        cudatest::expect_close(x.grad().to_vector(), expected_grad, 1e-4, 1e-6, "custom op backward");
    }

    void test_compile_errors_are_reported()
    {
        try
        {
            (void)cuda::compile("__global__ void bad( { invalid kernel");
            CHECK(false);
        }
        catch (const cuda::Error &e)
        {
            CHECK(std::string(e.what()).find("error") != std::string::npos);
            CHECK(std::string(e.what()).find("user_kernel.cu") != std::string::npos);
        }
    }
}

int main()
{
    if (!cudatest::gpu_ready()) return cudatest::skip_or_fail("test_cuda_control");
    const int status = test::run({
        {"CUDA graph replay equals eager", test_replay_equals_eager},
        {"synchronization rejected inside capture", test_sync_inside_capture_throws},
        {"CUDA compiled execution plan", test_compiled_execution_plan},
        {"CUDA recurrent execution plan", test_recurrent_execution_plan},
        {"CUDA compiled execution plan rejects custom row functions", test_custom_row_function_rejected},
    });
    if (!cuda::nvrtc_available()) return status | cudatest::skip_or_fail("test_cuda_control NVRTC", "NVRTC not found under CUDA_PATH");
    return status | test::run({
        {"NVRTC custom op on GPU", test_custom_op_on_gpu},
        {"NVRTC compile errors", test_compile_errors_are_reported},
    });
}

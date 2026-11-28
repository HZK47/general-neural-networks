#include "cuda_test_util.hpp"

namespace
{
    namespace cuda = nn::cuda;

    void test_requirements_and_disabling()
    {
        using cuda::detail::check_requirements;
        CHECK(check_requirements(12080, 8, 9).empty());
        CHECK(check_requirements(12040, 8, 9).find("R570") != std::string::npos);
        CHECK(check_requirements(12080, 6, 1).find("7.5") != std::string::npos);
        CHECK(check_requirements(12080, 7, 5).empty());
        const bool initially_enabled = !cuda::detail::env_flag("NN_CUDA_DISABLE");
        cuda::set_enabled(false);
        CHECK(!cuda::available());
        CHECK(cuda::unavailable_reason().find("set_enabled") != std::string::npos);
        CHECK_THROWS(cuda::Error, cuda::device());
        CHECK_THROWS(cuda::Error, cuda::Buffer(1));
        cuda::set_enabled(initially_enabled);
    }

    void test_device_properties()
    {
        const auto p = cuda::properties(cuda::device(0));
        CHECK(!p.name.empty());
        CHECK(p.major * 10 + p.minor >= 75);
        CHECK(p.total_memory > 0);
        CHECK(p.multiprocessors > 0);
        CHECK(p.warp_size == 32);
        CHECK_THROWS(std::out_of_range, cuda::device(cuda::device_count()));
    }

    void test_buffer_round_trip()
    {
        const auto host = cudatest::random(1000, 1);
        cuda::Buffer buffer(1000);
        buffer.upload(host);
        std::vector<float> back(1000);
        buffer.download(back);
        cudatest::expect_close(back, host, 0, 0, "round trip");
        CHECK(cuda::memory::stats().in_use >= 4000);
    }

    void test_streams_ordered_by_events()
    {
        const auto host = cudatest::random(3000, 8);
        cuda::Stream producer, consumer;
        cuda::Buffer buffer(3000);
        cuda::Event begin, end;
        begin.record(producer);
        buffer.upload(host, producer);
        end.record(producer);
        consumer.wait(end);
        std::vector<float> back(3000);
        buffer.download(back, consumer);
        cudatest::expect_close(back, host, 0, 0, "stream round trip");
        CHECK(end.ready());
        CHECK(begin.elapsed_ms(end) >= 0.0f);
        CHECK(consumer.ready());
    }

    void test_memory_limit_and_recovery()
    {
        cuda::memory::set_limit(64u << 20);
        CHECK_THROWS(cuda::OutOfMemory, cuda::Buffer(32u << 20));
        const auto before = cuda::memory::stats();
        {
            cuda::Buffer small(1024);
            CHECK(small.size() == 1024);
            CHECK(cuda::memory::stats().in_use == before.in_use + 4096);
            CHECK(cuda::memory::stats().peak_in_use >= before.in_use + 4096);
        }
        CHECK(cuda::memory::stats().in_use == before.in_use);
        cuda::memory::set_limit(0);
        cuda::memory::reset_peak();
        CHECK(cuda::memory::stats().peak_in_use == before.in_use);
    }

    void test_only_documented_calls_synchronize()
    {
        cuda::debug::reset_counters();
        cuda::Buffer buffer(256);
        buffer.upload(cudatest::random(256, 2));
        CHECK(cuda::debug::synchronizations() == 0);
        CHECK(cuda::debug::transfers() == 1);
        std::vector<float> back(256);
        buffer.download(back);
        CHECK(cuda::debug::synchronizations() == 1);
        CHECK(cuda::debug::transfers() == 2);
    }

    void test_stream_guard_restores_current()
    {
        const auto handle = cuda::Stream::current().handle();
        cuda::Stream first, second;
        {
            cuda::StreamGuard first_guard(first);
            CHECK(cuda::Stream::current().handle() == first.handle());
            {
                cuda::StreamGuard second_guard(second);
                CHECK(cuda::Stream::current().handle() == second.handle());
            }
            CHECK(cuda::Stream::current().handle() == first.handle());
        }
        CHECK(cuda::Stream::current().handle() == handle);
    }

    void test_staged_uploads_keep_temporary_sources_alive()
    {
        std::vector<cuda::Buffer> buffers;
        for (std::uint32_t i = 0; i < 36; ++i)
        {
            buffers.emplace_back(23456);
            buffers.back().upload(cudatest::random(23456, i));
        }
        std::vector<float> back(23456);
        for (std::uint32_t i = 0; i < buffers.size(); ++i)
        {
            buffers[i].download(back);
            cudatest::expect_close(back, cudatest::random(23456, i), 0, 0, "multiple asynchronous uploads");
        }
    }

    const cuda::Kernel &fill_kernel()
    {
        static const cuda::detail::KernelRef fill("runtime", "nn_fill_f32");
        return fill.get(cuda::device());
    }

    void test_embedded_kernel_launch_and_lazy_loading()
    {
        CHECK(cuda::detail::loaded_module_count(cuda::device()) == 0);
        cuda::Buffer buffer(1000);
        cuda::launch(fill_kernel(), {cuda::detail::grid_for(1000)}, {256}, 0, cuda::Stream::current(), buffer.data(), 2.5f, 1000LL);
        std::vector<float> back(1000);
        buffer.download(back);
        for (float value : back) CHECK(value == 2.5f);
        CHECK(cuda::detail::loaded_module_count(cuda::device()) == 1);
    }

    void test_launch_error_names_kernel()
    {
        cuda::Buffer buffer(12);
        try
        {
            cuda::launch(fill_kernel(), {1}, {2048}, 0, cuda::Stream::current(), buffer.data(), 1.0f, 12LL);
            CHECK(false);
        }
        catch (const cuda::Error &e)
        {
            const std::string message = e.what();
            CHECK(message.find("nn_fill_f32") != std::string::npos);
            CHECK(message.find("at launch") != std::string::npos);
        }
    }

    void test_public_module_api()
    {
        const auto &images = cuda::embedded::modules;
        const auto found = std::find_if(std::begin(images), std::end(images), [](const auto &image) { return std::string(image.name) == "runtime"; });
        CHECK(found != std::end(images));
        auto module = cuda::Module::from_ptx(cuda::detail::embedded_ptx(*found));
        cuda::Buffer buffer(12);
        cuda::launch(module.kernel("nn_fill_f32"), {1}, {256}, 0, cuda::Stream::current(), buffer.data(), 4.0f, 12LL);
        std::vector<float> back(12);
        buffer.download(back);
        for (float value : back) CHECK(value == 4.0f);
        CHECK_THROWS(cuda::Error, module.kernel("missing_kernel"));
    }

    void test_sync_after_launch()
    {
        cuda::Buffer buffer(12);
        cuda::debug::reset_counters();
        cuda::debug::set_sync_after_launch(true);
        cuda::launch(fill_kernel(), {1}, {256}, 0, cuda::Stream::current(), buffer.data(), 1.0f, 12LL);
        cuda::debug::set_sync_after_launch(false);
        CHECK(cuda::debug::synchronizations() == 1);
        cuda::launch(fill_kernel(), {1}, {256}, 0, cuda::Stream::current(), buffer.data(), 1.0f, 12LL);
        CHECK(cuda::debug::synchronizations() == 1);
        CHECK(cuda::debug::launches() == 2);
    }
}

int main()
{
    if (test::run({{"CUDA requirements and disabling", test_requirements_and_disabling}})) return 1;
    if (!cudatest::gpu_ready()) return cudatest::skip_or_fail("test_cuda_runtime");
    return test::run({
        {"device properties", test_device_properties},
        {"buffer round trip", test_buffer_round_trip},
        {"streams ordered by events", test_streams_ordered_by_events},
        {"memory limit and recovery", test_memory_limit_and_recovery},
        {"only documented calls synchronize", test_only_documented_calls_synchronize},
        {"nested stream guards", test_stream_guard_restores_current},
        {"staged uploads own host bytes", test_staged_uploads_keep_temporary_sources_alive},
        {"embedded kernel launch and lazy loading", test_embedded_kernel_launch_and_lazy_loading},
        {"launch error names kernel", test_launch_error_names_kernel},
        {"public module API", test_public_module_api},
        {"sync after launch", test_sync_after_launch},
    });
}

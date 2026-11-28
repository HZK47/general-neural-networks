#include "../nn_cuda_kernels.hpp"
#include "../tools/cuda_hash.hpp"
#include "test_util.hpp"

#include <chrono>
#include <cstring>

namespace
{
    namespace fs = std::filesystem;
    namespace embedded = nn::cuda::embedded;

    struct TemporaryDirectory
    {
        fs::path path;

        TemporaryDirectory()
        {
            const auto seed = std::chrono::steady_clock::now().time_since_epoch().count();
            for (unsigned attempt = 0; attempt != 100; ++attempt)
            {
                path = fs::temp_directory_path() / ("nn-cuda-hash-" + std::to_string(seed) + "-" + std::to_string(attempt));
                if (fs::create_directory(path))
                    return;
            }
            throw std::runtime_error("cannot create a temporary directory");
        }

        ~TemporaryDirectory()
        {
            std::error_code error;
            fs::remove_all(path, error);
        }
    };

    std::string ptx_of(const char *name)
    {
        for (const auto &module : embedded::modules)
        {
            if (std::strcmp(module.name, name) != 0)
                continue;
            std::string ptx;
            for (std::size_t part = 0; part < module.part_count; ++part)
                ptx += module.parts[part];
            return ptx;
        }
        throw test::Failure(std::string("missing embedded PTX module: ") + name);
    }

    void test_fresh()
    {
        CHECK(nn_tools::kernel_source_hash("../cuda") == embedded::source_hash);
    }

    void test_pieces()
    {
        CHECK(embedded::module_count == sizeof(embedded::modules) / sizeof(embedded::modules[0]));
        for (const auto &module : embedded::modules)
        {
            CHECK(module.part_count > 0);
            for (std::size_t part = 0; part < module.part_count; ++part)
                CHECK(std::strlen(module.parts[part]) <= 16000);
        }
    }

    void test_runtime_ptx()
    {
        const std::string ptx = ptx_of("runtime");
        CHECK(ptx.find(".visible .entry nn_fill_f32") != std::string::npos);
        CHECK(ptx.find(".target sm_75") != std::string::npos);
    }

    void test_crlf_hash()
    {
        TemporaryDirectory lf, crlf;
        std::ofstream(lf.path / "test.cu", std::ios::binary) << "first\nsecond\n";
        std::ofstream(crlf.path / "test.cu", std::ios::binary) << "first\r\nsecond\r\n";
        CHECK(nn_tools::kernel_source_hash(lf.path.string()) == "fnv1a64:396fd9f181ff4665");
        CHECK(nn_tools::kernel_source_hash(lf.path.string()) == nn_tools::kernel_source_hash(crlf.path.string()));
    }
}

int main()
{
    return test::run({{"embedded kernels are fresh", test_fresh}, {"PTX pieces fit MSVC limits", test_pieces},
                      {"runtime PTX targets sm_75", test_runtime_ptx}, {"source hash normalizes CRLF", test_crlf_hash}});
}

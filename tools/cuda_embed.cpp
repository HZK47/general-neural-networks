#include "cuda_hash.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace
{
    namespace fs = std::filesystem;

    class Library
    {
#ifdef _WIN32
        using Handle = HMODULE;
#else
        using Handle = void *;
#endif
        Handle handle_ = nullptr;

    public:
        Library() = default;
        Library(const Library &) = delete;
        Library &operator=(const Library &) = delete;
        ~Library()
        {
            if (!handle_)
                return;
#ifdef _WIN32
            FreeLibrary(handle_);
#else
            dlclose(handle_);
#endif
        }

        bool open(const fs::path &path)
        {
#ifdef _WIN32
            handle_ = LoadLibraryExW(fs::absolute(path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
#else
            handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
            return handle_ != nullptr;
        }

        template <typename Function>
        Function load(const char *name) const
        {
#ifdef _WIN32
            const auto symbol = GetProcAddress(handle_, name);
#else
            const auto symbol = dlsym(handle_, name);
#endif
            if (!symbol)
                throw std::runtime_error(std::string("missing NVRTC symbol: ") + name);
            static_assert(sizeof(Function) == sizeof(symbol), "unexpected function pointer size");
            Function function = nullptr;
            std::memcpy(&function, &symbol, sizeof(function));
            return function;
        }
    };

    std::string toolkit_path()
    {
#ifdef _MSC_VER
        std::size_t size = 0;
        if (getenv_s(&size, nullptr, 0, "CUDA_PATH") != 0 || size == 0)
            return {};
        std::string value(size, '\0');
        if (getenv_s(&size, value.data(), value.size(), "CUDA_PATH") != 0 || size == 0)
            return {};
        value.resize(size - 1);
        return value;
#else
        const char *value = std::getenv("CUDA_PATH");
        return value ? value : "";
#endif
    }

    void load_nvrtc(Library &library, const fs::path &explicit_path)
    {
        if (!explicit_path.empty())
        {
            if (!library.open(explicit_path))
                throw std::runtime_error("cannot load NVRTC: " + explicit_path.string());
            return;
        }
        const auto toolkit = toolkit_path();
        if (!toolkit.empty())
        {
#ifdef _WIN32
            const auto bin = fs::path(toolkit) / "bin";
            if (fs::is_directory(bin))
            {
                std::vector<fs::path> paths;
                for (const auto &entry : fs::directory_iterator(bin))
                {
                    const auto name = entry.path().filename().string();
                    const std::string suffix = "_0.dll";
                    if (name.size() > suffix.size() && name.rfind("nvrtc64_", 0) == 0 &&
                        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
                        paths.push_back(entry.path());
                }
                std::sort(paths.rbegin(), paths.rend());
                for (const auto &path : paths)
                    if (library.open(path))
                        return;
            }
#else
            for (const char *dir : {"lib64", "lib"})
                for (const char *name : {"libnvrtc.so.12", "libnvrtc.so.13"})
                    if (library.open(fs::path(toolkit) / dir / name))
                        return;
#endif
        }
#ifndef _WIN32
        if (library.open("libnvrtc.so.12") || library.open("libnvrtc.so.13"))
            return;
#endif
        throw std::runtime_error("cannot load NVRTC. Set CUDA_PATH or pass --nvrtc PATH");
    }

    struct Header
    {
        std::string name;
        std::string source;
    };

    struct Image
    {
        std::string name;
        int min_compute;
        std::string ptx;
    };

    std::string clean_ptx(const std::string &ptx)
    {
        std::string out;
        out.reserve(ptx.size());
        for (std::size_t begin = 0; begin < ptx.size();)
        {
            const auto newline = ptx.find('\n', begin);
            auto end = newline == std::string::npos ? ptx.size() : newline;
            while (end > begin && (ptx[end - 1] == ' ' || ptx[end - 1] == '\t' || ptx[end - 1] == '\r'))
                --end;
            out.append(ptx, begin, end - begin);
            if (newline == std::string::npos)
                break;
            out += '\n';
            begin = newline + 1;
        }
        return out;
    }

    class Compiler
    {
        struct ProgramHandle;
        using Program = ProgramHandle *;
        using Create = int (*)(Program *, const char *, const char *, int, const char *const *, const char *const *);
        using Destroy = int (*)(Program *);
        using Compile = int (*)(Program, int, const char *const *);
        using Size = int (*)(Program, std::size_t *);
        using Get = int (*)(Program, char *);
        using ErrorString = const char *(*)(int);

        Create create_;
        Destroy destroy_;
        Compile compile_;
        Size ptx_size_, log_size_;
        Get ptx_, log_;
        ErrorString error_string_;

        void check(int result, const std::string &operation) const
        {
            if (result != 0)
                throw std::runtime_error(operation + ": " + error_string_(result));
        }

        std::string get_text(Program program, Size size, Get read, const char *description) const
        {
            std::size_t n = 0;
            check(size(program, &n), description);
            if (!n)
                return {};
            std::string result(n, '\0');
            check(read(program, result.data()), description);
            if (result.back() == '\0')
                result.pop_back();
            return result;
        }

    public:
        explicit Compiler(const Library &library)
            : create_(library.load<Create>("nvrtcCreateProgram")), destroy_(library.load<Destroy>("nvrtcDestroyProgram")),
              compile_(library.load<Compile>("nvrtcCompileProgram")), ptx_size_(library.load<Size>("nvrtcGetPTXSize")),
              log_size_(library.load<Size>("nvrtcGetProgramLogSize")), ptx_(library.load<Get>("nvrtcGetPTX")),
              log_(library.load<Get>("nvrtcGetProgramLog")), error_string_(library.load<ErrorString>("nvrtcGetErrorString"))
        {
        }

        Image compile(const fs::path &path, const std::vector<Header> &headers, bool debug) const
        {
            const std::string source = nn_tools::detail::read_kernel_source(path);
            const std::string filename = path.filename().string();
            const std::string prefix = "// nn-module: arch=compute_";
            int compute = 75;
            if (source.rfind(prefix, 0) == 0)
            {
                const auto first_end = source.find('\n');
                const std::string suffix = source.substr(prefix.size(), first_end - prefix.size());
                if (suffix.empty() || suffix.find_first_not_of("0123456789") != std::string::npos)
                    throw std::runtime_error(filename + ": invalid compute architecture");
                compute = std::stoi(suffix);
            }

            std::vector<const char *> include_names, include_sources;
            for (const auto &header : headers)
            {
                include_names.push_back(header.name.c_str());
                include_sources.push_back(header.source.c_str());
            }
            struct ScopedProgram
            {
                Destroy destroy;
                Program handle = nullptr;
                ~ScopedProgram() { if (handle) destroy(&handle); }
            } program{destroy_};

            check(create_(&program.handle, source.c_str(), filename.c_str(), static_cast<int>(headers.size()),
                          include_sources.data(), include_names.data()), filename);
            const std::string architecture = "--gpu-architecture=compute_" + std::to_string(compute);
            const char *const options[] = {architecture.c_str(), "--std=c++17", "-lineinfo"};
            const int status = compile_(program.handle, debug ? 3 : 2, options);
            const std::string diagnostics = get_text(program.handle, log_size_, log_, "read NVRTC log");
            if (status != 0)
                throw std::runtime_error(filename + ": " + error_string_(status) + "\n" + diagnostics);
            if (!diagnostics.empty())
                std::cerr << diagnostics;
            return {path.stem().string(), compute, clean_ptx(get_text(program.handle, ptx_size_, ptx_, "read PTX"))};
        }
    };

    void write_header(std::ostream &out, const std::string &hash, const std::vector<Image> &images)
    {
        constexpr std::size_t limit = 16000;
        out << "// Generated by tools/cuda_embed.cpp. Do not edit.\n#pragma once\n\n#include <cstddef>\n\n"
               "namespace nn::cuda::embedded\n{\n"
               "    struct ModuleImage\n    {\n        const char *name;\n        int min_compute;\n"
               "        const char *const *parts;\n        std::size_t part_count;\n    };\n"
               "    inline constexpr const char *source_hash = \"" << hash << "\";\n\n";
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            const auto &image = images[i];
            if (image.ptx.empty() || image.ptx.find(")nnptx") != std::string::npos)
                throw std::runtime_error(image.name + ": PTX is empty or contains the raw string delimiter");
            out << "    inline const char *const module_" << i << "[] = {\n";
            for (std::size_t start = 0; start < image.ptx.size();)
            {
                std::size_t end = image.ptx.size();
                if (end - start > limit)
                {
                    end = image.ptx.rfind('\n', start + limit - 1);
                    if (end == std::string::npos || end < start)
                        throw std::runtime_error(image.name + ": PTX line exceeds the string literal limit");
                    ++end;
                }
                out << "R\"nnptx(";
                out.write(image.ptx.data() + start, static_cast<std::streamsize>(end - start));
                out << ")nnptx\",\n";
                start = end;
            }
            out << "    };\n\n";
        }
        out << "    inline const ModuleImage modules[] = {\n";
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            const auto &image = images[i];
            if (image.name.find_first_of("\r\n") != std::string::npos)
                throw std::runtime_error("invalid PTX module name");
            out << "        {" << std::quoted(image.name) << ", " << image.min_compute << ", module_" << i
                << ", sizeof(module_" << i << ") / sizeof(module_" << i << "[0])},\n";
        }
        out << "    };\n    inline constexpr std::size_t module_count = " << images.size() << ";\n}\n";
    }
}

int main(int argc, char *argv[])
try
{
    if (argc < 3)
        throw std::invalid_argument("usage: cuda_embed <cuda-dir> <output> [--debug] [--nvrtc PATH]");
    bool debug = false;
    fs::path library_path;
    for (int i = 3; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--debug")
            debug = true;
        else if (arg == "--nvrtc" && i + 1 < argc)
            library_path = argv[++i];
        else
            throw std::invalid_argument("invalid option: " + arg);
    }

    const fs::path directory = argv[1];
    const auto files = nn_tools::detail::kernel_files(directory);
    const auto hash = nn_tools::kernel_source_hash(directory.string());
    std::vector<Header> headers;
    for (const auto &file : files)
        if (file.extension() == ".cuh")
            headers.push_back({file.filename().string(), nn_tools::detail::read_kernel_source(file)});

    Library library;
    load_nvrtc(library, library_path);
    const Compiler compiler(library);
    std::vector<Image> images;
    for (const auto &file : files)
        if (file.extension() == ".cu")
            images.push_back(compiler.compile(file, headers, debug));
    if (images.empty())
        throw std::invalid_argument("no .cu sources in " + directory.string());
    if (hash != nn_tools::kernel_source_hash(directory.string()))
        throw std::runtime_error("kernel sources changed during compilation");

    std::ostringstream generated;
    write_header(generated, hash, images);
    std::ofstream output(argv[2], std::ios::binary | std::ios::trunc);
    output << generated.str();
    output.close();
    if (!output)
        throw std::runtime_error(std::string("cannot write: ") + argv[2]);
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << "cuda_embed: " << error.what() << '\n';
    return 1;
}

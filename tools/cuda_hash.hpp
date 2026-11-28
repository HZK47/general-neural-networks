#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn_tools
{
    namespace detail
    {
        inline std::string read_kernel_source(const std::filesystem::path &path)
        {
            std::ifstream file(path, std::ios::binary);
            if (!file)
                throw std::runtime_error("cannot open: " + path.string());
            const std::string raw((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            if (file.bad())
                throw std::runtime_error("cannot read: " + path.string());
            std::string source;
            source.reserve(raw.size());
            for (std::size_t i = 0; i < raw.size(); ++i)
            {
                if (raw[i] == '\r' && i + 1 < raw.size() && raw[i + 1] == '\n')
                    continue;
                source.push_back(raw[i]);
            }
            return source;
        }

        inline std::vector<std::filesystem::path> kernel_files(const std::filesystem::path &directory)
        {
            std::vector<std::filesystem::path> paths;
            for (const auto &entry : std::filesystem::directory_iterator(directory))
            {
                const auto extension = entry.path().extension();
                if ((extension == ".cu" || extension == ".cuh") && entry.is_regular_file())
                    paths.push_back(entry.path());
            }
            std::sort(paths.begin(), paths.end(), [](const auto &a, const auto &b) { return a.filename() < b.filename(); });
            return paths;
        }
    }

    inline std::string kernel_source_hash(const std::string &directory)
    {
        std::uint64_t hash = 14695981039346656037ull;
        const auto append = [&hash](const std::string &bytes) {
            for (const unsigned char byte : bytes)
            {
                hash ^= byte;
                hash *= 1099511628211ull;
            }
        };
        for (const auto &path : detail::kernel_files(directory))
        {
            append(path.filename().string() + '\n');
            append(detail::read_kernel_source(path));
        }
        std::ostringstream result;
        result << "fnv1a64:" << std::hex << std::setfill('0') << std::setw(16) << hash;
        return result.str();
    }
}

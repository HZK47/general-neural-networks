// Minimal test helpers shared by the test programs.
#pragma once

#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace test
{
    struct Failure : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    inline std::string where(const char *file, int line) { return std::string(file) + ":" + std::to_string(line); }

    struct Case
    {
        const char *name;
        std::function<void()> run;
    };

    // Runs each case, prints PASS/FAIL, and returns the process exit code.
    inline int run(const std::vector<Case> &cases)
    {
        int failures = 0;
        for (const auto &c : cases)
        {
            try
            {
                c.run();
                std::printf("PASS %s\n", c.name);
            }
            catch (const std::exception &e)
            {
                ++failures;
                std::printf("FAIL %s - %s\n", c.name, e.what());
            }
            std::fflush(stdout);
        }
        std::printf("%d/%zu passed\n", int(cases.size()) - failures, cases.size());
        return failures == 0 ? 0 : 1;
    }
}

#define CHECK(cond)                                                                    \
    do                                                                                 \
    {                                                                                  \
        if (!(cond))                                                                   \
            throw test::Failure(test::where(__FILE__, __LINE__) + " CHECK(" #cond ")"); \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                                                          \
    do                                                                                                             \
    {                                                                                                              \
        const double a_ = double(actual), e_ = double(expected), t_ = double(tol);                                 \
        if (!(std::abs(a_ - e_) <= t_))                                                                            \
            throw test::Failure(test::where(__FILE__, __LINE__) + " " #actual " = " + std::to_string(a_) +           \
                                ", expected " + std::to_string(e_) + " (tol " + std::to_string(t_) + ")");         \
    } while (0)

#define CHECK_THROWS(type, expr)                                                                       \
    do                                                                                                 \
    {                                                                                                  \
        bool thrown_ = false;                                                                          \
        try                                                                                            \
        {                                                                                              \
            expr;                                                                                      \
        }                                                                                              \
        catch (const type &)                                                                           \
        {                                                                                              \
            thrown_ = true;                                                                            \
        }                                                                                              \
        if (!thrown_)                                                                                  \
            throw test::Failure(test::where(__FILE__, __LINE__) + " expected " #type " from " #expr); \
    } while (0)

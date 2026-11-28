# Portable build of the tests, the demo and the benchmarks (GCC, Clang or MSVC).
#   cmake -S tests -B tests/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build tests/build --config Release
#   ctest --test-dir tests/build -C Release --output-on-failure
cmake_minimum_required(VERSION 3.16)
project(nn_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

if(MSVC)
    add_compile_options(/W4 /EHsc /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Wshadow)
    if(MINGW)
        add_link_options(-static) # avoid a mismatched libstdc++ DLL from another toolchain
    endif()
endif()

include(CTest)
function(nn_program name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
    target_link_libraries(${name} PRIVATE Threads::Threads)
endfunction()

foreach(t test_legacy test_compat test_kernels test_tensor test_network test_models)
    nn_program(${t} ${t}.cpp)
    add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
nn_program(test_multi_tu test_multi_tu_a.cpp test_multi_tu_b.cpp)
add_test(NAME test_multi_tu COMMAND test_multi_tu)
nn_program(demo ../main.cpp)
add_test(NAME demo COMMAND demo)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench_legacy.cpp")
    nn_program(bench_current bench_legacy.cpp)
endif()
nn_program(bench_models bench_models.cpp)

option(NN_CUDA_REQUIRED "Fail CUDA tests when NVIDIA CUDA is unavailable" OFF)
nn_program(test_cuda_embed test_cuda_embed.cpp)
add_test(NAME test_cuda_embed COMMAND test_cuda_embed WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

function(nn_cuda_program name)
    nn_program(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE ${CMAKE_DL_LIBS})
endfunction()

function(nn_cuda_test name)
    nn_cuda_program(${name} ${ARGN})
    add_test(NAME ${name} COMMAND ${name} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    if(NN_CUDA_REQUIRED)
        set_tests_properties(${name} PROPERTIES ENVIRONMENT "NN_CUDA_REQUIRED=1")
    endif()
endfunction()

foreach(t test_cuda_runtime test_cuda_exit test_cuda_kernels test_cuda_network test_cuda_tensor test_cuda_models test_cuda_control)
    nn_cuda_test(${t} ${t}.cpp)
endforeach()
nn_cuda_test(test_cuda_multi_tu test_cuda_multi_tu_a.cpp test_cuda_multi_tu_b.cpp)
nn_cuda_test(demo_cuda ../main_cuda.cpp)
nn_cuda_program(bench_cuda bench_cuda.cpp)
nn_cuda_program(cuda_embed ../tools/cuda_embed.cpp)

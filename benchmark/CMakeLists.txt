# Builds the benchmark harnesses against the library in the parent directory:
#   cmake -S benchmark -B build-bench -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-bench --config Release
# Linking the vc_delta3d target carries its link dependencies (libm, and
# compiler-rt's builtins under ClangCL) to the harnesses on every platform.
cmake_minimum_required(VERSION 3.22)
project(vc_delta3d_benchmark LANGUAGES C CXX)

add_subdirectory(.. vc_delta3d)

add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE vc_delta3d::vc_delta3d)

add_executable(ladder ladder.c)
target_link_libraries(ladder PRIVATE vc_delta3d::vc_delta3d)

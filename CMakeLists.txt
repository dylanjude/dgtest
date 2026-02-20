cmake_minimum_required(VERSION 3.14)
project(dg3d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(dg3d
    src/main.cpp
    src/DGSolver.cpp
    src/Kernels.cpp
)

target_include_directories(dg3d PRIVATE src)
target_compile_options(dg3d PRIVATE -O3 -Wall -Wextra)

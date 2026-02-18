cmake_minimum_required(VERSION 3.14)
project(dg2d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(dg2d
    src/main.cpp
    src/DGSolver.cpp
    src/Kernels.cpp
)

target_include_directories(dg2d PRIVATE src)
target_compile_options(dg2d PRIVATE -O2 -Wall -Wextra)

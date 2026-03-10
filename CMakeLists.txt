cmake_minimum_required(VERSION 3.14)
project(dg2d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OCCA
list(APPEND CMAKE_PREFIX_PATH "/home/dylan/local/occa-2.0.0/install")
find_package(OCCA REQUIRED)

add_executable(dg2d
    src/main.cpp
    src/DGSolver.cpp
)

target_include_directories(dg2d PRIVATE src)
target_compile_options(dg2d PRIVATE -O2 -Wall -Wextra)
target_link_libraries(dg2d PRIVATE OCCA::libocca)

# Pass OKL directory path as compile-time define
target_compile_definitions(dg2d PRIVATE
    DG2D_OKL_DIR="${CMAKE_SOURCE_DIR}/src/okl"
)

cmake_minimum_required(VERSION 3.20)
project(wds_directstorage_compile_check LANGUAGES CXX)
add_library(wds_bridge OBJECT "${LLAMA_SOURCE}/src/wds-directstorage-loader.cpp")
target_compile_features(wds_bridge PRIVATE cxx_std_17)
target_include_directories(wds_bridge PRIVATE "${LLAMA_SOURCE}/src" "${LLAMA_SOURCE}/include" "${LLAMA_SOURCE}/ggml/include" "${DSTORAGE_INCLUDE}" "${CUDART_INCLUDE}" "${CUDA_CRT_INCLUDE}")

add_library(wds_shared_weight OBJECT "${LLAMA_SOURCE}/ggml/src/ggml-cuda/wds-shared-weight.cpp")
target_compile_features(wds_shared_weight PRIVATE cxx_std_17)
target_include_directories(wds_shared_weight PRIVATE "${CUDART_INCLUDE}" "${CUDA_CRT_INCLUDE}")

cmake_minimum_required(VERSION 3.16)
project(roots_peer_dma_contract LANGUAGES CXX)
add_executable(roots-peer-dma-address-check address-check.cpp)
target_compile_features(roots-peer-dma-address-check PRIVATE cxx_std_17)
enable_testing()
add_test(NAME peer-dma-address-contract COMMAND roots-peer-dma-address-check)

add_executable(roots-compressed-dma-route-check compressed-route-check.cpp)
target_compile_features(roots-compressed-dma-route-check PRIVATE cxx_std_17)
add_test(NAME compressed-dma-route-contract COMMAND roots-compressed-dma-route-check)

add_executable(roots-compressed-pipeline-check compressed-pipeline-check.cpp)
target_compile_features(roots-compressed-pipeline-check PRIVATE cxx_std_17)
add_test(NAME compressed-dma-pipeline-contract COMMAND roots-compressed-pipeline-check)

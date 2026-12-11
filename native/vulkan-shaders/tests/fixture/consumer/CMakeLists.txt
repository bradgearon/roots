cmake_minimum_required(VERSION 3.19)
project(ShaderArchiveConsumer LANGUAGES CXX)
add_executable(ggml-vulkan main.cpp)
include("${CMAKE_CURRENT_SOURCE_DIR}/wds-vulkan-shader-consume.cmake")

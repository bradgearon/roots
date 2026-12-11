cmake_minimum_required(VERSION 3.19)
project(FakeGlslc LANGUAGES CXX)
add_executable(fake-glslc fake-generator.cpp)
set_target_properties(fake-glslc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

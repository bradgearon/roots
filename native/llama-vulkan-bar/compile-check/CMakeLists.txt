cmake_minimum_required(VERSION 3.20)
project(wds_vulkan_bar_compile_check LANGUAGES CXX)
if(NOT WIN32)
    message(FATAL_ERROR "Windows SDK required")
endif()
add_library(wds_vulkan_bar OBJECT "${LLAMA_SOURCE}/src/wds-vulkan-bar-loader.cpp")
target_compile_features(wds_vulkan_bar PRIVATE cxx_std_17)
target_include_directories(wds_vulkan_bar PRIVATE "${LLAMA_SOURCE}/src" "${LLAMA_SOURCE}/include" "${LLAMA_SOURCE}/ggml/include")

enable_testing()
add_executable(wds_overlapped_queue_check "../../windows-nvme-bar/overlapped-queue-check.cpp")
target_compile_features(wds_overlapped_queue_check PRIVATE cxx_std_17)
target_compile_definitions(wds_overlapped_queue_check PRIVATE _WIN32_WINNT=0x0A00)
add_test(NAME wds_overlapped_queue_check COMMAND wds_overlapped_queue_check)

add_executable(wds_sector_layout_check "../sector-layout-check.cpp")
target_compile_features(wds_sector_layout_check PRIVATE cxx_std_17)
add_test(NAME wds_sector_layout_check COMMAND wds_sector_layout_check)


# Compile the in-process acceptance program against the exact pinned
# public headers. Hardware execution/linkage requires the full engine.
add_library(wds_vulkan_residency_compile OBJECT "${LLAMA_SOURCE}/src/wds-vulkan-residency-check.cpp")
target_compile_features(wds_vulkan_residency_compile PRIVATE cxx_std_17)
target_include_directories(wds_vulkan_residency_compile PRIVATE "${LLAMA_SOURCE}/src" "${LLAMA_SOURCE}/include" "${LLAMA_SOURCE}/ggml/include")


add_library(wds_vulkan_metadata_compile OBJECT "${LLAMA_SOURCE}/src/wds-vulkan-metadata-cache.cpp")
target_compile_features(wds_vulkan_metadata_compile PRIVATE cxx_std_17)
target_include_directories(wds_vulkan_metadata_compile PRIVATE "${LLAMA_SOURCE}/src" "${LLAMA_SOURCE}/include" "${LLAMA_SOURCE}/ggml/include")
target_compile_definitions(wds_vulkan_metadata_compile PRIVATE _WIN32_WINNT=0x0A00)
# Compile the actual modified vocab implementation, not a mock of the
# transfer API. No Vulkan SDK/shader build is needed for this check.
add_library(wds_vulkan_vocab_compile OBJECT "${LLAMA_SOURCE}/src/llama-vocab.cpp")
target_compile_features(wds_vulkan_vocab_compile PRIVATE cxx_std_17)
target_include_directories(wds_vulkan_vocab_compile PRIVATE "${LLAMA_SOURCE}/src" "${LLAMA_SOURCE}/include" "${LLAMA_SOURCE}/ggml/include" "${LLAMA_SOURCE}/ggml/src")

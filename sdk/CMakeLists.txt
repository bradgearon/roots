cmake_minimum_required(VERSION 3.24)
project(RootsSDK VERSION 0.1.0 LANGUAGES C CXX)
if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "The first distributable native host is Windows x64. Portable contracts remain in native/roots-runtime and native/rax-reference.")
endif()
set(ROOTS_LLAMA_SOURCE "" CACHE PATH "Clean pinned llama.cpp checkout (b11960)")
set(CMAKE_CUDA_ARCHITECTURES "86;120" CACHE STRING "CUDA architectures for the package")
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
include(CTest)
set(ROOTS_LLAMA_CUDA ON CACHE BOOL "" FORCE)
set(ROOTS_LLAMA_VMM ON CACHE BOOL "" FORCE)
set(ROOTS_LLAMA_LIVE_GRAPH ON CACHE BOOL "" FORCE)
set(ROOTS_LLAMA_RAX_PROBE ON CACHE BOOL "" FORCE)
set(ROOTS_LLAMA_RCT_PROBE ON CACHE BOOL "" FORCE)
set(ROOTS_RUNTIME_TESTS "${BUILD_TESTING}" CACHE BOOL "" FORCE)
set(ROOTS_RAX_CUDA ON CACHE BOOL "" FORCE)
set(ROOTS_REPO "${CMAKE_CURRENT_LIST_DIR}/..")
# Keep the existing qualified compilation graph. No copies of numeric kernels.
add_subdirectory("${ROOTS_REPO}/native/roots-llama" llama EXCLUDE_FROM_ALL)
add_subdirectory("${ROOTS_REPO}/native/roots-runtime" runtime EXCLUDE_FROM_ALL)
set(SDK_PROGRAMS roots roots-rax-host roots-rct roots-runtime-cli)
add_custom_target(roots-sdk DEPENDS ${SDK_PROGRAMS})
if(BUILD_TESTING)
  add_subdirectory("${ROOTS_REPO}/native/rax-reference" qualification EXCLUDE_FROM_ALL)
  add_custom_target(roots-sdk-checks DEPENDS roots-sdk
    roots-runtime-check roots-mixed-check roots-intent-check roots-tiering-check
    rax-operation-memo-check rax-persistent-memo-check rax-hierarchical-memo-check
    rax-attention-evaluation-check rax-kv-mesh-check rax-kv-metadata-check
    rax-attention-evaluation-cuda rax-kv-streaming-mesh-cuda rax-kv-transfer-cuda)
endif()
# Explicit installation set. No probe binaries or source-tree shortcuts.
install(TARGETS ${SDK_PROGRAMS} RUNTIME_DEPENDENCY_SET roots-sdk-deps
  RUNTIME DESTINATION bin COMPONENT Runtime)
install(RUNTIME_DEPENDENCY_SET roots-sdk-deps
  DIRECTORIES "${CUDAToolkit_BIN_DIR}"
  PRE_EXCLUDE_REGEXES "^[Aa][Pp][Ii]-[Mm][Ss]-" "^[Ee][Xx][Tt]-[Mm][Ss]-" "^[Nn][Vv][Cc][Uu][Dd][Aa]\\.dll$"
  POST_EXCLUDE_REGEXES ".*[/\\\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\\\].*" ".*[/\\\\][Ss][Yy][Ss][Ww][Oo][Ww]64[/\\\\].*"
  RUNTIME DESTINATION bin COMPONENT Runtime)
# NVRTC loads these companion libraries dynamically; the PE dependency scan
# cannot see them. Only install the matching toolkit's redistribution DLLs.
file(GLOB SDK_NVRTC "${CUDAToolkit_BIN_DIR}/nvrtc64_*.dll"
  "${CUDAToolkit_BIN_DIR}/nvrtc-builtins64_*.dll"
  "${CUDAToolkit_BIN_DIR}/nvJitLink_*.dll")
if(SDK_NVRTC)
  install(FILES ${SDK_NVRTC} DESTINATION bin COMPONENT Runtime)
endif()
install(FILES apps/http/roots-serve.py
  "${ROOTS_REPO}/native/memory-fabric/serve-gemma-native.py"
  "${ROOTS_REPO}/native/memory-fabric/rax_http_backend.py"
  "${ROOTS_REPO}/native/memory-fabric/rax_host_build.py"
  DESTINATION share/roots/http COMPONENT Runtime)
install(FILES README.md INTEGRATION.md DESTINATION . COMPONENT Runtime)
install(FILES "${ROOTS_REPO}/LICENSE" DESTINATION share/roots/licenses COMPONENT Runtime)
if(EXISTS "${ROOTS_LLAMA_SOURCE}/LICENSE")
  install(FILES "${ROOTS_LLAMA_SOURCE}/LICENSE" DESTINATION share/roots/licenses RENAME llama-LICENSE COMPONENT Runtime)
endif()
find_package(Git QUIET)
set(SDK_REVISION "unknown")
if(Git_FOUND)
  execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${ROOTS_REPO}" rev-parse HEAD
    OUTPUT_VARIABLE SDK_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
configure_file(release.txt.in release.txt @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/release.txt" DESTINATION share/roots COMPONENT Runtime)

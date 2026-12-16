include_guard(GLOBAL)
# One native shader build for the CLI, API and embedded Android app.
  # AOT native Roots shader, not the GGML Vulkan backend.
  find_program(ROOTS_GLSLC NAMES glslc glslc.exe
    HINTS "${CMAKE_ANDROID_NDK}/shader-tools/windows-x86_64"
          "${CMAKE_ANDROID_NDK}/shader-tools/linux-x86_64"
          "${CMAKE_ANDROID_NDK}/shader-tools/darwin-x86_64"
          "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    NO_CMAKE_FIND_ROOT_PATH REQUIRED)
  set(rax_shader "${CMAKE_CURRENT_LIST_DIR}/../rax-reference/shaders")
  set(rax_spv "${CMAKE_CURRENT_BINARY_DIR}/roots-rax-projection.spv")
  set(rax_header "${CMAKE_CURRENT_BINARY_DIR}/roots-rax-projection-spv.h")
  add_custom_command(OUTPUT "${rax_header}"
    COMMAND "${ROOTS_GLSLC}" --target-env=vulkan1.0 -O -fshader-stage=compute "${rax_shader}/rax-projection.comp" -o "${rax_spv}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${rax_spv}" "-DOUTPUT=${rax_header}" -P "${rax_shader}/embed-spv.cmake"
    DEPENDS "${rax_shader}/rax-projection.comp" "${rax_shader}/embed-spv.cmake"
    VERBATIM)
  set(rax_sub_spv "${CMAKE_CURRENT_BINARY_DIR}/roots-rax-subgroup.spv")
  set(rax_sub_header "${CMAKE_CURRENT_BINARY_DIR}/roots-rax-subgroup-spv.h")
  add_custom_command(OUTPUT "${rax_sub_header}"
    COMMAND "${ROOTS_GLSLC}" --target-env=vulkan1.1 -DROOTS_RAX_SUBGROUP=1 -O -fshader-stage=compute "${rax_shader}/rax-projection.comp" -o "${rax_sub_spv}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${rax_sub_spv}" "-DOUTPUT=${rax_sub_header}" "-DSYMBOL=roots_rax_subgroup_spv" -P "${rax_shader}/embed-spv.cmake"
    DEPENDS "${rax_shader}/rax-projection.comp" "${rax_shader}/embed-spv.cmake"
    VERBATIM)
  set(rax_gemm_spv "${CMAKE_CURRENT_BINARY_DIR}/roots-rax-gemm.spv")
  set(rax_gemm_header "${CMAKE_CURRENT_BINARY_DIR}/roots-rax-gemm-spv.h")
  add_custom_command(OUTPUT "${rax_gemm_header}"
    COMMAND "${ROOTS_GLSLC}" --target-env=vulkan1.0 -DROOTS_RAX_GEMM=1 -O -fshader-stage=compute "${rax_shader}/rax-projection.comp" -o "${rax_gemm_spv}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${rax_gemm_spv}" "-DOUTPUT=${rax_gemm_header}" "-DSYMBOL=roots_rax_gemm_spv" -P "${rax_shader}/embed-spv.cmake"
    DEPENDS "${rax_shader}/rax-projection.comp" "${rax_shader}/embed-spv.cmake"
    VERBATIM)
  add_custom_target(roots-rax-vulkan-shader DEPENDS "${rax_header}" "${rax_sub_header}" "${rax_gemm_header}")
  add_library(roots-rax-vulkan INTERFACE)
  add_dependencies(roots-rax-vulkan roots-rax-vulkan-shader)
  target_include_directories(roots-rax-vulkan INTERFACE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(roots-rax-vulkan INTERFACE ROOTS_MOBILE_VULKAN=1)
  if(ANDROID)
    find_library(ROOTS_MOBILE_VULKAN_LIB vulkan REQUIRED)
    target_link_libraries(roots-rax-vulkan INTERFACE "${ROOTS_MOBILE_VULKAN_LIB}")
  else()
    find_package(Vulkan REQUIRED)
    target_link_libraries(roots-rax-vulkan INTERFACE Vulkan::Vulkan)
  endif()

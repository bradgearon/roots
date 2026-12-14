cmake_minimum_required(VERSION 3.20)
project(roots_rfc LANGUAGES CXX)
if(WIN32 AND NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Roots executable target requires a 64-bit compiler")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/EHsc> $<$<COMPILE_LANGUAGE:CXX>:/bigobj> $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
find_package(Threads REQUIRED)
# Make generator implementation inputs explicit: MSBuild's incremental
# header tracking can be stale across checkouts/shared drives.
set(rfc_compiler_headers
  "${CMAKE_CURRENT_SOURCE_DIR}/aot-cpu-x64.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/aot-graph-fusion.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/execution-graph.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/container-assembly.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/../memory-fabric/fabric-assembly.h")
# A content fingerprint changes the compiler's command line even if a
# checkout preserves timestamps, and independently invalidates the output.
set(rfc_compiler_inputs "${CMAKE_CURRENT_SOURCE_DIR}/rfc-plan.cpp" ${rfc_compiler_headers})
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${rfc_compiler_inputs})
set(rfc_compiler_digest "")
foreach(input IN LISTS rfc_compiler_inputs)
  file(SHA256 "${input}" input_hash)
  string(APPEND rfc_compiler_digest "${input_hash}")
endforeach()
string(SHA256 rfc_compiler_digest "${rfc_compiler_digest}")
add_executable(rfc-plan rfc-plan.cpp ${rfc_compiler_headers})
target_compile_definitions(rfc-plan PRIVATE ROOTS_RFC_COMPILER_FINGERPRINT="${rfc_compiler_digest}")
set(rfc_runtime_inputs
  "${CMAKE_CURRENT_SOURCE_DIR}/fabric-run.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpu-dispatch.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/rfc-prepared-plan.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/rfc-library-impl.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/rfc-library.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/resident-version.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/../memory-fabric/memory-fabric.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/../linux-fabric-pager/runtime-cuda-provider.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${rfc_runtime_inputs})
set(rfc_runtime_digest "")
foreach(input IN LISTS rfc_runtime_inputs)
  file(SHA256 "${input}" input_hash)
  string(APPEND rfc_runtime_digest "${input_hash}")
endforeach()
string(SHA256 rfc_runtime_digest "${rfc_runtime_digest}")
add_executable(fabric-run fabric-run.cpp)
function(roots_link_runtime target)
  target_compile_definitions(${target} PRIVATE ROOTS_RFC_RUNTIME_FINGERPRINT="${rfc_runtime_digest}")
  target_link_libraries(${target} PRIVATE Threads::Threads)
  if(WIN32)
    target_link_libraries(${target} PRIVATE bcrypt)
  else()
    target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
  endif()
endfunction()
roots_link_runtime(fabric-run)
if(WIN32)
  target_link_libraries(fabric-run PRIVATE advapi32)
  add_executable(fabric-submit fabric-submit.cpp)
  target_link_libraries(fabric-submit PRIVATE advapi32)
  add_executable(fabric-video fabric-video-win.cpp)
  target_link_libraries(fabric-video PRIVATE advapi32 user32 gdi32 ole32 windowscodecs d3d11 dxgi Threads::Threads)
  option(ROOTS_VIDEO_CUDA_PREVIEW "Enable the owned CUDA preview qualification source" OFF)
  if(ROOTS_VIDEO_CUDA_PREVIEW)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(fabric-video PRIVATE ROOTS_VIDEO_CUDA_PREVIEW=1)
    target_link_libraries(fabric-video PRIVATE CUDA::cuda_driver)
    add_executable(fabric-video-gl fabric-video-gl.cpp)
    target_link_libraries(fabric-video-gl PRIVATE CUDA::cuda_driver opengl32 gdi32 user32 Threads::Threads)
  endif()
endif()
set(ROOTS_PROGRAM "${CMAKE_CURRENT_SOURCE_DIR}/graph-smoke.rfa" CACHE FILEPATH "RFA source compiled into the executable")
set(ROOTS_BUDGET_MIB "4" CACHE STRING "Fixed payload budget (MiB)")
set(ROOTS_BACKEND "ram" CACHE STRING "Fixed backend: cuda or ram")
set(ROOTS_OPT "3" CACHE STRING "RFA optimization level (0..3)")
option(ROOTS_LIBRARY_ONLY "Compile a library plan (allows resident parameters)" OFF)
if(ROOTS_LIBRARY_ONLY)
  set(rfc_kind library)
else()
  set(rfc_kind executable)
endif()
set(ROOTS_CUBIN_ARCH "" CACHE STRING "Comma-separated CUDA architectures, empty for PTX only")
option(ROOTS_CUBIN_PORTABLE "Permit PTX fallback when no embedded CUBIN loads" ON)
if(NOT ROOTS_OPT MATCHES "^[0-3]$")
  message(FATAL_ERROR "ROOTS_OPT must be 0..3")
endif()
if(ROOTS_CUBIN_ARCH AND NOT ROOTS_BACKEND STREQUAL "cuda")
  message(FATAL_ERROR "CUBIN embedding requires ROOTS_BACKEND=cuda")
endif()
get_filename_component(program_path "${ROOTS_PROGRAM}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
# CMake FILEPATH cache values provided relative to the invocation directory
# can be normalized there before this project sees them. Resolve the
# documented basename shorthand when that normalized path does not exist.
if(NOT EXISTS "${program_path}")
  get_filename_component(program_name "${ROOTS_PROGRAM}" NAME)
  get_filename_component(rfc_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${program_name}" AND (ROOTS_PROGRAM STREQUAL program_name OR ROOTS_PROGRAM STREQUAL "${CMAKE_SOURCE_DIR}/${program_name}" OR ROOTS_PROGRAM STREQUAL "${CMAKE_CURRENT_BINARY_DIR}/${program_name}" OR ROOTS_PROGRAM STREQUAL "${rfc_repo_root}/${program_name}"))
    set(program_path "${CMAKE_CURRENT_SOURCE_DIR}/${program_name}")
  else()
    message(FATAL_ERROR "RFA source not found: ${program_path}. Set ROOTS_PROGRAM to an absolute source path.")
  endif()
endif()
set(generated "${CMAKE_CURRENT_BINARY_DIR}/rfc-embedded-plan.h")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/rfc-options.txt"
  CONTENT "${program_path}\n${ROOTS_BUDGET_MIB}\n${ROOTS_BACKEND}\n${ROOTS_OPT}\n${rfc_kind}\n${rfc_compiler_digest}\n")
set(specializations "${CMAKE_CURRENT_BINARY_DIR}/rfc-specializations.txt")
option(ROOTS_NATIVE_CPU "Emit direct x64 machine code for compiled RAM affine commands" ON)
set(cpu_outputs)
set(cpu_args)
set(cpu_publish)
if(ROOTS_NATIVE_CPU AND ROOTS_BACKEND STREQUAL "ram" AND ROOTS_OPT GREATER_EQUAL 2 AND
   (CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$" OR CMAKE_GENERATOR_PLATFORM STREQUAL "x64") AND
   NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM")
  if(MSVC)
    enable_language(ASM_MASM)
    set(cpu_asm "${CMAKE_CURRENT_BINARY_DIR}/rfc-cpu.asm")
  elseif(NOT WIN32 AND NOT APPLE)
    enable_language(ASM)
    set(cpu_asm "${CMAKE_CURRENT_BINARY_DIR}/rfc-cpu.S")
  endif()
  if(cpu_asm)
    set(cpu_outputs "${cpu_asm}")
    set(cpu_args "${cpu_asm}.tmp")
    set(cpu_publish COMMAND ${CMAKE_COMMAND} -E rename "${cpu_asm}.tmp" "${cpu_asm}")
    set_source_files_properties("${cpu_asm}" PROPERTIES GENERATED TRUE)
  endif()
endif()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/rfc-cpu-options.txt"
  CONTENT "${cpu_args}\n")
add_custom_command(OUTPUT "${generated}" "${specializations}" ${cpu_outputs}
  COMMAND $<TARGET_FILE:rfc-plan> "${program_path}" "${generated}.tmp" "${ROOTS_BUDGET_MIB}" "${ROOTS_BACKEND}" "${ROOTS_OPT}" "${specializations}.tmp" "${rfc_kind}" ${cpu_args}
  ${cpu_publish}
  COMMAND ${CMAKE_COMMAND} -E rename "${specializations}.tmp" "${specializations}"
  COMMAND ${CMAKE_COMMAND} -E rename "${generated}.tmp" "${generated}"
  DEPENDS rfc-plan ${rfc_compiler_inputs} "${program_path}" "${CMAKE_CURRENT_BINARY_DIR}/rfc-options.txt" "${CMAKE_CURRENT_BINARY_DIR}/rfc-cpu-options.txt"
  VERBATIM)
add_custom_target(rfc-plan-generated DEPENDS "${generated}" "${specializations}" ${cpu_outputs})
set(rfc_targets rfc-library)
set(ROOTS_LIBRARY_NAME "rfc-library" CACHE STRING "Native library basename")
add_library(rfc-library SHARED fabric-run.cpp)
set_target_properties(rfc-library PROPERTIES OUTPUT_NAME "${ROOTS_LIBRARY_NAME}" PREFIX "")
target_compile_definitions(rfc-library PRIVATE ROOTS_RFC_LIBRARY=1 ROOTS_RFC_EXPORTS=1)
set_target_properties(rfc-library PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
if(NOT ROOTS_LIBRARY_ONLY)
  add_executable(rfc-program fabric-run.cpp)
  list(APPEND rfc_targets rfc-program)
endif()
foreach(target IN LISTS rfc_targets)
  add_dependencies(${target} rfc-plan-generated)
  if(cpu_outputs)
    target_sources(${target} PRIVATE ${cpu_outputs})
  endif()
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(${target} PRIVATE ROOTS_EMBEDDED_PLAN=1)
  roots_link_runtime(${target})
endforeach()
if(ROOTS_CUBIN_ARCH)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_program(ROOTS_PTXAS NAMES ptxas HINTS "$ENV{CUDA_PATH}/bin" "$ENV{CUDA_HOME}/bin")
  if(NOT ROOTS_PTXAS)
    message(FATAL_ERROR "ptxas not found; install CUDA Toolkit or set ROOTS_PTXAS")
  endif()
  set(provider_dir "${CMAKE_CURRENT_SOURCE_DIR}/../linux-fabric-pager")
  set(cubin_header "${CMAKE_CURRENT_BINARY_DIR}/rfc-embedded-cubin.h")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/rfc-cubin-options.txt"
    CONTENT "${ROOTS_CUBIN_ARCH}\n${ROOTS_OPT}\n${ROOTS_PTXAS}\n")
  add_custom_command(OUTPUT "${cubin_header}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/embed-cubin.py"
      --provider-dir "${provider_dir}" --ptxas "${ROOTS_PTXAS}"
      --arch "${ROOTS_CUBIN_ARCH}" --opt "${ROOTS_OPT}" --output "${cubin_header}" --manifest "${specializations}"
    DEPENDS "${specializations}" "${CMAKE_CURRENT_SOURCE_DIR}/embed-cubin.py" "${CMAKE_CURRENT_BINARY_DIR}/rfc-cubin-options.txt"
      "${ROOTS_PTXAS}" "${provider_dir}/runtime-cuda-provider.h"
      "${provider_dir}/runtime-matrix-ptx.h" "${provider_dir}/runtime-address-ptx.h"
      "${provider_dir}/runtime-mixed-ptx.h" "${provider_dir}/runtime-register-graph-ptx.h"
    VERBATIM)
  add_custom_target(rfc-cubin-generated DEPENDS "${cubin_header}")
  add_dependencies(rfc-cubin-generated rfc-plan-generated)
  foreach(target IN LISTS rfc_targets)
    add_dependencies(${target} rfc-cubin-generated)
    target_compile_definitions(${target} PRIVATE ROOTS_EMBEDDED_CUBIN=1 ROOTS_CUBIN_PORTABLE=$<BOOL:${ROOTS_CUBIN_PORTABLE}>)
  endforeach()
endif()
include(CTest)
option(ROOTS_TEST_CUDA "Run hardware-dependent library qualification" OFF)
if(BUILD_TESTING)
  add_executable(video-navigation-check video-navigation-check.cpp)
  add_test(NAME video-navigation-contract COMMAND video-navigation-check)
  add_executable(gpu-video-layout-check gpu-video-layout-check.cpp)
  add_test(NAME gpu-video-layout-contract COMMAND gpu-video-layout-check)
  add_executable(desktop-motion-check desktop-motion-check.cpp)
  add_test(NAME desktop-motion-contract COMMAND desktop-motion-check)
  if(cpu_outputs)
    add_executable(rfc-cpu-code-check rfc-cpu-code-check.cpp ${cpu_outputs})
    add_dependencies(rfc-cpu-code-check rfc-plan-generated)
    target_include_directories(rfc-cpu-code-check PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME native-cpu-code-contract COMMAND rfc-cpu-code-check)
  endif()
  add_executable(assembly-check assembly-check.cpp)
  add_test(NAME assembly-contract COMMAND assembly-check)
  add_test(NAME aot-optimization-contract COMMAND ${CMAKE_COMMAND}
    "-DCOMPILER=$<TARGET_FILE:rfc-plan>"
    "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/rfc-affine-smoke.rfa"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/optimization-qualification"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/qualify-rfc-opt.cmake")
  if(NOT ROOTS_LIBRARY_ONLY)
  add_test(NAME compiled-info COMMAND rfc-program --info)
  set_tests_properties(compiled-info PROPERTIES PASS_REGULAR_EXPRESSION "format=RFA-AOT1")
  if(ROOTS_BACKEND STREQUAL "ram")
    add_test(NAME compiled-run COMMAND rfc-program)
    set_tests_properties(compiled-run PROPERTIES PASS_REGULAR_EXPRESSION "validated=yes allocated_bytes=0 retained_bytes=0")
    add_test(NAME standalone-parity COMMAND ${CMAKE_COMMAND}
      "-DPROGRAM=$<TARGET_FILE:rfc-program>" "-DRUNNER=$<TARGET_FILE:fabric-run>"
      "-DCOMPILER=$<TARGET_FILE:rfc-plan>" "-DSOURCE=${program_path}"
      "-DBUDGET=${ROOTS_BUDGET_MIB}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/qualification"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/qualify-executable.cmake")
  endif()
  add_test(NAME reject-arguments COMMAND rfc-program --invalid)
  set_tests_properties(reject-arguments PROPERTIES WILL_FAIL TRUE)
  endif()
  add_executable(rfc-library-check rfc-library-check.cpp)
  target_link_libraries(rfc-library-check PRIVATE rfc-library)
  if((ROOTS_BACKEND STREQUAL "ram" OR ROOTS_TEST_CUDA) AND NOT ROOTS_LIBRARY_ONLY AND program_path STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/graph-smoke.rfa")
    add_test(NAME library-persistent-context COMMAND rfc-library-check graph)
    set_tests_properties(library-persistent-context PROPERTIES ENVIRONMENT "ROOTS_RFC_REQUIRE_INTERPRETED=1")
  endif()
  if((ROOTS_BACKEND STREQUAL "ram" OR ROOTS_TEST_CUDA) AND ROOTS_LIBRARY_ONLY AND program_path STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/rfc-resident-smoke.rfa")
    add_test(NAME library-resident-parameters COMMAND rfc-library-check resident)
    if(ROOTS_BACKEND STREQUAL "cuda" AND ROOTS_TEST_CUDA)
      set_tests_properties(library-resident-parameters PROPERTIES ENVIRONMENT "ROOTS_RFC_REQUIRE_REPLAY=1;ROOTS_RFC_DISABLE_REPLAY=0;ROOTS_RFC_DISABLE_CAPTURE=0;ROOTS_RFC_DISABLE_PERSISTENT_BANK=0")
    elseif(cpu_outputs)
      set_tests_properties(library-resident-parameters PROPERTIES ENVIRONMENT "ROOTS_RFC_REQUIRE_CPU=1;ROOTS_RFC_CPU_MODE=auto;ROOTS_RFC_DISABLE_CPU_DIRECT=0;ROOTS_RFC_DISABLE_AFFINE_REDUCE=0")
    endif()
    if(ROOTS_OPT STREQUAL "3")
      set_property(TEST library-resident-parameters APPEND PROPERTY ENVIRONMENT
        "ROOTS_RFC_DISABLE_PREPARED_PLAN=0;ROOTS_RFC_REQUIRE_PREPARED=1;ROOTS_RFC_DISABLE_PERSISTENT_BANK=0")
      if(ROOTS_BACKEND STREQUAL "cuda")
        set_property(TEST library-resident-parameters APPEND PROPERTY ENVIRONMENT
          "ROOTS_RFC_DISABLE_ASYNC_READBACK=0;ROOTS_RFC_REQUIRE_ASYNC_READBACK=1;ROOTS_RFC_REQUIRE_HOST_VALIDATION=1")
      endif()
      add_test(NAME library-resident-interpreted COMMAND rfc-library-check resident)
      set_tests_properties(library-resident-interpreted PROPERTIES ENVIRONMENT
        "ROOTS_RFC_DISABLE_PREPARED_PLAN=1;ROOTS_RFC_DISABLE_ASYNC_READBACK=1;ROOTS_RFC_REQUIRE_INTERPRETED=1;ROOTS_RFC_REQUIRE_SYNC_READBACK=1")
      if(ROOTS_BACKEND STREQUAL "cuda")
        add_test(NAME library-resident-async-interpreted COMMAND rfc-library-check resident)
        set_tests_properties(library-resident-async-interpreted PROPERTIES ENVIRONMENT
          "ROOTS_RFC_DISABLE_PREPARED_PLAN=1;ROOTS_RFC_DISABLE_ASYNC_READBACK=0;ROOTS_RFC_REQUIRE_INTERPRETED=1;ROOTS_RFC_REQUIRE_ASYNC_READBACK=1;ROOTS_FABRIC_SERIAL_SEGMENTS=0")
        add_test(NAME library-resident-prepared-sync COMMAND rfc-library-check resident)
        set_tests_properties(library-resident-prepared-sync PROPERTIES ENVIRONMENT
          "ROOTS_RFC_DISABLE_PREPARED_PLAN=0;ROOTS_RFC_DISABLE_ASYNC_READBACK=1;ROOTS_RFC_DISABLE_PERSISTENT_BANK=0;ROOTS_RFC_REQUIRE_PREPARED=1;ROOTS_RFC_REQUIRE_SYNC_READBACK=1;ROOTS_FABRIC_SERIAL_SEGMENTS=0")
      endif()
      add_test(NAME library-resident-unfused COMMAND rfc-library-check resident)
      set_tests_properties(library-resident-unfused PROPERTIES ENVIRONMENT "ROOTS_RFC_DISABLE_AFFINE_REDUCE=1;ROOTS_RFC_REQUIRE_FUSION=0;ROOTS_RFC_REQUIRE_UNFUSED=1")
      if(ROOTS_BACKEND STREQUAL "cuda")
        set_property(TEST library-resident-parameters APPEND PROPERTY ENVIRONMENT "ROOTS_RFC_REQUIRE_FUSION=1;ROOTS_RFC_DISABLE_AFFINE_REDUCE=0")
      elseif(cpu_outputs)
        add_test(NAME library-resident-scalar-staged COMMAND rfc-library-check resident)
        set_tests_properties(library-resident-scalar-staged PROPERTIES ENVIRONMENT "ROOTS_RFC_CPU_MODE=scalar;ROOTS_RFC_DISABLE_CPU_DIRECT=1;ROOTS_RFC_DISABLE_AFFINE_REDUCE=1;ROOTS_RFC_REQUIRE_CPU=1;ROOTS_RFC_REQUIRE_UNFUSED=1")
      endif()
    endif()
  endif()
  if((ROOTS_BACKEND STREQUAL "ram" OR ROOTS_TEST_CUDA) AND ROOTS_LIBRARY_ONLY AND program_path STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/rfc-prepared-smoke.rfa")
    add_test(NAME library-prepared-multiple-results COMMAND rfc-library-check prepared)
    set_tests_properties(library-prepared-multiple-results PROPERTIES ENVIRONMENT
      "ROOTS_RFC_DISABLE_PREPARED_PLAN=0;ROOTS_RFC_DISABLE_PERSISTENT_BANK=0;ROOTS_RFC_REQUIRE_PREPARED=1")
    if(ROOTS_BACKEND STREQUAL "cuda")
      set_property(TEST library-prepared-multiple-results APPEND PROPERTY ENVIRONMENT
        "ROOTS_RFC_DISABLE_ASYNC_READBACK=0;ROOTS_RFC_REQUIRE_ASYNC_READBACK=1;ROOTS_RFC_REQUIRE_HOST_VALIDATION=1;ROOTS_FABRIC_SERIAL_SEGMENTS=0")
    endif()
    add_test(NAME library-prepared-multiple-results-legacy COMMAND rfc-library-check prepared)
    set_tests_properties(library-prepared-multiple-results-legacy PROPERTIES ENVIRONMENT
      "ROOTS_RFC_DISABLE_PREPARED_PLAN=1;ROOTS_RFC_DISABLE_ASYNC_READBACK=1;ROOTS_RFC_REQUIRE_INTERPRETED=1;ROOTS_RFC_REQUIRE_SYNC_READBACK=1")
  endif()

endif()

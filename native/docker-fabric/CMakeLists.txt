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
  add_compile_options(/EHsc /bigobj /utf-8)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
find_package(Threads REQUIRED)
add_executable(rfc-plan rfc-plan.cpp)
add_executable(fabric-run fabric-run.cpp)
function(roots_link_runtime target)
  target_link_libraries(${target} PRIVATE Threads::Threads)
  if(WIN32)
    target_link_libraries(${target} PRIVATE bcrypt)
  else()
    target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
  endif()
endfunction()
roots_link_runtime(fabric-run)
set(ROOTS_PROGRAM "${CMAKE_CURRENT_SOURCE_DIR}/graph-smoke.rfa" CACHE FILEPATH "RFA source compiled into the executable")
set(ROOTS_BUDGET_MIB "4" CACHE STRING "Fixed payload budget (MiB)")
set(ROOTS_BACKEND "ram" CACHE STRING "Fixed backend: cuda or ram")
set(ROOTS_OPT "3" CACHE STRING "RFA optimization level (0..3)")
set(ROOTS_CUBIN_ARCH "" CACHE STRING "Comma-separated CUDA architectures, empty for PTX only")
option(ROOTS_CUBIN_PORTABLE "Permit PTX fallback when no embedded CUBIN loads" ON)
if(NOT ROOTS_OPT MATCHES "^[0-3]$")
  message(FATAL_ERROR "ROOTS_OPT must be 0..3")
endif()
if(ROOTS_CUBIN_ARCH AND NOT ROOTS_BACKEND STREQUAL "cuda")
  message(FATAL_ERROR "CUBIN embedding requires ROOTS_BACKEND=cuda")
endif()
get_filename_component(program_path "${ROOTS_PROGRAM}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/rfc-embedded-plan.h")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/rfc-options.txt"
  CONTENT "${program_path}\n${ROOTS_BUDGET_MIB}\n${ROOTS_BACKEND}\n${ROOTS_OPT}\n")
set(specializations "${CMAKE_CURRENT_BINARY_DIR}/rfc-specializations.txt")
add_custom_command(OUTPUT "${generated}" "${specializations}"
  COMMAND $<TARGET_FILE:rfc-plan> "${program_path}" "${generated}.tmp" "${ROOTS_BUDGET_MIB}" "${ROOTS_BACKEND}" "${ROOTS_OPT}" "${specializations}.tmp"
  COMMAND ${CMAKE_COMMAND} -E rename "${specializations}.tmp" "${specializations}"
  COMMAND ${CMAKE_COMMAND} -E rename "${generated}.tmp" "${generated}"
  DEPENDS rfc-plan "${program_path}" "${CMAKE_CURRENT_BINARY_DIR}/rfc-options.txt"
  VERBATIM)
add_executable(rfc-program fabric-run.cpp "${generated}")
target_include_directories(rfc-program PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(rfc-program PRIVATE ROOTS_EMBEDDED_PLAN=1)
roots_link_runtime(rfc-program)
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
  target_sources(rfc-program PRIVATE "${cubin_header}")
  target_compile_definitions(rfc-program PRIVATE ROOTS_EMBEDDED_CUBIN=1 ROOTS_CUBIN_PORTABLE=$<BOOL:${ROOTS_CUBIN_PORTABLE}>)
endif()
include(CTest)
if(BUILD_TESTING)
  add_executable(assembly-check assembly-check.cpp)
  add_test(NAME assembly-contract COMMAND assembly-check)
  add_test(NAME aot-optimization-contract COMMAND ${CMAKE_COMMAND}
    "-DCOMPILER=$<TARGET_FILE:rfc-plan>"
    "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/rfc-affine-smoke.rfa"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/optimization-qualification"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/qualify-rfc-opt.cmake")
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

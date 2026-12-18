cmake_minimum_required(VERSION 3.20)
# Hash actual linked libraries rather than the timestamped host PE.
# Preserve the full binary fingerprint for diagnostics and legacy owners.
# In-tree RAX runtime compatibility instead uses its numerical source
# contract, not the incidental object/library bytes from a rebuild.
# Other linked libraries and prebuilt runtimes retain conservative hashes.
string(REPLACE "|" ";" libraries "${LIBRARIES}")
set(inventory "RAX-NUMERICAL-BUILD-1|${BUILD_SETTINGS}")
set(contract "RAX-OPERATION-SOURCE-CONTRACT-1|${BUILD_SETTINGS}|${RUNTIME_SETTINGS}")
foreach(lib IN LISTS libraries)
  if(NOT EXISTS "${lib}")
    message(FATAL_ERROR "RAX numerical identity missing linked library: ${lib}")
  endif()
  file(SHA256 "${lib}" digest)
  string(APPEND inventory "|${digest}")
  if(NOT IN_TREE_RUNTIME OR NOT lib STREQUAL RUNTIME_LIBRARY)
    string(APPEND contract "|${digest}")
  endif()
endforeach()
if(IN_TREE_RUNTIME)
  # Hash the checked-in runtime and every quoted local dependency. The
  # generated NVRTC source is derived from the generator + these inputs.
  # QualificationRetry is diagnostic scheduling only: it cannot change
  # the projection arithmetic, exact key, output or record geometry.
  set(pending rax-runtime.cu native-executable-cache.cmake
    native-fused-projection.cuh native-fused-dense.cuh native-fused-glu.cuh)
  set(visited "")
  while(pending)
    list(POP_FRONT pending name)
    if(name IN_LIST visited)
      continue()
    endif()
    list(APPEND visited "${name}")
    if(name STREQUAL "native-qualification-retry.h" OR name STREQUAL "rax-native-source.h")
      continue()
    endif()
    if(NOT EXISTS "${CORE}/${name}")
      message(FATAL_ERROR "RAX source contract missing dependency: ${name}")
    endif()
    file(STRINGS "${CORE}/${name}" includes REGEX "^[ \t]*#[ \t]*include[ \t]+\"[^\"]+\"")
    get_filename_component(parent "${CORE}/${name}" DIRECTORY)
    foreach(line IN LISTS includes)
      string(REGEX REPLACE "^[^\"]*\"([^\"]+)\".*$" "\\1" relative "${line}")
      get_filename_component(absolute "${parent}/${relative}" ABSOLUTE)
      file(RELATIVE_PATH child "${CORE}" "${absolute}")
      list(APPEND pending "${child}")
    endforeach()
  endwhile()
  list(SORT visited)
  foreach(name IN LISTS visited)
    if(name STREQUAL "native-qualification-retry.h" OR name STREQUAL "rax-native-source.h")
      continue()
    endif()
    file(SHA256 "${CORE}/${name}" digest)
    string(APPEND contract "|runtime:${name}=${digest}")
  endforeach()
endif()
foreach(name live-moe-runtime.h live-runtime-common.h ready-rcp.h ready-rcp-reader.h prompt-memo.h rax-plan.h rax-runtime.h)
  file(SHA256 "${CORE}/${name}" digest)
  string(APPEND inventory "|${name}=${digest}")
  string(APPEND contract "|${name}=${digest}")
endforeach()
# The compiled numerical archive includes operation-memo-layout.h.
# The model key includes the actual selected tensor identities and geometry.
# Include exact dispatch code, excluding worker scheduling and storage.
file(READ "${CORE}/live-moe-mapped.h" mapped)
string(FIND "${mapped}" "    void execute(const Spec&" first)
string(FIND "${mapped}" "    void finish_token()override" last)
if(first LESS 0 OR last LESS_EQUAL first)
  message(FATAL_ERROR "RAX mapped dispatch identity boundary changed")
endif()
math(EXPR count "${last}-${first}")
string(SUBSTRING "${mapped}" ${first} ${count} dispatch)
string(SHA256 digest "${dispatch}")
string(APPEND inventory "|dispatch=${digest}")
string(APPEND contract "|dispatch=${digest}")
# Reviewed cache-policy-only changes from 6d13b55e9d03.
# Normalize only these exact source revisions (including Windows line
# endings). Numerical edits to any of these files still change the ID.
# Keep the full binary fingerprint in inventory, never in this alias.
string(REPLACE "runtime:operation-memo-layout.h=f19411525f463c2ba87c17ebdff006eed858681c2eebcf8d5591204da83677c1" "runtime:operation-memo-layout.h=f23be096f58653e9cffe51e770dac2489bb9458fc4fe6edd32f868dfac609a23" contract "${contract}")
string(REPLACE "runtime:operation-memo-layout.h=9f81d1c7d755e3e9dbdb979c96275e7e5d7db4e3e8e8d94baadddd501496ce88" "runtime:operation-memo-layout.h=410c73ccc69b874cba0edcf26ac11bdc17e7639e88b613719a0da6f6424a83c7" contract "${contract}")
string(REPLACE "runtime:rax-runtime.cu=8c70f6d035337481f037304f0970594b5f0fc833a4dfa4b6a2e04222d3c16f64" "runtime:rax-runtime.cu=05ccaa7644f5016836a613f40d0d83ea9b44de6ec53d2ff82da2d4bed9b68c14" contract "${contract}")
string(REPLACE "runtime:rax-runtime.cu=02c619d1f5c8923b5d43b79cbf40e616ef3f3e6307490754b4f84c6ffc6b91ad" "runtime:rax-runtime.cu=cd697492b9ec2137e79fd0da38e86089b90b7f5d12de3a63795e8a20dfc48b25" contract "${contract}")
string(REPLACE "runtime:native-executable-cache.cuh=49a3e340c9138353f821faa3ba7f42cc2a7e331b7aca666b154012f1571ad2c0" "runtime:native-executable-cache.cuh=949bcd75bb4418096b2ba6fdc205f329ea28c95e7719cf52a1087906718a305f" contract "${contract}")
string(REPLACE "runtime:native-executable-cache.cuh=fc19b91a4e5b7d6ec4c9af078a5326fc1b3f482193860286b68fb6cf7b4ff15e" "runtime:native-executable-cache.cuh=4b91f6a596f5e6af6572f6d338db1b8b81bca7206ea8e836cbd1f3d48aedd942" contract "${contract}")
string(REPLACE "dispatch=447739acd8a4d3fa391a417792f310866ca49ce00bce51710ba3de2cb2322261" "dispatch=e791a449b29cef89af96096c36ac597d618c5359aaf1557e22d3d11f1a39307d" contract "${contract}")
string(REPLACE "dispatch=5d77cee13018865ed60cc762e98d9a30032f7209a559eeff666c2dfa8408694e" "dispatch=fddd6251a194c7309c42544539f41bc719c8740d9f8d2123e2ded6d42eac32b1" contract "${contract}")
string(SHA256 operation_contract_id "${contract}")
# The resident host sequence ABI must also be bumped for a semantic
# change to reset/capture/restore/decode state outside these dependencies.
string(SHA256 id "${inventory}")
# Dense exact records have their own dispatch identity. Do not re-key
# routed records for host-only changes to dense projection code.
set(dense_inventory "RAX-DENSE-NUMERICAL-BUILD-1|${id}")
foreach(name ../computational-tensor/rax-live.h dense-model-owner.h fixed-admission.h hybrid-projection.h)
  file(SHA256 "${CORE}/${name}" digest)
  string(APPEND dense_inventory "|${name}=${digest}")
endforeach()
string(SHA256 dense_id "${dense_inventory}")
get_filename_component(dir "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${dir}")
file(WRITE "${OUTPUT}.tmp" "#pragma once\nnamespace roots::rax2::persist { inline constexpr char numerical_build_id[] = \"${id}\"; inline constexpr char dense_numerical_build_id[] = \"${dense_id}\"; inline constexpr char operation_contract_id[] = \"${operation_contract_id}\"; }\n")
configure_file("${OUTPUT}.tmp" "${OUTPUT}" COPYONLY)
file(REMOVE "${OUTPUT}.tmp")
message(STATUS "RAX numerical build identity: ${id}")
message(STATUS "RAX operation compatibility contract: ${operation_contract_id}")

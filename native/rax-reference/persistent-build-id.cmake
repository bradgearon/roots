# Hash actual linked libraries rather than the timestamped host PE.
# Any numerical library change is conservative invalidation, even when
# it is semantically compatible. Host-only storage edits do not affect it.
string(REPLACE "|" ";" libraries "${LIBRARIES}")
set(inventory "RAX-NUMERICAL-BUILD-1|${BUILD_SETTINGS}")
foreach(lib IN LISTS libraries)
  if(NOT EXISTS "${lib}")
    message(FATAL_ERROR "RAX numerical identity missing linked library: ${lib}")
  endif()
  file(SHA256 "${lib}" digest)
  string(APPEND inventory "|${digest}")
endforeach()
foreach(name live-moe-runtime.h live-runtime-common.h ready-rcp.h ready-rcp-reader.h prompt-memo.h rax-plan.h rax-runtime.h)
  file(SHA256 "${CORE}/${name}" digest)
  string(APPEND inventory "|${name}=${digest}")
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
file(WRITE "${OUTPUT}.tmp" "#pragma once\nnamespace roots::rax2::persist { inline constexpr char numerical_build_id[] = \"${id}\"; inline constexpr char dense_numerical_build_id[] = \"${dense_id}\"; }\n")
configure_file("${OUTPUT}.tmp" "${OUTPUT}" COPYONLY)
file(REMOVE "${OUTPUT}.tmp")
message(STATUS "RAX numerical build identity: ${id}")

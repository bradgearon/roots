# Visual Studio's CUDA incremental dependency tracking does not reliably
# rebuild generated translation units after edits to nested Roots .inc files.
# Track the inputs at configure time and put their content fingerprint into
# the generated .cu itself. Unchanged input bytes keep its timestamp intact.
function(roots_cuda_generated_dependency_stamp source_var)
  set(fingerprint "")
  foreach(input IN LISTS ARGN)
    if(NOT EXISTS "${input}")
      message(FATAL_ERROR "Missing Roots CUDA generation input: ${input}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    file(SHA256 "${input}" digest)
    string(APPEND fingerprint "${digest}\n")
  endforeach()
  string(SHA256 fingerprint "${fingerprint}")
  set(${source_var} "${${source_var}}\n// Roots CUDA implementation inputs: ${fingerprint}\n" PARENT_SCOPE)
endfunction()

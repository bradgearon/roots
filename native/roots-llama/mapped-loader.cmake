# Private source replacement for the pinned callback loader. The stock file
# loader is unchanged, and the user's clean llama.cpp checkout is never edited.
# The upstream virtual loader creates optional tensors even if the directory
# does not contain them. RootsMap represents an actual GGUF, not virtual weights.
set(loader "${ROOTS_LLAMA_SOURCE}/src/llama-model-loader.cpp")
file(READ "${loader}" source)
set(old [=[        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }]=])
set(new [=[        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        // A real GGUF may omit optional biases, tied output weights, etc.
        // Preserve the same absent-optional semantics as the file loader.
        if (tid == -1 && (flags & TENSOR_NOT_REQUIRED)) {
            return nullptr;
        }
        if (tid == -1) {
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }
        type = gguf_get_tensor_type(metadata, tid);]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "Pinned callback loader anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/roots-mapped-llama-model-loader.cpp")
file(WRITE "${generated}.tmp" "${source}")
configure_file("${generated}.tmp" "${generated}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${loader}")
set_source_files_properties("${loader}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${generated}")
target_include_directories(llama PRIVATE "${ROOTS_LLAMA_SOURCE}/src")

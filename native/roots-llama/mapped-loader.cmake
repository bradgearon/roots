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
# Normal file-backed tensor catalog and RCT omissions are preserved.
set(old [=[        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));]=])
set(new [=[        if (roots::model_bytes::is_map(fname.c_str())) {
            this->use_mmap = false;
            this->use_direct_io = false;
        }
        metadata_ptr.reset(roots::model_bytes::metadata(fname.c_str(), params));]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RootsMap pinned file metadata anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[        if (n_split > 1) {]=])
set(new [=[        if (n_split > 1) {
            if (roots::model_bytes::is_map(fname.c_str()))
                throw std::runtime_error("RootsMap requires a single GGUF");]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RootsMap pinned split anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/roots-mapped-llama-model-loader.cpp")
file(WRITE "${generated}.tmp" "#include \"roots-model-byte-source.h\"\n${source}")
configure_file("${generated}.tmp" "${generated}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${loader}")
set_source_files_properties("${loader}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${generated}")
target_include_directories(llama PRIVATE "${ROOTS_LLAMA_SOURCE}/src")

include("${CMAKE_CURRENT_SOURCE_DIR}/rootsmap-file-loader.cmake")

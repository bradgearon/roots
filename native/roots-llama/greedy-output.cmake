# Private generated source for the exact pinned llama context. Preserve
# full raw logits unless the owner explicitly admits compact GPU sampling.
set(original_context "${ROOTS_LLAMA_SOURCE}/src/llama-context.cpp")
file(READ "${original_context}" context_source)
set(greedy_old [=[                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));]=])
set(greedy_new [=[                if (!roots_rax_greedy_submit(backend_res, t_logits, logits_out, n_outputs, n_vocab)) {
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                }]=])
string(FIND "${context_source}" "${greedy_old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "Pinned llama logits extraction anchor changed")
endif()
string(REPLACE "${greedy_old}" "${greedy_new}" context_source "${context_source}")
string(PREPEND context_source "#include \"roots-rax-greedy.h\"\n")
set(generated_context "${CMAKE_CURRENT_BINARY_DIR}/roots-llama-context.cpp")
file(WRITE "${generated_context}.tmp" "${context_source}")
configure_file("${generated_context}.tmp" "${generated_context}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original_context}")
set_source_files_properties("${original_context}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${generated_context}")
target_include_directories(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${ROOTS_LLAMA_SOURCE}/src")

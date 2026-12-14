// Shared model ingress for the existing Android JNI and native API.
#pragma once
#include <llama.h>
#include <ggml-backend.h>
#include <string>
#include <stdexcept>
namespace roots::mobile {
inline ggml_backend_dev_t gpu_device(){
    auto d=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if(!d)d=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    return d;
}
// The caller owns device-list lifetime and llama backend initialization.
// Retain GGUF's native quantization and tokenizer; never substitute a base
// GGUF for a requested RCT package.
inline llama_model* load_gguf(const std::string& filename,llama_model_params params){
    // b11960 uses load_mode; preserve AUTO placement for GGUF/Vulkan.
    // A caller may explicitly select MMAP for the CPU RCT route.
    return llama_model_load_from_file(filename.c_str(),params);
}
}

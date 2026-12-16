# Shared by the standalone shader project and the patched llama backend.
# The cache is a build artifact, not a model cache or a runtime dependency.
set(WDS_VK_FEATURES
    GGML_VULKAN_COOPMAT_GLSLC_SUPPORT
    GGML_VULKAN_COOPMAT2_GLSLC_SUPPORT
    GGML_VULKAN_COOPMAT2_DECODE_VECTOR_GLSLC_SUPPORT
    GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT
    GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT
    GGML_VULKAN_FLOAT_E2M1_GLSLC_SUPPORT
    GGML_VULKAN_FLOAT_E4M3_GLSLC_SUPPORT)
set(WDS_VK_FEATURE_FILES coopmat coopmat2 coopmat2_decode_vector integer_dot bfloat16 float_e2m1 float_e4m3)
set(WDS_VK_EXTENSIONS GL_KHR_cooperative_matrix GL_NV_cooperative_matrix
    GL_NV_cooperative_matrix_decode_vector GL_EXT_integer_dot_product
    GL_EXT_bfloat16 GL_EXT_float_e2m1 GL_EXT_float_e4m3)

# Use the same content and toolchain identity in both CMake projects.
# Do not use timestamps, model paths, GPU model or unrelated engine sources.
function(wds_vk_shader_key shader_dir compiler debug_info out)
    if(NOT EXISTS "${compiler}" OR NOT EXISTS "${shader_dir}/vulkan-shaders-gen.cpp")
        message(FATAL_ERROR "Shader source or glslc missing")
    endif()
    file(SHA256 "${compiler}" compiler_hash)
    file(SHA256 "${CMAKE_CURRENT_FUNCTION_LIST_FILE}" rules_hash)
    file(GLOB_RECURSE files LIST_DIRECTORIES false RELATIVE "${shader_dir}" "${shader_dir}/*")
    list(SORT files)
    set(debug OFF)
    if(debug_info)
        set(debug ON)
    endif()
    # Pure-data static archive, Release CRT /MD (Windows MSVC).
    # Other generators/toolchains may use the unmodified upstream route.
    set(identity "roots-vulkan-shader-archive-v1|Release|debug=${debug}|glslc=${compiler_hash}|rules=${rules_hash}|host=${CMAKE_HOST_SYSTEM_NAME}|target=${CMAKE_SYSTEM_NAME}|${CMAKE_SYSTEM_PROCESSOR}|${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}|${CMAKE_SIZEOF_VOID_P}")
    foreach(file IN LISTS files)
        file(SHA256 "${shader_dir}/${file}" hash)
        string(APPEND identity "|${file}:${hash}")
    endforeach()
    string(SHA256 key "${identity}")
    set(${out} "${key}" PARENT_SCOPE)
endfunction()

function(wds_vk_cache_ready dir key out)
    set(valid FALSE)
    if(EXISTS "${dir}/complete.txt" AND EXISTS "${dir}/features.cmake" AND
       EXISTS "${dir}/ggml-vulkan-shaders.hpp" AND
       EXISTS "${dir}/shader-archive${CMAKE_STATIC_LIBRARY_SUFFIX}")
        file(READ "${dir}/complete.txt" recorded)
        string(STRIP "${recorded}" recorded)
        file(SIZE "${dir}/shader-archive${CMAKE_STATIC_LIBRARY_SUFFIX}" archive_size)
        file(SIZE "${dir}/ggml-vulkan-shaders.hpp" header_size)
        if(recorded STREQUAL key AND archive_size GREATER 0 AND header_size GREATER 0)
            set(valid TRUE)
        endif()
    endif()
    set(${out} "${valid}" PARENT_SCOPE)
endfunction()

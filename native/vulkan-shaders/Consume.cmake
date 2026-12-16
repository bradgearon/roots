# Imported by ggml-vulkan only when a separately built shader cache
# is explicitly selected. There are NO shader generation targets here.
include("${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-shader-inputs.cmake")
wds_vk_shader_key("${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders" "${Vulkan_GLSLC_EXECUTABLE}"
    "${GGML_VULKAN_SHADER_DEBUG_INFO}" expected_shader_key)
wds_vk_cache_ready("${WDS_VULKAN_SHADER_CACHE_DIR}" "${expected_shader_key}" shader_cache_ok)
if(NOT shader_cache_ok)
    message(FATAL_ERROR "Roots Vulkan shader archive missing or stale; build native/vulkan-shaders separately (or use build-poetic-quest.cmd).")
endif()
include("${WDS_VULKAN_SHADER_CACHE_DIR}/features.cmake")
foreach(feature IN LISTS WDS_VK_FEATURES)
    if(NOT DEFINED ${feature})
        message(FATAL_ERROR "Incomplete Vulkan shader feature manifest: ${feature}")
    endif()
    if(${feature})
        target_compile_definitions(ggml-vulkan PRIVATE ${feature})
    endif()
endforeach()
if(MSVC)
    # The standalone archive is built with Release /MD. Do not silently
    # use it with Debug /MDd or a custom static CRT.
    if(DEFINED CMAKE_MSVC_RUNTIME_LIBRARY AND
       NOT CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreadedDLL" AND
       NOT CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        message(FATAL_ERROR "Roots Vulkan shader cache requires the default dynamic Release CRT")
    endif()
endif()
# Put the cache header first: an old in-tree generated header might exist.
target_include_directories(ggml-vulkan BEFORE PRIVATE "${WDS_VULKAN_SHADER_CACHE_DIR}")
target_link_libraries(ggml-vulkan PRIVATE "${WDS_VULKAN_SHADER_CACHE_DIR}/shader-archive${CMAKE_STATIC_LIBRARY_SUFFIX}")
# Enforce Release at build time, including multi-config Visual Studio.
add_custom_command(TARGET ggml-vulkan PRE_LINK
    COMMAND ${CMAKE_COMMAND} "-DCONFIG=$<CONFIG>" -P "${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-shader-release.cmake"
    VERBATIM)
message(STATUS "Roots Vulkan backend: linking cached shader archive ${expected_shader_key}")

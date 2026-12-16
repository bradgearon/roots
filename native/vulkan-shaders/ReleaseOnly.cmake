if(NOT CONFIG STREQUAL "Release")
    message(FATAL_ERROR "Roots cached Vulkan shader archive is Release-only; use upstream shader generation for other configurations.")
endif()

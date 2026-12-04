#pragma once
#include <stddef.h>
#if defined(_WIN32)
# if defined(ROOTS_EXPRESSION_RUNTIME_BUILD)
#  define RX_API __declspec(dllexport)
# else
#  define RX_API __declspec(dllimport)
# endif
#else
# define RX_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
// Status: 0 success, 1 invalid input/version, 2 budget or execution failure,
// 3 resource/internal failure. Caller owns returned buffer via rx_free_v1.
// All inputs are counted UTF-8; no remote file paths or executable names.
RX_API int rx_run_v1(const char* recipe,size_t recipe_size,const char* frame,size_t frame_size,
    const char* resource_version,size_t version_size,char** output,size_t* output_size);
RX_API void rx_free_v1(void* output);
#ifdef __cplusplus
}
#endif

#ifndef ROOTS_RFC_LIBRARY_H
#define ROOTS_RFC_LIBRARY_H
#include <stdint.h>
#ifdef _WIN32
#ifdef ROOTS_RFC_EXPORTS
#define RFC_API __declspec(dllexport)
#else
#define RFC_API __declspec(dllimport)
#endif
#define RFC_CALL __cdecl
#else
#define RFC_API __attribute__((visibility("default")))
#define RFC_CALL
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct rfc_context rfc_context;
enum { RFC_OK=0, RFC_INVALID=1, RFC_FAILED=2, RFC_BUFFER_SMALL=3, RFC_POISONED=4 };
typedef struct rfc_info {
    uint32_t abi_version, backend; /* 0 RAM, 1 CUDA */
    uint32_t return_count, parameter_count;
    uint64_t source_commands, compiled_commands, expanded_instructions, peak_bytes;
    uint64_t graph_commands_removed, graph_stages_removed, gpu_images;
} rfc_info;
typedef struct rfc_run_report {
    uint64_t invocation, retained_bytes;
    double elapsed_ms;
} rfc_run_report;
/* All status-returning functions use caller-owned storage. No C++ ABI or
   allocated strings cross the boundary. Handles are owned by their DLL.
   Calls on one handle serialize; destroy requires caller quiescence.
   A failed execution poisons that context (parameters may have changed). */
RFC_API uint32_t RFC_CALL rfc_abi_version(void);
RFC_API int32_t RFC_CALL rfc_program_info(rfc_info* info);
RFC_API int32_t RFC_CALL rfc_context_create(rfc_context** out);
RFC_API void RFC_CALL rfc_context_destroy(rfc_context* ctx);
RFC_API int32_t RFC_CALL rfc_context_run(rfc_context* ctx,uint64_t* results,uint32_t capacity,
                                         uint32_t* written,rfc_run_report* report);
/* Parameter buffers are zero initialized on creation and remain resident
   until destroy. Offset and count are bytes. Only explicit reads/writes
   transfer payloads. Names are ASCII NUL-terminated identifiers. */
RFC_API int32_t RFC_CALL rfc_parameter_size(rfc_context* ctx,const char* name,uint64_t* size);
RFC_API int32_t RFC_CALL rfc_parameter_write(rfc_context* ctx,const char* name,uint64_t offset,
                                             const void* data,uint64_t count);
RFC_API int32_t RFC_CALL rfc_parameter_read(rfc_context* ctx,const char* name,uint64_t offset,
                                            void* data,uint64_t count);
/* Returns required size including terminating NUL; copies when capacity
   is sufficient. Last error is thread-local and replaced on next API call. */
RFC_API uint64_t RFC_CALL rfc_context_log(rfc_context* ctx,char* text,uint64_t capacity);
RFC_API uint64_t RFC_CALL rfc_last_error(char* text,uint64_t capacity);
#ifdef __cplusplus
}
#endif
#endif

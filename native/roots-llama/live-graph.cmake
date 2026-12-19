# Build a private replacement of ggml-backend.cpp, not an upstream edit.
# Opt-in hook is thread-local; null retains original scheduling.
set(scheduler "${ROOTS_LLAMA_SOURCE}/ggml/src/ggml-backend.cpp")
file(READ "${scheduler}" source)
set(pre [=[    int prev_backend_id = -1;

    for (int split_id = 0;]=])
set(pre_new [=[    int prev_backend_id = -1;

    // Reject unsupported consumers before any split input copy or compute.
    auto * roots_hook = roots_live_graph_current;
    auto * roots_stream = roots_stream_graph_current;
    // Fail closed before split copies or kernels can touch an omitted weight.
    for (int i = 0; i < sched->n_splits; ++i) {
        auto & s = splits[i];
        for (int j = 0; j < s.n_inputs; ++j) {
            if (roots_rct_omitted(s.inputs[j])) return GGML_STATUS_FAILED;
        }
        for (int j = 0; j < s.graph.n_nodes; ++j) {
            auto * t = s.graph.nodes[j];
            if (roots_rct_omitted(t)) return GGML_STATUS_FAILED;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (!roots_rct_omitted(t->src[k])) continue;
                // Rank-three omitted sources are only legal for the
                // explicit routed adapter. Dense omissions retain the
                // original consumer restrictions. The hook must still
                // preflight the exact source; stock never runs it.
                const auto * w = t->src[k];
                const bool routed = w->ne[2] > 1 && w->ne[3] == 1 &&
                    (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K ||
                     w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q5_0);
                if (!roots_hook || k != 0 || w->view_src ||
                    (routed ? t->op != GGML_OP_MUL_MAT_ID :
                        (w->ne[2] != 1 || w->ne[3] != 1 ||
                         (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_GET_ROWS))))
                    return GGML_STATUS_FAILED;
            }
        }
    }
    if (roots_hook) {
        for (int i = 0; i < sched->n_splits; ++i) {
            auto & s = splits[i];
            if (!roots_hook->check(roots_hook->user, sched->backends[s.backend_id],
                                    s.graph.nodes, s.graph.n_nodes, s.inputs, s.n_inputs))
                return GGML_STATUS_FAILED;
        }
    }

    for (int split_id = 0;]=])
set(old [=[        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);]=])
set(new [=[        if (roots_hook || roots_stream) {
            for (int j = 0; j < split->graph.n_nodes;) {
                auto ** nodes = split->graph.nodes + j;
                int n = roots_hook ? roots_hook->window(roots_hook->user, split_backend, nodes, split->graph.n_nodes-j) : split->graph.n_nodes-j;
                if (roots_stream && n > 0 && n <= split->graph.n_nodes-j)
                    n = roots_stream->limit(roots_stream->user,nodes,n);
                if (n <= 0 || n > split->graph.n_nodes-j) return GGML_STATUS_FAILED;
                // Retire input copies and previous consumers before mapping
                // changes or dispatch on an independent native CUDA stream.
                if (roots_hook && !roots_hook->ordered_only) ggml_backend_synchronize(split_backend);
                if (roots_hook && !roots_hook->prepare(roots_hook->user, split_backend, nodes, n))
                    return GGML_STATUS_FAILED;
                int native = roots_hook ? roots_hook->dispatch(roots_hook->user, split_backend, nodes, n) : 0;
                if (native < 0) return GGML_STATUS_FAILED;
                if (!native) {
                    for (int k = 0; k < n; ++k)
                        for (int a = 0; a < GGML_MAX_SRC; ++a)
                            if (roots_rct_omitted(nodes[k]->src[a])) return GGML_STATUS_FAILED;
                    struct ggml_cgraph gv = ggml_graph_view(&split->graph, j, j+n);
                    enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                    if (ec != GGML_STATUS_SUCCESS) return ec;
                    if (roots_hook && roots_hook->after_stock && !roots_hook->after_stock(roots_hook->user, split_backend, nodes, n))
                        return GGML_STATUS_FAILED;
                }
                // The next window may unmap weights used by this one.
                if (roots_stream && !roots_stream->completed(roots_stream->user,split_backend,nodes,n)) return GGML_STATUS_FAILED;
                if (roots_hook && !roots_hook->ordered_only) ggml_backend_synchronize(split_backend);
                j += n;
            }
        } else if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);]=])
foreach(anchor IN ITEMS pre old)
  string(FIND "${source}" "${${anchor}}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "Pinned scheduler anchor changed: ${anchor}")
  endif()
endforeach()
string(REPLACE "${pre}" "${pre_new}" source "${source}")
string(REPLACE "${old}" "${new}" source "${source}")
set(copy_anchor [=[        // copy the input tensors to the split backend]=])
set(copy_new [=[        if (roots_stream) {
            for (int i=0;i<split->n_inputs;++i)
                if (!roots_stream->wait_input(roots_stream->user,split->inputs[i])) return GGML_STATUS_FAILED;
        }
        // copy the input tensors to the split backend]=])
string(FIND "${source}" "${copy_anchor}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "Pinned scheduler split copy anchor changed")
endif()
string(REPLACE "${copy_anchor}" "${copy_new}" source "${source}")
set(prefix [=[#include "roots-live-graph-hook.h"
#include "roots-rct-omit.h"
static thread_local roots_live_graph_hook * roots_live_graph_current = nullptr;
static thread_local roots_stream_graph_hook * roots_stream_graph_current = nullptr;
extern "C" roots_stream_graph_hook * roots_stream_graph_set(roots_stream_graph_hook * next) noexcept {
    auto * old=roots_stream_graph_current;roots_stream_graph_current=next;return old;
}
extern "C" roots_live_graph_hook * roots_live_graph_set(roots_live_graph_hook * next) noexcept {
    auto * old = roots_live_graph_current;
    roots_live_graph_current = next;
    return old;
}
]=])
set(generated "${CMAKE_CURRENT_BINARY_DIR}/roots-live-ggml-backend.cpp")
file(WRITE "${generated}.tmp" "${prefix}\n${source}")
configure_file("${generated}.tmp" "${generated}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${scheduler}")
set_source_files_properties("${scheduler}" TARGET_DIRECTORY ggml-base PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-base PRIVATE "${generated}")
target_include_directories(ggml-base PRIVATE "${ROOTS_LLAMA_SOURCE}/ggml/src" "${CMAKE_CURRENT_LIST_DIR}")
if(TARGET roots-llama)
    target_compile_definitions(roots-llama PRIVATE ROOTS_LLAMA_LIVE_GRAPH=1)
endif()

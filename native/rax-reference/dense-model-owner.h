#pragma once
#include "cognition-bridge.h"
// Reuse the RCT dense projection executor with an ordinary, fully backed
// model owner. No omitted RCT weights and no MoE expert leases.
namespace runnable {
inline void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
}
#include "../computational-tensor/rax-live.h"

namespace rax_page {
struct DenseProjectionOwner {
    std::exception_ptr failure;
    std::size_t match(const ggml_tensor*)const noexcept{return SIZE_MAX;}
    roots_live_graph_hook hook{
        this,
        [](void*,ggml_backend_t,ggml_tensor* const*,int,ggml_tensor* const*,int)noexcept{return true;},
        [](void*,ggml_backend_t,ggml_tensor* const*,int n)noexcept{return n;},
        [](void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;},
        [](void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return 0;},
        true,nullptr};
    roots::rax2::cognition::bridges::Capture bridge;
    roots_live_graph_hook bridge_hook{
        this,
        [](void*,ggml_backend_t,ggml_tensor* const*,int,ggml_tensor* const*,int)noexcept{return true;},
        [](void*,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
            return roots::rax2::cognition::bridges::limit(b,n,count);},
        [](void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
            auto& owner=*static_cast<DenseProjectionOwner*>(u);
            try{owner.bridge.before(b,n,count);return true;}
            catch(...){owner.failure=std::current_exception();return false;}},
        [](void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return 0;},
        true,
        [](void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
            auto& owner=*static_cast<DenseProjectionOwner*>(u);
            try{owner.bridge.after(b,n,count);return true;}
            catch(...){owner.failure=std::current_exception();return false;}}};
    void decode(llama_context* ctx,Token token,bool audit,bool worker_hook=false){
        failure=nullptr;
        const bool native=roots::rax2::cognition::bridges::native_capture(false)&&!audit;
        roots::rax2::cognition::bridges::NativeCaptureScope capture(native);
        auto prev=roots_live_graph_set((audit||worker_hook)?&hook:
            roots::rax2::cognition::bridges::capture_enabled()&&!native?&bridge_hook:nullptr);
        struct Restore{roots_live_graph_hook* p;~Restore(){roots_live_graph_set(p);}}restore{prev};
        const auto result=llama_decode(ctx,llama_batch_get_one(&token,1));
        llama_synchronize(ctx);
        if(failure)std::rethrow_exception(failure);
        capture.check();
        need(result==0,"dense native decode failed");
    }
};
using DenseRax=runnable::BasicRaxLive<DenseProjectionOwner>;
}

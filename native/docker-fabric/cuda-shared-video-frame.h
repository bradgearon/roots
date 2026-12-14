#pragma once
#include "shared-video-frame.h"
#include "../memory-fabric/native-cuda-provider.h"
namespace roots::memory::gl_preview {
// Lifetime: the owning GL/CUDA context remains current until destruction.
// A producer signals its Vulkan semaphore and completes the queue before
// setting the Win32 ready event. That gate prevents speculative GPU waits.
class shared_frame {
    shared_descriptor desc_;
    CUexternalMemory memory_=nullptr;
    CUexternalSemaphore ready_=nullptr,done_=nullptr;
    CUdeviceptr ptr_=0;
    win_handle ready_event_,done_event_,closed_,viewer_;
    bool locked_=false,claimed_=false;
    static void import_sem(CUexternalSemaphore& out,const std::string& name,const wchar_t* suffix){
        const auto object=object_name(name,suffix);CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC d{};
        d.type=CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32;d.handle.win32.name=object.c_str();
        native_cuda_check(cuImportExternalSemaphore(&out,&d),"import shared frame semaphore");
    }
    void cleanup()noexcept{
        if(ptr_&&cuMemFree(ptr_)!=CUDA_SUCCESS)std::abort();
        if(memory_&&cuDestroyExternalMemory(memory_)!=CUDA_SUCCESS)std::abort();
        if(ready_&&cuDestroyExternalSemaphore(ready_)!=CUDA_SUCCESS)std::abort();
        if(done_&&cuDestroyExternalSemaphore(done_)!=CUDA_SUCCESS)std::abort();
        if(locked_)ReleaseMutex(viewer_.value);
    }
public:
    shared_frame(shared_descriptor d,CUdevice device):desc_(std::move(d)){
        try{
            validate_share(desc_);CUuuid uuid{};native_cuda_check(cuDeviceGetUuid(&uuid,device),"CUDA device UUID");
            if(uuid_hex(uuid.bytes)!=desc_.uuid)throw std::runtime_error("shared source GPU UUID differs from GL device");
            viewer_=win_handle(OpenMutexW(SYNCHRONIZE|MUTEX_MODIFY_STATE,FALSE,object_name(desc_.name,L"-viewer").c_str()));
            auto lock=WaitForSingleObject(viewer_.value,0);
            if(lock==WAIT_ABANDONED){ReleaseMutex(viewer_.value);throw std::runtime_error("previous viewer abandoned share; restart producer");}
            if(lock!=WAIT_OBJECT_0)throw std::runtime_error("share already has a viewer");
            locked_=true;
            ready_event_=win_handle(OpenEventW(SYNCHRONIZE,FALSE,object_name(desc_.name,L"-ready-event").c_str()));
            done_event_=win_handle(OpenEventW(EVENT_MODIFY_STATE,FALSE,object_name(desc_.name,L"-done-event").c_str()));
            closed_=win_handle(OpenEventW(SYNCHRONIZE,FALSE,object_name(desc_.name,L"-closed").c_str()));
            const auto name=object_name(desc_.name,L"-memory");
            CUDA_EXTERNAL_MEMORY_HANDLE_DESC md{};md.type=CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
            md.handle.win32.name=name.c_str();md.size=desc_.memory_bytes;md.flags=CUDA_EXTERNAL_MEMORY_DEDICATED;
            native_cuda_check(cuImportExternalMemory(&memory_,&md),"import named external GPU memory");
            CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd{};bd.size=desc_.frame.allocation_bytes;
            native_cuda_check(cuExternalMemoryGetMappedBuffer(&ptr_,memory_,&bd),"map authorized external GPU buffer");
            import_sem(ready_,desc_.name,L"-ready-semaphore");import_sem(done_,desc_.name,L"-done-semaphore");
        }catch(...){cleanup();throw;}
    }
    ~shared_frame(){cleanup();}
    shared_frame(const shared_frame&)=delete;
    CUdeviceptr base()const{return ptr_;}
    const shared_descriptor& descriptor()const{return desc_;}
    bool closed()const{return WaitForSingleObject(closed_.value,0)==WAIT_OBJECT_0;}
    bool try_claim(){
        if(claimed_)throw std::logic_error("frame already claimed");
        if(closed())return false;
        const auto r=WaitForSingleObject(ready_event_.value,0);
        if(r==WAIT_TIMEOUT)return false;
        if(r!=WAIT_OBJECT_0)throw std::runtime_error("ready event failed");
        claimed_=true;return true;
    }
    void wait_ready(CUstream stream){
        if(!claimed_)throw std::logic_error("frame not claimed");
        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS p{};
        native_cuda_check(cuWaitExternalSemaphoresAsync(&ready_,&p,1,stream),"wait producer GPU frame");
    }
    void signal_done(CUstream stream){
        if(!claimed_)throw std::logic_error("frame not claimed");
        CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS p{};
        native_cuda_check(cuSignalExternalSemaphoresAsync(&done_,&p,1,stream),"release GPU frame to producer");
    }
    void retired(){
        if(!claimed_)throw std::logic_error("frame not claimed");
        // Called only after stream completion. The producer may now write.
        set_event(done_event_.value);claimed_=false;
    }
};
}

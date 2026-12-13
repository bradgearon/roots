#pragma once
#include "interleave-record.h"
#include "../memory-fabric/transfer-compression/affine-cpu.h"
#include "../memory-fabric/transfer-compression/affine-cuda.cuh"
#include <memory>
#include <chrono>
namespace roots::memory::affine::interleave {
enum class mode { host_unwrap, device_unwrap, mixed_cpu_gpu };
struct report {
    std::vector<integer> result;
    int exponent=0;
    double absolute_error=0,wall_ms=0;
    u64 weight_h2d=0,activation_h2d=0,cpu_result_h2d=0,final_d2h=0;
    u64 host_unwrapped_bytes=0,device_unwrapped_bytes=0;
    size_t cpu_chunks=0,gpu_chunks=0;
};
template<class T> class pinned {
    T* data_=nullptr;
public:
    explicit pinned(size_t n){
        gpu::check(cudaHostAlloc(reinterpret_cast<void**>(&data_),n*sizeof(T),cudaHostAllocDefault),"RIX1 pinned");
    }
    ~pinned(){if(data_)(void)cudaFreeHost(data_);}
    pinned(const pinned&)=delete;pinned& operator=(const pinned&)=delete;
    T* get()const{return data_;}
};
class event {
    cudaEvent_t e_=nullptr;
public:
    event(){gpu::check(cudaEventCreateWithFlags(&e_,cudaEventDisableTiming),"RIX1 event");}
    ~event(){if(e_)(void)cudaEventDestroy(e_);}
    event(const event&)=delete;event& operator=(const event&)=delete;
    cudaEvent_t get()const{return e_;}
};
class stream_owner {
    cudaStream_t s_=nullptr;
public:
    stream_owner(){gpu::check(cudaStreamCreateWithFlags(&s_,cudaStreamNonBlocking),"RIX1 stream");}
    ~stream_owner(){if(s_)(void)cudaStreamDestroy(s_);}
    stream_owner(const stream_owner&)=delete;
    cudaStream_t get()const{return s_;}
};
static __global__ void descriptors_from_columns(const word* flat,word nd,descriptor* out){
    const word i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<nd)out[i]={static_cast<std::int32_t>(flat[i]),flat[nd+i],flat[2*nd+i],flat[3*nd+i]};
}
struct slot {
    pinned<word> staging;
    pinned<integer> cpu_out;
    gpu::buffer<word> wire,flat;
    gpu::buffer<descriptor> desc;
    event ready,retired;
    bool busy=false;
    slot(word max_flat,word max_desc,word max_rows)
      :staging(max_flat),cpu_out(max_rows),wire(max_flat),flat(max_flat),desc(max_desc){}
};
// One immutable activation and one final output buffer. Two reusable
// slots, separate copy/compute streams, no per-chunk cudaMalloc.
// Owner supplies already validated records; no untrusted GPU decoder.
class session {
    stream_owner copy_,compute_;
    const image& x_;
    gpu::buffer<descriptor> xd_;
    gpu::buffer<word> xp_;
    gpu::buffer<integer> out_;
    std::vector<std::unique_ptr<slot>> slots_;
    word rows_,k_;
    word max_flat_=0,max_desc_=0,max_rows_=0;
    int device_=-1;
    void drain()noexcept{
        gpu::retire_on_error(copy_.get());gpu::retire_on_error(compute_.get());
    }
public:
    session(const std::vector<record>& records,const image& x,word rows,unsigned slots=2)
      :x_(x),xd_(x.descriptors().size()),xp_(x.payload().size()),out_(rows),rows_(rows),k_(x.count()){
        if(!rows||!slots||slots>2||records.empty())throw std::invalid_argument("RIX1 session geometry");
        gpu::check(cudaGetDevice(&device_),"RIX1 device");
        word first=0;
        for(const auto& r:records){
            if(r.first()!=first||r.k()!=k_||r.rows()>rows-first)
                throw std::invalid_argument("RIX1 record sequence");
            first+=r.rows();
            max_flat_=std::max(max_flat_,r.flat_words());max_desc_=std::max(max_desc_,r.descriptor_count());
            max_rows_=std::max(max_rows_,r.rows());
        }
        if(first!=rows)throw std::invalid_argument("RIX1 incomplete matrix");
        for(unsigned i=0;i<slots;++i)slots_.push_back(std::make_unique<slot>(max_flat_,max_desc_,max_rows_));
        try{
            gpu::check(cudaMemcpyAsync(xd_.get(),x.descriptors().data(),x.descriptors().size()*sizeof(descriptor),cudaMemcpyHostToDevice,copy_.get()),"RIX1 activation descriptors");
            if(!x.payload().empty())gpu::check(cudaMemcpyAsync(xp_.get(),x.payload().data(),x.payload().size()*4,cudaMemcpyHostToDevice,copy_.get()),"RIX1 activation payload");
            gpu::check(cudaStreamSynchronize(copy_.get()),"RIX1 activation ready");
        }catch(...){drain();throw;}
    }
    ~session(){drain();}
    session(const session&)=delete;session& operator=(const session&)=delete;
    u64 pinned_bytes()const{return u64(slots_.size())*(u64(max_flat_)*4+u64(max_rows_)*sizeof(integer));}
    u64 device_reserved_bytes()const{
        return x_.resident_bytes()+u64(rows_)*sizeof(integer)+
            u64(slots_.size())*(u64(max_flat_)*8+u64(max_desc_)*sizeof(descriptor));
    }
    report execute(const std::vector<record>& records,mode policy,unsigned active_slots){
        int current=-1;gpu::check(cudaGetDevice(&current),"RIX1 current device");
        if(current!=device_||!active_slots||active_slots>slots_.size()||records.empty())
            throw std::invalid_argument("RIX1 execution binding");
        const auto mx=x_.transform().get();word first=0;
        const int exponent=records.front().transform().exponent+mx.exponent;
        double bound=0;
        for(const auto& r:records){
            if(r.first()!=first||r.k()!=k_||r.rows()>rows_-first||
               r.flat_words()>max_flat_||r.rows()>max_rows_||
               r.descriptor_count()>max_desc_||r.transform().exponent+mx.exponent!=exponent)
                throw std::invalid_argument("RIX1 changed record geometry");
            dot_bound(r.transform(),mx,k_);
            bound=std::max(bound,product_error_bound(state(r.transform().bound,r.transform().exponent,r.error()),x_.transform(),k_));
            first+=r.rows();
        }
        if(first!=rows_)throw std::invalid_argument("RIX1 incomplete execution");
        report result;result.exponent=exponent;result.absolute_error=bound;
        result.result.resize(rows_);
        const auto start=std::chrono::steady_clock::now();
        try{
            for(size_t i=0;i<records.size();++i){
                const auto& r=records[i];auto& s=*slots_[i%active_slots];
                if(s.busy)gpu::check(cudaEventSynchronize(s.retired.get()),"RIX1 slot retired");
                const auto n=r.rows(),nd=r.descriptor_count();
                if(policy==mode::mixed_cpu_gpu&&i%4==0){
                    // Execute a CPU-owned chunk while preceding GPU
                    // work can still run. Only row results go to GPU.
                    auto w=r.decode();auto y=cpu::matvec(w,n,k_,x_);
                    for(word j=0;j<n;++j)s.cpu_out.get()[j]=y[j].grid;
                    gpu::check(cudaMemcpyAsync(out_.get()+r.first(),s.cpu_out.get(),size_t(n)*sizeof(integer),cudaMemcpyHostToDevice,copy_.get()),"RIX1 CPU output upload");
                    gpu::check(cudaEventRecord(s.retired.get(),copy_.get()),"RIX1 CPU slot retire");
                    result.cpu_result_h2d+=u64(n)*sizeof(integer);++result.cpu_chunks;s.busy=true;
                    if(r.wrapped())result.host_unwrapped_bytes+=r.flat_bytes();
                    continue;
                }
                const bool on_device=r.wrapped()&&policy!=mode::host_unwrap;
                if(on_device){
                    std::copy(r.wire().begin(),r.wire().end(),s.staging.get());
                    gpu::check(cudaMemcpyAsync(s.wire.get(),s.staging.get(),size_t(r.wire_bytes()),cudaMemcpyHostToDevice,copy_.get()),"RIX1 wrapped upload");
                    result.weight_h2d+=r.wire_bytes();result.device_unwrapped_bytes+=r.flat_bytes();
                }else{
                    // CPU expands ONLY the outer lossless wrapper.
                    // The data inside remains compressed RAC1.
                    auto flat=r.flat();std::copy(flat.begin(),flat.end(),s.staging.get());
                    gpu::check(cudaMemcpyAsync(s.flat.get(),s.staging.get(),size_t(r.flat_bytes()),cudaMemcpyHostToDevice,copy_.get()),"RIX1 packed upload");
                    result.weight_h2d+=r.flat_bytes();
                    if(r.wrapped())result.host_unwrapped_bytes+=r.flat_bytes();
                }
                gpu::check(cudaEventRecord(s.ready.get(),copy_.get()),"RIX1 copy completion");
                gpu::check(cudaStreamWaitEvent(compute_.get(),s.ready.get(),0),"RIX1 compute waits upload");
                if(on_device){
                    const word pages=rc::page_count(r.flat_words());
                    const auto* desc=reinterpret_cast<const rc::page_desc*>(s.wire.get());
                    const word* offsets=s.wire.get()+2*pages;
                    const word* payload=offsets+pages+1;
                    rc::gpu::unpack_kernel<<<rc::gpu::grid(pages),rc::gpu::threads,0,compute_.get()>>>(
                        r.flat_words(),0,pages,desc,offsets,payload,s.flat.get());
                    gpu::check(cudaGetLastError(),"RIX1 GPU outer unwrap");
                }
                descriptors_from_columns<<<(nd+127)/128,128,0,compute_.get()>>>(s.flat.get(),nd,s.desc.get());
                gpu::check(cudaGetLastError(),"RIX1 descriptor preparation");
                kernels::matrix<<<n,kernels::threads,0,compute_.get()>>>(s.desc.get(),s.flat.get()+4*nd,r.transform(),
                    xd_.get(),xp_.get(),mx,k_,blocks(k_),out_.get()+r.first());
                gpu::check(cudaGetLastError(),"RIX1 packed matvec");
                gpu::check(cudaEventRecord(s.retired.get(),compute_.get()),"RIX1 GPU slot retire");
                s.busy=true;++result.gpu_chunks;
            }
            gpu::check(cudaStreamSynchronize(copy_.get()),"RIX1 copy drain");
            gpu::check(cudaStreamSynchronize(compute_.get()),"RIX1 compute drain");
            result.wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            // Diagnostic output only; excluded from wall timing.
            gpu::check(cudaMemcpy(result.result.data(),out_.get(),size_t(rows_)*sizeof(integer),cudaMemcpyDeviceToHost),"RIX1 output audit");
            result.final_d2h=u64(rows_)*sizeof(integer);
            for(auto& s:slots_)s->busy=false;
        }catch(...){drain();for(auto& s:slots_)s->busy=false;throw;}
        return result;
    }
};
}

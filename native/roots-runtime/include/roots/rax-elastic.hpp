#pragma once
// Elastic dense RAX residency: a logical packed matrix has row-aligned
// backing chunks on existing RAM/Vulkan providers. The Roots ISA and
// registered tensor views are unchanged. No dense weight expansion.
#include "roots/rax.hpp"
#include "../../../rax-reference/rax-residual-cpu.h"
#include "../../../rax-reference/operation-memo-host.h"
#include <cstdlib>
#include "roots/projection.hpp"
#include "../../../rax-reference/elastic-plan.h"
#ifdef ROOTS_MOBILE_VULKAN
#include "roots/rax-vulkan.hpp"
#endif
#include <condition_variable>
#include <thread>
#include <iostream>
namespace roots::runtime::elastic {
namespace mem=roots::memory;
namespace policy=roots::rax2::elastic;
namespace rx=roots::rax2::runtime;
inline uint32_t ggml_type(isa::dtype t){
    for(uint32_t id:{0u,1u,2u,3u,6u,7u,8u,12u,13u,14u})if(isa::ggml_dtype(id)==t)return id;
    return UINT32_MAX;
}
struct Pool {
    std::shared_ptr<mem::provider> ram=std::make_shared<mem::ram_provider>(),gpu;
    uint64_t ram_cap=0,gpu_cap=0,ram_used=0,gpu_used=0,gpu_range=0,total_cap=UINT64_MAX;
    double fraction=0;
    bool spill=true;
    uint64_t allocations=0,spills=0;
    // Exact ordered physical partition description (no live addresses).
    std::vector<uint64_t> layout;
};
class WeightAllocation final:public mem::allocation {
public:
    struct Part {
        uint64_t offset=0,bytes=0,charged=0;
        bool gpu=false;
        std::unique_ptr<mem::allocation> data;
    };
private:
    std::shared_ptr<Pool> pool_;
    uint64_t size_,row_,ordinal_=0,version_=0;
    std::vector<Part> parts_;
    void release()noexcept{
        for(auto& p:parts_){
            p.data.reset();
            auto& used=p.gpu?pool_->gpu_used:pool_->ram_used;
            used-=p.charged;
        }
        parts_.clear();
    }
    void allocate_parts(double fraction){
        auto& p=*pool_;
        auto plan=policy::partition(size_/row_,row_,p.ram_cap-p.ram_used,
            p.gpu?p.gpu_cap-p.gpu_used:0,p.gpu_range,fraction);
        parts_.reserve(plan.size());
        for(auto c:plan){
            auto n=c.rows*row_,charged=policy::padded(n);
            auto& used=c.gpu?p.gpu_used:p.ram_used;
            auto& backing=c.gpu?p.gpu:p.ram;
            auto limit=c.gpu?p.gpu_cap:p.ram_cap;
            if(!backing||charged>limit-used||charged>p.total_cap-p.ram_used-p.gpu_used)throw std::length_error("RAX physical placement budget");
            auto data=backing->allocate(charged);
            if(!data)throw std::runtime_error("RAX physical allocation");
            parts_.push_back({c.row*row_,n,charged,c.gpu,std::move(data)});
            used+=charged;
        }
    }
    template<class F> void ranges(uint64_t at,uint64_t n,F&& f){
        mem::check_range(size_,at,n);
        for(auto& p:parts_){
            auto start=std::max(at,p.offset),end=std::min(at+n,p.offset+p.bytes);
            if(end>start)f(p,start-p.offset,start-at,end-start);
        }
    }
public:
    WeightAllocation(std::shared_ptr<Pool> pool,uint64_t bytes,uint64_t row,bool gpu):
        pool_(std::move(pool)),size_(bytes),row_(row){
        if(!pool_||!row||!bytes||bytes%row)throw std::invalid_argument("RAX logical weight extent");
        try{allocate_parts(gpu?pool_->fraction:0);}
        catch(...){
            release();
            if(!gpu||!pool_->spill||policy::padded(bytes)>pool_->ram_cap-pool_->ram_used)throw;
            // Only allocation/preflight failure can spill. Never replay a
            // partly submitted GPU projection after an execution error.
            try{allocate_parts(0);++pool_->spills;}
            catch(...){release();throw;}
        }
        ordinal_=++pool_->allocations;
        pool_->layout.insert(pool_->layout.end(),{ordinal_,size_,row_,parts_.size()});
        for(auto& p:parts_)pool_->layout.insert(pool_->layout.end(),{p.offset,p.bytes,p.gpu?1ull:0ull});
    }
    ~WeightAllocation()override{release();}
    WeightAllocation(const WeightAllocation&)=delete;
    uint64_t row_bytes()const{return row_;}
    uint64_t ordinal()const{return ordinal_;}
    uint64_t version()const{return version_;}
    const std::vector<Part>& parts()const{return parts_;}
    void read(mem::bytes at,void* out,size_t n)override{
        ranges(at,n,[&](Part& p,uint64_t off,uint64_t dst,uint64_t len){
            p.data->read(off,static_cast<unsigned char*>(out)+dst,mem::host_size(len));
        });
    }
    void write(mem::bytes at,const void* in,size_t n)override{
        if(version_==UINT64_MAX)throw std::overflow_error("RAX immutable weight generation");
        ++version_;
        ranges(at,n,[&](Part& p,uint64_t off,uint64_t src,uint64_t len){
            p.data->write(off,static_cast<const unsigned char*>(in)+src,mem::host_size(len));
        });
    }
    void* direct_host_destination(mem::bytes at,mem::bytes n)override{
        mem::check_range(size_,at,n);
        for(auto& p:parts_)if(at>=p.offset&&at-p.offset<=p.bytes&&n<=p.bytes-(at-p.offset))
            return p.data->direct_host_destination(at-p.offset,n);
        return nullptr;
    }
    void* mapped_write(mem::bytes at,mem::bytes n)override{
        mem::check_range(size_,at,n);
        for(auto& p:parts_)if(at>=p.offset&&at-p.offset<=p.bytes&&n<=p.bytes-(at-p.offset))
            return p.data->mapped_write(at-p.offset,n);
        return nullptr;
    }
    void finish_mapped_write()noexcept override{for(auto& p:parts_)p.data->finish_mapped_write();}
};
class WeightProvider final:public mem::provider {
    std::shared_ptr<Pool> pool_;
    uint64_t row_;bool gpu_;
public:
    WeightProvider(std::shared_ptr<Pool> p,uint64_t row,bool gpu):pool_(std::move(p)),row_(row),gpu_(gpu){}
    mem::address_space space()const noexcept override{return mem::address_space::device_memory;}
    std::unique_ptr<mem::allocation> allocate(mem::bytes n)override{
        return std::make_unique<WeightAllocation>(pool_,n,row_,gpu_);
    }
};
// Exactly one resident pool, registered with the same fabric using a
// geometry-specific provider. Per-matrix logical allocations are owned
// by the fabric; physical charges are shared across all geometries.
class Placement {
    mem::fabric& fabric_;std::shared_ptr<Pool> pool_;
    std::set<std::string> registered_;
public:
    Placement(mem::fabric& f,std::shared_ptr<Pool> p):fabric_(f),pool_(std::move(p)){}
    std::string endpoint(isa::dtype type,uint64_t cols){
        auto row=isa::storage_bytes(type,cols);
        auto id=ggml_type(type);
        bool gpu=pool_->gpu&&id!=UINT32_MAX;
        auto name=std::string("rax-weights-")+(gpu?"mixed-":"cpu-")+std::to_string(row);
        if(!registered_.contains(name)){
            fabric_.add_device(name,std::make_shared<WeightProvider>(pool_,row,gpu),pool_->ram_cap+pool_->gpu_cap);
            registered_.insert(name);
        }
        return name;
    }
    const Pool& stats()const{return *pool_;}
};
// A retained worker overlaps native GPU submission with independent CPU
// row chunks. It never re-enters fabric and retires before the lease ends.
class DispatchWorker {
    std::mutex lock_;std::condition_variable wake_,done_;
    std::function<void()> job_;
    bool stop_=false,pending_=false;
    std::exception_ptr error_;
    std::thread thread_;
    void loop(){
        std::unique_lock<std::mutex> l(lock_);
        for(;;){
            wake_.wait(l,[&]{return stop_||pending_;});
            if(stop_)return;
            l.unlock();
            try{job_();}catch(...){error_=std::current_exception();}
            l.lock();job_={};pending_=false;done_.notify_one();
        }
    }
public:
    DispatchWorker():thread_([this]{loop();}){}
    ~DispatchWorker(){
        {std::unique_lock<std::mutex> l(lock_);done_.wait(l,[&]{return !pending_;});stop_=true;}
        wake_.notify_one();thread_.join();
    }
    DispatchWorker(const DispatchWorker&)=delete;
    void start(std::function<void()> job){
        std::lock_guard<std::mutex> l(lock_);
        if(pending_)throw std::logic_error("RAX worker busy");
        error_=nullptr;job_=std::move(job);pending_=true;wake_.notify_one();
    }
    void wait(){
        std::unique_lock<std::mutex> l(lock_);done_.wait(l,[&]{return !pending_;});
        if(error_)std::rethrow_exception(error_);
    }
};
class Provider final:public mixed::TensorProvider {
    mem::fabric& owner_;
    mixed::MappedRamProvider reference_;
    mem::RowWorkers workers_;
    roots::rax2::cpu::AdaptiveProjection cpu_kernel_;
    bool accelerated_=true;
    roots::rax2::operation_memo::HostMemo memo_;
    std::map<uint64_t,uint64_t> sealed_versions_;
    size_t memo_limit_=0;
    unsigned memo_token_limit_=0; // zero permits any record fitting the cache
    unsigned memo_hint_total_=0,memo_hint_decode_=0;
    std::vector<unsigned char> cpu_output_;
#ifdef ROOTS_MOBILE_VULKAN
    std::unique_ptr<dma::RaxVulkanExecutor> gpu_;
    std::unique_ptr<DispatchWorker> gpu_worker_;
    std::string gpu_endpoint_;
    uint64_t gpu_range_=0,gpu_workspace_=0;
    mem::address gx_{},gy_{};
    uint64_t gx_bytes_=0,gy_bytes_=0;
    void grow(mem::address& a,uint64_t& old,uint64_t n){
        if(old>=n)return;
        if(old){owner_.release(a);old=0;}
        a=owner_.allocate(gpu_endpoint_,n);old=n;
    }
#endif
    struct Segment{mem::fabric::native_span span;uint32_t first,rows;bool gpu;};
    uint64_t calls_=0,cpu_rows_=0,gpu_rows_=0,gpu_calls_=0,overlap_calls_=0,cpu_token_rows_ = 0;
    double cpu_ms_=0,gpu_ms_=0;
    static bool is_weight(const mixed::Binding& b){return b.base.hardware_id.starts_with("rax-weights-");}
    static bool matrix(const mixed::Tensor& t){
        if(t.program.code.size()!=1)return false;
        const auto op=t.program.code.front().code;
        return isa::quantized_matmul(op)||op==isa::op::matmul_f32_t||op==isa::op::matmul_f16_weight;
    }
    static unsigned char* ptr(const mem::fabric::native_span& s){
        auto* p=s.data->direct_host_destination(s.offset,s.length);
        if(!p)p=s.data->mapped_write(s.offset,s.length);
        if(!p)throw std::runtime_error("RAX mapped native span");
        return static_cast<unsigned char*>(p);
    }
    bool cpu(const Segment& seg,isa::dtype dtype,uint32_t type,uint32_t cols,uint32_t tokens,
             const unsigned char* input,unsigned char* output,uint32_t stride){
        auto start=std::chrono::steady_clock::now();
        auto* weights=ptr(seg.span);
        const size_t out_bytes=size_t(tokens)*seg.rows*4;
        const bool direct=seg.first==0&&seg.rows==stride;
        unsigned char* out=output;
        if(!direct){cpu_output_.resize(out_bytes);out=cpu_output_.data();}
        rx::Plan p;bool residual=false;
        if(type!=UINT32_MAX&&rx::prepare_plan(p,type,seg.rows,cols,1,rx::Route::fp32))
            {
                std::span<const unsigned char> w(weights,mem::host_size(seg.span.length)),x(input,size_t(tokens)*cols*4);
                std::span<unsigned char> y(out,out_bytes);
                if(accelerated_)residual=cpu_kernel_.run(p,w,x,y,tokens,workers_);
                else roots::rax2::cpu::submit_fp32(p,w,x,y,tokens,workers_);
            }
        else workers_.rows(seg.rows,[&](unsigned first,unsigned last){
            for(unsigned r=first;r<last;++r)for(unsigned t=0;t<tokens;++t){
                float sum=0;
                for(unsigned k=0;k<cols;++k){
                    uint64_t at=uint64_t(r)*cols+k;
                    float w=dtype==isa::dtype::f32?isa::read_f32(weights,at):
                        dtype==isa::dtype::f16?isa::read_f16(weights,at):isa::read_quantized(dtype,weights,at);
                    sum=std::fma(isa::read_f32(input,uint64_t(t)*cols+k),w,sum);
                }
                isa::write_f32(out,uint64_t(t)*seg.rows+r,sum);
            }
        });
        if(!direct)for(unsigned t=0;t<tokens;++t)
            std::memcpy(output+(uint64_t(t)*stride+seg.first)*4,out+uint64_t(t)*seg.rows*4,seg.rows*4);
        cpu_rows_+=seg.rows;cpu_token_rows_+=uint64_t(seg.rows)*tokens;
        cpu_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        return residual;
    }
    // Each packed CPU projection is row-independent within a qualified
    // numerical kernel. Cache a token's activation and output rather than
    // the surrounding screen batch. Do not share FP32 with digit8, or
    // substitute a different reduction path for a GPU/split projection.
    void cpu_token_memo(const Segment& seg,isa::dtype dtype,uint32_t type,uint32_t cols,
                        uint32_t tokens,const unsigned char* input,unsigned char* output,
                        uint32_t rows,roots::rax2::operation_memo::Key key,const rx::Plan& plan,unsigned cache_tokens){
        const size_t nx=size_t(cols)*4,ny=size_t(rows)*4;
        key[5]=1;
        auto set_route=[&](bool residual){key[2]=uint64_t(type)|(uint64_t(residual?2:1)<<32);};
        auto save_all=[&](bool residual){
            set_route(residual);
            for(unsigned t=0;t<cache_tokens;++t)memo_.save(key,input+t*nx,nx,output+t*ny,ny);
        };
        auto selected=accelerated_?cpu_kernel_.qualified_route(plan,tokens):std::optional<bool>(false);
        if(!selected){
            // The first actual shape must still be qualified. Store only
            // the route that really ran, not a predicted approximation.
            save_all(cpu(seg,dtype,type,cols,tokens,input,output,rows));
            return;
        }
        set_route(*selected);
        std::vector<unsigned> missing;missing.reserve(tokens);
        for(unsigned t=0;t<tokens;++t)
            if(t>=cache_tokens||!memo_.find(key,input+t*nx,nx,output+t*ny,ny))missing.push_back(t);
        if(missing.empty())return;
        if(missing.size()==tokens){
            save_all(cpu(seg,dtype,type,cols,tokens,input,output,rows));
            return;
        }
        // Gather only misses. Keep the original batch's qualified kernel
        // instead of running adaptive selection again on a smaller shape.
        const auto start=std::chrono::steady_clock::now();
        const auto n=unsigned(missing.size());
        std::vector<unsigned char> packed(size_t(n)*nx),out(size_t(n)*ny);
        for(unsigned j=0;j<n;++j)std::memcpy(packed.data()+j*nx,input+missing[j]*nx,nx);
        auto* weights=ptr(seg.span);
        if(!cpu_kernel_.run_selected(plan,{weights,mem::host_size(seg.span.length)},packed,out,n,workers_,*selected)){
            // An invalid activation may reject digit8. As for ordinary
            // adaptive execution, recompute the entire original batch in
            // FP32; do not mix approximate and exact rows on fallback.
            roots::rax2::cpu::submit_fp32(plan,{weights,mem::host_size(seg.span.length)},
                {input,size_t(tokens)*nx},{output,size_t(tokens)*ny},tokens,workers_);
            cpu_rows_+=rows;cpu_token_rows_+=uint64_t(rows)*tokens;
            save_all(false);
        }else{
            cpu_rows_+=rows;cpu_token_rows_+=uint64_t(rows)*n;
            for(unsigned j=0;j<n;++j){
                auto t=missing[j];std::memcpy(output+t*ny,out.data()+j*ny,ny);
                if(t<cache_tokens)memo_.save(key,input+t*nx,nx,output+t*ny,ny);
            }
        }
        cpu_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
public:
    explicit Provider(mem::fabric& owner,unsigned workers):owner_(owner),workers_(workers){
        const auto* exact=std::getenv("ROOTS_RAX_CPU_FP32");accelerated_=!exact||std::string_view(exact)!="1";
    }
#ifdef ROOTS_MOBILE_VULKAN
    Provider(mem::fabric& owner,unsigned workers,const dma::VulkanDevice& device,
             std::string endpoint,uint64_t workspace,uint64_t range,const std::filesystem::path& native_cache_dir={}):
        Provider(owner,workers){
        if(!workspace||!range)throw std::invalid_argument("RAX Vulkan workspace");
        gpu_=std::make_unique<dma::RaxVulkanExecutor>(device,native_cache_dir);
        gpu_worker_=std::make_unique<DispatchWorker>();
        gpu_endpoint_=std::move(endpoint);gpu_range_=range;gpu_workspace_=workspace;
    }
    ~Provider()override{
        if(gx_bytes_)try{owner_.release(gx_);}catch(...){}
        if(gy_bytes_)try{owner_.release(gy_);}catch(...){}
    }
#endif
    void stable_cpu_routes(bool enabled){cpu_kernel_.stable_routes(enabled);}
    void projection_memo_hint(unsigned total,unsigned decode){memo_hint_total_=total;memo_hint_decode_=decode;}
    void enable_operation_memo(size_t bytes,bool decode_only=false,unsigned decode_lanes=1){
        memo_limit_=bytes;memo_token_limit_=decode_only?std::max(1u,decode_lanes):0;memo_.limit(bytes);
    }
    const roots::rax2::operation_memo::HostMemo& operation_memo()const{return memo_;}
#ifdef __linux__
    bool open_operation_disk(const std::filesystem::path& path,uint64_t bytes,bool restore,uint64_t route_seal,size_t queue_bytes){return memo_.open_disk(path,bytes,restore,route_seal,queue_bytes);}
#endif
    bool commit_operation_disk(uint64_t route_seal){return memo_.commit_disk(route_seal);}
    bool drain_operation_disk(){return memo_.drain_disk();}
    size_t restore_operation_memo(const std::vector<uint8_t>& profile,uint64_t tensors){return memo_.restore(profile,tensors);}
    std::vector<uint8_t> qualified_routes()const{
        namespace rp=roots::rax2::route_profile;
#ifdef ROOTS_MOBILE_VULKAN
        if(gpu_)return rp::encode(cpu_kernel_.routes(),gpu_->routes());
#endif
        return rp::encode(cpu_kernel_.routes(),{});
    }
    bool restore_qualified_routes(const uint8_t* data,size_t bytes){
        namespace rp=roots::rax2::route_profile;
        rp::Routes cpu,gpu;
        if(!rp::decode(data,bytes,cpu,gpu)||(!accelerated_&&!cpu.empty()))return false;
#ifdef ROOTS_MOBILE_VULKAN
        if(gpu_){if(!gpu_->restore_routes(gpu))return false;}
        else if(!gpu.empty())return false;
#else
        if(!gpu.empty())return false;
#endif
        return cpu_kernel_.restore_routes(cpu);
    }
    void seal_weights(){sealed_versions_.clear();}
    uint64_t calls()const{return calls_;}
    uint64_t residual_calls()const{return cpu_kernel_.residual_calls();}
    uint64_t i8mm_calls()const{return cpu_kernel_.i8mm_calls();}
    uint64_t qualified_cpu_shapes()const{return cpu_kernel_.qualified();}
    uint64_t cpu_rows()const{return cpu_rows_;}uint64_t cpu_token_rows()const{return cpu_token_rows_;}uint64_t gpu_rows()const{return gpu_rows_;}
    uint64_t gpu_calls()const{return gpu_calls_;}uint64_t overlap_calls()const{return overlap_calls_;}
    double cpu_ms()const{return cpu_ms_;}double gpu_ms()const{return gpu_ms_;}
    bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& b)const override{
        if(std::none_of(b.begin(),b.end(),is_weight))return reference_.supports(t,b);
        if(!matrix(t))return false;
        const auto& i=t.program.code.front();
        return is_weight(mixed::binding(b,isa::reg(t.program,i.b).address.object))&&
            !is_weight(mixed::binding(b,isa::reg(t.program,i.a).address.object))&&
            !is_weight(mixed::binding(b,isa::reg(t.program,i.dst).address.object));
    }
    void execute(mem::fabric& f,const mixed::Tensor& t,const std::vector<mixed::Binding>& b)override{
        if(&f!=&owner_||!supports(t,b))throw std::invalid_argument("RAX elastic tensor bindings");
        if(std::none_of(b.begin(),b.end(),is_weight)){reference_.execute(f,t,b);return;}
        (void)isa::validate(t.program);
        auto i=t.program.code.front();
        auto w=isa::reg(t.program,i.b),x=isa::reg(t.program,i.a),y=isa::reg(t.program,i.dst);
        const auto shape=isa::quantized_matmul(i.code)?isa::quant_geometry(t.program,i):isa::f32_geometry(t.program,i);
        if(!mixed::binding(b,y.address.object).writable)throw std::invalid_argument("RAX output read-only");
        const uint32_t type=ggml_type(w.type);
        const auto row_bytes=isa::storage_bytes(w.type,shape.k);
        std::vector<mem::fabric::native_binding> bindings{
            {mixed::locate(b,w.address),w.address.bytes,false},
            {mixed::locate(b,x.address),x.address.bytes,false},
            {mixed::locate(b,y.address),y.address.bytes,true}};
        namespace memo=roots::rax2::operation_memo;
        memo::Key key{};bool memoable=false,hit=false,row_memo=false;rx::Plan row_plan;
        // Lookup before allocating or growing GPU scratch. An exact
        // hit bypasses all transfers, kernel launches and weight reads.
        const unsigned cache_tokens=!memo_token_limit_?shape.m:
            memo_hint_total_==shape.m?std::min<unsigned>(shape.m,memo_hint_decode_):
            shape.m<=memo_token_limit_?shape.m:0;
        if(memo_limit_&&cache_tokens&&!mixed::binding(b,w.address.object).writable){
            f.with_allocations(bindings,[&](const auto& spans){
                auto* allocation=dynamic_cast<WeightAllocation*>(spans[0].data);
                if(!allocation||allocation->row_bytes()!=row_bytes)return;
                auto [it,_]=sealed_versions_.try_emplace(allocation->ordinal(),allocation->version());
                if(it->second!=allocation->version())return;
                key={allocation->ordinal(),spans[0].offset,type,shape.n,shape.k,shape.m};
                // Only use shape-independent rows for one contiguous
                // CPU-packed matrix with the tested independent arithmetic.
                // Mixed/GPU paths retain the existing exact batch key.
                auto row_key=key;row_key[5]=1;
                row_memo=allocation->parts().size()==1&&!allocation->parts().front().gpu&&
                    spans[0].length==uint64_t(shape.n)*row_bytes&&
                    type!=UINT32_MAX&&rx::prepare_plan(row_plan,type,shape.n,shape.k,1,rx::Route::fp32)&&
                    memo_.eligible(row_key,size_t(shape.k)*4,size_t(shape.n)*4);
                memoable=!row_memo&&cache_tokens==shape.m&&memo_.eligible(key,x.address.bytes,y.address.bytes);
                if(memoable){
                    hit=memo_.find(key,ptr(spans[1]),x.address.bytes,ptr(spans[2]),y.address.bytes);
                    if(hit)spans[2].data->finish_mapped_write();
                }
            });
            if(hit){++calls_;return;}
        }
#ifdef ROOTS_MOBILE_VULKAN
        bool gpu_ready=false;
        uint32_t gpu_chunk=0;
        if(gpu_&&bindings[0].base.hardware_id.starts_with("rax-weights-mixed-")&&type!=UINT32_MAX&&x.address.bytes<=gpu_range_&&x.address.bytes<gpu_workspace_){
            // Size to the largest allowed output tile, not an arbitrary
            // fixed row count. Keep only one input and one output workspace.
            const auto input=std::max(gx_bytes_,x.address.bytes);
            const auto cap=std::min(gpu_range_,gpu_workspace_>input?gpu_workspace_-input:0);
            gpu_chunk=uint32_t(std::min<uint64_t>(shape.n,cap/(uint64_t(shape.m)*4)));
            if(gpu_chunk){
                const auto out=uint64_t(gpu_chunk)*shape.m*4;
                if(gy_bytes_>gpu_workspace_-input){owner_.release(gy_);gy_bytes_=0;}
                try{
                    grow(gx_,gx_bytes_,x.address.bytes);grow(gy_,gy_bytes_,out);
                    bindings.push_back({gx_,x.address.bytes,true});
                    bindings.push_back({gy_,out,true});gpu_ready=true;
                }catch(const std::exception& e){std::clog<<"roots_rax_workspace_spill="<<e.what()<<std::endl;}
            }
        }
#endif
        f.with_allocations(bindings,[&](const auto& spans){
            auto* allocation=dynamic_cast<WeightAllocation*>(spans[0].data);
            if(!allocation||allocation->row_bytes()!=row_bytes||spans[0].offset%row_bytes)
                throw std::invalid_argument("RAX packed row binding");
            const uint64_t first=spans[0].offset,last=first+spans[0].length;
            std::vector<Segment> cpu_parts,gpu_parts;
            for(auto& part:allocation->parts()){
                auto a=std::max(first,part.offset),z=std::min(last,part.offset+part.bytes);
                if(z<=a)continue;
                Segment s{{part.data.get(),a-part.offset,z-a},uint32_t((a-first)/row_bytes),uint32_t((z-a)/row_bytes),part.gpu};
#ifdef ROOTS_MOBILE_VULKAN
                if(part.gpu&&gpu_ready){gpu_parts.push_back(s);continue;}
#endif
                cpu_parts.push_back(s);
            }
            auto* input=ptr(spans[1]);auto* output=ptr(spans[2]);
            if(row_memo&&gpu_parts.empty()&&cpu_parts.size()==1&&cpu_parts.front().first==0&&cpu_parts.front().rows==shape.n){
                cpu_token_memo(cpu_parts.front(),w.type,type,shape.k,shape.m,input,output,shape.n,key,row_plan,cache_tokens);
                spans[2].data->finish_mapped_write();return;
            }
            auto run_cpu=[&]{for(auto& p:cpu_parts)cpu(p,w.type,type,shape.k,shape.m,input,output,shape.n);};
#ifdef ROOTS_MOBILE_VULKAN
            if(!gpu_parts.empty()){
                auto* in=ptr(spans[3]);auto* out=ptr(spans[4]);
                std::memcpy(in,input,x.address.bytes);spans[3].data->finish_mapped_write();
                std::vector<Segment> deferred;
                auto run_gpu=[&]{
                    auto start=std::chrono::steady_clock::now();
                    for(auto& p:gpu_parts)for(uint32_t off=0;off<p.rows;){
                        auto rows=std::min(gpu_chunk,p.rows-off);
                        auto weight=p.span;weight.offset+=uint64_t(off)*row_bytes;weight.length=uint64_t(rows)*row_bytes;
                        auto dest=spans[4];dest.length=uint64_t(rows)*shape.m*4;
                        if(!gpu_->submit(type,rows,shape.k,shape.m,{weight,spans[3],dest})){
                            deferred.push_back({weight,p.first+off,rows,true});
                        }else{
                            for(unsigned t=0;t<shape.m;++t)
                                std::memcpy(output+(uint64_t(t)*shape.n+p.first+off)*4,out+uint64_t(t)*rows*4,rows*4);
                            gpu_rows_+=rows;++gpu_calls_;
                        }
                        off+=rows;
                    }
                    gpu_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                };
                if(cpu_parts.empty())run_gpu();
                else{
                    ++overlap_calls_;gpu_worker_->start(run_gpu);
                    std::exception_ptr error;
                    try{run_cpu();}catch(...){error=std::current_exception();}
                    gpu_worker_->wait();if(error)std::rethrow_exception(error);
                }
                for(auto& p:deferred)cpu(p,w.type,type,shape.k,shape.m,input,output,shape.n);
            }else
#endif
                run_cpu();
            if(memoable)memo_.save(key,input,x.address.bytes,output,y.address.bytes);
            spans[2].data->finish_mapped_write();
        });
        ++calls_;
    }
};
}

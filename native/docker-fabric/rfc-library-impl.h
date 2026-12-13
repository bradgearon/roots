// Included only by the embedded library translation unit, after executor.
#include "rfc-library.h"
#include "rfc-prepared-plan.h"
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {
thread_local char rfc_error[1024]{};
void clear_error() noexcept {rfc_error[0]=0;}
int32_t fail(int32_t status,const char* message) noexcept {
    std::snprintf(rfc_error,sizeof(rfc_error),"%s",message);return status;
}
uint64_t copy_text(std::string_view s,char* out,uint64_t capacity) noexcept {
    const auto required=uint64_t(s.size())+1;
    if(out&&capacity>=required){std::memcpy(out,s.data(),s.size());out[s.size()]=0;}
    return required;
}
const ca::plan& library_plan(){static const auto p=roots_embedded_plan();return p;}
uint32_t return_count(const ca::plan& p){
    return static_cast<uint32_t>(std::count_if(p.commands.begin(),p.commands.end(),[](const auto& c){return c.code==ca::op::return_reg;}));
}
const char* library_hw(){return roots_embedded_ram?"ram":"cuda0";}
}
struct rfc_context {
    std::mutex mutex;
    fabric memory;
    parameter_map parameters;
    std::optional<address> persistent_bank;
    std::optional<rfc_prepared_plan> prepared;
    uint32_t result_count=0;
    std::vector<uint64_t> values;
    bool replay=true;
    uint64_t retained_bytes=0,invocations=0;
    bool poisoned=false;
    std::string last_log;
    rfc_context(){
        const auto& p=library_plan();
        result_count=return_count(p);values.reserve(result_count);
        admit(p,roots_embedded_ram,false);
        add_backend(memory,roots_embedded_ram,roots_embedded_budget);
        const auto* disable=std::getenv("ROOTS_RFC_DISABLE_REPLAY");
        replay=!(disable&&std::string_view(disable)=="1");
        for(const auto& c:p.commands)if(c.code==ca::op::alloc&&c.parameter){
            auto [i,inserted]=parameters.try_emplace(c.x);
            if(!inserted)throw std::logic_error("duplicate parameter");
            i->second=rv::allocate(memory,library_hw(),c.size,c.segment);
            rv::visit(i->second,0,c.size,true,[&](const address& h,bytes n){
                memory.with_allocation(h,n,[&](allocation& a,bytes off,bytes length){
                    if(roots_embedded_ram){
                        const std::vector<uint32_t> zeros(16*1024,0);
                        for(bytes at=0;at<length;){auto k=std::min<bytes>(zeros.size()*4,length-at);a.write(off+at,zeros.data(),host_size(k));at+=k;}
                    }else dynamic_cast<cuda_allocation&>(a).fill_u32(off,length,0);
                });
            });
            retained_bytes+=c.size;
        }
        const bool registers=std::any_of(p.commands.begin(),p.commands.end(),[](const auto& c){return c.code==ca::op::reduce_reg;});
        const bool only_parameters=std::none_of(p.commands.begin(),p.commands.end(),[](const auto& c){return c.code==ca::op::alloc&&!c.parameter;});
        // The original budget may have been tight before the first register use.
        const auto* legacy=std::getenv("ROOTS_RFC_DISABLE_PERSISTENT_BANK");
        if(registers&&!(legacy&&std::string_view(legacy)=="1")&&
           (only_parameters||roots_embedded_budget-p.peak_bytes>=ca::register_bytes))
            persistent_bank.emplace(memory.allocate(library_hw(),ca::register_bytes));
        prepared=rfc_prepared_plan::build(memory,p,parameters,persistent_bank?&*persistent_bank:nullptr,
                                          roots_embedded_ram,replay);
    }
};
extern "C" {
uint32_t RFC_CALL rfc_abi_version(void){return 1;}
int32_t RFC_CALL rfc_program_info(rfc_info* info){
    clear_error();
    if(!info)return fail(RFC_INVALID,"null info");
    try{
        const auto& p=library_plan();
        *info={1,roots_embedded_ram?0u:1u,return_count(p),static_cast<uint32_t>(roots_embedded_parameters),
               roots_embedded_source_commands,p.commands.size(),p.expanded,p.peak_bytes,
               roots_embedded_graph_removed,roots_embedded_stages_removed,
#ifdef ROOTS_EMBEDDED_CUBIN
               roots::rfc_images::count
#else
               0
#endif
        };
        return RFC_OK;
    }catch(const std::exception& e){return fail(RFC_FAILED,e.what());}
    catch(...){return fail(RFC_FAILED,"unknown info failure");}
}
int32_t RFC_CALL rfc_context_create(rfc_context** out){
    clear_error();if(!out)return fail(RFC_INVALID,"null context output");*out=nullptr;
    try{auto ctx=std::make_unique<rfc_context>();*out=ctx.release();return RFC_OK;}
    catch(const std::exception& e){return fail(RFC_FAILED,e.what());}
    catch(...){return fail(RFC_FAILED,"unknown context creation failure");}
}
void RFC_CALL rfc_context_destroy(rfc_context* ctx){clear_error();delete ctx;}
int32_t RFC_CALL rfc_context_run(rfc_context* ctx,uint64_t* results,uint32_t capacity,uint32_t* written,rfc_run_report* report){
    clear_error();if(written)*written=0;if(report)*report={};
    if(!ctx||!written)return fail(RFC_INVALID,"null context or result count");
    try{
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if(ctx->poisoned)return fail(RFC_POISONED,"context poisoned by previous failure; destroy and recreate");
        const auto& p=library_plan();const auto count=ctx->result_count;
        if(capacity<count||(!results&&count)){*written=count;return fail(RFC_BUFFER_SMALL,"result buffer too small");}
        auto& values=ctx->values;values.clear();
        std::ostringstream log;publications registry;
        const auto start=clock_type::now();
        try{
            if(ctx->prepared)ctx->prepared->run(ctx->memory,log,values);
            else {
                log<<"prepared_plan=no\n";
                execute(ctx->memory,p,roots_embedded_ram,log,registry,&ctx->parameters,&values,
                        ctx->persistent_bank?&*ctx->persistent_bank:nullptr,ctx->replay);
            }
            if(!registry.empty()||values.size()!=count||ctx->memory.stats(library_hw()).allocated!=ctx->retained_bytes+(ctx->persistent_bank?ca::register_bytes:0))
                throw std::logic_error("library result or resource accounting mismatch");
            ctx->last_log=log.str();
            if(count)std::copy(values.begin(),values.end(),results);
            *written=count;++ctx->invocations;
            if(report)*report={ctx->invocations,ctx->retained_bytes,std::chrono::duration<double,std::milli>(clock_type::now()-start).count()};
            return RFC_OK;
        }catch(...){
            ctx->poisoned=true;
            try{ctx->last_log=log.str();}catch(...){}
            throw;
        }
    }catch(const std::exception& e){return fail(RFC_FAILED,e.what());}
    catch(...){return fail(RFC_FAILED,"unknown execution failure");}
}
int32_t RFC_CALL rfc_parameter_size(rfc_context* ctx,const char* name,uint64_t* size){
    clear_error();if(!ctx||!name||!size)return fail(RFC_INVALID,"null parameter argument");
    try{
        std::lock_guard<std::mutex> lock(ctx->mutex);
        const auto i=ctx->parameters.find(name);
        if(i==ctx->parameters.end())return fail(RFC_INVALID,"unknown parameter");
        *size=i->second.length;return RFC_OK;
    }catch(const std::exception& e){return fail(RFC_FAILED,e.what());}
    catch(...){return fail(RFC_FAILED,"unknown parameter failure");}
}
}
namespace {
int32_t parameter_transfer(rfc_context* ctx,const char* name,uint64_t offset,const void* src,void* dst,uint64_t count,bool write){
    clear_error();
    if(!ctx||!name||(!src&&write&&count)||(!dst&&!write&&count))return fail(RFC_INVALID,"null transfer argument");
    try{
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if(ctx->poisoned)return fail(RFC_POISONED,"context poisoned");
        const auto i=ctx->parameters.find(name);
        if(i==ctx->parameters.end()||offset>i->second.length||count>i->second.length-offset)
            return fail(RFC_INVALID,"unknown parameter or out-of-bounds range");
        if(!count)return RFC_OK;
        try{
            auto h=fabric::offset(rv::contiguous(i->second),offset);
            if(write)ctx->memory.upload(h,src,host_size(count));
            else ctx->memory.download(h,dst,host_size(count));
        }catch(...){ctx->poisoned=true;throw;}
        return RFC_OK;
    }catch(const std::exception& e){return fail(RFC_FAILED,e.what());}
    catch(...){return fail(RFC_FAILED,"unknown transfer failure");}
}
}
extern "C" {
int32_t RFC_CALL rfc_parameter_write(rfc_context* ctx,const char* name,uint64_t offset,const void* data,uint64_t count){
    return parameter_transfer(ctx,name,offset,data,nullptr,count,true);
}
int32_t RFC_CALL rfc_parameter_read(rfc_context* ctx,const char* name,uint64_t offset,void* data,uint64_t count){
    return parameter_transfer(ctx,name,offset,nullptr,data,count,false);
}
uint64_t RFC_CALL rfc_context_log(rfc_context* ctx,char* text,uint64_t capacity){
    clear_error();if(!ctx){fail(RFC_INVALID,"null context");return 0;}
    try{std::lock_guard<std::mutex> lock(ctx->mutex);return copy_text(ctx->last_log,text,capacity);}
    catch(...){fail(RFC_FAILED,"log retrieval failed");return 0;}
}
uint64_t RFC_CALL rfc_last_error(char* text,uint64_t capacity){return copy_text(rfc_error,text,capacity);}
}

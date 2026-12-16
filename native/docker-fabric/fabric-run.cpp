#include "execution-graph.h"
#include "resident-version.h"
#include "cpu-dispatch.h"
#ifndef ROOTS_EMBEDDED_PLAN
#ifdef _WIN32
#include "windows-job-wire.h"
#else
#include "local-job-wire.h"
#endif
#include "memory-watch.h"
#endif
#include "../linux-fabric-pager/runtime-cuda-provider.h"
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <optional>
#ifdef _WIN32
#include <bcrypt.h>
#else
#include <sys/random.h>
#endif
#include <type_traits>
using namespace roots::memory;
namespace ca=roots::memory::container_assembly;
namespace rv=roots::memory::resident_version;
using clock_type=std::chrono::steady_clock;
#ifndef ROOTS_EMBEDDED_PLAN
static std::string source(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    const auto n=f.tellg();
    if(n<=0||n>static_cast<std::streamoff>(ca::max_source))throw std::runtime_error("source unavailable or too large");
    std::string s(static_cast<size_t>(n),'\0');f.seekg(0);
    if(!f.read(s.data(),static_cast<std::streamsize>(s.size())))throw std::runtime_error("source read failed");
    return s;
}
#endif
#ifndef ROOTS_EMBEDDED_PLAN
namespace job=roots::memory::local_job;
#endif
static void add_backend(fabric& memory,bool ram,uint64_t budget){
    if(ram)memory.add_device("ram",std::make_shared<ram_provider>(),budget);
    else memory.add_device("cuda0",std::make_shared<cuda_provider>(),budget);
}
static void admit(const ca::plan& p,bool ram,bool shared){
    uint64_t work=0,macs=0;
    for(const auto& c:p.commands){
        if(c.code==ca::op::gemm){
            if(ram)throw std::invalid_argument("RAM reference does not implement GEMM");
            macs+=c.shape.macs();
        }else if(c.code==ca::op::acquire_write)work+=c.copy_bytes;
        else if(c.code!=ca::op::alloc&&c.code!=ca::op::free&&c.code!=ca::op::commit)work+=c.size;
    }
    if(shared&&(work>8ull*1024*1024*1024||macs>(1ull<<34)||(ram&&work>512*ca::mib)))
        throw std::length_error("shared job work limit");
}
// Opaque version stamp, generated independently of the published name and
// process-local registration ID. Stamps are freshness checks, not auth.
static std::string new_generation(){
    unsigned char raw[16];
#ifdef _WIN32
    if(BCryptGenRandom(nullptr,raw,static_cast<ULONG>(sizeof(raw)),BCRYPT_USE_SYSTEM_PREFERRED_RNG)!=0)
        throw std::runtime_error("generation entropy unavailable");
#else
    size_t at=0;
    while(at<sizeof(raw)){
        auto n=getrandom(raw+at,sizeof(raw)-at,0);
        if(n<0&&errno==EINTR)continue;
        if(n<=0)throw std::runtime_error("generation entropy unavailable");
        at+=static_cast<size_t>(n);
    }
#endif
    const char* hex="0123456789abcdef";std::string out;out.reserve(32);
    for(auto b:raw){out.push_back(hex[b>>4]);out.push_back(hex[b&15]);}
    return out;
}
struct publication {rv::view data;std::string generation;std::string instance{};bytes hot_offset=0,hot_length=0;uint64_t commits=0;};
static_assert(std::is_nothrow_swappable_v<address>);
using publications=std::unordered_map<std::string,publication>;
static bytes retained(const publications& registry){
    bytes total=0;for(const auto& e:registry)total+=e.second.data.length;return total;
}
using parameter_map=std::unordered_map<std::string,rv::view>;
struct graph_packet {
    size_t end=0,descriptors=0,fused_reductions=0;
    bool uses_bank=false,defines_bank=false,stable=false;
    uint64_t defined_mask=0;
    std::vector<fabric::native_binding> bindings;
    std::vector<std::vector<cuda_allocation::graph_op>> stages;
};
template<class Get,class Resident>
static graph_packet prepare_graph(const ca::plan& p,size_t index,Get&& get,Resident&& is_resident,bool replay,bool fuse_reduce){
    graph_packet packet;
    const auto& c=p.commands.at(index);
    auto& end=packet.end;end=index;
    auto& bindings=packet.bindings;
    auto& stages=packet.stages;
    size_t stage_id=0;auto& descriptors=packet.descriptors;auto& fused_reductions=packet.fused_reductions;
    auto& uses_bank=packet.uses_bank;auto& defines_bank=packet.defines_bank;auto& stable_bindings=packet.stable;stable_bindings=replay;
    for(;end<p.commands.size()&&p.commands[end].chain==c.chain;++end){
        const auto& item=p.commands[end];
        if(item.stage!=stage_id){
            stage_id=item.stage;stages.emplace_back();
        }
        auto& stage=stages.back();
        if(item.code==ca::op::reg_add){
            uses_bank=true;
            stage.push_back({SIZE_MAX,6,item.aot_graph?item.graph_mul:static_cast<uint32_t>(item.ra),item.aot_graph?item.graph_add:static_cast<uint32_t>(item.rb),item.aot_graph?item.graph_slot:static_cast<uint32_t>(item.rd)});
            packet.defined_mask|=uint64_t(1)<<item.rd;
            ++descriptors;continue;
        }
        stable_bindings=stable_bindings&&is_resident(item.x);
        const bool write=item.code!=ca::op::reduce_reg;
        uint32_t opcode=0,mul=0,add=0,slot=0;
        if(item.aot_graph){
            opcode=item.graph_opcode;mul=item.graph_mul;add=item.graph_add;slot=item.graph_slot;
            if(item.code==ca::op::reduce_reg)uses_bank=defines_bank=true;
            if(item.code==ca::op::exec_reg)uses_bank=true;
        }else if(item.code==ca::op::exec){
            auto f=ca::affine_coefficients(item);mul=f.mul;add=f.add;
        }else if(item.code==ca::op::fill){
            opcode=1;add=static_cast<uint32_t>(item.value);
        }else if(item.code==ca::op::reduce_reg){
            uses_bank=defines_bank=true;opcode=2;slot=static_cast<uint32_t>(item.rd);
        }else if(item.code==ca::op::exec_reg){
            uses_bank=true;opcode=item.value==1?4:5;slot=static_cast<uint32_t>(item.ra);
        }else throw std::logic_error("invalid graph command");
        const bool pair=fuse_reduce&&item.aot_reduce_pair;
        if(pair){
            const auto& reduction=p.commands.at(end+1);
            opcode=3;auto f=ca::affine_coefficients(item);mul=f.mul;add=f.add;slot=static_cast<uint32_t>(reduction.rd);
            uses_bank=defines_bank=true;++fused_reductions;
        }
        if(opcode==2||opcode==3)packet.defined_mask|=uint64_t(1)<<slot;
        const auto before=descriptors;
        rv::visit(get(item.x),item.offset,item.size,write,[&](const address& h,bytes n){
            stage.push_back({bindings.size(),opcode,mul,add,slot});
            bindings.push_back({h,n,write});++descriptors;
        });
        if(item.descriptor_count&&descriptors-before!=item.descriptor_count)
            throw std::logic_error("graph descriptor template mismatch");
        if(pair)++end;
    }

    return packet;
}
// Only observe graph-produced registers after a suffix containing no
// computations. Returning a duplicate register does not require a second DMA.
static uint64_t graph_readback_mask(const ca::plan& p,size_t end,uint64_t defined){
    uint64_t mask=0;
    for(size_t i=end;i<p.commands.size();++i){
        const auto& c=p.commands[i];
        if(c.code==ca::op::free)continue;
        if(c.code!=ca::op::return_reg&&c.code!=ca::op::check_reg)break;
        mask|=(uint64_t(1)<<c.ra)&defined;
    }
    return mask;
}
static void execute(fabric& memory,const ca::plan& p,bool ram,std::ostream& log,publications& registry,
                    const parameter_map* parameters=nullptr,std::vector<uint64_t>* returns=nullptr,
                    const address* persistent_bank=nullptr,bool replay=false){
    const bool integrated_readback=returns&&!ram&&!ca::env_one("ROOTS_RFC_DISABLE_ASYNC_READBACK");
    uint64_t cached_scalar_mask=0;
    std::array<uint64_t,64> cached_scalars{};
    bytes parameter_bytes=0;
    if(parameters)for(const auto& e:*parameters)parameter_bytes+=e.second.length;
    std::unordered_map<std::string,const rv::view*> active_parameters;
    const std::string hw=ram?"ram":"cuda0";
    admit(p,ram,false);
    std::unordered_map<std::string,rv::view> objects,borrowed;
    std::optional<address> bank;
    if(persistent_bank)bank=*persistent_bank;
    // A job owns every address it creates; no names survive a failed job.
    struct cleanup {
        fabric& mem;std::unordered_map<std::string,rv::view>& owned;std::optional<address>& bank;bool owns_bank;
        ~cleanup(){for(auto& entry:owned)try{rv::release(mem,entry.second);}
            catch(const std::exception& e){std::cerr<<"cleanup: "<<e.what()<<'\n';}
            if(owns_bank&&bank)try{mem.release(*bank);}catch(const std::exception& e){std::cerr<<"register cleanup: "<<e.what()<<'\n';}
        }
    } guard{memory,objects,bank,!persistent_bank};
    auto get=[&](const std::string& name)->const rv::view&{
        if(auto i=objects.find(name);i!=objects.end())return i->second;
        if(auto i=active_parameters.find(name);i!=active_parameters.end())return *i->second;
        return borrowed.at(name);
    };
    using router=linux_execution_router;
    const auto cpu=ram?ca::cpu_policy::read():ca::cpu_policy{};
    const bool fuse_reduce=!ca::env_one("ROOTS_RFC_DISABLE_AFFINE_REDUCE");
    auto cpu_log=[](std::ostream& log,const ca::cpu_metrics& m){
        log<<" cpu_direct_bytes="<<m.direct_bytes<<" cpu_staged_bytes="<<m.staged_bytes;
        if(m.native)log<<" cpu_lowering=x64_aot cpu_isa="<<(m.avx2?"avx2":"scalar");
    };
    for(size_t index=0;index<p.commands.size();++index){
        const auto& c=p.commands[index];
        const auto* serial_mode=std::getenv("ROOTS_FABRIC_SERIAL_SEGMENTS");
        if(c.chain&&!ram&&!(serial_mode&&std::string_view(serial_mode)=="1")){
            const auto start=clock_type::now();
            auto packet=prepare_graph(p,index,get,[&](const std::string& name){return active_parameters.contains(name);},replay,fuse_reduce);
            const auto end=packet.end,descriptors=packet.descriptors,fused_reductions=packet.fused_reductions;
            auto& bindings=packet.bindings;auto& stages=packet.stages;
            const bool uses_bank=packet.uses_bank,defines_bank=packet.defines_bank,stable_bindings=packet.stable;
            const auto readback=integrated_readback?graph_readback_mask(p,end,packet.defined_mask):0;
            if(uses_bank&&!bank){
                if(!defines_bank)throw std::logic_error("missing graph register bank");
                bank.emplace(memory.allocate(hw,ca::register_bytes));
            }
            if(uses_bank)bindings.push_back({*bank,ca::register_bytes,true});
            cuda_allocation::graph_execution result;
            try{
                memory.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
                    result=cuda_allocation::execute_graph(spans,bindings,stages,uses_bank,stable_bindings&&(!uses_bank||persistent_bank),readback);
                });
            }catch(const std::exception& e){
                throw std::runtime_error("graph starting line "+std::to_string(c.line)+": "+e.what());
            }
            cached_scalar_mask=result.readback_mask;cached_scalars=result.scalar_values;
            log<<"graph="<<c.chain<<" dispatch=stream_graph commands="<<end-index
               <<" stages="<<stages.size()<<" descriptors="<<descriptors<<" affine_reduce_fused="<<fused_reductions
               <<" kernel_launches="<<result.launches<<" completion_waits="<<result.completion_waits
               <<" zero_operations="<<result.zero_operations<<" descriptor_upload_bytes="<<result.descriptor_upload_bytes
               <<" scalar_readback_bytes="<<result.scalar_readback_bytes<<" async_scalar_readback="<<(result.readback_mask?"yes":"no")<<" cache_hit="<<(result.cache_hit?"yes":"no")
               <<" descriptor_cache_hit="<<(result.descriptor_hit?"yes":"no")<<" graph_replay="<<(result.replayed?"yes":"no")
               <<" graph_captured="<<(result.captured?"yes":"no")<<" graph_launches="<<result.graph_launches
               <<" setup_ms="<<result.setup_ms<<" enqueue_ms="<<result.enqueue_ms
               <<" wait_ms="<<result.wait_ms<<" elapsed_ms="
               <<std::chrono::duration<double,std::milli>(clock_type::now()-start).count()
               <<" allocated_bytes="<<memory.stats(hw).allocated<<'\n';
            index=end-1;continue;
        }
        if(c.batch&&!ram&&!(serial_mode&&std::string_view(serial_mode)=="1")){
            const auto start=clock_type::now();
            size_t end=index;
            std::vector<fabric::native_binding> bindings;
            std::vector<cuda_allocation::mixed_op> operations;
            std::vector<const ca::command*> reads;
            for(;end<p.commands.size()&&p.commands[end].batch==c.batch;++end){
                const auto& item=p.commands[end];
                const bool write=item.code==ca::op::exec||item.code==ca::op::fill;
                cuda_allocation::mixed_op op{};
                if(item.code==ca::op::exec){
                    auto f=ca::affine_coefficients(item);op={0,f.mul,f.add,0};
                }else if(item.code==ca::op::fill)op={1,0,static_cast<uint32_t>(item.value),0};
                else if(item.code==ca::op::sum||item.code==ca::op::check){
                    op={item.code==ca::op::sum?2u:3u,0,static_cast<uint32_t>(item.value),static_cast<uint32_t>(reads.size())};
                    reads.push_back(&item);
                }else throw std::logic_error("invalid mixed batch command");
                rv::visit(get(item.x),item.offset,item.size,write,[&](const address& h,bytes n){
                    bindings.push_back({h,n,write});operations.push_back(op);
                });
            }
            cuda_allocation::mixed_execution result;
            memory.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
                result=cuda_allocation::execute_mixed(spans,bindings,operations,reads.size());
            });
            // Assertions retire before any later batch or publication. On
            // failure the job cleanup drops all private working allocations.
            for(size_t i=0;i<reads.size();++i){
                const auto& item=*reads[i];
                const bool sum=item.code==ca::op::sum;
                if(result.results[i]!=(sum?item.value:0))
                    throw std::runtime_error("line "+std::to_string(item.line)+
                        (sum?": sum mismatch":": word mismatch count="+std::to_string(result.results[i])));
                log<<"line="<<item.line<<" object="<<item.x<<" batch="<<c.batch
                   <<(sum?" result=":" mismatch_count=")<<result.results[i]<<" validated=yes\n";
            }
            log<<"batch="<<c.batch<<" dispatch=mixed_table commands="<<end-index
               <<" descriptors="<<bindings.size()<<" kernel_launches="<<result.launches
               <<" result_slots="<<reads.size()<<" scalar_readback_bytes="<<result.scalar_readback_bytes
               <<" descriptor_upload_bytes="<<result.descriptor_upload_bytes<<" grid_blocks="<<result.blocks
               <<" cache_hit="<<(result.cache_hit?"yes":"no")<<" setup_ms="<<result.setup_ms
               <<" kernel_ms="<<result.execution_ms<<" elapsed_ms="
               <<std::chrono::duration<double,std::milli>(clock_type::now()-start).count()
               <<" allocated_bytes="<<memory.stats(hw).allocated<<'\n';
            index=end-1;continue;
        }
        try{
            auto start=clock_type::now();std::ostringstream metrics;
            if(ram&&cpu.fusion&&c.aot_reduce_pair&&((cpu.avx2&&c.cpu_fused)||!cpu.scalar||!c.cpu_affine)){
                const auto& reduction=p.commands.at(index+1);
                if(!bank)bank.emplace(memory.allocate(hw,ca::register_bytes));
                std::vector<fabric::native_binding> bindings;
                rv::visit(get(c.x),c.offset,c.size,true,[&](const address& h,bytes n){bindings.push_back({h,n,true});});
                const auto payload=bindings.size();
                bindings.push_back({fabric::offset(*bank,reduction.rd*8),8,true});
                ca::cpu_metrics report;uint64_t sum=0;
                memory.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
                    const auto f=ca::affine_coefficients(c);
                    for(size_t i=0;i<payload;++i){
                        const auto& s=spans[i];
                        sum+=ca::cpu_span(*s.data,s.offset,s.length,f,true,true,c,cpu,report);
                    }
                    const auto& reg=spans.back();reg.data->write(reg.offset,&sum,8);
                });
                metrics<<" route=ram dispatch=ram_affine_reduce affine_reduce_fused=1 instructions="<<ca::instruction_count(c)
                       <<" register="<<reduction.y<<" register_slot="<<reduction.rd
                       <<" reduction_line="<<reduction.line<<" segments_dispatched="<<payload
                       <<" kernel_launches=0 scalar_readback_bytes=0";
                cpu_log(metrics,report);
                log<<"line="<<c.line<<" object="<<c.x<<metrics.str()
                   <<" offset_bytes="<<c.offset<<" range_bytes="<<c.size
                   <<" elapsed_ms="<<std::chrono::duration<double,std::milli>(clock_type::now()-start).count()
                   <<" allocated_bytes="<<memory.stats(hw).allocated<<'\n';
                ++index;continue;
            }
            switch(c.code){
            case ca::op::alloc: {
                if(c.parameter){
                    if(!parameters)throw std::invalid_argument("resident parameter requires a library context");
                    const auto& v=parameters->at(c.x);
                    if(v.length!=c.size||v.segment!=c.segment||!active_parameters.emplace(c.x,&v).second)
                        throw std::logic_error("parameter geometry or lifetime");
                    metrics<<" parameter=resident segments="<<v.parts.size();break;
                }
                auto [i,inserted]=objects.try_emplace(c.x);
                if(!inserted)throw std::logic_error("duplicate runtime object");
                i->second=rv::allocate(memory,hw,c.size,c.segment);
                metrics<<" segments="<<i->second.parts.size();
                break;
            }
            case ca::op::fill:
                rv::visit(get(c.x),0,c.size,true,[&](const address& h,bytes length){
                memory.with_allocation(h,length,[&](allocation& a,bytes off,bytes n){
                    if(ram){
                        if(cpu.direct)if(auto* direct=dynamic_cast<ram_allocation*>(&a)){
                            std::fill_n(direct->words(off,n),host_size(n/4),static_cast<uint32_t>(c.value));return;
                        }
                        std::vector<uint32_t> chunk(16*1024,static_cast<uint32_t>(c.value));
                        for(bytes at=0;at<n;){auto k=std::min<bytes>(chunk.size()*4,n-at);a.write(off+at,chunk.data(),host_size(k));at+=k;}
                    }else dynamic_cast<cuda_allocation&>(a).fill_u32(off,n,static_cast<uint32_t>(c.value));
                });});break;
            case ca::op::exec:case ca::op::sum:{
                router::request req;
                if(c.code==ca::op::exec){
                    auto fused=ca::affine_coefficients(c);req.op=router::operation::affine_u32;
                    req.multiplier=fused.mul;req.addend=fused.add;
                }else req.op=router::operation::sum_u32;
                router::native_result r{};bool first=true;ca::cpu_metrics cpu_report;
                std::vector<fabric::native_binding> bindings;
                rv::visit(get(c.x),c.offset,c.size,c.code==ca::op::exec,[&](const address& h,bytes length){
                    bindings.push_back({h,length,c.code==ca::op::exec});
                });
                const auto dispatched=bindings.size();
                // Owner-only A/B switch; default batches multi-region CUDA ops.
                const auto* serial=std::getenv("ROOTS_FABRIC_SERIAL_SEGMENTS");
                const bool batched=!ram&&dispatched>1&&!(serial&&std::string_view(serial)=="1");
                cuda_allocation::table_execution table{};
                if(batched){
                    memory.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
                        table=cuda_allocation::fused_table(spans,bindings,req);
                    });
                    r=table.result;
                }else for(const auto& binding:bindings){
                memory.with_allocations({binding},[&](const std::vector<fabric::native_span>& spans){
                    const auto& s=spans.front();
                    if(ram){
                        auto begin=clock_type::now();
                        r.scalar+=ca::cpu_span(*s.data,s.offset,s.length,{req.multiplier,req.addend},
                            c.code==ca::op::exec,c.code==ca::op::sum,c,cpu,cpu_report);
                        r.execution_ms+=std::chrono::duration<double,std::milli>(clock_type::now()-begin).count();
                    }else {
                        auto q=dynamic_cast<cuda_allocation&>(*s.data).fused(s.offset,s.length,req);
                        r.scalar+=q.scalar;r.setup_ms+=q.setup_ms;r.execution_ms+=q.execution_ms;r.launches+=q.launches;
                        r.cache_hit=first?q.cache_hit:r.cache_hit&&q.cache_hit;
                    }
                    first=false;
                });}
                if(c.code==ca::op::sum&&r.scalar!=c.value)throw std::runtime_error("sum mismatch");
                metrics<<" route="<<(ram?"ram":"native")<<" instructions="<<ca::instruction_count(c)<<" kernel_launches="<<r.launches
                       <<" segments_dispatched="<<dispatched<<" cache_hit="<<(r.cache_hit?"yes":"no")<<" setup_ms="<<r.setup_ms<<" kernel_ms="<<r.execution_ms;
                metrics<<" dispatch="<<(batched?"address_table":"per_span");
                if(ram)cpu_log(metrics,cpu_report);
                if(batched)metrics<<" descriptor_cache_hit="<<(table.descriptor_hit?"yes":"no")
                                  <<" descriptor_upload_bytes="<<table.descriptor_upload_bytes
                                  <<" grid_blocks="<<table.blocks;
                if(c.code==ca::op::sum)metrics<<" result="<<r.scalar<<" result_bytes=8 scalar_readback_bytes="<<(ram?0:batched?table.scalar_readback_bytes:8*dispatched);
                break;
            }
            case ca::op::reduce_reg:case ca::op::exec_reg:{
                const bool write=c.code==ca::op::exec_reg;
                if(!bank){
                    if(write)throw std::logic_error("missing register bank");
                    bank.emplace(memory.allocate(hw,ca::register_bytes));
                }
                std::vector<fabric::native_binding> data;
                rv::visit(get(c.x),c.offset,c.size,write,[&](const address& h,bytes n){data.push_back({h,n,write});});
                auto all=data;
                const auto slot=(write?c.ra:c.rd)*8;
                all.push_back({fabric::offset(*bank,slot),8,!write});
                cuda_allocation::table_execution result{};ca::cpu_metrics cpu_report;
                memory.with_allocations(all,[&](const std::vector<fabric::native_span>& spans){
                    const auto& scalar=spans.back();
                    if(ram){
                        uint64_t value=0;
                        if(write)scalar.data->read(scalar.offset,&value,8);
                        const auto operand=static_cast<uint32_t>(value);
                        const ca::a::affine f=write?(c.value==1?ca::a::affine{1,operand}:ca::a::affine{operand,0}):ca::a::affine{1,0};
                        for(size_t i=0;i<data.size();++i){
                            const auto& span=spans[i];
                            const auto sum=ca::cpu_span(*span.data,span.offset,span.length,f,write,!write,c,cpu,cpu_report);
                            if(!write)value+=sum;
                        }
                        if(!write)scalar.data->write(scalar.offset,&value,8);
                    }else{
                        router::request req;req.op=write?router::operation::affine_u32:router::operation::sum_u32;
                        std::vector<fabric::native_span> payload(spans.begin(),spans.end()-1);
                        result=cuda_allocation::fused_table(payload,data,req,
                            &dynamic_cast<cuda_allocation&>(*scalar.data),scalar.offset,write?static_cast<unsigned>(c.value):0);
                    }
                });
                metrics<<" dispatch="<<(ram?"ram_register":"device_register")<<" register="<<c.y
                       <<" register_slot="<<(write?c.ra:c.rd)<<" register_op="<<(write?(c.value==1?"add":"mul"):"reduce")
                       <<" kernel_launches="<<result.result.launches<<" segments_dispatched="<<data.size()
                       <<" scalar_readback_bytes="<<result.scalar_readback_bytes<<" descriptor_upload_bytes="<<result.descriptor_upload_bytes
                       <<" kernel_ms="<<result.result.execution_ms;
                if(ram)cpu_log(metrics,cpu_report);
                break;
            }
            case ca::op::reg_add:{
                if(!bank)throw std::logic_error("missing register bank");
                double ms=0;
                memory.with_allocation(*bank,ca::register_bytes,[&](allocation& a,bytes off,bytes){
                    if(ram){
                        uint64_t lhs=0,rhs=0;
                        a.read(off+c.ra*8,&lhs,8);a.read(off+c.rb*8,&rhs,8);
                        auto value=lhs+rhs;a.write(off+c.rd*8,&value,8);
                    }else ms=dynamic_cast<cuda_allocation&>(a).add_register(off+c.rd*8,off+c.ra*8,off+c.rb*8);
                });
                metrics<<" dispatch="<<(ram?"ram_register":"device_register")<<" register_op=reg.add register_slot="<<c.rd
                       <<" kernel_launches="<<(ram?0:1)<<" scalar_readback_bytes=0 kernel_ms="<<ms;
                break;
            }
            case ca::op::return_reg:case ca::op::check_reg:{
                if(!bank)throw std::logic_error("missing register bank");
                const bool cached=(cached_scalar_mask&(uint64_t(1)<<c.ra))!=0;
                uint64_t value=0;
                if(cached)value=cached_scalars[c.ra];else memory.download(fabric::offset(*bank,c.ra*8),&value,8);
                if(c.code==ca::op::check_reg&&value!=c.value)throw std::runtime_error("register mismatch");
                if(returns&&c.code==ca::op::return_reg)returns->push_back(value);
                metrics<<" register="<<c.x<<" result="<<value<<" result_bytes=8 scalar_readback_bytes="<<((ram||cached)?0:8)
                       <<" scalar_cache_hit="<<(cached?"yes":"no")<<" validated=yes";break;
            }
            case ca::op::gemm:{
                cuda_allocation::matrix_execution r;
                memory.with_allocations({{rv::contiguous(get(c.x)),c.shape.a_bytes(),false},{rv::contiguous(get(c.y)),c.shape.b_bytes(),false},{rv::contiguous(get(c.z)),c.shape.c_bytes(),true}},
                    [&](const std::vector<fabric::native_span>& s){
                        r=cuda_allocation::gemm(dynamic_cast<cuda_allocation&>(*s[0].data),s[0].offset,
                            dynamic_cast<cuda_allocation&>(*s[1].data),s[1].offset,
                            dynamic_cast<cuda_allocation&>(*s[2].data),s[2].offset,c.shape,c.route);
                    });
                if(c.route==assembly::matrix_route::tensor&&!r.tensor)throw std::runtime_error("tensor route required");
                metrics<<" route="<<(r.tensor?"tensor":"scalar")<<" cache_hit="<<(r.cache_hit?"yes":"no")
                       <<" kernel_launches=1 setup_ms="<<r.setup_ms<<" kernel_ms="<<r.kernel_ms<<" tensor_jit_error="<<r.tensor_jit_error;
                break;
            }
            case ca::op::check:{
                std::vector<uint32_t> scratch(256*1024);
                bytes checked=0;
                rv::visit(get(c.x),c.offset,c.size,false,[&](const address& h,bytes length){
                for(bytes at=0;at<length;){
                    auto n=std::min<bytes>(scratch.size()*sizeof(uint32_t),length-at);
                    memory.download(fabric::offset(h,at),scratch.data(),host_size(n));
                    for(size_t i=0;i<n/4;++i)if(scratch[i]!=c.value)throw std::runtime_error("word mismatch at "+std::to_string((checked+at)/4+i));
                    at+=n;
                }
                checked+=length;});
                metrics<<" validated=yes readback_bytes="<<c.size;break;
            }
            case ca::op::publish:{
                auto i=objects.find(c.x);
                if(i==objects.end())throw std::runtime_error("publication missing");
                auto generation=new_generation();
                auto [dst,inserted]=registry.try_emplace(c.y,publication{{},generation,generation,0,c.size,0});
                if(!inserted)throw std::runtime_error("publication exists");
                using std::swap;swap(dst->second.data,i->second);objects.erase(i);
                metrics<<" published="<<c.y<<" generation="<<generation<<" retained_bytes="<<c.size;break;
            }
            case ca::op::acquire:{
                const auto& item=registry.at(c.y);
                if(item.data.length!=c.size||item.data.segment!=c.segment||item.generation!=c.generation||!borrowed.emplace(c.x,rv::borrow(item.data)).second)throw std::runtime_error("acquire mismatch");
                metrics<<" acquired="<<c.y<<" generation="<<item.generation<<" borrowed_bytes="<<c.size;break;
            }
            case ca::op::acquire_write:{
                const auto& item=registry.at(c.y);
                if(item.data.length!=c.size||item.data.segment!=c.segment||item.generation!=c.generation)throw std::runtime_error("stale write lease");
                rv::copy_stats copy{};
                auto [i,inserted]=objects.try_emplace(c.x);
                if(!inserted)throw std::runtime_error("duplicate write lease");
                i->second=rv::working(memory,hw,item.data,c.offset,c.write_length?c.write_length:c.size,copy);
                if(copy.copied!=c.copy_bytes)throw std::logic_error("copy budget mismatch");
                metrics<<" write_lease="<<c.y<<" generation="<<item.generation
                       <<" copy_bytes="<<copy.copied<<" provider_copy=yes staged_bytes="<<copy.staged
                       <<" copy_ms="<<copy.ms<<" copied_segments="<<copy.segments
                       <<" reused_segments="<<item.data.parts.size()-copy.segments;
                break;
            }
            case ca::op::commit:{
                auto& item=registry.at(c.y);
                auto i=objects.find(c.x);
                if(i==objects.end()||objects.size()!=1||!borrowed.empty()||item.generation!=c.generation||
                   item.data.length!=c.size)throw std::runtime_error("stale or nonquiescent commit");
                auto next=new_generation();
                // All kernels have retired. Swap the prepared mapping,
                // then reclaim only the old pieces that were replaced.
                rv::replace(item.data,i->second);
                using std::swap;swap(item.generation,next);
                rv::release(memory,i->second);objects.erase(i);
                // Conservative write hint from the successful lease; not a byte-difference claim.
                for(auto j=p.commands.rbegin();j!=p.commands.rend();++j)if(j->code==ca::op::acquire_write&&j->x==c.x&&j->y==c.y&&j->generation==c.generation){
                    item.hot_offset=j->offset;item.hot_length=j->write_length?j->write_length:j->size;break;
                }
                ++item.commits;
                metrics<<" committed="<<c.y<<" generation="<<item.generation<<" replaced_bytes="<<c.copy_bytes;
                break;
            }
            case ca::op::release:{
                if(borrowed.erase(c.x)!=1)throw std::runtime_error("unknown borrow");
                metrics<<" borrow_released=yes";break;
            }
            case ca::op::destroy:{
                auto i=registry.find(c.x);
                if(i==registry.end()||i->second.generation!=c.generation||!borrowed.empty()||!objects.empty())throw std::runtime_error("destroy requires quiescent publication");
                auto n=i->second.data.length;rv::release(memory,i->second.data);registry.erase(i);
                metrics<<" destroyed=yes logical_released="<<n;break;
            }
            case ca::op::free:{
                if(c.parameter){if(active_parameters.erase(c.x)!=1)throw std::logic_error("inactive parameter");metrics<<" parameter=retained";break;}
                auto& v=objects.at(c.x);bytes released=0;for(const auto& p:v.parts)if(p.owned)released+=p.length;
                rv::release(memory,v);objects.erase(c.x);
                metrics<<" logical_released="<<released;break;
            }
            }
            log<<"line="<<c.line<<" object="<<c.x<<metrics.str()
                     <<" offset_bytes="<<c.offset<<" range_bytes="<<c.size<<" elapsed_ms="<<std::chrono::duration<double,std::milli>(clock_type::now()-start).count()
                     <<" allocated_bytes="<<memory.stats(hw).allocated<<'\n';
        }catch(const std::exception& e){throw std::runtime_error("line "+std::to_string(c.line)+": "+e.what());}
    }
    if(bank){if(!persistent_bank)memory.release(*bank);bank.reset();}
    if(!objects.empty()||!borrowed.empty()||!active_parameters.empty()||memory.stats(hw).allocated!=retained(registry)+parameter_bytes+(persistent_bank?ca::register_bytes:0))throw std::runtime_error("allocation leak");
    log<<"validated=yes allocated_bytes=0 retained_bytes="<<retained(registry)+parameter_bytes;
    if(persistent_bank)log<<" persistent_register_bytes="<<ca::register_bytes;
    log<<'\n';
}
#ifndef ROOTS_EMBEDDED_PLAN
static int serve(const std::string& path,uint64_t budget,bool ram){
    #ifndef _WIN32
    job::endpoint ep(path);job::private_directory(path);
    #endif
    fabric memory;add_backend(memory,ram,budget);
    const std::string hw=ram?"ram":"cuda0";
    #ifdef _WIN32
    job::listener listener(path);
    const auto owner_pid=GetCurrentProcessId();
    #else
    job::fd listener(socket(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0));
    // Never unlink an existing socket; use a new owner-only directory.
    mode_t old=umask(0077);
    auto bound=bind(listener.value,reinterpret_cast<const sockaddr*>(&ep.addr),ep.length);
    int bind_error=errno;umask(old);errno=bind_error;
    job::check(bound==0,"bind owner socket");
    struct remove_socket {const std::string& path;~remove_socket(){unlink(path.c_str());}} cleanup{path};
    job::check(listen(listener.value,8)==0,"listen");
    const auto owner_pid=getpid();
    #endif
    publications registry;
    uint64_t job_id=0;
    std::cout<<"ready=yes backend="<<hw<<" pid="<<owner_pid<<std::endl;
    for(;;){
        #ifdef _WIN32
        job::accept(listener.pipe.value);
        struct disconnect {HANDLE value;~disconnect(){DisconnectNamedPipe(value);}} peer{listener.pipe.value};
        #else
        int client=accept4(listener.value,nullptr,nullptr,SOCK_CLOEXEC);
        if(client<0&&errno==EINTR)continue;
        job::fd peer(client);
        if(!job::same_user(peer.value))continue;
        #endif
        try{
            job::timeout(peer.value,5);
            auto packet=job::receive(peer.value);
            if(packet.starts_with(roots::memory::memory_watch::magic)){
                const auto* enabled=std::getenv("ROOTS_FABRIC_WATCH");
                if(!enabled||std::string_view(enabled)!="1")job::send(peer.value,"ERR WATCH disabled");
                else roots::memory::memory_watch::serve(peer.value,packet,memory,registry);
                #ifdef _WIN32
                if(job::receive(peer.value,2000)!="ACK")throw std::runtime_error("watch reply not acknowledged");
                #endif
                continue;
            }
            if(!packet.starts_with(job::magic))throw std::invalid_argument("invalid RFJ1 header");
            std::string reply;auto id=++job_id;
            try{
                ca::catalog catalog;
                for(const auto& e:registry)catalog.emplace(e.first,ca::publication_info{e.second.data.length,e.second.generation,e.second.data.segment});
                auto p=ca::compile(std::string_view(packet).substr(job::magic.size()),budget,&catalog);
                admit(p,ram,true);
                auto g=ca::graph(p);std::ostringstream log;
                execute(memory,p,ram,log,registry);
                reply="OK job="+std::to_string(id)+" backend="+hw+" owner_pid="+std::to_string(owner_pid)+
                      " waves="+std::to_string(g.waves)+" max_width="+std::to_string(g.max_width)+" allocated_bytes=0 validated=yes retained_bytes="+std::to_string(retained(registry))+"\n";
                const auto& last=p.commands.back();
                if(last.code==ca::op::publish||last.code==ca::op::commit){
                    reply.pop_back();reply+=" generation="+registry.at(last.y).generation+"\n";
                }
                auto detail=log.str();
                if(detail.size()<=job::packet_limit-reply.size())reply+=detail;
                else reply+="detail_omitted=yes\n";
            }catch(const std::exception& e){
                reply="ERR job="+std::to_string(id)+" "+std::string(e.what()).substr(0,1024)+
                      " allocated_bytes="+std::to_string(memory.stats(hw).allocated>=retained(registry)?memory.stats(hw).allocated-retained(registry):memory.stats(hw).allocated)+" retained_bytes="+std::to_string(retained(registry));
            }
            // Fail closed instead of serving a new job with leaked backing.
            if(memory.stats(hw).allocated!=retained(registry))throw std::runtime_error("owner allocation leak");
            job::send(peer.value,reply);
            #ifdef _WIN32
            if(job::receive(peer.value,2000)!="ACK")throw std::runtime_error("job reply not acknowledged");
            #endif
        }catch(const std::exception& e){
            std::cerr<<"job connection: "<<e.what()<<'\n';
            if(memory.stats(hw).allocated!=retained(registry))throw;
        }
    }
}
#endif
#ifdef ROOTS_EMBEDDED_PLAN
#include "rfc-embedded-plan.h"
#ifdef ROOTS_RFC_LIBRARY
#include "rfc-library-impl.h"
#else
int main(int argc,char** argv){
    try{
        if(argc>2||(argc==2&&std::string_view(argv[1])!="--info"))throw std::invalid_argument("usage: program [--info]");
        auto p=roots_embedded_plan();
        std::cout<<"format=RFA-AOT1 commands="<<p.commands.size()<<" expanded_instructions="<<p.expanded<<" peak_bytes="<<p.peak_bytes<<" backend="<<(roots_embedded_ram?"ram":"cuda0")
                 <<" optimization="<<roots_embedded_opt<<" fused_commands="<<roots_embedded_fused
                 <<" stored_instructions="<<roots_embedded_stored<<" dependency_waves="<<roots_embedded_waves
                 <<" source_commands="<<roots_embedded_source_commands<<" graph_commands_removed="<<roots_embedded_graph_removed
                 <<" graph_stages_removed="<<roots_embedded_stages_removed<<" parameters="<<roots_embedded_parameters
                 <<" dead_commands_removed="<<roots_embedded_dead_removed<<" cpu_native_kernels="<<roots_embedded_cpu_kernels
                 <<" affine_reduce_pairs="<<roots_embedded_reduce_pairs
#ifdef ROOTS_EMBEDDED_CUBIN
                 <<" gpu_architectures="<<roots::rfc_images::architectures<<" gpu_images="<<roots::rfc_images::count
                 <<" gpu_image_bytes="<<roots::rfc_images::total_bytes()<<" specialized_kernels="<<roots::rfc_images::specialization_count<<" portable="<<ROOTS_CUBIN_PORTABLE
#else
                 <<" gpu_architectures=ptx gpu_images=0"
#endif
                 <<'\n';
        if(argc==2)return 0;
        if(roots_embedded_parameters)throw std::invalid_argument("program declares resident parameters; build a library");
        admit(p,roots_embedded_ram,false);
        fabric memory;add_backend(memory,roots_embedded_ram,roots_embedded_budget);
        publications registry;execute(memory,p,roots_embedded_ram,std::cout,registry);
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
#endif // ROOTS_RFC_LIBRARY
#else
int main(int argc,char** argv){
    try{
        if(argc>1&&std::string_view(argv[1])=="--serve"){
            if(argc<4||argc>5||(argc==5&&std::string_view(argv[4])!="--ram"))throw std::invalid_argument("usage: fabric-run --serve SOCKET BUDGET_MIB [--ram]");
            auto cap=ca::number(argv[3],4096);if(!cap)throw std::invalid_argument("zero budget");
            return serve(argv[2],cap*ca::mib,argc==5);
        }
        const auto mode=argc>1?std::string_view(argv[1]):std::string_view{};
        bool validate=mode=="--validate"||mode=="--graph",ram=mode=="--ram";
        int at=validate||ram?2:1;
        if(argc<at+1||argc>at+2)throw std::invalid_argument("usage: fabric-run [--validate|--graph|--ram] FILE [BUDGET_MIB]");
        auto budget=argc==at+2?ca::number(argv[at+1],4096):1024;
        auto p=ca::compile(source(argv[at]),budget*ca::mib);
        std::cout<<"commands="<<p.commands.size()<<" expanded_instructions="<<p.expanded<<" peak_bytes="<<p.peak_bytes<<'\n';
        auto g=ca::graph(p);
        std::cout<<"dependency_waves="<<g.waves<<" max_width="<<g.max_width<<'\n';
        if(!validate){admit(p,ram,false);fabric memory;add_backend(memory,ram,budget*ca::mib);publications registry;execute(memory,p,ram,std::cout,registry);}
        else{
            if(mode=="--graph")for(size_t i=0;i<g.wave.size();++i)std::cout<<"line="<<p.commands[i].line<<" wave="<<g.wave[i]<<" batch="<<p.commands[i].batch<<" graph="<<p.commands[i].chain<<" stage="<<p.commands[i].stage<<'\n';
            std::cout<<"validated=source-only\n";
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

#endif // ROOTS_EMBEDDED_PLAN

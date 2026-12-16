// Included after the executor and its shared graph preparation helpers.
// Only a single graph over context-owned parameters and its terminal scalar
// observations is eligible. No dynamic allocation, publication or pointer
// caching. General programs continue to use the existing interpreter.
#pragma once
#include <bit>
struct rfc_prepared_plan {
    struct cpu_step {
        const ca::command* command=nullptr;
        size_t first=0,count=0,slot=0;
        ca::a::affine affine{};
        bool fused=false;
    };
    bool ram=false;
    size_t begin=0,end=0;
    uint64_t readback_mask=0,observed_mask=0,retained_bytes=0;
    size_t return_count=0;
    ca::cpu_policy cpu{};
    graph_packet graph;
    cuda_allocation::graph_prevalidation gpu_validation;
    std::vector<cpu_step> cpu_steps;
    std::vector<const ca::command*> observations;
    std::vector<fabric::native_span> scratch;

    static std::optional<rfc_prepared_plan> build(fabric& memory,const ca::plan& p,
            const parameter_map& parameters,const address* bank,bool ram,bool replay){
        if(ca::env_one("ROOTS_RFC_DISABLE_PREPARED_PLAN")||!bank||
           (!ram&&ca::env_one("ROOTS_FABRIC_SERIAL_SEGMENTS")))return std::nullopt;
        rfc_prepared_plan out;out.ram=ram;
        if(ram)out.cpu=ca::cpu_policy::read();
        std::unordered_map<std::string,bool> active;
        size_t i=0;
        for(;i<p.commands.size();++i){
            const auto& c=p.commands[i];
            if(c.code!=ca::op::alloc||!c.parameter)break;
            const auto& v=parameters.at(c.x);
            if(v.length!=c.size||v.segment!=c.segment||!active.emplace(c.x,true).second)
                throw std::logic_error("prepared parameter mismatch");
            out.retained_bytes+=c.size;
        }
        if(active.empty()||active.size()!=parameters.size()||i==p.commands.size()||!p.commands[i].chain)
            return std::nullopt;
        out.begin=i;
        const auto chain=p.commands[i].chain;
        uint64_t defined=0;
        for(;i<p.commands.size()&&p.commands[i].chain==chain;++i){
            const auto& c=p.commands[i];
            if(c.code==ca::op::reg_add){
                if(!(defined&(uint64_t(1)<<c.ra))||!(defined&(uint64_t(1)<<c.rb)))return std::nullopt;
                defined|=uint64_t(1)<<c.rd;
                continue;
            }
            if(!active.contains(c.x))return std::nullopt;
            switch(c.code){
            case ca::op::exec:case ca::op::fill:break;
            case ca::op::reduce_reg:defined|=uint64_t(1)<<c.rd;break;
            case ca::op::exec_reg:if(!(defined&(uint64_t(1)<<c.ra)))return std::nullopt;break;
            default:return std::nullopt;
            }
        }
        out.end=i;
        for(;i<p.commands.size();++i){
            const auto& c=p.commands[i];
            if(c.code==ca::op::free&&c.parameter){
                if(active.erase(c.x)!=1)throw std::logic_error("prepared free mismatch");
            }else if(c.code==ca::op::return_reg||c.code==ca::op::check_reg){
                const auto bit=uint64_t(1)<<c.ra;
                if(!(defined&bit))return std::nullopt;
                out.observed_mask|=bit;
                out.observations.push_back(&c);
                if(c.code==ca::op::return_reg)++out.return_count;
            }else return std::nullopt;
        }
        if(!active.empty()||out.observations.empty())return std::nullopt;
        auto get=[&](const std::string& n)->const rv::view&{return parameters.at(n);};
        const bool fusion=!ca::env_one("ROOTS_RFC_DISABLE_AFFINE_REDUCE");
        if(!ram){
            out.graph=prepare_graph(p,out.begin,get,[&](const std::string& n){return parameters.contains(n);},replay,fusion);
            if(out.graph.end!=out.end||!out.graph.uses_bank||
               (out.observed_mask&~out.graph.defined_mask))throw std::logic_error("prepared graph mismatch");
            if(!ca::env_one("ROOTS_RFC_DISABLE_ASYNC_READBACK"))out.readback_mask=out.observed_mask;
        }else{
            for(size_t at=out.begin;at<out.end;++at){
                const auto& c=p.commands[at];cpu_step step;
                step.command=&c;step.first=out.graph.bindings.size();step.slot=c.rd;
                if(c.code==ca::op::exec)step.affine=ca::affine_coefficients(c);
                if(c.code!=ca::op::reg_add){
                    rv::visit(get(c.x),c.offset,c.size,c.code!=ca::op::reduce_reg,[&](const address& h,bytes n){
                        out.graph.bindings.push_back({h,n,c.code!=ca::op::reduce_reg});
                    });
                    step.count=out.graph.bindings.size()-step.first;
                    if(c.descriptor_count&&step.count!=c.descriptor_count)
                        throw std::logic_error("prepared CPU descriptor mismatch");
                }
                if(fusion&&c.aot_reduce_pair&&((out.cpu.avx2&&c.cpu_fused)||!out.cpu.scalar||!c.cpu_affine)){
                    const auto& reduction=p.commands.at(at+1);
                    if(reduction.code!=ca::op::reduce_reg||at+1>=out.end)throw std::logic_error("prepared pair mismatch");
                    step.fused=true;step.slot=reduction.rd;++at;++out.graph.fused_reductions;
                }
                out.cpu_steps.push_back(step);
            }
        }
        out.graph.bindings.push_back({*bank,ca::register_bytes,true});
        out.scratch.reserve(out.graph.bindings.size());
        memory.with_allocations(out.graph.bindings,out.scratch,[&](const auto& spans){
            if(spans.back().length!=ca::register_bytes)throw std::logic_error("prepared bank mismatch");
            if(ram)for(const auto& span:spans){
                if(!dynamic_cast<ram_allocation*>(span.data)||span.offset%4||span.length%4)
                    throw std::logic_error("prepared RAM span mismatch");
            }
        });
        return out;
    }
    void run(fabric& memory,std::ostream& log,std::vector<uint64_t>& returns){
        std::array<uint64_t,64> registers{};
        ca::cpu_metrics cpu_report;
        cuda_allocation::graph_execution gpu;
        const auto start=clock_type::now();
        memory.with_allocations(graph.bindings,scratch,[&](const auto& spans){
            const auto& bank=spans.back();
            if(ram){
                for(const auto& step:cpu_steps){
                    const auto& c=*step.command;
                    if(c.code==ca::op::reg_add){registers[c.rd]=registers[c.ra]+registers[c.rb];continue;}
                    const bool write=c.code!=ca::op::reduce_reg;
                    const bool reduce=c.code==ca::op::reduce_reg||step.fused;
                    auto f=step.affine;
                    if(c.code==ca::op::exec_reg){
                        const auto v=static_cast<uint32_t>(registers[c.ra]);
                        f=c.value==1?ca::a::affine{1,v}:ca::a::affine{v,0};
                    }else if(c.code==ca::op::fill)f={0,static_cast<uint32_t>(c.value)};
                    uint64_t sum=0;
                    for(size_t i=step.first;i<step.first+step.count;++i){
                        const auto& s=spans[i];
                        sum+=ca::cpu_span(*s.data,s.offset,s.length,f,write,reduce,c,cpu,cpu_report);
                    }
                    if(reduce)registers[step.slot]=sum;
                }
                // Preserve the private bank's register contents without
                // repeated lock acquisitions or temporary payload copies.
                bank.data->write(bank.offset,registers.data(),ca::register_bytes);
            }else{
                gpu=cuda_allocation::execute_graph(spans,graph.bindings,graph.stages,true,graph.stable,readback_mask,&gpu_validation);
                registers=gpu.scalar_values;
                // Legacy comparison: individual synchronous DtoH reads.
                // Duplicate scalar observations share the local snapshot.
                for(size_t i=0;i<64;++i)if((observed_mask&(uint64_t(1)<<i))&&!(gpu.readback_mask&(uint64_t(1)<<i)))
                    bank.data->read(bank.offset+i*8,&registers[i],8);
            }
        });
        // Do not publish output until every source assertion succeeds.
        for(auto* c:observations)if(c->code==ca::op::check_reg&&registers[c->ra]!=c->value)
            throw std::runtime_error("prepared register mismatch at line "+std::to_string(c->line));
        for(auto* c:observations)if(c->code==ca::op::return_reg)returns.push_back(registers[c->ra]);
        log<<"prepared_plan=yes route="<<(ram?"ram":"cuda")<<" affine_reduce_fused="<<graph.fused_reductions
           <<" prepared_bindings="<<graph.bindings.size()<<" commands="<<end-begin;
        if(ram){
            log<<" cpu_direct_bytes="<<cpu_report.direct_bytes<<" cpu_staged_bytes="<<cpu_report.staged_bytes;
            if(cpu_report.native)log<<" cpu_lowering=x64_aot cpu_isa="<<(cpu_report.avx2?"avx2":"scalar");
        }else{
            log<<" stages="<<graph.stages.size()<<" descriptors="<<graph.descriptors
               <<" kernel_launches="<<gpu.launches<<" completion_waits="<<gpu.completion_waits
               <<" descriptor_upload_bytes="<<gpu.descriptor_upload_bytes
               <<" host_validation_hit="<<(gpu.host_validation_hit?"yes":"no")
               <<" descriptor_cache_hit="<<(gpu.descriptor_hit?"yes":"no")
               <<" graph_replay="<<(gpu.replayed?"yes":"no")<<" graph_captured="<<(gpu.captured?"yes":"no")
               <<" graph_launches="<<gpu.graph_launches<<" async_scalar_readback="<<(gpu.readback_mask?"yes":"no")
               <<" async_scalar_readback_bytes="<<gpu.scalar_readback_bytes
               <<" scalar_readback_bytes="<<8*std::popcount(observed_mask)
               <<" sync_scalar_reads="<<std::popcount(observed_mask&~gpu.readback_mask)
               <<" setup_ms="<<gpu.setup_ms<<" enqueue_ms="<<gpu.enqueue_ms<<" wait_ms="<<gpu.wait_ms;
        }
        log<<" elapsed_ms="<<std::chrono::duration<double,std::milli>(clock_type::now()-start).count()<<'\n';
        for(auto* c:observations)log<<"line="<<c->line<<" register="<<c->x<<" result="<<registers[c->ra]
            <<" validated=yes\n";
        log<<"validated=yes allocated_bytes=0 retained_bytes="<<retained_bytes<<" persistent_register_bytes=512\n";
    }
};

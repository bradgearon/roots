#include "roots/mixed.hpp"
namespace roots::runtime::mixed {
inline void disjoint(range a,range b){if(c::overlaps(a,b))throw std::invalid_argument("mixed output aliases input");}
inline void extent(range r,uint64_t n,uint64_t align){r.validate(align);if(r.bytes!=n)throw std::invalid_argument("mixed range extent");}
inline void packed_extent(range r,roots::rct::Desc d){
    if(d.offset||!d.count||d.count>roots::rct::block_size||d.bits<2||d.bits>8||d.exponent< -512||d.exponent>512)
        throw std::invalid_argument("mixed RCT descriptor");
    extent(r,uint64_t(d.bits)*((d.count+63u)/64u)*8,8);
}
std::vector<operand> accesses(const Operation& operation){
        if(const auto* selected=std::get_if<Read>(&operation)){
            const auto& op=*selected;
            op.destination.validate(1);
            if(op.offset>UINT64_MAX-op.destination.bytes)throw std::invalid_argument("mixed read extent");
            return {{op.destination,access::write}};
        }else if(const auto* selected=std::get_if<PeerRead>(&operation)){
            const auto& op=*selected;
            op.destination.validate(1);return {{op.destination,access::write}};
        }else if(const auto* selected=std::get_if<Move>(&operation)){
            const auto& op=*selected;
            op.source.validate(1);extent(op.destination,op.source.bytes,1);
            return {{op.source,access::read},{op.destination,access::write}};
        }else if(const auto* selected=std::get_if<Unpack>(&operation)){
            const auto& op=*selected;
            namespace rcp=roots::memory::compression;
            auto pages=rcp::page_count(op.words);
            if(op.words>(1u<<20))throw std::length_error("mixed RCP reference limit");
            extent(op.descriptors,uint64_t(pages)*8,4);extent(op.offsets,uint64_t(pages+1)*4,4);
            extent(op.destination,uint64_t(rcp::output_words(op.words,op.instruction))*4,4);
            disjoint(op.destination,op.descriptors);disjoint(op.destination,op.offsets);
            std::vector<operand> out{{op.descriptors,access::read},{op.offsets,access::read},{op.destination,access::write}};
            if(op.payload){op.payload->validate(4);if(op.payload->bytes>uint64_t(op.words)*4)throw std::length_error("mixed RCP payload");
                disjoint(op.destination,*op.payload);out.push_back({*op.payload,access::read});}
            return out;
        }else if(const auto* selected=std::get_if<Dot>(&operation)){
            const auto& op=*selected;
            packed_extent(op.weights,op.weight_desc);packed_extent(op.activations,op.activation_desc);
            if(op.weight_desc.count!=op.activation_desc.count||op.instruction.prefix<2||op.instruction.prefix>op.weight_desc.bits)
                throw std::invalid_argument("mixed RCT geometry");
            extent(op.destination,16,8);disjoint(op.destination,op.weights);disjoint(op.destination,op.activations);
            return {{op.weights,access::read},{op.activations,access::read},{op.destination,access::write}};
        }else{
            const auto& op=std::get<Tensor>(operation);
            (void)isa::compile(op.program,op.fuse);
            std::vector<operand> out;
            for(auto instruction:op.program.code)for(auto item:isa::accesses(op.program,instruction)){
                auto i=std::find_if(out.begin(),out.end(),[&](auto a){return a.address.object==item.address.object&&a.address.offset==item.address.offset&&a.address.bytes==item.address.bytes;});
                if(i==out.end())out.push_back(item);else if(i->mode!=item.mode)i->mode=access::read_write;
            }
            // Existing tensor binding validation also requires unused registers.
            for(auto v:op.program.registers)if(std::none_of(out.begin(),out.end(),[&](auto a){return a.address.object==v.address.object&&a.address.offset==v.address.offset&&a.address.bytes==v.address.bytes;}))
                out.push_back({v.address,access::read});
            return out;
        }

}
Plan compile(const Program& program){
    if(program.empty()||program.size()>1024)throw std::length_error("mixed program node limit");
    Plan p;std::map<uint64_t,std::vector<size_t>> history;
    size_t total_ranges=0;uint64_t work=0;
    for(size_t i=0;i<program.size();++i){
        isa::graph_node node;node.instructions={i,1};node.ranges=accesses(program[i]);
        if(auto t=std::get_if<Tensor>(&program[i])){
            auto amount=isa::validate(t->program);
            if(amount>UINT64_MAX-work)throw std::overflow_error("mixed work overflow");
            work+=amount;
        }
        total_ranges+=node.ranges.size();if(total_ranges>16384)throw std::length_error("mixed range limit");
        isa::append_dependency_node(p.dependencies,history,std::move(node));
    }
    p.dependencies.work=work;return p;
}
bool MappedRamProvider::supports(const Tensor&,const std::vector<Binding>& b)const{
        return std::all_of(b.begin(),b.end(),[](auto& x){return x.base.space==mem::address_space::system_memory;});
    }
void MappedRamProvider::execute(mem::fabric& f,const Tensor& t,const std::vector<Binding>& b){
        std::vector<mem::fabric::native_binding> req;
        for(auto x:b)req.push_back({x.base,x.extent,x.writable});
        f.with_allocations(req,[&](const std::vector<mem::fabric::native_span>& spans){
            std::vector<isa::host_binding> host;
            for(size_t i=0;i<b.size();++i){
                auto* ptr=spans[i].data->direct_host_destination(spans[i].offset,spans[i].length);
                if(!ptr)throw std::runtime_error("missing mapped RAM");
                host.push_back({b[i].object,static_cast<unsigned char*>(ptr),b[i].extent,b[i].writable});
            }
            struct Finish {
                const std::vector<Binding>& b;
                const std::vector<mem::fabric::native_span>& spans;
                ~Finish(){for(size_t i=0;i<b.size();++i)if(b[i].writable)spans[i].data->finish_mapped_write();}
            } finish{b,spans};
            isa::execute_reference(t.program,host,t.fuse);
        });
    }
const Binding& binding(const std::vector<Binding>& b,uint64_t id){
    auto i=std::find_if(b.begin(),b.end(),[&](auto& x){return x.object==id;});
    if(i==b.end())throw std::invalid_argument("missing mixed binding");return *i;
}
mem::address locate(const std::vector<Binding>& b,range r){
    const auto& x=binding(b,r.object);mem::check_range(x.extent,r.offset,r.bytes);
    return mem::fabric::offset(x.base,r.offset);
}
bool same_registration(const mem::address& a,const mem::address& b){
    return a.hardware_id==b.hardware_id&&a.space==b.space&&a.registration_id==b.registration_id&&a.generation==b.generation;
}
std::vector<Binding> tensor_bindings(const Tensor& t,const std::vector<Binding>& all){
    std::vector<Binding> out;
    for(auto v:t.program.registers)if(std::none_of(out.begin(),out.end(),[&](auto& x){return x.object==v.address.object;}))
        out.push_back(binding(all,v.address.object));
    return out;
}
template<class T> inline std::vector<T> read_ram(mem::fabric& f,const std::vector<Binding>& b,range r){
    auto a=locate(b,r);if(a.space!=mem::address_space::system_memory)throw std::invalid_argument("compressed reference requires RAM");
    std::vector<T> out(mem::host_size(r.bytes/sizeof(T)));f.download(a,out.data(),mem::host_size(r.bytes));return out;
}
// Execute synchronously inside one existing exclusive owner job. Caller
// retains registrations/readers; no retry, no publication on failure.
// Ready waves are ordered serially until event-backed leases are integrated.
Stats execute(mem::fabric& f,const Program& program,const std::vector<Binding>& bindings,
        const std::vector<std::shared_ptr<mem::rootsmap_reader>>& readers,TensorProvider* provider,
        const std::vector<PeerSource>& peers){
    auto plan=compile(program);
    if(bindings.empty()||bindings.size()>16384)throw std::length_error("mixed binding limit");
    for(size_t i=0;i<bindings.size();++i){
        auto& b=bindings[i];if(!b.object||!b.extent||b.extent>UINT64_MAX-b.base.offset||f.remaining(b.base)<b.extent)
            throw std::invalid_argument("invalid mixed binding");
        for(size_t k=0;k<i;++k){
            const auto& a=bindings[k];
            if(a.object==b.object||(same_registration(a.base,b.base)&&c::overlaps({1,a.base.offset,a.extent},{1,b.base.offset,b.extent})))
                throw std::invalid_argument("aliased mixed bindings");
        }
    }
    std::vector<mem::fabric::native_binding> preflight;
    std::set<size_t> used_peers;
    for(size_t i=0;i<program.size();++i){
        auto& op=program[i];
        for(auto a:plan.dependencies.nodes[i].ranges){
            auto dst=locate(bindings,a.address);bool write=a.mode!=access::read;
            if(write&&!binding(bindings,a.address.object).writable)throw std::invalid_argument("read-only mixed destination");
            preflight.push_back({dst,a.address.bytes,write});
            if(a.mode==access::read_write)preflight.push_back({dst,a.address.bytes,false});
            if((std::holds_alternative<Unpack>(op)||std::holds_alternative<Dot>(op)||std::holds_alternative<Read>(op))&&dst.space!=mem::address_space::system_memory)
                throw std::invalid_argument("reference ingress/compression requires RAM; add explicit Move");
        }
        if(auto r=std::get_if<Read>(&op)){
            if(r->reader>=readers.size()||!readers[r->reader])throw std::invalid_argument("missing RootsMap reader");
            mem::check_range(readers[r->reader]->size(),r->offset,r->destination.bytes);
        }
        if(auto r=std::get_if<PeerRead>(&op)){
            if(r->peer>=peers.size()||!used_peers.insert(r->peer).second)throw std::invalid_argument("missing or repeated peer lease");
            const auto& source=peers[r->peer];
            if(!source.lease||!source.exchange||source.bytes!=r->destination.bytes||!source.chunk||source.chunk>mem::rpc::max_chunk||!source.width||source.width>mem::rpc::max_window)
                throw std::invalid_argument("invalid peer source");
            if(locate(bindings,r->destination).space!=mem::address_space::system_memory)throw std::invalid_argument("peer ingress requires explicit RAM destination");
        }
        if(auto t=std::get_if<Tensor>(&op)){
            if(!provider||!provider->supports(*t,tensor_bindings(*t,bindings)))throw std::invalid_argument("no qualified tensor provider");
        }
    }
    f.with_allocations(preflight,[](const std::vector<mem::fabric::native_span>&){});
    // Reuse one bounded staging pipeline across all reads in this submission.
    // The reader and its persistent shard workers remain owned by the caller.
    std::unique_ptr<mem::rootsmap_pipeline> pipeline;
    Stats stats;
    for(auto& wave:plan.dependencies.waves)for(auto index:wave){
        const auto& operation=program[index];
            if(const auto* selected=std::get_if<Read>(&operation)){
                const auto& op=*selected;
                auto dst=locate(bindings,op.destination);
                if(!pipeline)pipeline=std::make_unique<mem::rootsmap_pipeline>(8*mem::striped::mib,true);
                pipeline->read(*readers[op.reader],op.offset,op.destination.bytes,[&](mem::bytes offset,const void* data,size_t n){
                    f.upload(mem::fabric::offset(dst,offset),data,n);
                });stats.read_bytes+=op.destination.bytes;
            }else if(const auto* selected=std::get_if<PeerRead>(&operation)){
                const auto& op=*selected;
                const auto& source=peers[op.peer];
                mem::rpc::read_windowed_into(f,locate(bindings,op.destination),source.bytes,source.lease,source.exchange,source.chunk,source.width);
                stats.peer_bytes+=source.bytes;
            }else if(const auto* selected=std::get_if<Move>(&operation)){
                const auto& op=*selected;
                auto result=f.transfer(locate(bindings,op.source),locate(bindings,op.destination),op.source.bytes);
                if(result.moved!=op.source.bytes)throw std::runtime_error("incomplete mixed move");
                stats.moved_bytes+=result.moved;
            }else if(const auto* selected=std::get_if<Unpack>(&operation)){
                const auto& op=*selected;
                namespace rcp=roots::memory::compression;
                rcp::image img;img.words=op.words;
                auto desc=read_ram<uint32_t>(f,bindings,op.descriptors);
                for(size_t i=0;i<desc.size();i+=2)img.desc.push_back({desc[i],desc[i+1]});
                img.offset=read_ram<uint32_t>(f,bindings,op.offsets);
                if(op.payload)img.payload=read_ram<uint32_t>(f,bindings,*op.payload);
                auto out=compressed_isa::execute(op.instruction,img);
                f.upload(locate(bindings,op.destination),out.data(),out.size()*sizeof(uint32_t));
            }else if(const auto* selected=std::get_if<Dot>(&operation)){
                const auto& op=*selected;
                auto w=read_ram<roots::rct::U>(f,bindings,op.weights),a=read_ram<roots::rct::U>(f,bindings,op.activations);
                auto d=compressed_isa::execute(op.instruction,roots::rct::view(op.weight_desc,w),roots::rct::view(op.activation_desc,a));
                int64_t out[]={d.coefficient,d.exponent};f.upload(locate(bindings,op.destination),out,sizeof(out));
            }else{
                const auto& op=std::get<Tensor>(operation);
                provider->execute(f,op,tensor_bindings(op,bindings));
            }
        ++stats.completed;
    }
    return stats;
}
}

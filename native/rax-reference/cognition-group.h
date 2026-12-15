#pragma once
// Included by the existing standalone replay executable after its device
// helpers. The graph uses the SAME RAX runtime, not a second arithmetic path.
#include <iomanip>
#include <limits>
#include <sstream>

namespace cognition_group {
constexpr std::uint64_t budget=512ull*1024*1024;
struct Fragment {
    rt::RoutedPlan plan{};
    bool dense=false;
    std::vector<rt::ExpertRegion> regions;
    std::vector<std::unique_ptr<Device<std::uint8_t>>> weights;
    std::unique_ptr<Device<rt::ExpertRegion>> table;
    std::unique_ptr<Device<float>> output;
    std::unique_ptr<Device<std::int32_t>> route_ids;
    std::unique_ptr<Device<std::uint32_t>> status;
    std::unique_ptr<Device<std::uint8_t>> work;
    std::vector<std::int32_t> host_ids;
    unsigned source_kind{},source_index{};

    Fragment(const std::filesystem::path& file,std::uint64_t& remaining){
        const auto bytes=std::filesystem::file_size(file);
        std::ifstream in(file,std::ios::binary);need(bool(in),"open group fragment");
        char magic[8];read(in,magic,8);
        dense=std::string(magic,8)=="RAXCG002";
        need(dense||std::string(magic,8)=="RAXCG001","group fragment magic");
        std::array<std::uint32_t,9> h{};read(in,h.data(),h.size());
        const auto [type,rows,cols,experts,slots,route,width,count,cases]=h;
        need(rows&&rows<=(dense?262144u:65536u)&&cols&&cols<=65536&&
            experts&&experts<=1024&&slots&&slots<=32&&slots<=experts&&
            width==rows&&count&&count<=experts&&cases&&cases<=4096,
            "group requires complete-output projection fixtures");
        auto& p=plan;
        if(dense){
            need(experts==1&&slots==1&&count==1&&route>=3&&route<=6&&
                rt::prepare(p.matrix,type,rows,cols,1,rt::Route(route)),"group dense plan");
            p.slots=1;p.input_vectors=1;p.input_bytes=std::size_t(cols)*4;
            p.output_bytes=std::size_t(rows)*4;p.id_bytes=4;p.status_bytes=4;
            p.workspace_bytes=p.matrix.workspace_bytes;
        }else need(rt::prepare_routed(p,type,rows,cols,experts,slots,1,rt::Route(route)),"group routed plan");
        const auto weight_bytes=std::uint64_t(count)*p.matrix.expert_bytes;
        const auto fixture_bytes=std::uint64_t(cases)*(p.id_bytes+p.input_bytes+4ull*slots*width);
        const auto charge=weight_bytes+p.output_bytes+p.workspace_bytes+
            std::uint64_t(experts)*sizeof(rt::ExpertRegion)+p.id_bytes+p.status_bytes;
        need(charge<=remaining&&fixture_bytes<=budget&&
            44ull+count*4ull+weight_bytes+fixture_bytes==bytes,"group fragment extent or memory budget");
        remaining-=charge;
        regions.resize(experts);
        std::vector<std::uint8_t> raw(p.matrix.expert_bytes);
        for(unsigned i=0;i<count;++i){
            std::uint32_t id;read(in,&id,1);
            need(id<experts&&!regions[id].address,"group duplicate or invalid expert ID");
            read(in,raw.data(),raw.size());
            auto d=std::make_unique<Device<std::uint8_t>>(raw.size());d->upload(raw);
            regions[id]={std::uint64_t(reinterpret_cast<std::uintptr_t>(d->p)),raw.size()};
            weights.push_back(std::move(d));
        }
        table=std::make_unique<Device<rt::ExpertRegion>>(experts);table->upload(regions);
        output=std::make_unique<Device<float>>(std::size_t(rows)*slots);
        route_ids=std::make_unique<Device<std::int32_t>>(slots);
        status=std::make_unique<Device<std::uint32_t>>(slots);
        work=std::make_unique<Device<std::uint8_t>>(p.workspace_bytes);
        host_ids.resize(slots);
    }
    void read_ids(std::istream& in){
        read(in,host_ids.data(),host_ids.size());
        for(auto id:host_ids)
            need(id>=0&&unsigned(id)<regions.size()&&regions[id].address,"group missing expert binding");
    }
    bool submit(const float* input,cudaStream_t stream){
        const auto& p=plan;
        ck(cudaMemcpyAsync(route_ids->p,host_ids.data(),p.id_bytes,cudaMemcpyHostToDevice,stream));
        (void)rt::native_cache_take_executable();
        if(dense)ck(rt::submit(p.matrix,0,weights.front()->p,p.matrix.weight_bytes,input,p.input_bytes,
            output->p,p.output_bytes,work->p,p.workspace_bytes,stream));
        else ck(rt::submit_routed_indirect(p,table->p,table->n*sizeof(rt::ExpertRegion),
            input,p.input_bytes,route_ids->p,p.id_bytes,output->p,p.output_bytes,
            status->p,p.status_bytes,work->p,p.workspace_bytes,stream));
        return rt::native_cache_take_executable()!=nullptr;
    }
    void write_output(std::ostream& out){
        if(!dense)for(auto v:status->download())need(v==0,"group route status");
        auto values=output->download();
        for(auto v:values)need(std::isfinite(v),"nonfinite group output");
        out.write(reinterpret_cast<const char*>(values.data()),std::streamsize(values.size()*4));
        need(bool(out),"group output write");
    }
};
inline int run(const std::filesystem::path& manifest,const std::filesystem::path& input,
               const std::filesystem::path& destination){
    need(std::filesystem::file_size(manifest)<=1024*1024,"group manifest extent");
    std::ifstream spec(manifest,std::ios::binary);
    std::string magic;unsigned count=0,ports=0;
    need(bool(spec>>magic>>count>>ports)&&magic=="RAXGROUP1"&&count>=2&&count<=8&&ports&&ports<=count,
        "group manifest header");
    ck(cudaSetDevice(0));
    std::vector<std::unique_ptr<Fragment>> nodes;
    std::vector<std::size_t> port_cols(ports);
    std::uint64_t remaining=budget,id_bytes=0,out_bytes=0,direct=0;
    for(unsigned i=0;i<count;++i){
        std::string file;unsigned kind=0,index=0;
        need(bool(spec>>std::quoted(file)>>kind>>index)&&!file.empty()&&file.size()<=4096&&kind<=1,
             "group node record");
        auto path=std::filesystem::u8path(file);
        if(path.is_relative())path=manifest.parent_path()/path;
        auto node=std::make_unique<Fragment>(path,remaining);
        node->source_kind=kind;node->source_index=index;
        if(kind==0){
            need(index<ports,"group external port index");
            auto& n=port_cols[index];
            need(!n||n==node->plan.matrix.cols,"shared input dimensions");
            n=node->plan.matrix.cols;
        }else{
            need(index<i&&nodes[index]->plan.output_bytes==node->plan.input_bytes,
                 "group dependency must be an earlier, exactly shaped output");
            ++direct;
        }
        id_bytes+=node->plan.id_bytes;out_bytes+=node->plan.output_bytes;
        nodes.push_back(std::move(node));
    }
    std::string extra;need(!(spec>>extra),"trailing group manifest data");
    struct Port{
        std::vector<float> host;
        Device<float> device;
        explicit Port(std::size_t n):host(n),device(n){}
    };
    std::vector<std::unique_ptr<Port>> external;
    std::uint64_t in_bytes=id_bytes;
    for(auto cols:port_cols){
        need(cols&&cols*4ull<=remaining,"unused or oversized external port");
        remaining-=cols*4ull;in_bytes+=cols*4ull;
        external.push_back(std::make_unique<Port>(cols));
    }
    const auto bytes=std::filesystem::file_size(input);
    need(in_bytes&&bytes&&bytes%in_bytes==0,"group input record extent");
    const auto trials=bytes/in_bytes;
    need(trials<=4096&&trials*out_bytes<=budget,"group output budget");
    need(!std::filesystem::exists(destination),"group output destination exists");
    std::ifstream in(input,std::ios::binary);need(bool(in),"open group inputs");
    // The graph's outputs and weights remain resident. Only roots are
    // uploaded and final output vectors copied back, once per case.
    std::ofstream out(destination,std::ios::binary);need(bool(out),"open group output");
    Stream stream;
    std::uint64_t native=0;
    for(std::uint64_t trial=0;trial<trials;++trial){
        for(auto& p:external){
            read(in,p->host.data(),p->host.size());
            for(auto v:p->host)need(std::isfinite(v),"nonfinite external input");
        }
        for(auto& n:nodes)n->read_ids(in);
        for(auto& p:external)
            ck(cudaMemcpyAsync(p->device.p,p->host.data(),p->host.size()*4,cudaMemcpyHostToDevice,stream.s));
        for(auto& n:nodes){
            const float* x=n->source_kind==0?external[n->source_index]->device.p:
                nodes[n->source_index]->output->p;
            native+=n->submit(x,stream.s);
        }
        ck(cudaStreamSynchronize(stream.s));
        for(auto& n:nodes)n->write_output(out);
    }
    out.flush();need(bool(out),"group output flush");
    std::cout<<"rax_cognition_group_invoke=yes nodes="<<count<<" external_ports="<<ports
        <<" direct_edges="<<direct<<" cases="<<trials<<" native_calls="<<native
        <<" output_bytes="<<trials*out_bytes<<" resident_bytes="<<budget-remaining
        <<" model_loaded=no"<<std::endl;
    return 0;
}
}

#pragma once
#include "roots/language.hpp"
namespace roots::runtime::language {
// A bounded source-level method compiler. It expands named calls into the
// same intent language; it neither accepts native code nor creates resources.
// Parameters are hygienic token substitutions (no textual concatenation).
struct Method {std::vector<std::string> args;std::vector<std::vector<std::string>> body;};
inline std::string lower_methods(std::string_view source){
    if(source.empty()||source.size()>65536)throw std::length_error("method source limit");
    std::map<std::string,Method> methods;std::vector<std::vector<std::string>> main;
    std::optional<std::string> active;std::istringstream lines{std::string(source)};std::string line;
    size_t rows=0;
    while(std::getline(lines,line)){
        std::istringstream words(line);std::string token;std::vector<std::string> w;
        while(words>>token){if(w.size()>=10||!identifier(token))throw std::invalid_argument("method token");w.push_back(token);}
        if(w.empty())continue;
        if(++rows>1024)throw std::length_error("method source rows");
        if(w[0]=="method"){
            if(active||w.size()<2||methods.size()>=64)throw std::invalid_argument("method declaration");
            Method m;std::set<std::string> args;
            for(size_t i=2;i<w.size();++i)if(!args.insert(w[i]).second)throw std::invalid_argument("duplicate parameter");else m.args.push_back(w[i]);
            if(!methods.emplace(w[1],std::move(m)).second)throw std::invalid_argument("duplicate method");
            active=w[1];
        }else if(w[0]=="end"){
            if(w.size()!=1||!active||methods.at(*active).body.empty())throw std::invalid_argument("method end");
            active.reset();
        }else if(active)methods.at(*active).body.push_back(std::move(w));
        else main.push_back(std::move(w));
    }
    if(active||main.empty())throw std::invalid_argument("unfinished or empty method program");
    std::string out;std::set<std::string> stack;size_t expanded=0,visits=0;
    using Args=std::map<std::string,std::string>;
    std::function<void(const std::vector<std::string>&,const Args&)> emit;
    emit=[&](const auto& original,const Args& args){
        if(++visits>4096)throw std::length_error("method expansion budget");
        auto w=original;
        // Instruction keyword is never a parameter. All other tokens can
        // be bound to a single identifier from the caller.
        for(size_t i=1;i<w.size();++i)if(auto it=args.find(w[i]);it!=args.end())w[i]=it->second;
        if(w[0]=="call"){
            if(w.size()<2)throw std::invalid_argument("call arity");
            auto it=methods.find(w[1]);
            if(it==methods.end()||w.size()!=it->second.args.size()+2||stack.size()>=16||!stack.insert(w[1]).second)
                throw std::invalid_argument("unknown, recursive or mismatched method call");
            Args nested;for(size_t i=0;i<it->second.args.size();++i)nested.emplace(it->second.args[i],w[i+2]);
            for(auto& row:it->second.body)emit(row,nested);
            stack.erase(w[1]);return;
        }
        if(++expanded>1024)throw std::length_error("expanded method rows");
        for(size_t i=0;i<w.size();++i){if(i)out+=' ';out+=w[i];}
        out+='\n';if(out.size()>65536)throw std::length_error("expanded method bytes");
    };
    for(auto& row:main)emit(row,{});
    return out;
}
struct Limits {uint64_t tensor_work=uint64_t(1)<<41, transfer_bytes=uint64_t(1)<<34;size_t nodes=1024;};
struct PreparedIntent {
    const Catalog catalog;
    const Result lowered;
    const mixed::Plan plan;
    const uint64_t transfer_bytes;
};
inline PreparedIntent prepare(std::string_view source,Catalog catalog,Limits limits={}){
    auto lowered=compile(lower_methods(source),catalog);auto plan=mixed::compile(lowered.program);
    if(!limits.nodes||plan.dependencies.nodes.size()>limits.nodes||plan.dependencies.work>limits.tensor_work)
        throw std::length_error("intent execution budget");
    uint64_t bytes=0;
    for(auto& op:lowered.program){
        uint64_t n=0;
        if(auto p=std::get_if<mixed::Move>(&op))n=p->source.bytes;
        if(auto p=std::get_if<mixed::PeerRead>(&op))n=p->destination.bytes;
        if(auto p=std::get_if<mixed::Read>(&op))n=p->destination.bytes;
        if(n>limits.transfer_bytes-bytes)throw std::length_error("intent transfer budget");
        bytes+=n;
    }
    return {std::move(catalog),std::move(lowered),std::move(plan),bytes};
}
inline std::string describe(const Catalog& catalog){
    // Machine-readable line-oriented catalog, not an authorization token.
    // No lease IDs, native addresses or private credentials.
    auto name=[](const std::string& s){if(!identifier(s))throw std::invalid_argument("catalog identifier");return s;};
    auto role=[](Role r){switch(r){case Role::activation:return "tensor";case Role::weight:return "weight";case Role::scalar:return "scalar";}throw std::invalid_argument("catalog role");};
    std::ostringstream out;
    out<<"roots-intent-v2\n";
    for(auto& b:catalog.buffers){port(b.port);out<<"buffer "<<name(b.name)<<" "<<role(b.port.role)<<" "<<name(b.port.contract)<<" "<<b.port.bytes<<" "<<name(b.endpoint)<<" "<<(b.initialized?"ready":"empty")<<" "<<(b.writable?"write":"read")<<"\n";}
    for(auto& r:catalog.remotes){port(r.port);out<<"remote "<<name(r.name)<<" "<<name(r.port.contract)<<" "<<r.port.bytes<<" "<<name(r.endpoint)<<"\n";}
    for(auto& r:catalog.storage){port(r.port);out<<"storage "<<name(r.name)<<" "<<name(r.port.contract)<<" "<<r.port.bytes<<" "<<name(r.endpoint)<<"\n";}
    for(auto& s:catalog.stages){validate_stage(s);out<<"stage "<<name(s.name)<<" "<<name(s.input.contract)<<" "<<name(s.weight.contract)<<" "<<name(s.output.contract)<<"\n";}
    for(auto& l:catalog.links)if(l.qualified)out<<"link "<<name(l.from)<<" "<<name(l.to)<<"\n";
    return out.str();
}
struct Invocation {mixed::Stats stats;std::vector<uint64_t> outputs;};
// Host must hold the exclusive owner scope and attest content generations
// and initialized flags. Enforce the exact endpoint signature used to
// compile the program, not just byte lengths. Publish is an observation
// request, returned only after successful completion, not network export.
inline Invocation execute(roots::memory::fabric& owner,const PreparedIntent& method,
        const std::vector<mixed::Binding>& bindings,mixed::TensorProvider* provider,
        const std::vector<mixed::PeerSource>& peers={},
        const std::vector<std::shared_ptr<roots::memory::rootsmap_reader>>& readers={}){
    if(bindings.size()!=method.catalog.buffers.size())throw std::invalid_argument("intent binding catalog size");
    for(auto& b:method.catalog.buffers){
        const auto& actual=mixed::binding(bindings,b.object);
        if(actual.extent!=b.port.bytes||actual.base.hardware_id!=b.endpoint||actual.writable!=b.writable)
            throw std::invalid_argument("intent binding signature mismatch");
    }
    auto stats=mixed::execute(owner,method.lowered.program,bindings,readers,provider,peers);
    return {stats,method.lowered.outputs};
}
}

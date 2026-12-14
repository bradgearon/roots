#pragma once
#include "roots/mixed.hpp"
#include <sstream>
#include <map>
#include <set>
#include <cmath>
#include <string_view>
#include <tuple>
namespace roots::runtime::language {
// LLM output is intent, not trusted code. Names resolve only against a
// caller-authorized catalog. No file paths, native handles or peer addresses.
enum class Role { activation, weight, scalar };
struct Port {Role role;std::string contract;uint64_t bytes;};
inline bool compatible(const Port& a,const Port& b){
    return a.role==b.role&&a.contract==b.contract&&a.bytes==b.bytes;
}
struct Buffer {std::string name;uint64_t object;Port port;std::string endpoint;bool initialized,writable;bool peer_ingress=false;};
struct Remote {std::string name;size_t peer;Port port;std::string endpoint;};
struct Link {std::string from,to;double bytes_per_us,setup_us;bool qualified;};
// Stage identity must include model/weight generation; activation contract
// includes layout, type, and semantic interface (not merely dimensions).
// Symbolic tensor object IDs 1,2,3 are input, weight, output.
struct Stage {std::string name;Port input,weight,output;isa::program program;};
struct Storage {std::string name;size_t reader;uint64_t offset;Port port;std::string endpoint;};
struct Catalog {std::vector<Buffer> buffers;std::vector<Remote> remotes;std::vector<Stage> stages;std::vector<Link> links;std::vector<Storage> storage;};
struct Result {mixed::Program program;std::vector<std::string> decisions;std::vector<uint64_t> outputs;};
inline bool identifier(std::string_view s){
    if(s.empty()||s.size()>128)return false;
    for(char ch:s)if(!((ch>='a'&&ch<='z')||(ch>='A'&&ch<='Z')||(ch>='0'&&ch<='9')||ch=='_'||ch=='.'||ch=='-'||ch==':'))return false;
    return true;
}
inline void port(const Port& p){
    if(!p.bytes||!identifier(p.contract)||(p.role!=Role::weight&&p.role!=Role::activation&&p.role!=Role::scalar)||(p.role==Role::scalar&&p.bytes!=4))throw std::invalid_argument("intent port");
}
inline void validate_stage(const Stage& s){
    port(s.input);port(s.weight);port(s.output);
    if(s.input.role==Role::weight||s.weight.role!=Role::weight||s.output.role==Role::weight)
        throw std::invalid_argument("stage port roles");
    (void)isa::validate(s.program);
    for(auto v:s.program.registers){
        const auto id=v.address.object;
        if(id<1||id>3)throw std::invalid_argument("stage has unbound object");
        roots::memory::check_range(id==1?s.input.bytes:id==2?s.weight.bytes:s.output.bytes,v.address.offset,v.address.bytes);
    }
    // Stage is a pure input+immutable-weight -> output method. No KV,
    // partial output initialization, scratch or stateful hidden side effects.
    bool defined=false,uses_input=false,uses_weight=false;
    for(auto i:s.program.code){
        if(i.code==isa::op::kv_store||i.code==isa::op::channel_store)
            throw std::invalid_argument("stateful stage not admitted");
        auto a=isa::accesses(s.program,i);
        for(auto x:a){
            if(x.address.object!=3&&x.mode!=mixed::access::read)throw std::invalid_argument("stage writes immutable input");
            if(x.address.object==3&&x.mode!=mixed::access::write&&!defined)throw std::invalid_argument("stage reads undefined output");
            uses_input|=x.address.object==1;uses_weight|=x.address.object==2;
        }
        const auto& d=isa::reg(s.program,i.dst);
        if(d.address.object==3&&d.address.offset==0&&d.address.bytes==s.output.bytes)defined=true;
    }
    if(!defined||!uses_input||!uses_weight)throw std::invalid_argument("incomplete stage contract");
}
inline Result compile(std::string_view text,const Catalog& catalog){
    if(text.empty()||text.size()>65536||catalog.buffers.empty()||catalog.buffers.size()>1024||
       catalog.remotes.size()>128||catalog.stages.size()>128||catalog.links.size()>256||catalog.storage.size()>128)throw std::length_error("intent limits");
    std::map<std::string,size_t> names,remote,stages,storage;
    std::set<uint64_t> objects;std::set<size_t> peer_ids;
    std::vector<bool> ready;
    for(size_t i=0;i<catalog.buffers.size();++i){
        const auto& b=catalog.buffers[i];port(b.port);
        if(!identifier(b.name)||!identifier(b.endpoint)||!b.object||!names.emplace(b.name,i).second||!objects.insert(b.object).second)
            throw std::invalid_argument("buffer catalog");
        ready.push_back(b.initialized);
    }
    for(size_t i=0;i<catalog.remotes.size();++i){
        const auto& r=catalog.remotes[i];port(r.port);
        if(!identifier(r.name)||!identifier(r.endpoint)||r.port.role!=Role::weight||!remote.emplace(r.name,i).second||!peer_ids.insert(r.peer).second)
            throw std::invalid_argument("remote weight catalog");
    }
    for(size_t i=0;i<catalog.storage.size();++i){
        auto& r=catalog.storage[i];port(r.port);
        if(!identifier(r.name)||!identifier(r.endpoint)||r.port.role!=Role::weight||r.offset>UINT64_MAX-r.port.bytes||
            !storage.emplace(r.name,i).second)throw std::invalid_argument("storage weight catalog");
    }
    for(size_t i=0;i<catalog.stages.size();++i){
        auto& s=catalog.stages[i];if(!identifier(s.name)||!stages.emplace(s.name,i).second)throw std::invalid_argument("stage catalog");
        validate_stage(s);
    }
    for(auto& l:catalog.links)if(!identifier(l.from)||!identifier(l.to)||!std::isfinite(l.bytes_per_us)||l.bytes_per_us<=0||
       !std::isfinite(l.setup_us)||l.setup_us<0)throw std::invalid_argument("intent link cost");
    auto index=[&](const std::string& name){auto i=names.find(name);if(i==names.end())throw std::invalid_argument("unknown buffer "+name);return i->second;};
    auto range=[&](size_t i){const auto& b=catalog.buffers[i];return mixed::range{b.object,0,b.port.bytes};};
    size_t route_queries=0;
    auto cost=[&](const std::string& from,const std::string& to,uint64_t n){
        if(++route_queries>2000000)throw std::length_error("intent route search budget");
        double best=std::numeric_limits<double>::infinity();
        for(auto& l:catalog.links)if(l.qualified&&l.from==from&&l.to==to)
            best=std::min(best,l.setup_us+double(n)/l.bytes_per_us);
        return best;
    };
    Result result;std::set<size_t> consumed;
    auto move=[&](size_t s,size_t d){
        const auto& a=catalog.buffers[s];const auto& b=catalog.buffers[d];
        if(s==d||!ready[s]||!b.writable||!compatible(a.port,b.port)||
           !std::isfinite(cost(a.endpoint,b.endpoint,a.port.bytes)))throw std::invalid_argument("ineligible movement");
        result.program.push_back(mixed::Move{range(s),range(d)});ready[d]=true;
        result.decisions.push_back("move "+a.name+" -> "+b.name);
    };
    auto fetch=[&](size_t s,size_t d){
        auto& a=catalog.remotes[s];auto& b=catalog.buffers[d];
        if(!b.writable||!b.peer_ingress||!compatible(a.port,b.port)||consumed.contains(s)||
           !std::isfinite(cost(a.endpoint,b.endpoint,a.port.bytes)))throw std::invalid_argument("ineligible remote movement");
        consumed.insert(s);result.program.push_back(mixed::PeerRead{a.peer,range(d)});ready[d]=true;
        result.decisions.push_back("fetch "+a.name+" -> "+b.name);
    };
    auto load=[&](size_t s,size_t d){
        const auto& a=catalog.storage[s];const auto& b=catalog.buffers[d];
        if(!b.writable||!b.peer_ingress||!compatible(a.port,b.port)||!std::isfinite(cost(a.endpoint,b.endpoint,a.port.bytes)))
            throw std::invalid_argument("ineligible storage movement");
        result.program.push_back(mixed::Read{a.reader,a.offset,range(d)});ready[d]=true;
        result.decisions.push_back("load "+a.name+" -> "+b.name);
    };
    enum class Source { local,peer,storage };
    auto weight_route=[&](size_t d){
            auto& dest=catalog.buffers[d];
            if(dest.port.role!=Role::weight)throw std::invalid_argument("ensure only admits immutable weight groups");
            if(ready[d])return std::tuple{0.0,size_t(0),Source::local,std::optional<size_t>{}};
            double best=std::numeric_limits<double>::infinity();size_t selected=0;Source kind=Source::local;
            std::optional<size_t> staging;
            for(size_t i=0;i<catalog.buffers.size();++i)if(i!=d&&ready[i]&&compatible(catalog.buffers[i].port,dest.port)){
                auto c=cost(catalog.buffers[i].endpoint,dest.endpoint,dest.port.bytes);if(c<best){best=c;selected=i;kind=Source::local;staging.reset();}
            }
            for(size_t i=0;i<catalog.remotes.size();++i)if(!consumed.contains(i)&&compatible(catalog.remotes[i].port,dest.port)){
                auto c=cost(catalog.remotes[i].endpoint,dest.endpoint,dest.port.bytes);
                if(dest.peer_ingress&&c<best){best=c;selected=i;kind=Source::peer;staging.reset();}
                // A GPU endpoint may require a registered RAM staging slot.
                // Only consider already reserved writable, compatible slots.
                for(size_t k=0;k<catalog.buffers.size();++k){
                    auto& slot=catalog.buffers[k];
                    if(k==d||ready[k]||!slot.writable||!slot.peer_ingress||!compatible(slot.port,dest.port))continue;
                    auto total=cost(catalog.remotes[i].endpoint,slot.endpoint,dest.port.bytes)+cost(slot.endpoint,dest.endpoint,dest.port.bytes);
                    if(total<best){best=total;selected=i;kind=Source::peer;staging=k;}
                }
            }
            for(size_t i=0;i<catalog.storage.size();++i)if(compatible(catalog.storage[i].port,dest.port)){
                auto c=cost(catalog.storage[i].endpoint,dest.endpoint,dest.port.bytes);
                if(dest.peer_ingress&&c<best){best=c;selected=i;kind=Source::storage;staging.reset();}
                for(size_t k=0;k<catalog.buffers.size();++k){
                    const auto& slot=catalog.buffers[k];
                    if(k==d||ready[k]||!slot.writable||!slot.peer_ingress||!compatible(slot.port,dest.port))continue;
                    auto total=cost(catalog.storage[i].endpoint,slot.endpoint,dest.port.bytes)+cost(slot.endpoint,dest.endpoint,dest.port.bytes);
                    if(total<best){best=total;selected=i;kind=Source::storage;staging=k;}
                }
            }
            return std::tuple{best,selected,kind,staging};

    };
    auto ensure=[&](size_t d){
        const auto& dest=catalog.buffers[d];
        if(dest.port.role!=Role::weight)throw std::invalid_argument("ensure only admits immutable weight groups");
        if(ready[d]){result.decisions.push_back("reuse "+dest.name);return;}
        auto [best,selected,kind,staging]=weight_route(d);
        if(!std::isfinite(best)||!dest.writable)throw std::invalid_argument("no qualified weight movement route");
        if(kind==Source::local){move(selected,d);return;}
        auto ingress=staging.value_or(d);
        if(kind==Source::peer)fetch(selected,ingress);else load(selected,ingress);
        if(staging)move(ingress,d);
    };
    auto run=[&](size_t stage_id,size_t i,size_t g,size_t o){
        auto& stage=catalog.stages[stage_id];
        auto& a=catalog.buffers[i];auto& b=catalog.buffers[g];auto& c=catalog.buffers[o];
        if(i==g||i==o||g==o||!ready[i]||!ready[g]||!c.writable||
           !compatible(a.port,stage.input)||!compatible(b.port,stage.weight)||!compatible(c.port,stage.output)||
           a.endpoint!=b.endpoint||a.endpoint!=c.endpoint)throw std::invalid_argument("stage interface or residency mismatch");
        auto program=stage.program;const uint64_t ids[]={0,a.object,b.object,c.object};
        for(auto& v:program.registers)v.address.object=ids[v.address.object];
        result.program.push_back(mixed::Tensor{std::move(program),true});ready[o]=true;
        result.decisions.push_back("run "+stage.name+" on "+a.endpoint);
    };
    auto stage_index=[&](const std::string& name){auto s=stages.find(name);if(s==stages.end())throw std::invalid_argument("unknown stage "+name);return s->second;};
    std::istringstream lines{std::string(text)};std::string line;size_t count=0;
    while(std::getline(lines,line)){
        std::istringstream input(line);std::vector<std::string> w;std::string token;
        while(input>>token){if(!identifier(token)||w.size()==5)throw std::invalid_argument("intent token");w.push_back(token);}
        if(w.empty())continue;
        if(++count>1024)throw std::length_error("intent instruction limit");
        if(w[0]=="move"&&w.size()==3){move(index(w[1]),index(w[2]));}
        else if(w[0]=="fetch"&&w.size()==3){
            auto r=remote.find(w[1]);if(r==remote.end())throw std::invalid_argument("unknown remote weight");
            fetch(r->second,index(w[2]));
        }else if(w[0]=="load"&&w.size()==3){
            auto r=storage.find(w[1]);if(r==storage.end())throw std::invalid_argument("unknown storage weight");
            load(r->second,index(w[2]));
        }else if(w[0]=="ensure"&&w.size()==2){ensure(index(w[1]));}
        else if(w[0]=="invoke"&&w.size()==4){
            // Resolve the best weight replica on the requested output endpoint.
            // Activation movement is explicit; never substitute a different
            // activation just because its representation is compatible.
            auto s=stage_index(w[1]),i=index(w[2]),o=index(w[3]);
            auto& stage=catalog.stages[s];auto& out=catalog.buffers[o];
            if(!ready[i]||!out.writable||i==o||catalog.buffers[i].endpoint!=out.endpoint||
                !compatible(catalog.buffers[i].port,stage.input)||!compatible(out.port,stage.output))
                throw std::invalid_argument("invoke interface or endpoint mismatch");
            double best=std::numeric_limits<double>::infinity();size_t selected=0;
            for(size_t g=0;g<catalog.buffers.size();++g){
                const auto& weight=catalog.buffers[g];
                if(weight.endpoint!=out.endpoint||!compatible(weight.port,stage.weight)||(!ready[g]&&!weight.writable))continue;
                auto [score,source,kind,staging]=weight_route(g);
                if(score<best){best=score;selected=g;}
            }
            if(!std::isfinite(best))throw std::invalid_argument("no qualified stage weight placement");
            ensure(selected);run(s,i,selected,o);
        }else if(w[0]=="publish"&&w.size()==2){
            auto i=index(w[1]);auto& b=catalog.buffers[i];
            if(!ready[i]||b.port.role==Role::weight||std::find(result.outputs.begin(),result.outputs.end(),b.object)!=result.outputs.end())
                throw std::invalid_argument("invalid intent output");
            result.outputs.push_back(b.object);result.decisions.push_back("publish "+b.name);
        }else if(w[0]=="run"&&w.size()==5){run(stage_index(w[1]),index(w[2]),index(w[3]),index(w[4]));
        }else throw std::invalid_argument("unknown intent instruction or arity");
    }
    if(!count||result.program.empty())throw std::invalid_argument("intent has no executable operation");
    (void)mixed::compile(result.program);
    return result;
}
}

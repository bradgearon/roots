#pragma once
#include <string>
#include <string_view>
#include <stdexcept>
#include <map>
#include <cstdint>
#include "../roots-llama/roots-rax-attention-hook.h"

namespace roots::rax2::command {
// Set once by the executable before backend initialization. No process
// environment is used for the public inference options in this table.
inline std::map<std::string,std::string,std::less<>> values;
inline const char* get(std::string_view key){
    const auto i=values.find(key);return i==values.end()?nullptr:i->second.c_str();
}
inline bool enabled(std::string_view key,bool fallback=false){
    const auto* v=get(key);return v?std::string_view(v)=="1":fallback;
}
inline std::uint64_t number(std::string_view s,std::uint64_t maximum){
    if(s.empty())throw std::invalid_argument("empty numeric RAX option");
    std::uint64_t n=0;
    for(char c:s){
        if(c<'0'||c>'9'||std::uint64_t(c-'0')>maximum||n>(maximum-std::uint64_t(c-'0'))/10)
            throw std::invalid_argument("invalid numeric RAX option");
        n=n*10+unsigned(c-'0');
    }
    return n;
}
inline void parse(int argc,char** argv,int first){
    values.clear();
    for(int i=first;i<argc;++i){
        std::string key=argv[i],value;
        auto eq=key.find('=');
        if(eq!=std::string::npos){value=key.substr(eq+1);key.resize(eq);}
        auto required=[&]{
            if(eq==std::string::npos){
                if(++i>=argc)throw std::invalid_argument("missing value: "+key);
                value=argv[i];
            }
            if(value.empty())throw std::invalid_argument("empty value: "+key);
        };
        auto flag=[&](bool on){
            if(eq!=std::string::npos)throw std::invalid_argument("flag takes no value: "+key);
            value=on?"1":"0";
        };
        std::string canonical=key;
        if(key=="--elastic-kv"||key=="--kv-index"||key=="--kv-canonical"||key=="--mesh-tma"||
           key=="--mesh-trace"||key=="--skip-chat-probe"||key=="--async-operation-restore"||
           key=="--mesh-residency"||key=="--accept-cache-upgrade"||key=="--meow"||key=="--meow-think")flag(true);
        else if(key=="--no-async-operation-restore"||key=="--no-mesh-residency"){
            canonical=key=="--no-async-operation-restore"?"--async-operation-restore":"--mesh-residency";flag(false);
        }else if(key=="--attention"){
            required();if(value!="stock"&&value!="recursive"&&value!="mesh")throw std::invalid_argument("invalid attention policy");
        }else if(key=="--mesh-tma-mma"){
            required();if(value!="off"&&value!="on"&&value!="auto")throw std::invalid_argument("invalid mesh MMA policy");
        }else if(key=="--routed-prefill-width"){
            required();if(!number(value,32))throw std::invalid_argument("routed prefill width must be 1..32");
        }else if(key=="--operation-memo-mib"||key=="--partial-memo-mib"||key=="--segment-memo-mib"||key=="--prompt-memo-mib"){
            required();number(value,UINT64_MAX/(1ull<<20));
        }else if(key=="--persist-dir"||key=="--persist-archive"||key=="--reuse-archive"){required();}
        else throw std::invalid_argument("unknown RAX host option: "+key);
        if(!values.emplace(canonical,value).second)throw std::invalid_argument("duplicate RAX host option: "+canonical);
    }
    if((enabled("--accept-cache-upgrade")&&get("--reuse-archive"))||
       (get("--persist-archive")&&(enabled("--accept-cache-upgrade")||get("--reuse-archive"))))
        throw std::invalid_argument("choose one of --accept-cache-upgrade, --reuse-archive or --persist-archive");
    if(enabled("--meow-think")&&!enabled("--meow"))throw std::invalid_argument("--meow-think requires --meow");
    roots_rax_runtime_policy p{};
    const auto* attention=get("--attention");
    p.attention=attention&&std::string_view(attention)=="mesh"?2:attention&&std::string_view(attention)=="recursive"?1:0;
    p.tma=enabled("--mesh-tma");p.residency=enabled("--mesh-residency",true);p.trace=enabled("--mesh-trace");
    const auto* mma=get("--mesh-tma-mma");
    p.mma=mma&&std::string_view(mma)=="auto"?2:mma&&std::string_view(mma)=="on"?1:0;
    p.canonical=enabled("--kv-canonical");
    if(const auto* v=get("--segment-memo-mib"))p.segment_memo=number(v,UINT64_MAX/(1ull<<20))!=0;
    p.index=enabled("--kv-index")||p.canonical||p.segment_memo;
    if((p.tma||p.canonical||p.segment_memo||p.trace||p.mma)&&p.attention!=2)
        throw std::invalid_argument("mesh options require --attention mesh");
    if((p.segment_memo||p.mma||p.trace||p.canonical)&&!p.tma)
        throw std::invalid_argument("mesh segment memo, canonical collection, MMA and trace require --mesh-tma");
    if((p.index||p.segment_memo)&&!enabled("--elastic-kv"))
        throw std::invalid_argument("KV index and segment memo require --elastic-kv");
    roots_rax_runtime_policy_set(p);
}
}

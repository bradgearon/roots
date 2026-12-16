#pragma once
// Opt-in same-UID read-only publication snapshots. No raw native addresses,
// working versions, uninitialized allocations, or arbitrary process memory.
#ifdef _WIN32
#include "windows-job-wire.h"
#else
#include "local-job-wire.h"
#endif
#include "resident-version.h"
#include "container-assembly.h"
#include <chrono>
#include <sstream>
namespace roots::memory::memory_watch {
namespace job=local_job;
namespace ca=container_assembly;
namespace rv=resident_version;
inline constexpr std::string_view magic="RFW1";
inline constexpr size_t max_snapshot=8*1024*1024,packet_bytes=48*1024;
template<class Registry,class Handle>
void serve(Handle peer,std::string_view packet,fabric& memory,const Registry& registry){
    std::string header;
    std::vector<unsigned char> payload;
    try{
        if(packet.size()>512||packet.find('\0')!=std::string_view::npos)throw std::invalid_argument("watch request size");
        std::istringstream in{std::string(packet.substr(magic.size()))};
        std::string op,name,offset,count,generation,extra;
        in>>op;
        if(op=="LIST"){
            if(in>>extra)throw std::invalid_argument("LIST operands");
            std::ostringstream out;out<<"OK WATCH LIST\n";
            for(const auto& [key,item]:registry)
                out<<key<<' '<<item.generation<<' '<<item.data.length<<' '<<item.data.segment<<' '
                   <<item.instance<<' '<<item.hot_offset<<' '<<item.hot_length<<' '<<item.commits<<'\n';
            header=out.str();
        }else if(op=="READ"){
            if(!(in>>name>>offset>>count)||!ca::valid_name(name))throw std::invalid_argument("READ name offset count [generation]");
            if(in>>generation){if(!ca::valid_generation(generation)||(in>>extra))throw std::invalid_argument("watch generation");}
            const auto i=registry.find(name);
            if(i==registry.end())throw std::invalid_argument("publication not found");
            const auto& item=i->second;
            if(!generation.empty()&&generation!=item.generation)throw std::invalid_argument("stale publication generation");
            const auto at=ca::number(offset,item.data.length);
            const auto n=ca::number(count,std::min<uint64_t>(max_snapshot,item.data.length-at));
            if(!n)throw std::invalid_argument("empty snapshot");
            payload.resize(host_size(n));size_t pos=0;
            // The owner is serial and all jobs are retired at this boundary.
            rv::visit(item.data,at,n,false,[&](const address& a,bytes len){
                memory.download(a,payload.data()+pos,host_size(len));pos+=host_size(len);
            });
            header="OK WATCH DATA "+name+" "+item.generation+" "+item.instance+" "+
                std::to_string(item.data.length)+" "+std::to_string(at)+" "+std::to_string(n)+"\n";
        }else throw std::invalid_argument("unknown watch operation");
    }catch(const std::exception& e){job::send(peer,"ERR WATCH "+std::string(e.what()).substr(0,512));return;}
    // Finish a coherent snapshot before emitting any packet. Bound slow
    // reader impact: no subscription held inside the serial owner.
    job::timeout(peer,1);
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    job::send(peer,header);
    for(size_t at=0;at<payload.size();){
        if(std::chrono::steady_clock::now()>deadline)throw std::runtime_error("watch send deadline");
        const auto n=std::min(packet_bytes,payload.size()-at);
        job::send(peer,std::string_view(reinterpret_cast<const char*>(payload.data()+at),n));at+=n;
    }
}
}

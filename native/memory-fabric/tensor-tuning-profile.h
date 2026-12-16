#pragma once
#include "tensor-matrix-plan.h"
#include "tensor-source-id.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <optional>
#include <sstream>
namespace roots::memory::compute::tensor {
// Data-only profile. Never stores executable images, pointers or addresses.
// Explicit full-precision policies only; reduced precision is not autotuned.
enum class graph_policy { ordinary, concurrent, fused };
struct profile_choice {
    projection_policy projection=projection_policy::automatic;
    graph_policy graph=graph_policy::ordinary;
    double median_wall_ms=0;
};
inline bool valid_profile_choice(profile_choice c){
    bool projection=c.projection==projection_policy::automatic||c.projection==projection_policy::generic||
        c.projection==projection_policy::specialized_gemv||c.projection==projection_policy::tiled||
        c.projection==projection_policy::tiled8||c.projection==projection_policy::tiled16;
    bool graph=c.graph==graph_policy::ordinary||c.graph==graph_policy::concurrent||c.graph==graph_policy::fused;
    return projection&&graph&&std::isfinite(c.median_wall_ms)&&c.median_wall_ms>0;
}
inline execution_options profile_options(profile_choice c){
    if(!valid_profile_choice(c))throw std::invalid_argument("invalid tensor tuning choice");
    execution_options o;o.projection=c.projection;o.graph=c.graph!=graph_policy::ordinary;
    o.fuse_graph=c.graph==graph_policy::fused;return o;
}
inline std::string tuning_key(const program& p,std::string_view hardware,std::string_view revision){
    if(hardware.empty()||revision.empty()||hardware.find_first_of("\r\n")!=std::string_view::npos||
       revision.find_first_of("\r\n")!=std::string_view::npos)throw std::invalid_argument("invalid tuning identity");
    (void)validate(p);
    std::ostringstream s;s.imbue(std::locale::classic());
    s<<"roots-tensor-profile-v1:"<<hardware.size()<<":"<<hardware<<":"<<revision.size()<<":"<<revision
        <<":"<<p.work_budget<<":"<<p.register_budget<<":"<<max_work<<":"<<p.registers.size()<<":"<<p.code.size();
    for(auto& v:p.registers){
        // Logical object identity and byte ranges preserve alias topology.
        // No live device pointers or physical allocation IDs in this key.
        s<<":"<<v.address.object<<":"<<v.address.offset<<":"<<v.address.bytes<<":"<<int(v.type)<<":"<<unsigned(v.rank);
        for(auto n:v.shape)s<<":"<<n;
    }
    for(auto& i:p.code){
        uint32_t bits=0;std::memcpy(&bits,&i.imm,4);
        s<<":"<<int(i.code)<<":"<<i.dst<<":"<<i.a<<":"<<i.b<<":"<<bits<<":"<<int(i.matrix);
    }
    return s.str();
}
class tuning_profiles {
    std::filesystem::path directory_;
    static constexpr uint64_t limit=2u<<20;
    std::filesystem::path path(const std::string& key)const{return directory_/(tensor_source_id(key)+".profile");}
public:
    explicit tuning_profiles(std::filesystem::path directory):directory_(std::move(directory)){
        if(directory_.empty())throw std::invalid_argument("empty profile directory");
    }
    std::optional<profile_choice> load(const std::string& key)const{
        auto file=path(key);std::error_code error;auto size=std::filesystem::file_size(file,error);
        if(error||size>limit||!size)return {};
        std::ifstream in(file,std::ios::binary);in.imbue(std::locale::classic());
        std::string magic,stored;
        if(!std::getline(in,magic)||!std::getline(in,stored)||magic!="RTP1"||stored!=key)return {};
        int projection=-1,graph=-1;double ms=0;
        if(!(in>>projection>>graph>>ms))return {};
        in>>std::ws;if(!in.eof())return {};
        // Reject unknown integers before conversion to enums.
        if(projection<0||projection>int(projection_policy::specialized_gemv)||graph<0||graph>int(graph_policy::fused))return {};
        profile_choice c{static_cast<projection_policy>(projection),static_cast<graph_policy>(graph),ms};
        if(!valid_profile_choice(c))return {};
        return c;
    }
    // Caller MUST qualify the measured route against an independent
    // reference before saving. Use one writer per profile directory.
    void save(const std::string& key,profile_choice c)const{
        if(key.empty()||key.size()>limit/2||key.find_first_of("\r\n")!=std::string::npos||!valid_profile_choice(c))
            throw std::invalid_argument("invalid tuning profile record");
        std::filesystem::create_directories(directory_);
        auto dest=path(key),tmp=dest;tmp+=".tmp";
        {
            std::ofstream out(tmp,std::ios::binary|std::ios::trunc);out.imbue(std::locale::classic());
            out<<"RTP1\n"<<key<<"\n"<<int(c.projection)<<" "<<int(c.graph)<<" "<<std::setprecision(17)<<c.median_wall_ms<<"\n";
            out.close();if(!out)throw std::runtime_error("write tensor tuning profile");
        }
        std::error_code error;std::filesystem::rename(tmp,dest,error);
        if(error){std::error_code ignored;std::filesystem::remove(tmp,ignored);throw std::runtime_error("publish tensor tuning profile: "+error.message());}
    }
};
inline const char* profile_projection_name(projection_policy p){
    switch(p){
    case projection_policy::automatic:return "auto";
    case projection_policy::generic:return "generic";
    case projection_policy::specialized_gemv:return "specialized";
    case projection_policy::tiled:return "tiled4";
    case projection_policy::tiled8:return "tiled8";
    case projection_policy::tiled16:return "tiled16";
    default:return "unsupported";
    }
}
inline const char* profile_graph_name(graph_policy p){
    switch(p){case graph_policy::ordinary:return "ordinary";case graph_policy::concurrent:return "concurrent";
    case graph_policy::fused:return "fused";}return "unsupported";
}
}

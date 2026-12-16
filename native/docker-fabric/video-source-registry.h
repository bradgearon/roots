#pragma once
// Per-user opt-in GPU video registry. No enumeration of foreign allocation
// handles, raw addresses or application memory. Only producer manifests.
#include "shared-video-frame.h"
#include <filesystem>
#include <algorithm>
#include <vector>
#include <system_error>
namespace roots::memory::gl_preview {
namespace fs=std::filesystem;
inline fs::path video_registry_directory(){
    wchar_t path[32768]{};
    const DWORD n=GetEnvironmentVariableW(L"LOCALAPPDATA",path,32768);
    if(!n||n>=32768)throw std::runtime_error("LOCALAPPDATA unavailable");
    return fs::path(path)/L"Roots"/L"VideoSources";
}
inline uint64_t process_birth(HANDLE process){
    FILETIME created{},exit{},kernel{},user{};
    if(!GetProcessTimes(process,&created,&exit,&kernel,&user))return 0;
    return (uint64_t(created.dwHighDateTime)<<32)|created.dwLowDateTime;
}
struct registered_source {
    shared_descriptor share;
    DWORD pid=0;
    uint64_t birth=0;
    std::string id()const{
        return share.name+"-"+std::to_string(pid)+"-"+std::to_string(birth);
    }
};
inline bool registration_live(const registered_source& r){
    if(!r.pid||!r.birth)return false;
    DWORD session=0,ours=0;
    if(!ProcessIdToSessionId(r.pid,&session)||!ProcessIdToSessionId(GetCurrentProcessId(),&ours)||session!=ours)return false;
    // Query and synchronize only: never read the producer's process memory.
    HANDLE h=OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|SYNCHRONIZE,FALSE,r.pid);
    if(!h)return false;
    win_handle owner(h);
    return process_birth(owner.value)==r.birth&&WaitForSingleObject(owner.value,0)==WAIT_TIMEOUT;
}
inline registered_source parse_registration(std::istream& in){
    registered_source r;std::string magic;
    uint64_t pid=0;
    if(!(in>>magic>>pid>>r.birth)||magic!="RGD1"||!pid||pid>0xffffffffull||!r.birth)
        throw std::invalid_argument("invalid RGD1 registration");
    r.pid=static_cast<DWORD>(pid);r.share=parse_share(in);return r;
}
inline void write_registration(std::ostream& out,const registered_source& r){
    if(!r.pid||!r.birth)throw std::invalid_argument("invalid producer identity");
    out<<"RGD1 "<<r.pid<<' '<<r.birth<<'\n';write_share(out,r.share);
}
class video_registration {
    fs::path path_;
public:
    explicit video_registration(const shared_descriptor& share,const fs::path& dir=video_registry_directory()){
        validate_share(share);
        registered_source r{share,GetCurrentProcessId(),process_birth(GetCurrentProcess())};
        if(!r.birth)throw std::runtime_error("producer creation time unavailable");
        fs::create_directories(dir);
        auto path=dir/(r.id()+".rgd");
        auto tmp=path;tmp+=L".tmp";
        try{
            {std::ofstream out(tmp,std::ios::binary|std::ios::trunc);write_registration(out,r);out.close();
             if(!out)throw std::runtime_error("video registration write failed");}
            if(!MoveFileExW(tmp.c_str(),path.c_str(),MOVEFILE_WRITE_THROUGH))
                throw std::runtime_error("publish video registration: "+std::to_string(GetLastError()));
            path_=std::move(path);
        }catch(...){std::error_code ec;fs::remove(tmp,ec);throw;}
    }
    ~video_registration(){std::error_code ec;if(!path_.empty())fs::remove(path_,ec);}
    video_registration(const video_registration&)=delete;
    const fs::path& path()const{return path_;}
};
inline std::vector<registered_source> discover_video_sources(const fs::path& dir=video_registry_directory()){
    std::vector<registered_source> out;std::error_code ec;
    fs::directory_iterator it(dir,fs::directory_options::skip_permission_denied,ec),end;
    unsigned inspected=0;
    for(;!ec&&it!=end&&inspected<512;it.increment(ec),++inspected){
        const auto p=it->path();
        if(p.extension()!=L".rgd")continue;
        auto attrs=GetFileAttributesW(p.c_str());
        if(attrs==INVALID_FILE_ATTRIBUTES||(attrs&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)))continue;
        std::error_code size_error;const auto size=fs::file_size(p,size_error);
        if(size_error||!size||size>4096)continue;
        try{
            std::ifstream in(p,std::ios::binary);
            auto r=parse_registration(in);
            if(p.filename()!=fs::path(r.id()+".rgd")||!registration_live(r))continue;
            out.push_back(std::move(r));
            if(out.size()>=64)break;
        }catch(const std::exception&){/* incomplete/stale/malformed registration */}
    }
    std::sort(out.begin(),out.end(),[](const auto& a,const auto& b){return a.id()<b.id();});
    return out;
}
}

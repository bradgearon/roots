#pragma once
#include "portable-sha256.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <cmath>
#include <vector>
#include <string_view>
#include <iostream>
#ifdef __linux__
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/utsname.h>
#endif
namespace roots::rax2::resident_cache {
namespace fs=std::filesystem;
inline bool enabled(const char* name="ROOTS_RAX_PERSIST"){
    auto* v=std::getenv(name);return !v||std::string_view(v)!="0";
}
inline std::string digest(std::string_view value){
    roots::mobile::Sha256 h;h.add(value.data(),value.size());return h.finish();
}
inline fs::path directory(const fs::path& model){
    if(!enabled())return {};
    if(const auto* p=std::getenv("ROOTS_RAX_PERSIST_DIR");p&&*p)return fs::absolute(p);
    auto p=fs::absolute(model);p+=".rax-cache";return p;
}
inline void private_directory(const fs::path& p){
    if(p.empty())return;
    if(fs::create_directories(p))fs::permissions(p,fs::perms::owner_all,fs::perm_options::replace);
#ifdef __linux__
    struct stat st{};
    if(::lstat(p.c_str(),&st)!=0||!S_ISDIR(st.st_mode)||st.st_uid!=::geteuid()||(st.st_mode&0022))
        throw std::runtime_error("RAX cache directory must be owner-controlled");
#endif
}
inline bool atomic_text(const fs::path& path,std::string_view value){
    if(path.empty())return false;
#ifdef __linux__
    auto tmp=path.string()+".tmp.XXXXXX";
    std::vector<char> name(tmp.begin(),tmp.end());name.push_back(0);
    int fd=::mkstemp(name.data());if(fd<0)return false;
    bool ok=true;size_t at=0;
    while(at<value.size()){
        auto n=::write(fd,value.data()+at,value.size()-at);
        if(n<=0){ok=false;break;}at+=size_t(n);
    }
    if(ok&&::fsync(fd)!=0)ok=false;
    if(::close(fd)!=0)ok=false;
    if(ok)ok=::rename(name.data(),path.c_str())==0;
    if(!ok)::unlink(name.data());
    return ok;
#else
    return false;
#endif
}
inline std::string stamp(const fs::path& file){
#ifdef __linux__
    struct stat s{};
    if(::stat(file.c_str(),&s)!=0||!S_ISREG(s.st_mode)||s.st_size<=0)throw std::runtime_error("RAX identity source stat");
    std::ostringstream out;
    out<<s.st_dev<<':'<<s.st_ino<<':'<<s.st_size<<':'<<s.st_mtim.tv_sec<<':'<<s.st_mtim.tv_nsec
       <<':'<<s.st_ctim.tv_sec<<':'<<s.st_ctim.tv_nsec;
    return out.str();
#else
    return std::to_string(fs::file_size(file))+":"+std::to_string(fs::last_write_time(file).time_since_epoch().count());
#endif
}
inline bool hex_digest(std::string_view s){
    return s.size()==64&&std::all_of(s.begin(),s.end(),[](char c){return(c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
// Reuse a locally verified content digest only while the same inode,
// device, size, nanosecond modification and change times remain intact.
// A replaced/rebuilt executable or model is hashed again.
inline std::string content_id(const fs::path& file,const fs::path& root,std::ostream& log){
    const auto before=stamp(file);
    const auto key=digest(fs::absolute(file).string()+"|"+before);
    auto sidecar=root/(key+".sha256");
    if(!root.empty()&&enabled("ROOTS_RAX_IDENTITY_CACHE")){
        std::error_code ec;
        if(fs::file_size(sidecar,ec)==130&&!ec){
            std::ifstream in(sidecar);std::string id,seal;
            if(std::getline(in,id)&&std::getline(in,seal)&&hex_digest(id)&&seal==digest(key+"|"+id)&&stamp(file)==before){
                log<<"roots_rax_cache_identity=metadata_hit file="<<file.filename().string()<<std::endl;
                return id;
            }
        }
    }
    auto id=roots::mobile::sha256_file(file,fs::file_size(file));
    if(stamp(file)!=before)throw std::runtime_error("RAX identity source changed");
    if(!root.empty()&&enabled("ROOTS_RAX_IDENTITY_CACHE"))(void)atomic_text(sidecar,id+"\n"+digest(key+"|"+id)+"\n");
    log<<"roots_rax_cache_identity=content_verified file="<<file.filename().string()<<std::endl;
    return id;
}
inline std::optional<double> read_fraction(const fs::path& file){
    if(file.empty())return {};
    std::error_code ec;auto n=fs::file_size(file,ec);if(ec||n>256)return {};
    std::ifstream in(file);std::string body,seal;
    if(!std::getline(in,body)||!std::getline(in,seal)||seal!=digest(body))return {};
    std::istringstream p(body);std::string magic;double fraction=-1;
    if(!(p>>magic>>fraction)||magic!="RAXPLAN2"||!std::isfinite(fraction)||fraction<0||fraction>1)return {};
    p>>std::ws;if(!p.eof())return {};
    return fraction;
}
inline bool write_fraction(const fs::path& file,double fraction){
    if(file.empty()||!std::isfinite(fraction)||fraction<0||fraction>1)return false;
    std::ostringstream p;p<<"RAXPLAN2 "<<std::setprecision(17)<<fraction;auto body=p.str();
    return atomic_text(file,body+"\n"+digest(body)+"\n");
}
}

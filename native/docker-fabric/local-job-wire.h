#pragma once
// Same-owner local IPC only. No network listener or cross-tenant identity.
// One bounded packet per request/reply; no mutation retry after lost reply.
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <stdexcept>
#include <system_error>

namespace roots::memory::local_job {
inline constexpr std::size_t packet_limit=128*1024;
inline constexpr std::string_view magic="RFJ1";
struct fd {
    int value;
    explicit fd(int v):value(v){if(v<0)throw std::system_error(errno,std::generic_category(),"socket");}
    ~fd(){close(value);}
    fd(const fd&)=delete;fd& operator=(const fd&)=delete;
};
inline void check(bool ok,const char* what){if(!ok)throw std::system_error(errno,std::generic_category(),what);}
struct endpoint {
    sockaddr_un addr{};socklen_t length=0;
    explicit endpoint(std::string_view path){
        if(path.empty()||path.front()!='/'||path.size()>=sizeof(addr.sun_path)||path.find('\0')!=std::string_view::npos)
            throw std::invalid_argument("absolute socket path required");
        addr.sun_family=AF_UNIX;std::memcpy(addr.sun_path,path.data(),path.size());
        length=static_cast<socklen_t>(offsetof(sockaddr_un,sun_path)+path.size()+1);
    }
};
inline bool same_user(int s){
    ucred peer{};socklen_t n=sizeof(peer);
    return getsockopt(s,SOL_SOCKET,SO_PEERCRED,&peer,&n)==0&&n==sizeof(peer)&&peer.uid==geteuid();
}
inline void timeout(int s,int seconds){
    timeval t{seconds,0};
    check(setsockopt(s,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof(t))==0,"receive timeout");
    check(setsockopt(s,SOL_SOCKET,SO_SNDTIMEO,&t,sizeof(t))==0,"send timeout");
}
inline void send(int s,std::string_view p){
    if(p.empty()||p.size()>packet_limit)throw std::length_error("job packet size");
    auto n=::send(s,p.data(),p.size(),MSG_NOSIGNAL);
    check(n>=0,"send job packet");
    if(static_cast<std::size_t>(n)!=p.size())throw std::runtime_error("short job send");
}
inline std::string receive(int s){
    std::string p(packet_limit,'\0');
    auto n=recv(s,p.data(),p.size(),MSG_TRUNC);
    check(n>=0,"receive job packet");
    if(!n||static_cast<std::size_t>(n)>p.size())throw std::runtime_error("invalid job packet");
    p.resize(static_cast<std::size_t>(n));return p;
}
inline std::string read_source(const char* path,std::size_t limit){
    std::ifstream f(path,std::ios::binary|std::ios::ate);auto n=f.tellg();
    if(n<=0||n>static_cast<std::streamoff>(limit))throw std::runtime_error("source unavailable or too large");
    std::string s(static_cast<std::size_t>(n),'\0');f.seekg(0);
    if(!f.read(s.data(),static_cast<std::streamsize>(s.size())))throw std::runtime_error("source read failed");
    return s;
}
inline std::string submit(std::string_view path,std::string_view source){
    if(source.empty()||source.size()>packet_limit-magic.size())throw std::length_error("job source size");
    endpoint ep(path);fd s(socket(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0));timeout(s.value,120);
    check(connect(s.value,reinterpret_cast<const sockaddr*>(&ep.addr),ep.length)==0,"connect owner");
    if(!same_user(s.value))throw std::runtime_error("owner UID mismatch");
    std::string p(magic);p.append(source);send(s.value,p);return receive(s.value);
}
inline void private_directory(std::string_view path){
    auto slash=path.rfind('/');if(slash==std::string_view::npos||slash==0||slash+1==path.size())
        throw std::invalid_argument("socket needs private parent directory");
    std::string parent(path.substr(0,slash));struct stat st{};
    check(lstat(parent.c_str(),&st)==0,"socket directory");
    if(!S_ISDIR(st.st_mode)||st.st_uid!=geteuid()||(st.st_mode&0077))
        throw std::runtime_error("socket directory must be owner-only (0700)");
}
}

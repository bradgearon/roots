#pragma once
// Header-only local client. Does not link CUDA or include pager headers.
// No automatic retries: a lost reply can leave a mutating request ambiguous.
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/time.h>
#include <unistd.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <charconv>
#include <stdexcept>
#include <system_error>
#include <string>
#include <string_view>
#include <sstream>
#include "../memory-fabric/fabric-assembly.h"

namespace roots::memory {
class fabric_runtime_client {
public:
    struct handle {uint64_t id=0, bytes=0;std::string session;};
    struct status_info {
        uint64_t pid=0,allocations=0,fabric_bytes=0,host_cache_bytes=0,budget_bytes=0;
        std::string session;
    };
private:
    sockaddr_un addr_{};
    socklen_t length_=0;
    std::string session_;
    struct fd {
        int value;
        explicit fd(int v):value(v){if(v<0)throw std::system_error(errno,std::generic_category(),"socket");}
        ~fd(){close(value);}
        fd(const fd&)=delete;fd& operator=(const fd&)=delete;
    };
    static void check(bool ok,const char* what){if(!ok)throw std::system_error(errno,std::generic_category(),what);}
    std::string call(const std::string& request) const {
        if(request.size()>assembly::max_request_bytes)throw std::invalid_argument("request too long");
        fd peer(socket(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0));
        timeval timeout{120,0};
        check(setsockopt(peer.value,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout))==0,"receive timeout");
        check(setsockopt(peer.value,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout))==0,"send timeout");
        check(connect(peer.value,reinterpret_cast<const sockaddr*>(&addr_),length_)==0,"connect");
        ucred cred{};socklen_t len=sizeof(cred);
        check(getsockopt(peer.value,SOL_SOCKET,SO_PEERCRED,&cred,&len)==0,"peer credentials");
        if(len!=sizeof(cred)||cred.uid!=geteuid())throw std::runtime_error("runtime peer UID mismatch");
        auto sent=send(peer.value,request.data(),request.size(),MSG_NOSIGNAL);
        check(sent>=0&&static_cast<size_t>(sent)==request.size(),"send packet");
        char buf[2048];
        auto n=recv(peer.value,buf,sizeof(buf),MSG_TRUNC);
        check(n>=0,"receive packet");
        if(n==0||static_cast<size_t>(n)>sizeof(buf))throw std::runtime_error("invalid runtime response");
        std::string response(buf,static_cast<size_t>(n));
        if(!response.starts_with("OK "))throw std::runtime_error(response);
        return response;
    }
    static std::string field(const std::string& response,std::string_view key){
        std::istringstream in(response);
        for(std::string part;in>>part;){
            auto p=part.find('=');
            if(p!=std::string::npos&&std::string_view(part).substr(0,p)==key)return part.substr(p+1);
        }
        throw std::runtime_error("missing response field "+std::string(key));
    }
    static uint64_t integer(const std::string& response,std::string_view key){
        auto s=field(response,key);uint64_t n=0;
        auto p=std::from_chars(s.data(),s.data()+s.size(),n);
        if(p.ec!=std::errc{}||p.ptr!=s.data()+s.size())throw std::runtime_error("invalid numeric response");
        return n;
    }
    std::string guarded(const std::string& cmd) const {return call("at "+session_+" "+cmd);}
    std::string id(const handle& h) const {
        if(!h.id||h.session!=session_)throw std::invalid_argument("stale or foreign runtime handle");
        return std::to_string(h.id);
    }
public:
    explicit fabric_runtime_client(std::string_view name="dev"){
        if(name.empty()||name.size()>48||name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string_view::npos)
            throw std::invalid_argument("invalid runtime name");
        const auto label="roots-fabric-"+std::to_string(geteuid())+"-"+std::string(name);
        if(label.size()>=sizeof(addr_.sun_path))throw std::invalid_argument("socket name too long");
        addr_.sun_family=AF_UNIX;std::memcpy(addr_.sun_path+1,label.data(),label.size());
        length_=static_cast<socklen_t>(offsetof(sockaddr_un,sun_path)+1+label.size());
        session_=field(call("status"),"session");
        if(session_.size()!=32||session_.find_first_not_of("0123456789abcdef")!=std::string::npos)
            throw std::runtime_error("invalid runtime session");
    }
    status_info status() const {
        const auto s=guarded("status");
        return {integer(s,"pid"),integer(s,"allocations"),integer(s,"fabric_bytes"),
                integer(s,"host_cache_bytes"),integer(s,"budget_bytes"),field(s,"session")};
    }
    handle allocate_mib(unsigned mib) const {
        const auto s=guarded("alloc "+std::to_string(mib));
        return {integer(s,"id"),integer(s,"bytes"),session_};
    }
    std::string increment(const handle& h,unsigned rounds=1) const {
        return guarded("inc "+id(h)+" "+std::to_string(rounds));
    }
    // Versioned little-endian SDK wire format. Session checked on both ends.
    std::string execute(const handle& h,const std::vector<assembly::instruction>& program) const {
        (void)id(h);
        return call(assembly::encode(session_,h.id,program));
    }
    std::string gemm(const handle& a,const handle& b,const handle& c,assembly::matrix_shape shape,
                     assembly::matrix_route route=assembly::matrix_route::automatic) const {
        shape.validate();
        const char* name=nullptr;
        switch(route){
        case assembly::matrix_route::automatic:name="auto";break;
        case assembly::matrix_route::tensor:name="tensor";break;
        case assembly::matrix_route::scalar:name="scalar";break;
        default:throw std::invalid_argument("invalid matrix route");
        }
        return guarded("gemm "+id(a)+" "+id(b)+" "+id(c)+" "+std::to_string(shape.m)+" "+
                       std::to_string(shape.n)+" "+std::to_string(shape.k)+" "+name);
    }
    uint32_t peek(const handle& h,uint64_t index) const {
        return static_cast<uint32_t>(integer(guarded("peek "+id(h)+" "+std::to_string(index)),"value"));
    }
    void poke(const handle& h,uint64_t index,uint32_t value) const {
        guarded("poke "+id(h)+" "+std::to_string(index)+" "+std::to_string(value));
    }
    void verify(const handle& h,uint32_t expected) const {
        guarded("verify "+id(h)+" "+std::to_string(expected));
    }
    void release(const handle& h) const {guarded("free "+id(h));}
    std::string reclaim() const {return guarded("reclaim");}
};
}

#pragma once
#include "memory-fabric.h"
#include <chrono>
#include <functional>
namespace roots::memory::rpc {
using packet=std::vector<unsigned char>;
constexpr bytes max_chunk=1024*1024;
constexpr std::size_t request_size=32,response_size=16,max_window=16;
enum class op:unsigned char {describe=1,read=2,close=3};
enum class status:unsigned char {ok=0,invalid=1,denied=2,unavailable=3};
inline void put64(packet& p,std::size_t at,bytes v){for(unsigned i=0;i<8;++i)p.at(at+i)=static_cast<unsigned char>(v>>(i*8));}
inline bytes get64(const packet& p,std::size_t at){bytes v=0;for(unsigned i=0;i<8;++i)v|=bytes(p.at(at+i))<<(i*8);return v;}
inline packet request(op code,bytes lease,bytes offset=0,bytes count=0){
    packet p(request_size);p[0]='R';p[1]='M';p[2]=1;p[3]=static_cast<unsigned char>(code);
    put64(p,8,lease);put64(p,16,offset);put64(p,24,count);return p;
}
inline packet response(status code,bytes value=0){
    packet p(response_size);p[0]='R';p[1]='M';p[2]=1;p[3]=static_cast<unsigned char>(code);put64(p,8,value);return p;
}
inline bool header(const packet& p){return p.size()>=8&&p[0]=='R'&&p[1]=='M'&&p[2]==1&&p[4]==0&&p[5]==0&&p[6]==0&&p[7]==0;}
class service {
    using clock=std::chrono::steady_clock;
    struct lease{std::string peer;address a;bytes length;clock::time_point expiry;};
    fabric& f_;
    std::mutex mutex_;
    std::unordered_map<bytes,lease> leases_;
    bytes next_=1;
    std::size_t limit_;
public:
    explicit service(fabric& f,std::size_t max_leases=128):f_(f),limit_(max_leases){if(!limit_)throw std::invalid_argument("lease capacity");}
    // Trusted owner only. peer comes from the authenticated transport,
    // never a field in the request. Lease IDs are identifiers, not secrets.
    bytes grant(std::string peer,address a,bytes n,std::chrono::seconds ttl){
        if(peer.empty()||peer.size()>256||!n||ttl<=std::chrono::seconds(0)||ttl>std::chrono::hours(1))throw std::invalid_argument("lease");
        std::lock_guard<std::mutex> lock(mutex_);
        auto now=clock::now();for(auto i=leases_.begin();i!=leases_.end();)if(i->second.expiry<=now)i=leases_.erase(i);else ++i;
        if(n>f_.remaining(a)||leases_.size()>=limit_||next_==UINT64_MAX)throw std::runtime_error("lease rejected");
        auto id=next_++;leases_.emplace(id,lease{std::move(peer),std::move(a),n,now+ttl});return id;
    }
    void revoke(bytes id){std::lock_guard<std::mutex> lock(mutex_);leases_.erase(id);}
    void revoke_peer(const std::string& peer){std::lock_guard<std::mutex> lock(mutex_);for(auto i=leases_.begin();i!=leases_.end();)if(i->second.peer==peer)i=leases_.erase(i);else ++i;}
    packet handle(const std::string& authenticated_peer,const packet& p){
        if(p.size()!=request_size||!header(p)||authenticated_peer.empty())return response(status::invalid);
        const auto code=static_cast<op>(p[3]);const auto id=get64(p,8),offset=get64(p,16),n=get64(p,24);
        if((code!=op::describe&&code!=op::read&&code!=op::close)||
           (code!=op::read&&(offset||n))||(code==op::read&&(!n||n>max_chunk)))return response(status::invalid);
        std::lock_guard<std::mutex> lock(mutex_);auto i=leases_.find(id);
        if(i==leases_.end()||i->second.peer!=authenticated_peer)return response(status::denied);
        if(i->second.expiry<=clock::now()){leases_.erase(i);return response(status::denied);}
        if(code==op::close){leases_.erase(i);return response(status::ok);}
        const auto& l=i->second;
        try {
            if(l.length>f_.remaining(l.a))return response(status::unavailable);
            if(code==op::describe)return response(status::ok,l.length);
            check_range(l.length,offset,n);
            auto out=response(status::ok,n);out.resize(response_size+host_size(n));
            f_.download(fabric::offset(l.a,offset),out.data()+response_size,host_size(n));return out;
        }catch(const std::exception&){return response(status::unavailable);}
    }
};
// Exchange must use an authenticated, integrity-protected peer session,
// enforce receive size before allocation, and have a deadline. One
// request/response at a time. Never route untrusted bytes to a physical address.
using exchange=std::function<packet(const packet&)>;
inline bytes checked_response(const packet& p,bytes payload){
    if(!header(p)||p[3]!=static_cast<unsigned char>(status::ok)||payload>max_chunk||p.size()!=response_size+host_size(payload))
        throw std::runtime_error("memory RPC rejected");
    return get64(p,8);
}
inline address pull(fabric& local,const std::string& hw,bytes lease,const exchange& send,bytes max_object,bytes chunk=max_chunk){
    if(!chunk||chunk>max_chunk||!max_object)throw std::invalid_argument("RPC import limit");
    const auto n=checked_response(send(request(op::describe,lease)),0);
    if(!n||n>max_object)throw std::length_error("RPC object too large");
    auto a=local.allocate(hw,n);
    try {
        for(bytes at=0;at<n;){
            auto k=std::min(chunk,n-at);auto p=send(request(op::read,lease,at,k));
            if(checked_response(p,k)!=k)throw std::runtime_error("RPC length mismatch");
            local.upload(fabric::offset(a,at),p.data()+response_size,host_size(k));at+=k;
        }
        if(checked_response(send(request(op::close,lease)),0)!=0)throw std::runtime_error("RPC close");
    }catch(...){local.release(a);throw;}
    return a;
}
 // Ordered window transport: send up to 16 requests before collecting
 // replies in exactly the same order. A failed exchange abandons the
 // session. The callback enforces transport byte caps and deadlines.
using window_exchange=std::function<std::vector<packet>(const std::vector<packet>&)>;
// Same RM protocol for a caller-owned destination. On failure the
// destination may be partial and must not be published. The trusted
// transport supplies authentication, integrity, deadlines and byte caps.
inline void read_windowed_into(fabric& local,const address& a,bytes n,bytes lease,
        const window_exchange& send,bytes chunk=max_chunk,std::size_t width=8){
    if(!lease||!send||!n||!chunk||chunk>max_chunk||!width||width>max_window||n>local.remaining(a))
        throw std::invalid_argument("RPC destination/window limit");
    auto single=[&](packet p){auto r=send({std::move(p)});if(r.size()!=1)throw std::runtime_error("RPC reply count");return std::move(r.front());};
    if(checked_response(single(request(op::describe,lease)),0)!=n)
        throw std::runtime_error("RPC immutable extent mismatch");
    for(bytes at=0;at<n;){
        std::vector<packet> requests;std::vector<bytes> sizes;
        bytes next=at;
        while(requests.size()<width&&next<n){auto k=std::min(chunk,n-next);requests.push_back(request(op::read,lease,next,k));sizes.push_back(k);next+=k;}
        auto replies=send(requests);
        if(replies.size()!=requests.size())throw std::runtime_error("RPC window reply count");
        for(std::size_t i=0;i<replies.size();++i)if(checked_response(replies[i],sizes[i])!=sizes[i])throw std::runtime_error("RPC window length");
        for(std::size_t i=0;i<replies.size();++i){local.upload(fabric::offset(a,at),replies[i].data()+response_size,host_size(sizes[i]));at+=sizes[i];}
    }
    if(checked_response(single(request(op::close,lease)),0)!=0)throw std::runtime_error("RPC close");
}
inline address pull_windowed(fabric& local,const std::string& hw,bytes lease,
        const window_exchange& send,bytes max_object,bytes chunk=max_chunk,std::size_t width=8){
    if(!chunk||chunk>max_chunk||!max_object||!width||width>max_window)throw std::invalid_argument("RPC window limit");
    auto single=[&](packet p){auto r=send({std::move(p)});if(r.size()!=1)throw std::runtime_error("RPC reply count");return std::move(r.front());};
    const auto n=checked_response(single(request(op::describe,lease)),0);
    if(!n||n>max_object)throw std::length_error("RPC object too large");
    auto a=local.allocate(hw,n);
    try{
        for(bytes at=0;at<n;){
            std::vector<packet> requests;std::vector<bytes> sizes;
            bytes next=at;
            while(requests.size()<width&&next<n){auto k=std::min(chunk,n-next);requests.push_back(request(op::read,lease,next,k));sizes.push_back(k);next+=k;}
            auto replies=send(requests);
            if(replies.size()!=requests.size())throw std::runtime_error("RPC window reply count");
            for(std::size_t i=0;i<replies.size();++i)if(checked_response(replies[i],sizes[i])!=sizes[i])throw std::runtime_error("RPC window length");
            for(std::size_t i=0;i<replies.size();++i){local.upload(fabric::offset(a,at),replies[i].data()+response_size,host_size(sizes[i]));at+=sizes[i];}
        }
        if(checked_response(single(request(op::close,lease)),0)!=0)throw std::runtime_error("RPC close");
    }catch(...){local.release(a);throw;}
    return a;
}
}

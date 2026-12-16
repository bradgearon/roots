#pragma once
// Separate execution capability: existing RM read leases cannot execute.
// Transport must authenticate the peer, bound frames, and enforce deadlines.
#include "memory-rpc.h"

namespace roots::memory::execution_rpc {
using rpc::packet;
using rpc::status;
using sum_backend=std::function<uint64_t(fabric&,const address&,bytes)>;
inline constexpr bytes max_range=64ull*1024*1024;
inline constexpr unsigned max_calls=64;
inline packet request(bytes lease,bytes offset,bytes count){
    packet p(rpc::request_size);p[0]='R';p[1]='X';p[2]=1;p[3]=1;
    rpc::put64(p,8,lease);rpc::put64(p,16,offset);rpc::put64(p,24,count);return p;
}
inline packet response(status code,bytes value=0){
    auto p=rpc::response(code,value);p[1]='X';return p;
}
inline bool header(const packet& p){
    return p.size()>=8&&p[0]=='R'&&p[1]=='X'&&p[2]==1&&p[4]==0&&p[5]==0&&p[6]==0&&p[7]==0;
}
inline uint64_t sum(const rpc::exchange& send,bytes lease,bytes offset,bytes count){
    if(!lease||offset%4||!count||count%4||count>max_range)throw std::invalid_argument("execution range");
    auto p=send(request(lease,offset,count));
    if(p.size()!=rpc::response_size||!header(p)||p[3]!=static_cast<unsigned char>(status::ok))
        throw std::runtime_error("execution RPC rejected");
    return rpc::get64(p,8);
}
// Portable reference only. Explicit RAM backend, never silently read back VRAM.
inline uint64_t ram_sum(fabric& f,const address& a,bytes n){
    if(a.space!=address_space::system_memory||a.offset%4||!n||n%4||n>max_range)
        throw std::invalid_argument("RAM sum geometry");
    uint64_t result=0;
    f.with_allocations({{a,n,false}},[&](const std::vector<fabric::native_span>& spans){
        const auto& s=spans.front();std::vector<unsigned char> chunk(64*1024);
        for(bytes at=0;at<n;){
            const auto len=host_size(std::min<bytes>(chunk.size(),n-at));
            s.data->read(s.offset+at,chunk.data(),len);
            for(size_t i=0;i<len;i+=4){
                uint32_t v=0;for(unsigned j=0;j<4;++j)v|=uint32_t(chunk[i+j])<<(8*j);
                result+=v;
            }
            at+=len;
        }
    });return result;
}
class service {
    using clock=std::chrono::steady_clock;
    struct lease {std::string peer;address base;bytes length;unsigned remaining;clock::time_point expires;};
    fabric& f_;
    sum_backend backend_;
    std::mutex mutex_;
    std::unordered_map<bytes,lease> leases_;
    bytes next_=1;
    size_t limit_;
public:
    explicit service(fabric& f,sum_backend backend,size_t limit=128)
        :f_(f),backend_(std::move(backend)),limit_(limit){
        if(!backend_||!limit_||limit_>1024)throw std::invalid_argument("execution service configuration");
    }
    // Only trusted owner code may grant immutable ranges. Allocation must
    // remain live and immutable until expiry/revocation. Backend must be
    // synchronous and revalidate the exact address under the fabric lock.
    bytes grant(std::string peer,address base,bytes n,unsigned calls,std::chrono::seconds ttl){
        if(peer.empty()||peer.size()>256||base.offset%4||!n||n%4||n>max_range||
           !calls||calls>max_calls||ttl<=std::chrono::seconds(0)||ttl>std::chrono::hours(1))
            throw std::invalid_argument("execution grant");
        std::lock_guard<std::mutex> l(mutex_);auto now=clock::now();
        for(auto i=leases_.begin();i!=leases_.end();)if(i->second.expires<=now)i=leases_.erase(i);else ++i;
        if(n>f_.remaining(base)||leases_.size()>=limit_||next_==UINT64_MAX)throw std::runtime_error("execution grant rejected");
        auto id=next_++;leases_.emplace(id,lease{std::move(peer),std::move(base),n,calls,now+ttl});return id;
    }
    void revoke(bytes id){std::lock_guard<std::mutex> l(mutex_);leases_.erase(id);}
    void revoke_peer(const std::string& peer){
        std::lock_guard<std::mutex> l(mutex_);
        for(auto i=leases_.begin();i!=leases_.end();)if(i->second.peer==peer)i=leases_.erase(i);else ++i;
    }
    packet handle(const std::string& authenticated_peer,const packet& p){
        if(p.size()!=rpc::request_size||!header(p)||p[3]!=1||authenticated_peer.empty())return execution_rpc::response(status::invalid);
        const auto id=rpc::get64(p,8),offset=rpc::get64(p,16),n=rpc::get64(p,24);
        if(!id||offset%4||!n||n%4||n>max_range)return execution_rpc::response(status::invalid);
        std::lock_guard<std::mutex> l(mutex_);auto i=leases_.find(id);
        if(i==leases_.end()||i->second.peer!=authenticated_peer)return execution_rpc::response(status::denied);
        if(i->second.expires<=clock::now()){leases_.erase(i);return execution_rpc::response(status::denied);}
        auto& g=i->second;
        if(offset>g.length||n>g.length-offset)return execution_rpc::response(status::denied);
        auto src=fabric::offset(g.base,offset);
        if(!--g.remaining)leases_.erase(i);
        try{return execution_rpc::response(status::ok,backend_(f_,src,n));}
        catch(const std::exception&){return execution_rpc::response(status::unavailable);}
    }
};
}

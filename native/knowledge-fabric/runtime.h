#pragma once
// First CPU qualification of Roots reference objects, query interrupts and
// lossless state pages. No network, model mutation or external SQL authority.
#include "../memory-fabric/transfer-compression/compression-assembly.h"
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <istream>
#include <ostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
namespace roots::knowledge {
namespace rcp=roots::memory::compression;
using word=std::uint32_t;
using u64=std::uint64_t;
using identity=std::array<unsigned char,32>;
inline constexpr word max_records=1000000,max_fragment=65536,max_state_words=1u<<24;
inline void need(bool ok,const char* message){if(!ok)throw std::invalid_argument(message);}
inline u64 read_le(std::istream& in,unsigned n){
    u64 v=0;for(unsigned i=0;i<n;++i){auto c=in.get();need(c!=std::char_traits<char>::eof(),"truncated binary record");v|=u64(static_cast<unsigned char>(c))<<(8*i);}return v;
}
inline void write_le(std::ostream& out,u64 v,unsigned n){
    for(unsigned i=0;i<n;++i)out.put(static_cast<char>((v>>(8*i))&255));
    if(!out)throw std::runtime_error("binary write failed");
}
inline void check_identity(const identity& id){
    need(std::any_of(id.begin(),id.end(),[](auto x){return x!=0;}),"missing identity digest");
}
// RKI1: 40-byte header; 24 bytes per sorted ID. Offsets are in uint32 tokens,
// not bytes. The separate immutable token store is not loaded by load().
struct entry {word id,count;u64 offset,signature;};
inline constexpr u64 index_header_bytes=40,index_entry_bytes=24;
class index {
    identity tokenizer_;
    std::vector<entry> entries_;
public:
    index(identity tokenizer,std::vector<entry> records,u64 token_count)
        :tokenizer_(tokenizer),entries_(std::move(records)){
        check_identity(tokenizer_);need(entries_.size()<=max_records,"index record limit");
        word prev=0;
        for(const auto& e:entries_){
            need(e.id>prev&&e.count&&e.count<=max_fragment&&e.offset<=token_count&&e.count<=token_count-e.offset,"invalid index entry");
            prev=e.id;
        }
    }
    static index load(std::istream& in,u64 token_count,const identity& expected){
        need(read_le(in,4)==0x31494b52u,"RKI1 magic");
        const auto n=read_le(in,4);need(n<=max_records,"index record limit");
        identity got{};for(auto& x:got)x=static_cast<unsigned char>(read_le(in,1));
        need(got==expected,"tokenizer digest mismatch");
        std::vector<entry> records;records.reserve(static_cast<size_t>(n));
        for(u64 i=0;i<n;++i){
            const auto id=word(read_le(in,4)),count=word(read_le(in,4));
            const auto offset=read_le(in,8),signature=read_le(in,8);
            records.push_back({id,count,offset,signature});
        }
        need(in.peek()==std::char_traits<char>::eof()&&!in.bad(),"trailing index bytes");
        return index(got,std::move(records),token_count);
    }
    void save(std::ostream& out)const{
        write_le(out,0x31494b52u,4);write_le(out,entries_.size(),4);
        for(auto x:tokenizer_)write_le(out,x,1);
        for(const auto& e:entries_){write_le(out,e.id,4);write_le(out,e.count,4);write_le(out,e.offset,8);write_le(out,e.signature,8);}
    }
    const entry& find(word id)const{
        auto it=std::lower_bound(entries_.begin(),entries_.end(),id,[](const entry& e,word x){return e.id<x;});
        if(it==entries_.end()||it->id!=id)throw std::out_of_range("knowledge ID absent");
        return *it;
    }
    // Small-index candidate scan, not a trained semantic encoder or ANN.
    std::vector<word> nearest(u64 signature,size_t k)const{
        need(k>0&&k<=64,"candidate limit");
        std::vector<std::pair<int,word>> best;best.reserve(k+1);
        for(const auto& e:entries_){
            const auto candidate=std::pair{std::popcount(signature^e.signature),e.id};
            if(best.size()==k&&candidate>=best.back())continue;
            best.insert(std::lower_bound(best.begin(),best.end(),candidate),candidate);
            if(best.size()>k)best.pop_back();
        }
        std::vector<word> ids;for(const auto& x:best)ids.push_back(x.second);return ids;
    }
    u64 bytes()const{return index_header_bytes+index_entry_bytes*entries_.size();}
};
inline u64 token_store_words(std::istream& in){
    in.seekg(0,std::ios::end);const auto end=in.tellg();
    need(end>=0&&static_cast<u64>(end)%4==0,"invalid token store extent");
    return static_cast<u64>(end)/4;
}
inline std::vector<word> resolve(std::istream& store,const index& idx,word id,word limit,word vocab){
    const auto& e=idx.find(id);
    need(e.count<=limit&&vocab>0,"fragment token budget");
    need(e.offset<=u64((std::numeric_limits<std::streamoff>::max)())/4,"offset overflow");
    store.clear();store.seekg(static_cast<std::streamoff>(e.offset*4),std::ios::beg);
    need(bool(store),"token seek failed");
    std::vector<word> tokens;tokens.reserve(e.count);
    for(word i=0;i<e.count;++i){const auto v=word(read_le(store,4));need(v<vocab,"token outside vocabulary");tokens.push_back(v);}
    return tokens;
}
// An owner-side control channel, NOT a parser for arbitrary generated prose.
// IDs address pre-authorized descriptors; no raw prompt or URL is sent.
enum class source {local,mesh,internet,sql};
struct request {source from;word id;};
inline unsigned source_bit(source s){
    const auto v=static_cast<unsigned>(s);need(v<4,"unknown query source");return 1u<<v;
}
inline request parse_query(std::string_view frame){
    need(frame.size()<=64&&frame.starts_with("QUERY "),"invalid query frame");
    frame.remove_prefix(6);const auto at=frame.find(' ');need(at!=frame.npos,"missing query ID");
    auto name=frame.substr(0,at);frame.remove_prefix(at+1);
    source from;
    if(name=="LOCAL")from=source::local;else if(name=="MESH")from=source::mesh;
    else if(name=="INTERNET")from=source::internet;else if(name=="SQL")from=source::sql;
    else throw std::invalid_argument("unknown query source");
    word id=0;auto p=std::from_chars(frame.data(),frame.data()+frame.size(),id);
    need(id&&p.ec==std::errc{}&&p.ptr==frame.data()+frame.size(),"invalid query ID");return {from,id};
}
enum class query_state {queued,running,ready,failed,canceled};
struct receipt {source from;word id;std::string provenance;std::vector<word> tokens;};
struct grant {unsigned sources=1;word max_live=8,max_total=32,max_tokens=2048,vocab=0;};
struct dispatch {u64 ticket;request query;word token_limit;};
// Single scheduler-thread state machine; providers perform asynchronous work
// outside it and marshal completions back. No I/O runs in submit or poll.
// Cancel removes the result entitlement; a running slot stays charged until
// its provider retires, even if the result is no longer wanted.
class broker {
    struct slot {request query;query_state state=query_state::queued;bool inflight=false;std::optional<receipt> result;};
    grant grant_;std::map<u64,slot> slots_;u64 next_=1;word issued_=0;
    slot& get(u64 ticket){auto it=slots_.find(ticket);if(it==slots_.end())throw std::out_of_range("unknown query ticket");return it->second;}
public:
    explicit broker(grant g):grant_(g){
        need(g.sources&&!(g.sources&~15u)&&g.max_live&&g.max_live<=64&&g.max_total&&g.max_total<=4096&&g.max_tokens&&g.max_tokens<=max_fragment&&g.vocab,"invalid query grant");
    }
    u64 submit(request q){
        need(q.id&&(grant_.sources&source_bit(q.from)),"query source not granted");
        need(slots_.size()<grant_.max_live&&issued_<grant_.max_total,"query budget exhausted");
        const auto t=next_++;slots_.emplace(t,slot{q,query_state::queued,false,std::nullopt});++issued_;return t;
    }
    std::optional<dispatch> claim(){
        for(auto& [t,s]:slots_)if(s.state==query_state::queued){
            s.state=query_state::running;s.inflight=true;return dispatch{t,s.query,grant_.max_tokens};
        }return std::nullopt;
    }
    query_state poll(u64 t){return get(t).state;}
    // The adapter is trusted to enforce source ACLs and provenance. Neither a
    // ticket nor the model's requested ID confers permission to access data.
    bool complete(u64 t,receipt r){
        auto it=slots_.find(t);if(it==slots_.end()||!it->second.inflight)return false;
        auto& s=it->second;s.inflight=false;
        if(s.state==query_state::canceled){slots_.erase(it);return false;}
        if(r.from!=s.query.from||r.id!=s.query.id||r.provenance.empty()||r.provenance.size()>1024||r.tokens.size()>grant_.max_tokens||
           std::any_of(r.tokens.begin(),r.tokens.end(),[&](word x){return x>=grant_.vocab;})){
            s.state=query_state::failed;return false;
        }
        s.result=std::move(r);s.state=query_state::ready;return true;
    }
    void fail(u64 t){
        auto it=slots_.find(t);if(it==slots_.end()||!it->second.inflight)return;
        if(it->second.state==query_state::canceled){slots_.erase(it);return;}
        it->second.inflight=false;it->second.state=query_state::failed;
    }
    void cancel(u64 t){
        auto& s=get(t);if(s.inflight){s.state=query_state::canceled;s.result.reset();}else slots_.erase(t);
    }
    receipt take(u64 t){
        auto& s=get(t);need(s.state==query_state::ready,"query not ready");
        auto r=std::move(*s.result);slots_.erase(t);return r;
    }
};
// Model/layout identity must be computed by the engine over the exact
// model, tokenizer, state layout and serialization version. The opaque
// words must include any sampler/recurrent/position state needed to resume.
class state_pages {
    struct page {
        word count=0;std::vector<word> raw;std::optional<rcp::image> packed;
        explicit page(const std::vector<word>& v):count(word(v.size())){
            auto p=rcp::execute(rcp::pack_u32{count},v);
            if(p.bytes()<v.size()*sizeof(word))packed=std::move(p);else raw=v;
        }
        u64 bytes()const{return packed?packed->bytes():raw.size()*sizeof(word);}
        std::vector<word> read()const{return packed?rcp::execute(rcp::unpack_u32{0,1},*packed):raw;}
    };
    identity key_;word words_=0;std::vector<std::shared_ptr<const page>> pages_;
public:
    explicit state_pages(identity key):key_(key){check_identity(key_);}
    word words()const{return words_;}
    size_t page_count()const{return pages_.size();}
    state_pages fork()const{return *this;}
    void append(const std::vector<word>& input){
        need(input.size()<=max_state_words-words_,"state limit");if(input.empty())return;
        auto next=pages_;size_t i=0;
        if(!next.empty()&&next.back()->count<rcp::page_words){
            auto tail=next.back()->read();const auto n=std::min(input.size(),size_t(rcp::page_words)-tail.size());
            tail.insert(tail.end(),input.begin(),input.begin()+n);next.back()=std::make_shared<const page>(tail);i=n;
        }
        for(;i<input.size();){
            auto n=std::min(size_t(rcp::page_words),input.size()-i);
            next.push_back(std::make_shared<const page>(std::vector<word>(input.begin()+i,input.begin()+i+n)));i+=n;
        }
        pages_=std::move(next);words_+=word(input.size());
    }
    std::vector<word> read_page(size_t i,const identity& expected)const{
        need(expected==key_,"state identity mismatch");return pages_.at(i)->read();
    }
    std::vector<word> restore(const identity& expected)const{
        need(expected==key_,"state identity mismatch");
        std::vector<word> out;out.reserve(words_);
        for(const auto& p:pages_){auto v=p->read();out.insert(out.end(),v.begin(),v.end());}return out;
    }
    u64 payload_bytes()const{u64 n=0;for(const auto& p:pages_)n+=p->bytes();return n;}
    size_t shared_pages(const state_pages& other)const{
        size_t n=0;for(size_t i=0;i<std::min(pages_.size(),other.pages_.size());++i)if(pages_[i]==other.pages_[i])++n;return n;
    }
};
// Compiler contract: a backend advertises a *qualified* operation and
// conservative error/peak bytes. A plan never infers support from a codec name.
enum class format {raw,rcp1,rac1,rax1,rvq1,reference};
enum class operation {resolve,dot,matvec,attention,restore};
enum class execution {direct,decode_window,transcode,materialize,remote,query};
struct route {format repr;operation op;execution mode;bool qualified;u64 peak_bytes;double error,estimated_us;};
inline std::optional<route> select_route(operation op,const std::vector<route>& candidates,u64 budget,double error_limit,bool remote_allowed=false){
    need(budget&&std::isfinite(error_limit)&&error_limit>=0,"invalid execution budget");
    std::optional<route> best;
    for(const auto& c:candidates){
        if(!c.qualified||c.op!=op||!c.peak_bytes||c.peak_bytes>budget||!std::isfinite(c.error)||c.error<0||c.error>error_limit||
            !std::isfinite(c.estimated_us)||c.estimated_us<0||(!remote_allowed&&c.mode==execution::remote))continue;
        if(!best||std::tie(c.estimated_us,c.peak_bytes)<std::tie(best->estimated_us,best->peak_bytes))best=c;
    }
    return best;
}
}

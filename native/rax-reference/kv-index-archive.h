#pragma once
// IGFBP2-inspired persistent metadata. No addresses or owner generations
// are serialized. A verified sealed payload is bound to its current PageId
// once at seal/restore, never rehashed per attention query.
#include "kv-attention-index.h"
#include "portable-sha256.h"
#include "persistent-memo.h"
#include <optional>
#include <bit>
namespace roots::rax2::kv::index {
inline bool digest_valid(std::string_view d){
    return d.size()==64&&std::all_of(d.begin(),d.end(),[](char c){
        return (c>='0'&&c<='9')||(c>='a'&&c<='f');
    });
}
inline void hash_word(roots::mobile::Sha256& hash,std::uint64_t value){
    std::uint8_t bytes[8];
    for(unsigned i=0;i<8;++i)bytes[i]=std::uint8_t(value>>(8*i));
    hash.add(bytes,8);
}
struct PageIdentity {
    std::string model; // trusted complete model/numerical identity, SHA-256
    std::uint64_t position_policy=0,numerical_policy=0;
    bool valid()const{return digest_valid(model)&&position_policy&&numerical_policy;}
};
struct IndexedPage {
    std::string content;
    Bounds bounds;
    std::uint32_t value_dims=0;
    IndexedPage(std::string digest,Bounds state,std::uint32_t dv):
        content(std::move(digest)),bounds(std::move(state)),value_dims(dv){}
};
class Archive {
    // Canonical wire record: 24-byte header, 64-byte digest, norm and
    // fixed-width extrema. All inactive dimensions are zero padding.
    static constexpr std::uint32_t magic=0x3149564bu; // KVI1
    static constexpr std::size_t header=96;
    PageIdentity identity_;
    unsigned dims_,slots_;
    std::vector<std::optional<IndexedPage>> records_;
    std::vector<bool> dirty_;
    std::unique_ptr<persist::Store> store_;
    std::size_t cursor_=0;
    std::uint64_t restored_=0,hits_=0,misses_=0;
    std::size_t extent()const{return header+std::size_t(dims_)*16;}
    static void put32(persist::Bytes& b,std::size_t off,std::uint32_t v){
        for(unsigned i=0;i<4;++i)b[off+i]=std::uint8_t(v>>(i*8));
    }
    static std::uint32_t get32(const persist::Bytes& b,std::size_t off){
        std::uint32_t v=0;for(unsigned i=0;i<4;++i)v|=std::uint32_t(b[off+i])<<(i*8);return v;
    }
    static void put64(persist::Bytes& b,std::size_t off,double v){
        const auto bits=std::bit_cast<std::uint64_t>(v);
        for(unsigned i=0;i<8;++i)b[off+i]=std::uint8_t(bits>>(i*8));
    }
    static double get64(const persist::Bytes& b,std::size_t off){
        std::uint64_t v=0;for(unsigned i=0;i<8;++i)v|=std::uint64_t(b[off+i])<<(i*8);
        return std::bit_cast<double>(v);
    }
    bool valid(const IndexedPage& p)const{
        const auto& b=p.bounds;
        if(!digest_valid(p.content)||!b.tokens||b.low.empty()||b.low.size()>dims_||
            b.low.size()!=b.high.size()||!p.value_dims||p.value_dims>dims_||
            !std::isfinite(b.value_norm)||b.value_norm<0)return false;
        for(std::size_t i=0;i<b.low.size();++i)
            if(!std::isfinite(b.low[i])||!std::isfinite(b.high[i])||b.low[i]>b.high[i])return false;
        return true;
    }
    persist::Bytes encode(const IndexedPage& p)const{
        persist::Bytes b(extent(),0);
        put32(b,0,magic);put32(b,4,1);put32(b,8,p.bounds.tokens);
        put32(b,12,unsigned(p.bounds.low.size()));put32(b,16,p.value_dims);
        std::memcpy(b.data()+24,p.content.data(),64);
        put64(b,88,p.bounds.value_norm);
        for(std::size_t i=0;i<p.bounds.low.size();++i){
            put64(b,header+8*i,p.bounds.low[i]);
            put64(b,header+8*(dims_+i),p.bounds.high[i]);
        }
        return b;
    }
    std::optional<IndexedPage> decode(const persist::Bytes& b)const{
        if(b.size()!=extent()||get32(b,0)!=magic||get32(b,4)!=1||get32(b,20))return {};
        const auto n=get32(b,8),dk=get32(b,12),dv=get32(b,16);
        if(!n||!dk||dk>dims_||!dv||dv>dims_)return {};
        // Placeholder is never exposed. Lookup must bind a current PageId.
        Bounds state(PageId{1,0,1,0,0,0},dk);
        state.tokens=n;state.value_norm=get64(b,88);
        for(unsigned i=0;i<dk;++i){
            state.low[i]=get64(b,header+8*i);
            state.high[i]=get64(b,header+8*(dims_+i));
        }
        IndexedPage p(std::string(reinterpret_cast<const char*>(b.data()+24),64),std::move(state),dv);
        if(!valid(p))return {};
        return p;
    }
    unsigned slot(std::string_view key)const noexcept{
        return unsigned(persist::checksum(key.data(),key.size())%slots_);
    }
    std::string content_key(const PageDescriptor& p,const std::int64_t* positions,
                            const double* keys,const double* values)const{
        if(!p.sealed||!p.id.valid()||!p.tokens||!p.key_dims||p.key_dims>dims_||
            !p.value_dims||p.value_dims>dims_||!positions||!keys||!values||
            p.tokens>attention::page_tokens)
            throw std::invalid_argument("sealed KV index input");
        // Reference inputs are canonical decoded post-position values,
        // NOT pointer values, padding, or mutable backing addresses.
        roots::mobile::Sha256 h;
        constexpr std::string_view domain="ROOTS-KV-INDEX-CANONICAL-V1";
        h.add(domain.data(),domain.size());h.add(identity_.model.data(),identity_.model.size());
        for(auto word:{identity_.position_policy,identity_.numerical_policy,
                std::uint64_t(p.id.layer),std::uint64_t(p.id.key_head),std::uint64_t(p.id.value_head),
                std::uint64_t(p.tokens),std::uint64_t(p.key_dims),std::uint64_t(p.value_dims),
                std::uint64_t(p.key_encoding),std::uint64_t(p.value_encoding)})hash_word(h,word);
        for(unsigned t=0;t<p.tokens;++t){
            hash_word(h,std::uint64_t(positions[t]));
            for(unsigned d=0;d<p.key_dims;++d){
                const auto x=keys[std::size_t(t)*p.key_dims+d];
                if(!std::isfinite(x))throw std::invalid_argument("nonfinite sealed key");
                hash_word(h,std::bit_cast<std::uint64_t>(x));
            }
            for(unsigned d=0;d<p.value_dims;++d){
                const auto x=values[std::size_t(t)*p.value_dims+d];
                if(!std::isfinite(x))throw std::invalid_argument("nonfinite sealed value");
                hash_word(h,std::bit_cast<std::uint64_t>(x));
            }
        }
        return h.finish();
    }
public:
    Archive(std::filesystem::path root,PageIdentity identity,unsigned max_dims,unsigned slots):
        identity_(std::move(identity)),dims_(max_dims),slots_(slots){
        static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559,"KV index binary64 ABI");
        if(!identity_.valid()||!dims_||dims_>1024||!slots_||
            std::uint64_t(slots_)*extent()>256ull*1024*1024)
            throw std::invalid_argument("KV index archive budget/identity");
        records_.resize(slots_);dirty_.resize(slots_,false);
        roots::mobile::Sha256 h;constexpr std::string_view kind="ROOTS-KV-INDEX-ARCHIVE-V1";
        h.add(kind.data(),kind.size());h.add(identity_.model.data(),identity_.model.size());
        hash_word(h,identity_.position_policy);hash_word(h,identity_.numerical_policy);
        hash_word(h,dims_);hash_word(h,slots_);
        const auto id=h.finish();
        store_=std::make_unique<persist::Store>(root/id,slots_,extent(),0,0,id,0,
            std::filesystem::path{},8ull*1024*1024);
        store_->visit_operations([&](std::uint64_t at,const persist::Bytes& data){
            auto p=decode(data);
            if(at<slots_&&p&&slot(p->content)==at){records_[std::size_t(at)]=std::move(p);++restored_;}
            return true;
        });
    }
    ~Archive(){try{checkpoint(slots_,true);}catch(...){}}
    Archive(const Archive&)=delete;Archive& operator=(const Archive&)=delete;
    // Call at sealing/restoration after the owner has retired writes.
    // The returned Bounds is query-independent and has the current live
    // generation. Consumers retain it and use log_mass_upper(expected,...).
    // An owner must invalidate its live binding on all content mutations.
    IndexedPage prepare(const PageDescriptor& p,const std::int64_t* positions,
                        const double* keys,const double* values){
        const auto digest=content_key(p,positions,keys,values);
        const auto at=slot(digest);
        if(records_[at]&&records_[at]->content==digest&&
            records_[at]->bounds.tokens==p.tokens&&records_[at]->bounds.low.size()==p.key_dims&&
            records_[at]->value_dims==p.value_dims){
            auto result=*records_[at];result.bounds.id=p.id;++hits_;return result;
        }
        ++misses_;Bounds state(p.id,p.key_dims);
        for(unsigned t=0;t<p.tokens;++t)
            state.add(keys+std::size_t(t)*p.key_dims,values+std::size_t(t)*p.value_dims,p.value_dims);
        IndexedPage result(digest,std::move(state),p.value_dims);
        if(!valid(result))throw std::runtime_error("invalid KV metadata");
        records_[at]=result;dirty_[at]=true;return result;
    }
    // Independent of attention execution. No disk I/O on the query path;
    // the bounded writer gets immutable copies at retired boundaries.
    void checkpoint(unsigned max_records=32,bool drain=false){
        unsigned submitted=0;
        for(unsigned visited=0;visited<slots_&&submitted<max_records;++visited){
            const auto at=cursor_;cursor_=(cursor_+1)%slots_;
            if(!dirty_[at]||!records_[at])continue;
            const auto data=encode(*records_[at]);
            if(!store_->operation(at,data.data(),drain)){cursor_=at;break;}
            dirty_[at]=false;++submitted;
        }
    }
    std::uint64_t restored()const noexcept{return restored_;}
    std::uint64_t hits()const noexcept{return hits_;}
    std::uint64_t misses()const noexcept{return misses_;}
    bool healthy()const noexcept{return store_&&!store_->failed();}
};
} // namespace roots::rax2::kv::index

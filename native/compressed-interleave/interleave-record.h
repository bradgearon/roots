#pragma once
// RIX1 independent row chunks. Outer RCP1 is lossless; inner RAC1
// remains executable. No dense reconstruction or requantization.
#include "../memory-fabric/transfer-compression/affine-archive.h"
namespace roots::memory::affine::interleave {
namespace ar=archive;
namespace rc=compression;
inline constexpr word max_chunk_values=16u*1024*1024;
inline constexpr word max_flat_words=max_chunk_values;
class record {
    word first_=0,rows_=0,k_=0,flat_=0;
    int exponent_=0;double error_=0;
    bool wrapped_=false;
    metadata meta_{};
    std::vector<word> wire_;
    static word count(word rows,word k){
        if(!rows||!k||k%block_words||u64(rows)*k>max_chunk_values)
            throw std::invalid_argument("RIX1 chunk shape");
        return rows*k;
    }
    static void extent(word first,word rows,word k,word flat){
        const word n=count(rows,k),nd=blocks(n);
        if(first>max_words||rows>max_words-first||flat<4*nd||
           flat>4*nd+(n+3)/4||flat>max_flat_words)
            throw std::invalid_argument("RIX1 flat extent");
    }
    void validate(){
        extent(first_,rows_,k_,flat_);
        auto image=decode();
        meta_=image.transform().get();
    }
public:
    record(const record&)=default;record(record&&)=default;
    record& operator=(const record&)=default;record& operator=(record&&)=default;
    word first()const{return first_;}
    word rows()const{return rows_;}
    word k()const{return k_;}
    word flat_words()const{return flat_;}
    word descriptor_count()const{return blocks(count(rows_,k_));}
    bool wrapped()const{return wrapped_;}
    metadata transform()const{return meta_;}
    double error()const{return error_;}
    const std::vector<word>& wire()const{return wire_;}
    u64 wire_bytes()const{return u64(wire_.size())*4;}
    u64 flat_bytes()const{return u64(flat_)*4;}
    // Wire layout: RCP page descriptors, offsets including sentinel,
    // packed data. Raw fallback is the flat stream directly.
    std::vector<word> flat()const{
        if(!wrapped_){
            if(wire_.size()!=flat_)throw std::invalid_argument("RIX1 raw extent");
            return wire_;
        }
        const word pages=rc::page_count(flat_);
        const size_t header=size_t(pages)*3+1;
        if(wire_.size()<header||wire_.size()>=flat_)throw std::invalid_argument("RIX1 RCP extent");
        rc::image in;in.words=flat_;in.desc.resize(pages);
        for(word p=0;p<pages;++p)in.desc[p]={wire_[2*p],wire_[2*p+1]};
        in.offset.assign(wire_.begin()+2*pages,wire_.begin()+header);
        in.payload.assign(wire_.begin()+header,wire_.end());
        return rc::execute(rc::unpack_u32{0,pages},in);
    }
    image decode()const{
        auto v=flat();
        const word n=count(rows_,k_),nd=blocks(n);
        if(v.size()<size_t(nd)*4)throw std::invalid_argument("RIX1 RAC directory extent");
        std::vector<descriptor> desc(nd);
        for(word i=0;i<nd;++i)desc[i]={program::signed32(v[i]),v[nd+i],v[2*nd+i],v[3*nd+i]};
        std::vector<word> payload(v.begin()+4*nd,v.end());
        return image::from_packed(n,exponent_,error_,std::move(desc),std::move(payload));
    }
    static record prepare(word first,word rows,word k,const image& w,bool allow_wrapper=true){
        const auto m=w.transform().get();const word n=count(rows,k);
        if(w.count()!=n||m.gain!=1||m.bias!=0)throw std::invalid_argument("RIX1 weight metadata");
        record out;out.first_=first;out.rows_=rows;out.k_=k;out.exponent_=m.exponent;
        out.error_=w.transform().error_bound();
        const word nd=blocks(n);out.flat_=word(size_t(nd)*4+w.payload().size());
        extent(first,rows,k,out.flat_);
        out.wire_.resize(out.flat_);
        // Structure-of-arrays exposes repeated descriptor fields to RCP1.
        for(word i=0;i<nd;++i){
            const auto d=w.descriptors()[i];
            out.wire_[i]=word(d.base);out.wire_[nd+i]=d.stride;
            out.wire_[2*nd+i]=d.offset;out.wire_[3*nd+i]=d.bits;
        }
        std::copy(w.payload().begin(),w.payload().end(),out.wire_.begin()+4*nd);
        if(allow_wrapper){
            auto z=rc::execute(rc::pack_u32{out.flat_},out.wire_);
            if(z.bytes()<out.flat_bytes()){
                std::vector<word> compact;compact.reserve(size_t(z.bytes()/4));
                for(auto p:z.desc){compact.push_back(p.base);compact.push_back(p.width);}
                compact.insert(compact.end(),z.offset.begin(),z.offset.end());
                compact.insert(compact.end(),z.payload.begin(),z.payload.end());
                out.wire_=std::move(compact);out.wrapped_=true;
            }
        }
        out.validate();return out;
    }
    void write(std::ostream& out)const{
        const unsigned char magic[]={'R','I','X','1'};
        ar::write_bytes(out,magic,4);
        u64 h=ar::seed,eb=0;std::memcpy(&eb,&error_,8);
        ar::write32(out,first_,&h);ar::write32(out,rows_,&h);ar::write32(out,k_,&h);
        ar::write32(out,word(exponent_),&h);ar::write64(out,eb,&h);
        ar::write32(out,flat_,&h);ar::write32(out,word(wire_.size()),&h);
        ar::write32(out,wrapped_?1:0,&h);
        ar::write_words(out,wire_.size(),[&](size_t i){return wire_[i];},h);
        ar::write64(out,h);
    }
    // A bounded stream record. An authenticated mesh receiver can expose
    // its authorized bytes through this interface. FNV is NOT authentication.
    // Validate RAC semantics on CPU before allowing GPU-side RCP expansion.
    static record read(std::istream& in,word expected_first,word expected_k,u64 budget){
        unsigned char magic[4];ar::read_bytes(in,magic,4);
        if(std::memcmp(magic,"RIX1",4))throw std::invalid_argument("RIX1 magic");
        record out;u64 h=ar::seed;
        out.first_=ar::read32(in,&h);out.rows_=ar::read32(in,&h);out.k_=ar::read32(in,&h);
        out.exponent_=program::signed32(ar::read32(in,&h));
        const auto eb=ar::read64(in,&h);std::memcpy(&out.error_,&eb,8);
        out.flat_=ar::read32(in,&h);const word size=ar::read32(in,&h),flags=ar::read32(in,&h);
        extent(out.first_,out.rows_,out.k_,out.flat_);
        exponent_check(out.exponent_);
        if(out.first_!=expected_first||out.k_!=expected_k||flags>1||
           !std::isfinite(out.error_)||out.error_<0||!size||
           (flags?size>=out.flat_:size!=out.flat_)||u64(size)*4>budget)
            throw std::invalid_argument("RIX1 record policy");
        out.wrapped_=flags!=0;out.wire_.resize(size);
        ar::read_words(in,size,[&](size_t i,word v){out.wire_[i]=v;},h);
        if(ar::read64(in)!=h)throw std::invalid_argument("RIX1 checksum");
        out.validate();return out;
    }
private:
    record()=default;
};
}

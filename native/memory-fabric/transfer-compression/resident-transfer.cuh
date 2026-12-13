#pragma once
#include "compression-cuda.cuh"
#include <chrono>
#include <limits>
namespace roots::memory::compression {
// A synchronous, bounded-chunk transfer object. The trusted owner must keep
// the stream alive, serialize access, and keep its current device selected.
// Budget is committed codec storage (not CUDA allocator or temporary scratch).
// Not yet registered with memory-fabric's live allocation table.
class resident_transfer {
    struct segment {
        std::uint64_t first;
        word words;
        gpu::buffer<word> raw;
        std::optional<device_image> packed;
        std::uint64_t bytes()const{return packed?packed->bytes():std::uint64_t(words)*4;}
    };
    int device_=-1;
    cudaStream_t stream_;
    word chunk_,window_;
    std::uint64_t budget_,words_=0,bytes_=0;
    std::vector<segment> segments_;
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    void current()const {
        int d=-1;gpu::check(cudaGetDevice(&d),"RCP1 transfer device");
        if(d!=device_)throw std::invalid_argument("RCP1 transfer device mismatch");
    }
public:
    struct stats {
        std::uint64_t logical_bytes=0,resident_bytes=0,packed_chunks=0,raw_chunks=0;
        std::uint64_t h2d_bytes=0,d2h_bytes=0,size_d2h_bytes=0;
        double upload_ms=0,pack_ms=0,unpack_ms=0,download_ms=0;
    };
private:
    stats stats_;
public:
    resident_transfer(cudaStream_t stream,word chunk_words,word decode_window_words,std::uint64_t budget)
      :stream_(stream),chunk_(chunk_words),window_(decode_window_words),budget_(budget) {
        if(!chunk_||chunk_>max_words||chunk_%page_words||!window_||window_>chunk_||window_%page_words||!budget_)
            throw std::invalid_argument("RCP1 streaming geometry");
        gpu::check(cudaGetDevice(&device_),"RCP1 transfer device");
    }
    resident_transfer(const resident_transfer&)=delete;
    resident_transfer& operator=(const resident_transfer&)=delete;
    std::uint64_t words()const{return words_;}
    const stats& metrics()const{return stats_;}
    // Accept one bounded host range, retire ingress, then compact in place of
    // retaining the staging allocation. On failure no new segment is published.
    // Arbitrarily large logical objects may consist of many bounded chunks.
    void append(const word* host,word n){
        current();
        if(!host||!n||n>chunk_||words_>UINT64_MAX/4-n)
            throw std::invalid_argument("RCP1 streaming append");
        segment s{words_,n, gpu::buffer<word>(n),std::nullopt};
        try{
            auto t=clock::now();
            gpu::check(cudaMemcpyAsync(s.raw.get(),host,size_t(n)*4,cudaMemcpyHostToDevice,stream_),"RCP1 stream ingress");
            gpu::check(cudaStreamSynchronize(stream_),"RCP1 ingress retired");
            const double upload=ms(t);
            t=clock::now();
            s.packed=device_image::execute(pack_u32{n},s.raw.get(),stream_);
            const double pack=ms(t);
            const auto stored=s.bytes();
            if(stored>budget_-bytes_)throw std::length_error("RCP1 committed storage budget");
            if(s.packed)s.raw=gpu::buffer<word>();
            const bool compressed=bool(s.packed);
            segments_.push_back(std::move(s));
            words_+=n;bytes_+=stored;
            stats_.logical_bytes=words_*4;stats_.resident_bytes=bytes_;
            stats_.h2d_bytes+=std::uint64_t(n)*4;stats_.size_d2h_bytes+=4;
            stats_.upload_ms+=upload;stats_.pack_ms+=pack;
            if(compressed)++stats_.packed_chunks;else ++stats_.raw_chunks;
        }catch(...){gpu::retire_on_error(stream_);throw;}
    }
    // Decode only the selected pages into a reusable bounded device window.
    // Supports arbitrary word-aligned readback including across chunk boundaries.
    // Host output may be partially written on failure; never implicitly retry.
    void read(std::uint64_t first,word* host,std::uint64_t count){
        current();
        if(!host||!count||first>words_||count>words_-first||count>SIZE_MAX/4)
            throw std::invalid_argument("RCP1 streaming read range");
        const auto end=first+count;
        auto it=std::upper_bound(segments_.begin(),segments_.end(),first,
            [](std::uint64_t p,const segment& s){return p<s.first;});
        if(it!=segments_.begin())--it;
        gpu::buffer<word> scratch;
        try{
            for(;it!=segments_.end()&&it->first<end;++it){
                const auto& s=*it;
                word at=word(std::max(first,s.first)-s.first);
                const word stop=word(std::min(end,s.first+s.words)-s.first);
                while(at<stop){
                    const word* src=nullptr;
                    word take=0;
                    if(s.packed){
                        if(!scratch.get())scratch=gpu::buffer<word>(window_);
                        const word page=at/page_words;
                        const word within=at%page_words;
                        const word pages=std::min(window_/page_words,(stop-1)/page_words-page+1);
                        const unpack_u32 op{page,pages};
                        const word decoded=output_words(s.words,op);
                        auto t=clock::now();
                        s.packed->execute(op,scratch.get(),decoded,stream_);
                        stats_.unpack_ms+=ms(t);
                        take=std::min(stop-at,decoded-within);
                        src=scratch.get()+within;
                    }else{
                        take=std::min(stop-at,window_);
                        src=s.raw.get()+at;
                    }
                    auto t=clock::now();
                    gpu::check(cudaMemcpyAsync(host+(s.first+at-first),src,size_t(take)*4,cudaMemcpyDeviceToHost,stream_),"RCP1 stream egress");
                    gpu::check(cudaStreamSynchronize(stream_),"RCP1 egress retired");
                    stats_.download_ms+=ms(t);stats_.d2h_bytes+=std::uint64_t(take)*4;
                    at+=take;
                }
            }
        }catch(...){gpu::retire_on_error(stream_);throw;}
    }
};
}

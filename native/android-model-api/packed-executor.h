#pragma once
// Portable packed RWM1 projection. Reuses the existing RCP page directory,
// RVQ arithmetic and canonical tile order; no dense weights are produced.
#include "packed-model.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
namespace roots::mobile {
class RowWorkers {
    std::vector<std::thread> threads_;
    std::mutex lock_;
    std::condition_variable work_,done_;
    std::function<void(unsigned,unsigned)> job_;
    std::atomic<unsigned> next_{0};
    unsigned rows_=0,remaining_=0;
    uint64_t epoch_=0;
    bool stopping_=false;
    std::exception_ptr error_;
    void run_rows(){
        try{
            for(;;){const auto a=next_.fetch_add(32,std::memory_order_relaxed);if(a>=rows_)break;
                job_(a,std::min(a+32,rows_));}
        }catch(...){std::lock_guard<std::mutex> l(lock_);if(!error_)error_=std::current_exception();}
    }
    void worker(){
        uint64_t seen=0;
        for(;;){
            {std::unique_lock<std::mutex> l(lock_);work_.wait(l,[&]{return stopping_||epoch_!=seen;});
             if(stopping_)return;seen=epoch_;}
            run_rows();
            {std::lock_guard<std::mutex> l(lock_);if(--remaining_==0)done_.notify_one();}
        }
    }
    void stop()noexcept{
        {std::lock_guard<std::mutex> l(lock_);stopping_=true;}work_.notify_all();
        for(auto& t:threads_)if(t.joinable())t.join();
    }
public:
    explicit RowWorkers(unsigned n){
        require(n>=1&&n<=16,"packed CPU worker count");
        try{for(unsigned i=1;i<n;++i)threads_.emplace_back([this]{worker();});}
        catch(...){stop();throw;}
    }
    ~RowWorkers(){stop();}
    RowWorkers(const RowWorkers&)=delete;RowWorkers& operator=(const RowWorkers&)=delete;
    // Caller serializes this object. No work is retained after return.
    template<class F> void rows(unsigned n,F&& f){
        if(!n)return;
        if(threads_.empty()||n<128){f(0,n);return;}
        {std::lock_guard<std::mutex> l(lock_);job_=std::forward<F>(f);rows_=n;next_=0;
         remaining_=unsigned(threads_.size());error_=nullptr;++epoch_;}
        work_.notify_all();run_rows();
        std::unique_lock<std::mutex> l(lock_);done_.wait(l,[&]{return !remaining_;});
        job_={};if(error_)std::rethrow_exception(error_);
    }
};
struct PackedWorkspace {
    std::vector<double> lut,residual,output;
    uint64_t calls=0,logical_weights=0;
    size_t scratch_bytes()const{return (lut.capacity()+residual.capacity()+output.capacity())*sizeof(double);}
};
inline unsigned packed_id(const rct::word* words,unsigned index,unsigned bits)noexcept{
    const unsigned pos=index*bits,shift=pos%32;
    auto v=words[pos/32]>>shift;
    if(shift+bits>32)v|=words[pos/32+1]<<(32-shift);
    return v&((1u<<bits)-1);
}
inline void packed_project(const rct::MatrixProgram& p,std::span<const float> input,
                           std::span<float> output,PackedWorkspace& scratch,RowWorkers& workers){
    require(input.size()==p.cols&&output.size()==p.rows,"packed projection extent");
    for(float x:input)require(std::isfinite(x),"packed projection nonfinite input");
    scratch.output.assign(p.rows,0.0);
    for(const auto& t:p.tiles){
        const auto& o=t.object;const auto s=o.shape;
        const auto c=o.codes.view(),e=o.extra.view(),sc=o.scales.stream.view();
        const auto* x=input.data()+t.col;
        const auto groups=s.groups(),entries=s.entries();
        scratch.lut.resize(size_t(groups)*entries);
        scratch.residual.resize(s.corrections?size_t(groups)*16:0);
        // Each four-weight dictionary entry is evaluated once per activation
        // group. Preserve reference double precision and accumulation order.
        for(unsigned g=0;g<groups;++g){
            for(unsigned j=0;j<entries;++j){
                double v=0;for(unsigned z=0;z<4;++z)v+=double(o.dict[j*4+z])*x[g*4+z];
                scratch.lut[g*entries+j]=v;
            }
            if(s.corrections)for(unsigned j=0;j<16;++j){
                double v=0;for(unsigned z=0;z<4;++z)v+=double(o.residual[j*4+z])*x[g*4+z];
                scratch.residual[g*16+j]=v;
            }
        }
        workers.rows(s.rows,[&](unsigned first,unsigned last){
            for(unsigned row=first;row<last;++row){
                double y=0;
                for(unsigned k=0;k<s.tiles();++k){
                    const unsigned b=row*s.tiles()+k;
                    // Each 5-bit block is exactly ten aligned logical words.
                    // Fetch each through the RCP page reader once, instead of
                    // repeating random page lookups for every dictionary ID.
                    std::array<rct::word,10> base{};
                    for(unsigned j=0;j<s.base_bytes()/4;++j)base[j]=c.get(b*(s.base_bytes()/4)+j);
                    double v=0;
                    for(unsigned g=0;g<64;++g)v+=scratch.lut[(k*64+g)*entries+packed_id(base.data(),g,s.bits)];
                    if(s.corrections==64){
                        std::array<rct::word,8> extra{};
                        for(unsigned j=0;j<8;++j)extra[j]=e.get(b*8+j);
                        for(unsigned j=0;j<64;++j)v+=scratch.residual[(k*64+j)*16+packed_id(extra.data(),j,4)];
                    }else for(unsigned j=0;j<s.corrections;++j){
                        auto id=e.bits(b*s.extra_bytes(),j,10);
                        v+=scratch.residual[(k*64+(id>>4))*16+(id&15)];
                    }
                    unsigned q=rct::scale_at(sc,b,o.scales.wide);
                    y+=std::ldexp(v*double(64+(q&127)),int(q>>7)-262);
                }
                scratch.output[t.row+row]+=y;
            }
        });
    }
    for(unsigned i=0;i<p.rows;++i){
        output[i]=static_cast<float>(scratch.output[i]);
        require(std::isfinite(output[i]),"packed projection nonfinite output");
    }
    ++scratch.calls;scratch.logical_weights+=uint64_t(p.rows)*p.cols;
}
}

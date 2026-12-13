#pragma once
#include "affine-cuda.cuh"
#include <chrono>
namespace roots::memory::affine::batch_check {
struct measurement {double dp4a_ms,tensor_ms;u64 count;};
inline std::vector<integer> oracle(const image& a,word rows,word k,const image& x,word batch){
    std::vector<integer> out(size_t(rows)*batch);
    const word nb=blocks(k);
    dot_bound(a.transform().get(),x.transform().get(),k);
    for(word r=0;r<rows;++r)for(word c=0;c<batch;++c){
        integer sum=0;
        for(word b=0;b<nb;++b)sum+=block_dot(a,r*nb+b,x,c*nb+b,block_words);
        out[size_t(r)*batch+c]=sum;
    }
    return out;
}
inline measurement compare(const image& a,const device_tensor& da,word rows,word k,
                           const image& x,const device_tensor& dx,word batch,cudaStream_t stream){
    const auto expected=oracle(a,rows,k,x,batch);
    const auto exponent=a.transform().get().exponent+x.transform().get().exponent;
    const bool exact=a.transform().error_bound()==0&&x.transform().error_bound()==0;
    std::vector<double> dp,tc;
    std::vector<integer> actual(expected.size());
    auto run=[&](batch_backend backend,std::vector<double>& times,int i){
        const auto t=std::chrono::steady_clock::now();
        auto y=da.matmul_batch(rows,k,batch,dx,backend,stream);
        const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        if(i>=2)times.push_back(ms);
        if(y.exponent!=exponent||y.count!=expected.size()||y.exact!=exact)
            throw std::runtime_error("RAC1 batch result metadata");
        gpu::check(cudaMemcpyAsync(actual.data(),y.grid.get(),actual.size()*sizeof(integer),cudaMemcpyDeviceToHost,stream),"RAC1 batch diagnostic");
        gpu::check(cudaStreamSynchronize(stream),"RAC1 batch diagnostic retired");
        if(actual!=expected)throw std::runtime_error("RAC1 batch exact integer mismatch");
    };
    for(int i=0;i<9;++i){
        if(i%2){run(batch_backend::tensor_core,tc,i);run(batch_backend::dp4a,dp,i);}
        else{run(batch_backend::dp4a,dp,i);run(batch_backend::tensor_core,tc,i);}
    }
    std::sort(dp.begin(),dp.end());std::sort(tc.begin(),tc.end());
    return {dp[dp.size()/2],tc[tc.size()/2],expected.size()};
}
}

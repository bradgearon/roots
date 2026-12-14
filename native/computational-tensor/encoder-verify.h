#pragma once
// Included after the canonical encoder and assembly declarations.
namespace rct_encode_verify {
namespace gpu=roots::rct::encode_gpu;
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer{
    T* data=nullptr;
    explicit Buffer(std::size_t n){check(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(T)));}
    ~Buffer(){if(data)(void)cudaFree(data);}
};
struct Stream{
    cudaStream_t stream=nullptr;
    Stream(){check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}
    ~Stream(){if(stream){(void)cudaStreamSynchronize(stream);(void)cudaStreamDestroy(stream);}}
};
inline ra::MatrixProgram program(const Packed& q){
    return {q.s.rows,q.s.cols,1,{{0,0,ra::bind(q.s,q.dict,q.residual,q.scales,q.codes,q.extra)}}};
}
inline double score(const Packed& q,const std::vector<float>& w,const std::vector<std::vector<float>>& samples){
    if(!rct_cuda_encoder_enabled())return calibrated_error(q,w,samples);
    const auto count=std::min<std::size_t>(samples.size(),16);
    require(count&&w.size()==std::size_t(q.s.rows)*q.s.cols,"GPU score geometry");
    auto start=Clock::now();check(cudaSetDevice(0));
    auto p=program(q);ra::ResidentMatrix native(p,256ull*1024*1024);
    std::vector<float> x,y(count*q.s.rows);std::vector<double> ref(y.size());
    x.reserve(count*q.s.cols);
    for(std::size_t i=0;i<count;++i){
        const auto& sample=samples[i*samples.size()/count];
        require(sample.size()==q.s.cols,"GPU score sample");
        x.insert(x.end(),sample.begin(),sample.end());
    }
    Buffer<float> dw(w.size()),dx(x.size()),dy(y.size());Buffer<double> dr(ref.size());
    Stream s;auto st=s.stream;
    check(cudaMemcpyAsync(dw.data,w.data(),w.size()*sizeof(float),cudaMemcpyHostToDevice,st));
    check(cudaMemcpyAsync(dx.data,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,st));
    native.matmul(dx.data,dy.data,unsigned(count),st);
    gpu::dense_reference(dw.data,dx.data,dr.data,q.s.rows,q.s.cols,unsigned(count),st);
    check(cudaMemcpyAsync(y.data(),dy.data,y.size()*sizeof(float),cudaMemcpyDeviceToHost,st));
    check(cudaMemcpyAsync(ref.data(),dr.data,ref.size()*sizeof(double),cudaMemcpyDeviceToHost,st));
    check(cudaStreamSynchronize(st));
    double err=0,norm=0;
    for(std::size_t i=0;i<ref.size();++i){
        require(std::isfinite(y[i])&&std::isfinite(ref[i]),"GPU calibration finite");
        double d=ref[i]-y[i];err+=d*d;norm+=ref[i]*ref[i];
    }
    require(norm>0&&std::isfinite(err)&&std::isfinite(norm),"GPU calibration norm");
    std::cout<<"rct_gpu_score=yes samples="<<count<<" rows="<<q.s.rows<<" elapsed_ms="<<ms(start)<<std::endl;
    return std::sqrt(err/norm);
}
inline bool enabled(){
    const char* mode=std::getenv("ROOTS_RCT_TILE_VERIFY");
    if(!mode)return false;
    require(std::string_view(mode)=="full"||std::string_view(mode)=="gpu","RCT tile verification policy");
    return std::string_view(mode)=="gpu";
}
inline void verify(const Packed& q,const std::vector<float>& x){
    const auto sh=q.s;require(x.size()==sh.cols,"GPU tile audit input");
    auto start=Clock::now();check(cudaSetDevice(0));
    auto p=program(q);ra::ResidentMatrix native(p,256ull*1024*1024);
    std::vector<float> y(sh.rows);Buffer<float> dx(x.size()),dy(y.size());
    Stream s;auto st=s.stream;
    check(cudaMemcpyAsync(dx.data,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,st));
    native.matmul(dx.data,dy.data,1,st);
    check(cudaMemcpyAsync(y.data(),dy.data,y.size()*sizeof(float),cudaMemcpyDeviceToHost,st));
    check(cudaStreamSynchronize(st));
    for(float v:y)require(std::isfinite(v),"GPU tile audit finite");
    // Reference uses the original independent packed encoder evaluator on
    // a small row slice, not another invocation of the same CUDA kernel.
    unsigned n=std::min(16u,sh.rows);
    Packed sample=q;sample.s.rows=n;
    sample.scales.resize(std::size_t(n)*sh.tiles());
    sample.codes.resize(std::size_t(n)*sh.tiles()*sh.base_bytes());
    sample.extra.resize(std::size_t(n)*sh.tiles()*sh.extra_bytes());
    for(unsigned i=0;i<n;++i){
        unsigned r=n==1?0:i*(sh.rows-1)/(n-1);
        auto from=std::size_t(r)*sh.tiles(),to=std::size_t(i)*sh.tiles();
        std::copy_n(q.scales.data()+from,sh.tiles(),sample.scales.data()+to);
        std::copy_n(q.codes.data()+from*sh.base_bytes(),sh.tiles()*sh.base_bytes(),sample.codes.data()+to*sh.base_bytes());
        if(sh.extra_bytes())std::copy_n(q.extra.data()+from*sh.extra_bytes(),sh.tiles()*sh.extra_bytes(),sample.extra.data()+to*sh.extra_bytes());
    }
    const auto ref=execute_float(sample,x.data());double err=0,norm=0;
    for(unsigned i=0;i<n;++i){
        auto r=n==1?0:i*(sh.rows-1)/(n-1);
        require(std::isfinite(ref[i]),"GPU tile reference finite");
        double d=ref[i]-y[r];err+=d*d;norm+=ref[i]*ref[i];
    }
    auto relative=std::sqrt(err/std::max(norm,1e-30));
    require(std::isfinite(relative)&&relative<2e-4,"GPU tile assembly parity");
    std::cout<<"rct_gpu_tile_audit=yes executed_rows="<<sh.rows<<" reference_rows="<<n
        <<" relative_l2="<<relative<<" elapsed_ms="<<ms(start)<<std::endl;
}
}

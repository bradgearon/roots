#pragma once
// Included after the canonical encoder and assembly declarations.
#include "../memory-fabric/cuda-destination.h"
#include <future>
namespace rct_encode_verify {
namespace gpu=roots::rct::encode_gpu;
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer{
    T* data=nullptr;
    explicit Buffer(std::size_t n){check(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(T)));}
    ~Buffer(){if(data)(void)cudaFree(data);}
};
template<class T> struct Pinned{
    T* data=nullptr;
    explicit Pinned(std::size_t n){check(cudaMallocHost(reinterpret_cast<void**>(&data),n*sizeof(T)));}
    ~Pinned(){if(data)(void)cudaFreeHost(data);}
    Pinned(const Pinned&)=delete;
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
    Pinned<float> hw(w.size()),hx(x.size()),hy(y.size());Pinned<double> hr(ref.size());
    std::copy(w.begin(),w.end(),hw.data);std::copy(x.begin(),x.end(),hx.data);
    Buffer<float> dw(w.size()),dx(x.size()),dy(y.size());Buffer<double> dr(ref.size());
    Stream transfer,s;auto st=s.stream;
    roots::memory::cuda_destination weights(dw.data,w.size()*sizeof(float),transfer.stream),
        activations(dx.data,x.size()*sizeof(float),transfer.stream);
    weights.append(hw.data,0,w.size()*sizeof(float));weights.seal();weights.wait_on(st);
    activations.append(hx.data,0,x.size()*sizeof(float));activations.seal();activations.wait_on(st);
    native.matmul(dx.data,dy.data,unsigned(count),st);
    gpu::dense_reference(dw.data,dx.data,dr.data,q.s.rows,q.s.cols,unsigned(count),st);
    check(cudaMemcpyAsync(hy.data,dy.data,y.size()*sizeof(float),cudaMemcpyDeviceToHost,st));
    check(cudaMemcpyAsync(hr.data,dr.data,ref.size()*sizeof(double),cudaMemcpyDeviceToHost,st));
    check(cudaStreamSynchronize(st));
    std::copy_n(hy.data,y.size(),y.data());std::copy_n(hr.data,ref.size(),ref.data());
    double err=0,norm=0;
    for(std::size_t i=0;i<ref.size();++i){
        require(std::isfinite(y[i])&&std::isfinite(ref[i]),"GPU calibration finite");
        double d=ref[i]-y[i];err+=d*d;norm+=ref[i]*ref[i];
    }
    require(norm>0&&std::isfinite(err)&&std::isfinite(norm),"GPU calibration norm");
    std::cout<<"rct_gpu_score=yes samples="<<count<<" rows="<<q.s.rows<<" elapsed_ms="<<ms(start)<<" dma_acquired=yes"<<std::endl;
    return std::sqrt(err/norm);
}
inline bool disabled(){const auto* mode=std::getenv("ROOTS_RCT_TILE_VERIFY");return mode&&std::string_view(mode)=="none";}
inline bool enabled(){
    const char* mode=std::getenv("ROOTS_RCT_TILE_VERIFY");
    if(!mode)return false;
    require(std::string_view(mode)=="none"||std::string_view(mode)=="full"||std::string_view(mode)=="gpu","RCT tile verification policy");
    return std::string_view(mode)=="gpu";
}
inline void verify(const Packed& q,const std::vector<float>& x){
    const auto sh=q.s;require(x.size()==sh.cols,"GPU tile audit input");
    auto start=Clock::now();check(cudaSetDevice(0));
    auto p=program(q);ra::ResidentMatrix native(p,256ull*1024*1024);
    Pinned<float> input(x.size()),output(sh.rows);
    std::copy(x.begin(),x.end(),input.data);
    Buffer<float> dx(x.size()),dy(sh.rows);
    Stream upload,compute;auto st=compute.stream;
    roots::memory::cuda_destination incoming(dx.data,x.size()*sizeof(float),upload.stream);
    const unsigned n=std::min(16u,sh.rows);
    // Independent CPU reference: copy only the sampled packed row spans,
    // then evaluate the canonical instructions while the GPU runs all rows.
    auto cpu=std::async(std::launch::async,[&]{
        Packed sample{};sample.s=sh;sample.s.rows=n;
        sample.dict=q.dict;sample.residual=q.residual;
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
        return execute_float(sample,x.data());
    });
    incoming.append(input.data,0,x.size()*sizeof(float));incoming.seal();incoming.wait_on(st);
    native.matmul(dx.data,dy.data,1,st);
    check(cudaMemcpyAsync(output.data,dy.data,sh.rows*sizeof(float),cudaMemcpyDeviceToHost,st));
    check(cudaStreamSynchronize(st));
    for(unsigned i=0;i<sh.rows;++i)require(std::isfinite(output.data[i]),"GPU tile audit finite");
    const auto ref=cpu.get();double err=0,norm=0;
    for(unsigned i=0;i<n;++i){
        auto r=n==1?0:i*(sh.rows-1)/(n-1);
        require(std::isfinite(ref[i]),"GPU tile reference finite");
        double d=ref[i]-output.data[r];err+=d*d;norm+=ref[i]*ref[i];
    }
    auto relative=std::sqrt(err/std::max(norm,1e-30));
    require(std::isfinite(relative)&&relative<2e-4,"GPU tile assembly parity");
    std::cout<<"rct_gpu_tile_audit=yes executed_rows="<<sh.rows<<" reference_rows="<<n
        <<" relative_l2="<<relative<<" elapsed_ms="<<ms(start)<<" parallel_cpu_reference=yes dma_acquired=yes"<<std::endl;
}
}
static int rct_encoder_check(){
    constexpr unsigned rows=256,cols=256;
    std::vector<float> w(rows*cols);
    for(unsigned i=0;i<w.size();++i)w[i]=float(std::sin(i*.031)+.25*std::cos(i*.117));
    std::vector<std::vector<float>> inputs(16,std::vector<float>(cols));
    for(unsigned j=0;j<inputs.size();++j)for(unsigned c=0;c<cols;++c)
        inputs[j][c]=float(std::cos((c+1)*(j+1)*.017));
    calibrate(inputs,cols);
    std::vector<I8> dict(128);
    for(unsigned i=4;i<dict.size();++i)dict[i]=I8(int((i*37)%121)-60);
    std::vector<U16> initial(rows,encode(.025)),actual(rows),expected=initial;
    std::vector<U8> codes(rows*64),reference(codes.size());
    roots::rct::encode_gpu::assign(w.data(),rows,unsigned(hessian.size()),dict.data(),32,
        hessian.front().data(),initial.data(),actual.data(),codes.data());
    for(unsigned b=0;b<rows;++b)rct_cpu_assign_block(w,dict,b,expected[b],reference.data()+b*64);
    require(actual==expected&&codes==reference,"GPU encoder exact fixture assignment");
    auto hybrid_scales=initial;std::vector<U8> hybrid_codes(codes.size());
    require(rct_gpu_assign(w,dict,hybrid_scales,hybrid_codes)&&hybrid_scales==expected&&hybrid_codes==reference,
        "CPU/GPU hybrid exact fixture assignment");
    auto variants=compress(w,{rows,cols,5,0},2);
    require(variants.size()==1,"GPU encoder fixture variant");
    const auto& q=variants.front();
    rct_encode_verify::verify(q,inputs.front());
    double cpu=calibrated_error(q,w,inputs),gpu=rct_encode_verify::score(q,w,inputs);
    require(std::isfinite(gpu)&&std::abs(cpu-gpu)<2e-4,"GPU encoder calibration score");
    for(unsigned bits:{6u,8u}){
        auto wide=compress(w,{rows,cols,bits,0},64);
        require(wide.size()==1,"wide encoder fixture variant");
        rct_encode_verify::verify(wide.front(),inputs.front());
        const auto reference=calibrated_error(wide.front(),w,inputs),device=rct_encode_verify::score(wide.front(),w,inputs);
        require(std::isfinite(device)&&std::abs(reference-device)<2e-4,"wide dictionary calibration parity");
    }
    std::cout<<"rct_gpu_encoder_check=yes wide_dictionary_check=yes blocks="<<rows<<" exact_assignment=yes hybrid_assignment=yes assembly_audit=yes score_parity=yes cpu_score="
        <<cpu<<" gpu_score="<<gpu<<std::endl;
    return 0;
}

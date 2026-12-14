#include "affine-cuda.cuh"
#include "affine-batch-check.h"
#include "affine-adaptive.h"
#include "affine-rate-distortion.h"
#include "affine-program-cuda.cuh"
#include <cuda_fp16.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
namespace rac=roots::memory::affine;
using namespace rac;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
using clock_type=std::chrono::steady_clock;
static double elapsed(clock_type::time_point t){return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();}
static double median(std::vector<double> a){std::sort(a.begin(),a.end());return a[a.size()/2];}
struct shape {word rows,cols;};
static_assert(sizeof(shape)==8);
template<class T> std::vector<T> load(const char* path,shape& s,bool raw){
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    require(bool(file),"fixture open");
    const auto length=file.tellg();require(length>=8,"fixture header size");
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char*>(&s),sizeof(s))),"fixture header");
    require(s.rows>=256&&s.rows<=2048&&s.cols>=256&&s.cols<=4096&&s.cols%block_words==0,"fixture bounded shape");
    const u64 n=u64(s.rows)*s.cols,bytes=raw?n/32*34:n*4;
    require(bytes%sizeof(T)==0&&length==std::streamoff(bytes+8),"fixture payload extent");
    std::vector<T> data(size_t(bytes/sizeof(T)));
    require(bool(file.read(reinterpret_cast<char*>(data.data()),std::streamsize(bytes))),"fixture payload");
    return data;
}
static constexpr unsigned baseline_threads=128;
static __device__ void reduce_row(float value,float* out,word row){
    __shared__ float warp_sums[baseline_threads/32];
    const unsigned lane=threadIdx.x%32,w=threadIdx.x/32;
    for(int d=16;d;d/=2)value+=__shfl_down_sync(0xffffffffu,value,d);
    if(!lane)warp_sums[w]=value;
    __syncthreads();
    if(!threadIdx.x){
        float sum=0;
        for(unsigned i=0;i<baseline_threads/32;++i)sum+=warp_sums[i];
        out[row]=sum;
    }
}
static __global__ void dense_rows(const float* a,const float* x,word k,float* out){
    const word r=blockIdx.x;
    float sum=0;
    for(word j=threadIdx.x;j<k;j+=blockDim.x)sum=__fmaf_rn(a[size_t(r)*k+j],x[j],sum);
    reduce_row(sum,out,r);
}
// Direct GGUF Q8_0 reference kernel. The original 34-byte block contains
// one little-endian binary16 scale and 32 signed integer lanes. No dense
// weight buffer is created for this path. This is not llama.cpp's kernel.
static __global__ void q8_rows(const unsigned char* a,const float* x,word k,float* out){
    const word r=blockIdx.x;
    const auto row=a+size_t(r)*(k/32)*34;
    float sum=0;
    for(word j=threadIdx.x;j<k;j+=blockDim.x){
        const auto p=row+(j/32)*34;
        const unsigned short scale_bits=static_cast<unsigned short>(unsigned(p[0])|(unsigned(p[1])<<8));
        const float scale=__half2float(__ushort_as_half(scale_bits));
        const int code=p[2+j%32],q=code<128?code:code-256;
        sum=__fmaf_rn(scale*float(q),x[j],sum);
    }
    reduce_row(sum,out,r);
}
template<class T> static void upload(gpu::buffer<T>& out,const std::vector<T>& v,cudaStream_t s){
    gpu::check(cudaMemcpyAsync(out.get(),v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice,s),"Spark fixture upload");
    gpu::check(cudaStreamSynchronize(s),"Spark fixture upload retired");
}
template<class T> static std::vector<T> readback(const gpu::buffer<T>& out,word n,cudaStream_t s){
    std::vector<T> v(n);
    gpu::check(cudaMemcpyAsync(v.data(),out.get(),v.size()*sizeof(T),cudaMemcpyDeviceToHost,s),"Spark result readback");
    gpu::check(cudaStreamSynchronize(s),"Spark readback retired");
    return v;
}
struct baseline_result {std::vector<float> output;double ms;};
template<class Launch> static baseline_result baseline(word rows,cudaStream_t stream,Launch launch){
    std::vector<double> times;std::vector<float> output;
    for(int i=0;i<12;++i){
        auto start=clock_type::now();
        gpu::buffer<float> dest(rows);
        launch(dest.get());
        gpu::check(cudaGetLastError(),"Spark reference launch");
        gpu::check(cudaStreamSynchronize(stream),"Spark reference retired");
        if(i>=3)times.push_back(elapsed(start));
        if(i==11)output=readback(dest,rows,stream);
    }
    return {std::move(output),median(times)};
}
int main(int argc,char** argv)try{
    const bool prepared_only=argc==4&&std::string(argv[3])=="--prepared";
    require(argc==3||prepared_only,"usage: roots-affine-spark-check float-fixture q8-fixture [--prepared]");
    shape s{},qshape{};
    auto weights=load<float>(argv[1],s,false);
    auto q8=load<unsigned char>(argv[2],qshape,true);
    require(s.rows==qshape.rows&&s.cols==qshape.cols,"matching fixture shapes");
    int devices=0;
    gpu::check(cudaGetDeviceCount(&devices),"Spark CUDA discovery");
    require(devices>0,"no CUDA device");
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){
            cudaDeviceProp p{};
            gpu::check(cudaGetDeviceProperties(&p,i),"Spark CUDA properties");
            if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){selected=i;break;}
        }
        require(selected>=0,"RTX 5080 not found");
        gpu::check(cudaSetDevice(selected),"Spark select RTX 5080");
    }
    cudaStream_t stream=nullptr;
    gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"Spark stream");
    struct stream_guard{cudaStream_t s;~stream_guard(){(void)cudaStreamDestroy(s);}} guard{stream};
    double peak=0,weight_norm=0;
    for(float w:weights){require(std::isfinite(w),"nonfinite Spark fixture");peak=std::max(peak,std::fabs(double(w)));weight_norm+=double(w)*w;}
    require(peak>0&&weight_norm>0,"degenerate Spark fixture");
    // A deterministic, nonconstant dyadic activation is exactly encodable
    // in the RAC1 integer grid. Weight error is isolated from input error.
    std::vector<std::int32_t> grid(s.cols);
    std::vector<float> activation(s.cols);
    word random_state=0x62c7d5abu;double l1=0;
    for(word j=0;j<s.cols;++j){
        random_state^=random_state<<13;random_state^=random_state>>17;random_state^=random_state<<5;
        grid[j]=std::int32_t(random_state%255)-127;
        activation[j]=float(grid[j])/128.0f;l1+=std::fabs(double(activation[j]));
    }
    auto exact_x=image::pack(grid,-7);
    device_tensor packed_x(exact_x,stream);
    std::vector<double> reference(s.rows),sum_abs(s.rows);
    double output_norm=0;
    for(word r=0;r<s.rows;++r){
        for(word j=0;j<s.cols;++j){
            const double v=double(weights[size_t(r)*s.cols+j])*activation[j];
            reference[r]+=v;sum_abs[r]+=std::fabs(v);
        }
        output_norm+=reference[r]*reference[r];
    }
    require(output_norm>0,"degenerate Spark activation");
    gpu::buffer<float> dense(weights.size()),dx(activation.size());
    gpu::buffer<unsigned char> raw_q8(q8.size());
    upload(dense,weights,stream);upload(dx,activation,stream);upload(raw_q8,q8,stream);
    auto fp=baseline(s.rows,stream,[&](float* out){dense_rows<<<s.rows,baseline_threads,0,stream>>>(dense.get(),dx.get(),s.cols,out);});
    auto qb=baseline(s.rows,stream,[&](float* out){q8_rows<<<s.rows,baseline_threads,0,stream>>>(raw_q8.get(),dx.get(),s.cols,out);});
    for(word r=0;r<s.rows;++r){
        const double tolerance=128*double((std::numeric_limits<float>::epsilon)())*sum_abs[r]+1e-20;
        require(std::fabs(double(fp.output[r])-reference[r])<=tolerance,"FP32 GPU oracle parity");
        require(std::fabs(double(qb.output[r])-reference[r])<=tolerance,"Q8_0 GPU oracle parity");
    }
    dense=gpu::buffer<float>();raw_q8=gpu::buffer<unsigned char>();dx=gpu::buffer<float>();
    std::cout<<std::setprecision(9)<<"rac_spark_fixture=yes rows="<<s.rows<<" cols="<<s.cols
             <<" source_q8_bytes="<<q8.size()<<" fp32_bytes="<<weights.size()*4<<" peak_weight="<<peak
             <<" weight_rms="<<std::sqrt(weight_norm/weights.size())
             <<" fp32_reference_ms="<<fp.ms<<" q8_reference_ms="<<qb.ms
             <<" activation=synthetic_exact_dyadic validated=yes\n";
    if(prepared_only){
        namespace p=rac::program;
        rate_plan rp(weights,{0.05,0.20,1u<<20,true});
        auto compressed=rp.encode(weights,0.01);
        const auto& w=compressed.encoded.tensor;
        const auto mw=w.transform().get(),mx=exact_x.transform().get();
        const double peak=double(s.cols)*std::ldexp(double(mw.bound),mw.exponent)*std::ldexp(double(mx.bound),mx.exponent);
        int e=0;if(peak>0)(void)std::frexp(peak/100,&e);
        e=std::max(min_exp,std::min(max_exp,e));
        const double inherited=product_error_bound(w.transform(),exact_x.transform(),s.cols);
        const double budget=error_add_up(inherited,std::ldexp(.5,e));
        p::stage stage{s.rows,s.cols,std::max(min_exp,e-31),e,0,0,false,true,p::route::automatic,budget};
        p::plan plan(s.cols,{stage});
        auto expected=p::execute_cpu(plan,{&w},exact_x);
        device_tensor dw(w,stream);
        p::session adaptive(plan);
        auto first=adaptive.execute({&dw},packed_x,stream,true);
        require(first.output->matches_encoding(expected.output,stream),"Qwen RAX calibration parity");
        auto fixed=p::specialize(plan,first.stages);
        p::session resident(fixed);
        std::vector<double> measurements;
        for(unsigned i=0;i<12;++i){
            auto begin=clock_type::now();
            auto result=resident.execute({&dw},packed_x,stream);
            auto elapsed_ms=elapsed(begin);
            require(result.output->matches_encoding(expected.output,stream)&&result.stages[0].attempts==1,"Qwen RAX prepared parity");
            if(i>=3)measurements.push_back(elapsed_ms);
        }
        double err=0;
        for(word r=0;r<s.rows;++r){double v=expected.output.at(r).real()-reference[r];err+=v*v;}
        const double error=std::sqrt(err/output_norm),prepared_ms=median(measurements);
        std::cout<<"qwen_rax_projection_qualified=yes rows="<<s.rows<<" cols="<<s.cols
                 <<" q8_ms="<<qb.ms<<" prepared_ms="<<prepared_ms
                 <<" source_q8_bytes="<<q8.size()<<" rax_bytes="<<dw.resident_bytes()
                 <<" output_nrmse="<<error<<" candidate="<<(error<=.015&&prepared_ms<qb.ms*.98?"yes":"no")
                 <<" synthetic_activation=yes live_route=not_enabled\n";
        return 0;
    }
    struct profile{word bits;double fraction;};
    const profile profiles[]={{8,0},{8,1.0/1024},{8,1.0/512},{8,1.0/256},{8,1.0/128},{8,1.0/64},{8,1.0/32},
                              {4,1.0/32},{4,1.0/16},{4,1.0/8}};
    word accepted=0,batch_profiles=0;
    for(const auto p:profiles){
        const double budget=peak*p.fraction;
        const auto begin=clock_type::now();
        std::optional<adaptive_image> packed;
        try{packed=pack_adaptive(weights,{budget,p.bits,1u<<20});}
        catch(const std::invalid_argument&){
            std::cout<<"rac_spark_profile=reject max_bits="<<p.bits<<" peak_fraction="<<p.fraction<<" abs_budget="<<budget<<"\n";
            continue;
        }
        const double pack_ms=elapsed(begin);
        ++accepted;
        auto& a=*packed;
        require(a.certified_max_error<=budget,"Spark adaptive budget");
        double err2=0;
        for(word i=0;i<a.tensor.count();++i){
            const double e=a.tensor.at(i).real()-double(weights[i]);
            require(std::fabs(e)<=a.certified_max_error,"Spark encoded weight certificate");
            err2+=e*e;
        }
        device_tensor dw(a.tensor,stream);
        const auto cpu=matvec(a.tensor,s.rows,s.cols,exact_x);
        const double bound=std::nextafter(a.certified_max_error*l1,(std::numeric_limits<double>::infinity)());
        std::vector<double> times;std::vector<integer> output;int exponent=0;
        for(int i=0;i<12;++i){
            const auto start=clock_type::now();
            auto result=dw.matvec(s.rows,s.cols,packed_x,stream);
            if(i>=3)times.push_back(elapsed(start));
            auto trial=readback(result.grid,s.rows,stream);
            require(result.count==s.rows,"Spark packed output size");
            for(word r=0;r<s.rows;++r)
                require(trial[r]==cpu[r].grid&&result.exponent==cpu[r].exponent,"Spark packed GPU exact integer parity");
            require(result.exact==(a.certified_max_error==0),"Spark exact provenance");
            if(i==11){output=std::move(trial);exponent=result.exponent;}
        }
        double e2=0,max_error=0,cross=0,new_norm=0;
        for(word r=0;r<s.rows;++r){
            const double y=std::ldexp(double(output[r]),exponent),error=std::fabs(y-reference[r]);
            // Allow only a conservative binary64 reference/output conversion
            // rounding margin in addition to the certified weight error.
            const double round=double((std::numeric_limits<double>::epsilon)())*(sum_abs[r]+std::fabs(y)+1)*(s.cols+8);
            require(error<=bound+round,"Spark row error certificate");
            max_error=std::max(max_error,error);e2+=error*error;
            cross+=y*reference[r];new_norm+=y*y;
        }
        if(batch_profiles==0||(batch_profiles==1&&a.nibble_blocks>blocks(a.tensor.count())*3/4)){
            constexpr word batch=16;
            std::vector<std::int32_t> input_batch(size_t(batch)*s.cols);
            for(word c=0;c<batch;++c)for(word j=0;j<s.cols;++j)
                input_batch[size_t(c)*s.cols+j]=grid[(j+c*17)%s.cols];
            auto bx=image::pack(input_batch,-7);
            device_tensor dbx(bx,stream);
            auto measurement=batch_check::compare(a.tensor,dw,s.rows,s.cols,bx,dbx,batch,stream);
            ++batch_profiles;
            std::cout<<"rac_spark_tensor_core=yes peak_fraction="<<p.fraction<<" rows="<<s.rows
                     <<" k="<<s.cols<<" batch="<<batch<<" dp4a_ms="<<measurement.dp4a_ms
                     <<" wmma_u8_ms="<<measurement.tensor_ms<<" speedup="<<measurement.dp4a_ms/measurement.tensor_ms
                     <<" packed_weight_bytes="<<dw.resident_bytes()
                     <<" packed_activation_bytes="<<dbx.resident_bytes()
                     <<" dense_global_input_materialization_bytes=0 integer_parity=yes validated=yes\n";
        }
        const auto resident=dw.resident_bytes();
        std::cout<<"rac_spark_profile=accept max_bits="<<p.bits<<" peak_fraction="<<p.fraction
                 <<" abs_budget="<<budget<<" exponent="<<a.tensor.transform().get().exponent
                 <<" resident_bytes="<<resident<<" ratio_fp32="<<double(weights.size()*4)/resident
                 <<" ratio_q8="<<double(q8.size())/resident<<" constant_blocks="<<a.constant_blocks
                 <<" nibble_blocks="<<a.nibble_blocks<<" byte_blocks="<<a.byte_blocks
                 <<" weight_max_error="<<a.certified_max_error<<" weight_nrmse="<<std::sqrt(err2/weight_norm)
                 <<" output_nrmse="<<std::sqrt(e2/output_norm)<<" output_cosine="<<(new_norm>0?cross/std::sqrt(new_norm*output_norm):0)
                 <<" output_max_error="<<max_error<<" output_abs_bound="<<bound
                 <<" pack_cpu_ms="<<pack_ms<<" matvec_ms="<<median(times)
                 <<" dense_materialization_bytes=0 integer_parity=yes validated=yes\n";
    }
    // Local rate-distortion profiles: share the candidate search, then
    // allocate the available error budget to the cheapest bytes saved.
    word total_rate_accepted=0;
    for(bool variable_widths:{false,true}){
    const auto plan_start=clock_type::now();
    std::optional<rate_plan> plan;
    try{plan.emplace(weights,rate_options{0.15,0.20,1u<<20,variable_widths});}
    catch(const std::invalid_argument& e){std::cout<<"rac_spark_rate_plan=reject variable_widths="<<variable_widths<<" reason="<<e.what()<<"\n";}
    word rate_accepted=0;
    if(plan){
        std::cout<<"rac_spark_rate_plan_ms="<<elapsed(plan_start)<<" variable_widths="<<variable_widths<<" local_block_nrmse_limit=0.20\n";
        for(double target:{0.01,0.025,0.05,0.075,0.10,0.15}){
            const auto t=clock_type::now();
            std::optional<rate_image> rate;
            try{rate=plan->encode(weights,target);}
            catch(const std::invalid_argument& e){
                std::cout<<"rac_spark_rate_profile=reject variable_widths="<<variable_widths<<" target_nrmse="<<target<<" reason="<<e.what()<<"\n";continue;
            }
            const double encode_ms=elapsed(t);
            const auto& a=rate->encoded;
            require(rate->weight_nrmse<=target&&rate->worst_block_nrmse<=0.20,"Spark local rate error gate");
            device_tensor dw(a.tensor,stream);
            auto cpu=matvec(a.tensor,s.rows,s.cols,exact_x);
            std::vector<double> times;std::vector<integer> out;
            int exponent=0;
            for(int i=0;i<12;++i){
                const auto start=clock_type::now();
                auto y=dw.matvec(s.rows,s.cols,packed_x,stream);
                if(i>=3)times.push_back(elapsed(start));
                auto got=readback(y.grid,s.rows,stream);
                for(word r=0;r<s.rows;++r)require(got[r]==cpu[r].grid&&y.exponent==cpu[r].exponent,"Spark rate GPU integer parity");
                if(i==11){out=std::move(got);exponent=y.exponent;}
            }
            double err2=0,cross=0,ynorm=0,max_err=0;
            const double bound=std::nextafter(a.certified_max_error*l1,(std::numeric_limits<double>::infinity)());
            for(word r=0;r<s.rows;++r){
                const double y=std::ldexp(double(out[r]),exponent),err=std::fabs(y-reference[r]);
                const double rounding=double((std::numeric_limits<double>::epsilon)())*(sum_abs[r]+std::fabs(y)+1)*(s.cols+8);
                require(err<=bound+rounding,"Spark rate row certificate");
                err2+=err*err;cross+=y*reference[r];ynorm+=y*y;max_err=std::max(max_err,err);
            }
            ++rate_accepted;
            std::cout<<"rac_spark_rate_profile=accept variable_widths="<<variable_widths<<" target_nrmse="<<target<<" weight_nrmse="<<rate->weight_nrmse
                     <<" worst_block_nrmse="<<rate->worst_block_nrmse<<" exponent="<<a.tensor.transform().get().exponent
                     <<" packed_bytes="<<dw.resident_bytes()<<" ratio_q8="<<double(q8.size())/dw.resident_bytes()
                     <<" constant_blocks="<<a.constant_blocks<<" nibble_blocks="<<a.nibble_blocks<<" byte_blocks="<<a.byte_blocks
                     <<" certified_max_error="<<a.certified_max_error<<" output_nrmse="<<std::sqrt(err2/output_norm)
                     <<" output_cosine="<<(ynorm>0?cross/std::sqrt(ynorm*output_norm):0)
                     <<" output_max_error="<<max_err<<" matvec_ms="<<median(times)<<" encode_ms="<<encode_ms
                     <<" width_counts=";
            for(word bits=0;bits<=8;++bits)std::cout<<(bits?",":"")<<rate->width_counts[bits];
            std::cout<<" dense_materialization_bytes=0 integer_parity=yes validated=yes\n";
        }
    }
    total_rate_accepted+=rate_accepted;
    require(rate_accepted>0,"no Spark local rate-distortion profile accepted");
    std::cout<<"rac_spark_rate_accepted="<<rate_accepted<<" variable_widths="<<variable_widths<<" validated=yes\n";
    }
    require(total_rate_accepted>0,"no rate profiles");
    require(accepted>0&&batch_profiles>0,"no Spark precision/tensor-core profile accepted");
    std::cout<<"rac_spark_accepted_profiles="<<accepted<<" real_weight_slice_qualification=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

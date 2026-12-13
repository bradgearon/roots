#include "affine-program-cuda.cuh"
#include "affine-archive-cuda.cuh"
#include "affine-rate-distortion.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
namespace a=roots::memory::affine;
namespace p=a::program;
using a::word;using a::integer;using a::u64;
static void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
struct slice {word rows,cols;std::vector<float> values;};
static slice load(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(bool(f),"Spark graph fixture open");
    const auto bytes=f.tellg();f.seekg(0);
    slice s{};
    require(bool(f.read(reinterpret_cast<char*>(&s.rows),4).read(reinterpret_cast<char*>(&s.cols),4)),"Spark graph header");
    require(s.rows>=256&&s.rows<=2048&&s.cols>=256&&s.cols<=4096&&s.cols%256==0,"Spark graph bounded shape");
    require(bytes==std::streamoff(8+u64(s.rows)*s.cols*4),"Spark graph file extent");
    s.values.resize(size_t(s.rows)*s.cols);
    require(bool(f.read(reinterpret_cast<char*>(s.values.data()),std::streamsize(s.values.size()*4))),"Spark graph payload");
    return s;
}
static std::vector<float> square(const slice& s,word n){
    std::vector<float> out(size_t(n)*n);
    for(word r=0;r<n;++r)std::copy_n(s.values.data()+size_t(r)*s.cols,n,out.data()+size_t(r)*n);
    return out;
}
static std::vector<double> dense(const std::vector<float>& w,const std::vector<double>& x,word n,bool relu){
    std::vector<double> out(n,0);
    for(word r=0;r<n;++r){
        double sum=0;
        for(word j=0;j<n;++j)sum+=double(w[size_t(r)*n+j])*x[j];
        out[r]=relu?std::max(0.0,sum):sum;
    }
    return out;
}
// Derive a bounded search interval from represented magnitude. Coarsest
// exponent ensures <= 201 distinct integer positions across the complete
// signed envelope. This is a qualification policy, not a quality target.
static p::stage make_stage(const a::image& w,const a::image& x,word n,bool relu){
    const auto mw=w.transform().get(),mx=x.transform().get();
    const double peak=double(n)*std::ldexp(double(mw.bound),mw.exponent)*std::ldexp(double(mx.bound),mx.exponent);
    int e=0;if(peak>0)(void)std::frexp(peak/100,&e);
    e=std::max(a::min_exp,std::min(a::max_exp,e));
    const double inherited=a::product_error_bound(w.transform(),x.transform(),n);
    const double budget=a::error_add_up(inherited,std::ldexp(0.5,e));
    return {n,n,std::max(a::min_exp,e-31),e,0,0,relu,true,p::route::automatic,budget};
}
static void text_stage(std::ostream& out,const p::stage& s){
    out<<s.rows<<' '<<s.k<<' '<<s.min_exponent<<' '<<s.max_exponent<<' '<<s.bias<<' '
       <<s.bias_exponent<<' '<<word(s.relu)<<' '<<word(s.bounded)<<' '<<word(s.backend)<<' '<<s.budget<<'\n';
}
static p::plan compile_file(word n,p::stage first,p::stage second,const char* path){
    std::ostringstream text;text<<std::setprecision(17)<<n<<" 2\n";text_stage(text,first);text_stage(text,second);
    std::istringstream in(text.str());auto bytes=p::serialize(p::compile_text(in));
    {
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        require(bool(out.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(bytes.size()))),"Spark graph schedule write");
    }
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    require(bool(file)&&file.tellg()==std::streamoff(bytes.size()),"Spark graph schedule extent");
    file.seekg(0);
    std::vector<unsigned char> restored(bytes.size());
    require(bool(file.read(reinterpret_cast<char*>(restored.data()),std::streamsize(restored.size()))),"Spark graph schedule read");
    require(restored==bytes,"Spark graph schedule roundtrip");
    return p::deserialize(restored);
}
int main(int argc,char** argv)try{
    require(argc==4,"usage: roots-rag-spark-check weight-fixture-a weight-fixture-b schedule.rag");
    const auto first=load(argv[1]),second=load(argv[2]);
    const word n=std::min({512u,first.rows,first.cols,second.rows,second.cols})/256*256;
    require(n>=256,"Spark graph common square geometry");
    const auto w1=square(first,n),w2=square(second,n);
    require(w1!=w2,"Spark graph requires distinct slices");
    int devices=0;a::gpu::check(cudaGetDeviceCount(&devices),"Spark graph discovery");
    if(!devices)return 77;
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){
            cudaDeviceProp prop{};a::gpu::check(cudaGetDeviceProperties(&prop,i),"Spark graph device properties");
            if(std::string(prop.name).find("RTX 5080")!=std::string::npos&&prop.major==12&&prop.minor==0){selected=i;break;}
        }
        require(selected>=0,"Spark graph RTX 5080 not found");a::gpu::check(cudaSetDevice(selected),"Spark graph select device");
    }
    cudaStream_t stream=nullptr;a::gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"Spark graph stream");
    struct guard{cudaStream_t s;~guard(){(void)cudaStreamDestroy(s);}} lifetime{stream};
    // Synthetic exact dyadic input, not a real token activation.
    std::vector<std::int32_t> xgrid(n);std::vector<double> xreal(n);
    word seed=0x1234cafeu;
    for(word j=0;j<n;++j){
        seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
        xgrid[j]=int(seed%255)-127;xreal[j]=std::ldexp(double(xgrid[j]),-14);
    }
    auto x=a::image::pack(xgrid,-14,0,true);
    const auto hidden_real=dense(w1,xreal,n,true);
    const auto final_real=dense(w2,hidden_real,n,false);
    double norm=0;for(auto v:final_real)norm+=v*v;require(norm>0,"Spark graph degenerate reference");
    a::device_tensor dx(x,stream);
    a::rate_plan rp1(w1,{0.05,0.20,1u<<20,true}),rp2(w2,{0.05,0.20,1u<<20,true});
    word accepted=0;
    for(double target:{0.01,0.025,0.05}){
        std::optional<a::rate_image> wa,wb;
        try{wa=rp1.encode(w1,target);wb=rp2.encode(w2,target);}
        catch(const std::invalid_argument& e){std::cout<<"rag_spark_profile=reject target="<<target<<" reason="<<e.what()<<"\n";continue;}
        const auto& a0=wa->encoded.tensor;const auto& b0=wb->encoded.tensor;
        const auto s1=make_stage(a0,x,n,true);
        const auto cpu_hidden=p::execute_cpu(p::plan(n,{s1}),{&a0},x);
        // Calibrate the second stage's envelope to the encoded reference
        // intermediate of this fixture, then freeze both stage policies.
        const auto s2=make_stage(b0,cpu_hidden.output,n,false);
        auto plan=compile_file(n,s1,s2,argv[3]);
        const auto cpu=p::execute_cpu(plan,{&a0,&b0},x);
        a::device_tensor da(a0,stream),db(b0,stream);
        p::session session(plan);
        auto initial=session.execute({&da,&db},dx,stream,true);
        require(initial.output->matches_encoding(cpu.output,stream),"Spark graph calibration parity");
        std::vector<double> times;
        std::vector<p::trace> chosen;
        for(int i=0;i<9;++i){
            const auto start=std::chrono::steady_clock::now();
            auto run=session.execute({&da,&db},dx,stream);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(i>=2)times.push_back(ms);
            require(run.output->matches_encoding(cpu.output,stream),"Spark graph GPU packed parity");
            chosen=run.stages;
            for(size_t j=0;j<run.stages.size();++j){
                require(run.stages[j].exponent==cpu.stages[j].exponent&&run.stages[j].absolute_error==cpu.stages[j].absolute_error,"Spark graph stage policy parity");
            }
        }
        std::sort(times.begin(),times.end());
        // Freeze the calibrated grid and route. Re-check on each call.
        namespace ax=a::archive;
        auto fixed=p::specialize(plan,chosen);
        p::session prepared(fixed);
        std::vector<double> fixed_times;
        for(int i=0;i<9;++i){
            auto start=std::chrono::steady_clock::now();
            auto run=prepared.execute({&da,&db},dx,stream);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(i>=2)fixed_times.push_back(ms);
            require(run.output->matches_encoding(cpu.output,stream),"RAX1 prepared graph parity");
            for(auto t:run.stages)require(t.attempts==1,"RAX1 prepared one attempt");
        }
        std::sort(fixed_times.begin(),fixed_times.end());
        // Reuse the temporary schedule filename for the complete package.
        {
            std::ofstream file(argv[3],std::ios::binary|std::ios::trunc);
            ax::writer writer(file,fixed);writer.append(a0);writer.append(b0);writer.finish();
        }
        const u64 budget=std::max(dx.resident_bytes()+a0.resident_bytes()+ax::output_upper(n),
            dx.resident_bytes()+cpu.stages[0].bytes+b0.resident_bytes()+ax::output_upper(n));
        std::vector<double> stream_times;u64 uploaded=0,peak=0;
        for(int i=0;i<5;++i){
            auto start=std::chrono::steady_clock::now();
            std::ifstream file(argv[3],std::ios::binary);
            ax::reader reader(file);auto run=ax::execute_streamed(reader,dx,budget,stream);
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(i)stream_times.push_back(ms);
            require(run.result.output->matches_encoding(cpu.output,stream),"RAX1 streamed Spark parity");
            require(run.weight_upload_bytes==da.resident_bytes()+db.resident_bytes()&&run.logical_peak_bytes<=budget,"RAX1 streamed Spark accounting");
            uploaded=run.weight_upload_bytes;peak=run.logical_peak_bytes;
        }
        std::sort(stream_times.begin(),stream_times.end());
        std::cout<<"rax_spark_target="<<target<<" adaptive_ms="<<times[times.size()/2]
                 <<" prepared_ms="<<fixed_times[fixed_times.size()/2]<<" file_stream_ms="<<stream_times[stream_times.size()/2]
                 <<" weight_upload_bytes="<<uploaded<<" logical_peak_bytes="<<peak<<" budget_bytes="<<budget
                 <<" one_attempt_per_stage=yes validated=yes\n";
        double e2=0,cross=0,ynorm=0,max_err=0,hidden_e2=0,hidden_norm=0;
        const double bound=cpu.output.transform().error_bound();
        for(word i=0;i<n;++i){
            const double y=cpu.output.at(i).real(),err=std::fabs(y-final_real[i]);
            const double h=cpu_hidden.output.at(i).real(),he=std::fabs(h-hidden_real[i]);
            // Reference summation in binary64 has a small separate
            // rounding margin; propagated bounds refer to ideal reals.
            const double margin=1e-10*(1+std::fabs(y)+std::fabs(final_real[i]));
            require(err<=bound+margin&&he<=cpu_hidden.output.transform().error_bound()+margin,"Spark graph original reference envelope");
            e2+=err*err;cross+=y*final_real[i];ynorm+=y*y;max_err=std::max(max_err,err);
            hidden_e2+=he*he;hidden_norm+=hidden_real[i]*hidden_real[i];
        }
        const u64 q8_bytes=u64(n)*n*2/32*34,packed_bytes=da.resident_bytes()+db.resident_bytes();
        ++accepted;
        std::cout<<std::setprecision(9)<<"rag_spark_profile=accept target="<<target<<" square="<<n
                 <<" stages=2 schedule_bytes="<<p::serialize(plan).size()
                 <<" source_q8_bytes="<<q8_bytes<<" packed_weight_bytes="<<packed_bytes
                 <<" ratio_q8="<<double(q8_bytes)/packed_bytes
                 <<" weight1_nrmse="<<wa->weight_nrmse<<" weight2_nrmse="<<wb->weight_nrmse
                 <<" hidden_bytes="<<cpu_hidden.output.resident_bytes()<<" final_bytes="<<cpu.output.resident_bytes()
                 <<" hidden_nrmse="<<(hidden_norm>0?std::sqrt(hidden_e2/hidden_norm):0)
                 <<" output_nrmse="<<std::sqrt(e2/norm)<<" output_cosine="<<(ynorm>0?cross/std::sqrt(ynorm*norm):0)
                 <<" observed_max_error="<<max_err<<" propagated_bound="<<bound
                 <<" median_graph_ms="<<times[times.size()/2]<<" exponent1="<<cpu.stages[0].exponent
                 <<" exponent2="<<cpu.stages[1].exponent<<" intermediate_payload_d2h_bytes=0"
                 <<" diagnostic_readback_excluded=yes validated=yes\n";
    }
    require(accepted>0,"no Spark compressed graph profile accepted");
    std::cout<<"rag_spark_accepted="<<accepted<<" real_weight_slice_chain=yes transformer_inference=no validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

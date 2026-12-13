#include "affine-cuda.cuh"
#include "affine-graph-fixture.h"
#include "affine-output-fixture.h"
#include "affine-bounded-fixture.h"
#include <chrono>
#include <iostream>
using namespace roots::memory::affine;
namespace f=graph_fixture;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void reject(F fn){bool ok=false;try{fn();}catch(const std::exception&){ok=true;}require(ok,"expected rejection");}
static std::vector<integer> download(const device_result& r,cudaStream_t stream){
    std::vector<integer> out(r.count);
    gpu::check(cudaMemcpyAsync(out.data(),r.grid.get(),out.size()*sizeof(integer),cudaMemcpyDeviceToHost,stream),"RAC1 graph readback");
    gpu::check(cudaStreamSynchronize(stream),"RAC1 graph readback retired");return out;
}
int main()try{
    int devices=0;auto status=cudaGetDeviceCount(&devices);
    if(status==cudaErrorNoDevice||status==cudaErrorInsufficientDriver||(!devices&&status==cudaSuccess))return 77;
    gpu::check(status,"device discovery");
    if(std::getenv("ROOTS_RCP_REQUIRE_5080")){
        int selected=-1;
        for(int i=0;i<devices;++i){cudaDeviceProp p{};gpu::check(cudaGetDeviceProperties(&p,i),"device properties");
            if(std::string(p.name).find("RTX 5080")!=std::string::npos&&p.major==12&&p.minor==0){selected=i;break;}}
        require(selected>=0,"RTX 5080 not found");gpu::check(cudaSetDevice(selected),"select RTX 5080");
    }
    cudaStream_t stream=nullptr;gpu::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    struct guard{cudaStream_t s;~guard(){(void)cudaStreamDestroy(s);}} lifetime{stream};
    auto a=f::first_matrix(),x=f::activation(),b=f::second_matrix();
    const auto oracle=repack_exact(matvec(a,f::hidden,f::input,x),f::activation_op);
    device_tensor da(a,stream),dx(x,stream),db(b,stream);
    std::vector<double> times,fused_times;
    u64 hidden_bytes=0;
    for(int iteration=0;iteration<10;++iteration){
        auto start=std::chrono::steady_clock::now();
        auto acc=da.matvec(f::hidden,f::input,dx,stream);
        auto h=device_tensor::repack_exact(acc,f::activation_op,stream);
        acc.grid=gpu::buffer<integer>(); // accumulator no longer needed
        hidden_bytes=h.resident_bytes();
        require(hidden_bytes==oracle.resident_bytes(),"GPU exact packed output extent");
        auto y=db.matvec(f::output,f::hidden,h,stream);
        if(iteration)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        auto got=download(y,stream);
        require(y.exponent==-9,"GPU graph exponent");
        for(word r=0;r<f::output;++r)require(got[r]==f::expected(r),"GPU independent graph parity");
    }
    auto acc=da.matvec(f::hidden,f::input,dx,stream);
    reject([&]{(void)device_tensor::repack_exact(acc,{-3,0,false},stream);});
    auto good=device_tensor::repack_exact(acc,f::activation_op,stream);
    auto y=db.matvec(f::output,f::hidden,good,stream);
    auto got=download(y,stream);require(got[0]==f::expected(0),"rejected repack preserves source");
    // Approximate inputs do not gain an exact provenance by re-encoding.
    auto approx=image::floats({0.1f,0.2f},-3,false);
    device_tensor dapprox(approx,stream);
    auto ar=dapprox.dot(dapprox,stream);
    reject([&]{(void)device_tensor::repack_exact(ar,{-6,0,false},stream);});
    // Tail, all-zero block, and wider rejection via trusted fixture results.
    int dev=-1;gpu::check(cudaGetDevice(&dev),"fixture device");
    auto make_fixture_result=[&](std::vector<integer> v,int e){
        device_result r{gpu::buffer<integer>(v.size()),word(v.size()),e,dev,true};
        gpu::check(cudaMemcpyAsync(r.grid.get(),v.data(),v.size()*sizeof(integer),cudaMemcpyHostToDevice,stream),"fixture upload");
        gpu::check(cudaStreamSynchronize(stream),"fixture retired");return r;
    };
    auto tail=make_fixture_result({-4,0,8},-4);
    auto packed=device_tensor::repack_exact(tail,{-3,1,true},stream);
    auto tref=image::pack({1,1,1});device_tensor ones(tref,stream);
    auto sum=packed.dot(ones,stream);require(sum.exponent==-3&&download(sum,stream)[0]==6,"tail exact graph");
    auto wide=make_fixture_result({0,1,256},0);
    reject([&]{(void)device_tensor::repack_exact(wide,{0,0,false},stream);});
    // Measure the fused graph after warming, excluding diagnostic readback.
    for(int iteration=0;iteration<10;++iteration){
        auto start=std::chrono::steady_clock::now();
        auto h=da.matvec_packed(f::hidden,f::input,dx,f::activation_op,stream);
        auto out=db.matvec(f::output,f::hidden,h,stream);
        if(iteration)fused_times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        auto got=download(out,stream);
        require(out.exponent==-9&&h.resident_bytes()==oracle.resident_bytes(),"fused graph extent");
        for(word r=0;r<f::output;++r)require(got[r]==f::expected(r),"fused graph parity");
        if(!iteration)require(h.matches_encoding(oracle,stream),"fused graph exact encoding");
    }
    reject([&]{(void)da.matvec_packed(f::hidden,f::input,dx,{-3,0,false},stream);});
    require(da.matvec_packed(f::hidden,f::input,dx,f::activation_op,stream).matches_encoding(oracle,stream),"fused rejection preserves inputs");
    std::sort(fused_times.begin(),fused_times.end());
    // Larger nonconstant fixture: 4099 rows (tail tile), 1024 columns.
    // Every row varies by [-3,-1,1,3], whose sum is exactly zero.
    // The activation sums to one so the independently known result is base.
    constexpr word large_rows=4099,large_k=1024;
    std::vector<std::int32_t> large_w(size_t(large_rows)*large_k),large_out(large_rows);
    for(word r=0;r<large_rows;++r){
        const word block=r/256,j=r%256;
        const int b=block%3==0?-2:block%3==1?int(j%16)-7:int(j%256)-120;
        for(word c=0;c<large_k;++c)large_w[size_t(r)*large_k+c]=b+2*int(c%4)-3;
        large_out[r]=std::max(0,b+1);
    }
    auto big_a=image::pack(large_w,-4),big_x=image::pack(std::vector<std::int32_t>(large_k,1),-10);
    auto big_ref=image::pack(large_out,-4);
    device_tensor big_da(big_a,stream),big_dx(big_x,stream);
    std::vector<double> big_split,big_fused;
    for(int i=0;i<10;++i){
        auto t=std::chrono::steady_clock::now();
        auto acc=big_da.matvec(large_rows,large_k,big_dx,stream);
        auto split=device_tensor::repack_exact(acc,{-4,1,true},stream);
        acc.grid=gpu::buffer<integer>();
        if(i)big_split.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
        require(split.matches_encoding(big_ref,stream),"large split parity");
        t=std::chrono::steady_clock::now();
        auto fused=big_da.matvec_packed(large_rows,large_k,big_dx,{-4,1,true},stream);
        if(i)big_fused.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
        require(fused.matches_encoding(big_ref,stream),"large fused every encoded word parity");
    }
    {
        // Rows > 1 require complete codec blocks, so use a full-width fixture.
        std::vector<std::int32_t> wide_w(3*256);
        for(word r=0;r<3;++r)std::fill_n(wide_w.begin()+r*256,256,r==0?0:r==1?1:256);
        auto wide_m=image::pack(wide_w,0),unit_x=image::pack(std::vector<std::int32_t>(256,1),-8);
        device_tensor wm(wide_m,stream),ux(unit_x,stream);
        reject([&]{(void)wm.matvec_packed(3,256,ux,{0,0,false},stream);});
        auto single=image::pack(std::vector<std::int32_t>(256,-2),0);
        device_tensor sd(single,stream);
        auto constant=sd.matvec_packed(1,256,ux,{0,0,true},stream);
        require(constant.matches_encoding(image::pack({0},0),stream),"fused constant zero payload");
    }
    std::sort(big_split.begin(),big_split.end());std::sort(big_fused.begin(),big_fused.end());
    std::cout<<"rac_fused_rows="<<large_rows<<" rac_k="<<large_k<<" output_packed_bytes="<<big_ref.resident_bytes()
             <<" split_accumulator_bytes="<<u64(large_rows)*8<<" fused_accumulator_bytes=0"
             <<" fused_provisional_capacity_bytes="<<u64(blocks(large_rows))*256
             <<" split_median_ms="<<big_split[big_split.size()/2]<<" fused_median_ms="<<big_fused[big_fused.size()/2]
             <<" validated=yes\n";
    std::cout<<"rac_fused_graph_median_ms="<<fused_times[fused_times.size()/2]
             <<" intermediate_dense_accumulator_bytes=0 repack_metadata_d2h_bytes=12 validated=yes\n";
    std::sort(times.begin(),times.end());
    std::cout<<"rac_graph_layers=2 hidden_elements="<<f::hidden<<" hidden_fp32_bytes="<<u64(f::hidden)*4
             <<" hidden_packed_bytes="<<hidden_bytes<<" repack_metadata_d2h_bytes=12 intermediate_payload_d2h_bytes=0"
             <<" dense_fp32_materialization_bytes=0 median_graph_ms="<<times[times.size()/2]<<" validated=yes\n";
    {
        namespace v=output_fixture;
        // Test output packing independently of the matvec, including
        // odd-width cross-word tails and a following partial block.
        for(word bits=1;bits<=8;++bits){
            for(word n:{3u,17u,33u,65u,255u,259u}){
                const auto a=v::accumulator(bits,n);
                std::vector<integer> input;input.reserve(n);
                for(auto x:a)input.push_back(x.grid);
                const auto ref=repack_exact(a,v::op);
                const auto src=make_fixture_result(std::move(input),-13);
                auto h=device_tensor::repack_exact(src,v::op,stream);
                require(h.matches_encoding(ref,stream),"GPU variable-width repack every word");
            }
        }
        const auto a=v::matrix(),x=v::activation(),ref=v::oracle();
        device_tensor da(a,stream),dx(x,stream);
        auto acc=da.matvec(v::rows,v::k,dx,stream);
        auto split=device_tensor::repack_exact(acc,v::op,stream);
        auto fused=da.matvec_packed(v::rows,v::k,dx,v::op,stream);
        auto legacy=device_tensor::repack_exact(acc,{-5,2,false,false},stream);
        require(split.matches_encoding(ref,stream)&&fused.matches_encoding(ref,stream),"GPU variable output split/fused encoding parity");
        require(fused.resident_bytes()<legacy.resident_bytes(),"GPU variable output storage reduction");
        // Feed compressed output directly into a second independent
        // matrix-vector operation; use one row to permit the tail.
        std::vector<std::int32_t> second(v::rows);
        for(word i=0;i<v::rows;++i)second[i]=int(i%7)-3;
        auto w=image::pack(second,-3,0,true);
        device_tensor dw(w,stream);
        auto y=dw.matvec(1,v::rows,fused,stream);
        const auto expected=v::expected();
        integer total=0;
        for(word i=0;i<v::rows;++i)total+=integer(second[i])*expected[i];
        require(y.exponent==-8&&download(y,stream)[0]==total,"GPU variable output second layer");
        reject([&]{(void)device_tensor::repack_exact(acc,{-4,0,false,true},stream);});
        require(fused.matches_encoding(ref,stream),"GPU variable output rejection preserves result");
        std::cout<<"rac_variable_output_gpu_rows="<<v::rows<<" packed_bytes="<<fused.resident_bytes()
                 <<" legacy_bytes="<<legacy.resident_bytes()
                 <<" all_widths=1_to_8 split_fused_parity=yes chained_matvec=yes"
                 <<" fused_dense_global_accumulator_bytes=0 validated=yes\n";
    }
    {
        namespace b=bounded_fixture;
        const auto a=b::matrix(),x=b::activation(),w=b::second();
        const auto acc=matvec(a,b::rows,b::k,x);
        const double first_error=matvec_error_bound(a,b::rows,b::k,x);
        const auto h_ref=repack_bounded(acc,b::first_op,first_error,b::first_budget);
        const auto second_ref=matvec(w,1,b::rows,h_ref);
        const double second_error=matvec_error_bound(w,1,b::rows,h_ref);
        const auto y_ref=repack_bounded(second_ref,b::second_op,second_error,b::second_budget);
        device_tensor da(a,stream),dx(x,stream),dw(w,stream);
        auto dacc=da.matvec(b::rows,b::k,dx,stream);
        require(!dacc.exact&&dacc.absolute_error==first_error,"GPU first error metadata");
        reject([&]{(void)device_tensor::repack_exact(dacc,b::first_op,stream);});
        reject([&]{(void)device_tensor::repack_bounded(dacc,b::first_op,0.001,stream);});
        reject([&]{(void)da.matvec_packed_bounded(b::rows,b::k,dx,b::first_op,0.001,stream);});
        auto split=device_tensor::repack_bounded(dacc,b::first_op,b::first_budget,stream);
        auto fused=da.matvec_packed_bounded(b::rows,b::k,dx,b::first_op,b::first_budget,stream);
        require(split.matches_encoding(h_ref,stream)&&fused.matches_encoding(h_ref,stream),"GPU bounded split/fused reference parity");
        require(split.error_bound()==h_ref.transform().error_bound(),"GPU propagated bound parity");
        auto y=dw.matvec(1,b::rows,fused,stream);
        require(!y.exact&&y.absolute_error==second_error,"GPU chained bound metadata");
        auto output=device_tensor::repack_bounded(y,b::second_op,b::second_budget,stream);
        auto fused_output=dw.matvec_packed_bounded(1,b::rows,fused,b::second_op,b::second_budget,stream);
        require(output.matches_encoding(y_ref,stream)&&fused_output.matches_encoding(y_ref,stream),"GPU bounded final reference parity");
        const double observed=std::fabs(y_ref.at(0).real()-b::reference());
        require(observed<=output.error_bound()&&output.error_bound()<=b::second_budget,"GPU bounded original reference");
        // Also exercise approximate dot and batched result metadata.
        auto d=dx.dot(dx,stream);
        require(!d.exact&&d.absolute_error==dot_error_bound(x,x),"GPU dot propagated error");
        auto batch=da.matmul_batch(b::rows,b::k,1,dx,batch_backend::dp4a,stream);
        require(!batch.exact&&batch.absolute_error==first_error,"GPU batch propagated error");
        std::cout<<"rac_bounded_graph_gpu_observed="<<observed<<" certified="<<output.error_bound()
                 <<" hidden_error="<<fused.error_bound()<<" hidden_bytes="<<fused.resident_bytes()
                 <<" intermediate_payload_d2h_bytes=0 split_fused_parity=yes validated=yes\n";
    }
    std::cout<<"RAC1 CUDA exact graph passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

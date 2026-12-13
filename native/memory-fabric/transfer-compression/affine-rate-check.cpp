#include "affine-rate-distortion.h"
#include <iostream>
using namespace roots::memory::affine;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void reject(F fn){bool ok=false;try{fn();}catch(const std::invalid_argument&){ok=true;}require(ok,"expected rejection");}
int main()try{
    std::vector<float> values(3*block_words+3);
    for(word j=0;j<block_words;++j){
        values[j]=0.125f;
        values[block_words+j]=float(int(j%16)-8)/256;
        values[2*block_words+j]=float(int(j)-128)/1024;
    }
    values[3*block_words]=0;values[3*block_words+1]=0;values[3*block_words+2]=0;
    rate_plan p(values,{0.20,0.20,1u<<20});
    auto high=p.encode(values,0);
    require(high.weight_nrmse==0&&high.encoded.constant_blocks==2&&high.encoded.nibble_blocks==1&&high.encoded.byte_blocks==1,"rate exact mixed baseline");
    auto low=p.encode(values,0.1);
    require(low.encoded.tensor.resident_bytes()<high.encoded.tensor.resident_bytes()&&low.weight_nrmse<=0.1&&low.worst_block_nrmse<=0.20,"rate chooses cheaper blocks");
    for(word i=0;i<values.size();++i)require(std::fabs(low.encoded.tensor.at(i).real()-values[i])<=low.encoded.certified_max_error,"rate pointwise certificate");
    auto zeros=std::vector<float>(257,0);
    rate_plan z(zeros,{0,0,1u<<20});
    require(z.encode(zeros,0).encoded.constant_blocks==2,"zero norm");
    reject([&]{(void)p.encode(values,0.21);});
    reject([]{rate_plan invalid({0,1,0.1234567f},{0,0,16});});
    reject([]{rate_plan invalid({(std::numeric_limits<float>::infinity)()},{0.1,0.2,1u<<20});});
    // Exact width selection and cross-word/last-word safety. Each tail
    // has at least two adjacent codes and the full code range.
    for(word bits=1;bits<=8;++bits){
        for(word n:{3u,5u,17u,31u,33u,65u,255u,256u,259u}){
            std::vector<std::int32_t> v(n);
            for(word i=0;i<n;++i)v[i]=int((i%3==0?0:i%3==1?1:(1u<<bits)-1)*3)-7;
            const auto x=image::pack(v,-5,0,true);
            integer sum=0,dot_ref=0;
            for(word i=0;i<n;++i){require(x.at(i).grid==v[i],"variable lane exact tail");sum+=v[i];dot_ref+=integer(v[i])*v[i];}
            require(x.descriptors()[0].bits==bits&&x.sum().grid==sum&&dot(x,x).grid==dot_ref,"variable lane exact arithmetic");
            u64 expected=0;for(word b=0;b<blocks(n);++b)expected+=16+4*((block_length(n,b)*bits+31)/32);
            require(x.resident_bytes()==expected,"variable lane storage extent");
        }
    }
    // Identical budgets, no change to original codec's default behavior.
    rate_plan variable(values,{0.20,0.20,1u<<20,true});
    auto narrow=variable.encode(values,0.10);
    require(narrow.weight_nrmse<=0.10&&narrow.worst_block_nrmse<=0.20,"variable rate error gate");
    require(narrow.encoded.tensor.resident_bytes()<=low.encoded.tensor.resident_bytes(),"variable rate fixture storage");
    std::cout<<"rac_variable_rate_bytes="<<narrow.encoded.tensor.resident_bytes()
             <<" legacy_rate_bytes="<<low.encoded.tensor.resident_bytes()<<" validated=yes\n";
    std::cout<<"rac_rate_exact_bytes="<<high.encoded.tensor.resident_bytes()<<" rac_rate_compact_bytes="<<low.encoded.tensor.resident_bytes()
             <<" measured_nrmse="<<low.weight_nrmse<<" worst_block_nrmse="<<low.worst_block_nrmse<<" validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

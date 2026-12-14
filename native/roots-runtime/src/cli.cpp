#include <roots/roots.hpp>
#include <charconv>
#include <fstream>
#include <iostream>
#include <limits>
#include <string_view>
namespace rt=roots::runtime;
namespace t=rt::isa;
static void help() {
    std::cout<<"roots runtime info\n"
             <<"roots runtime assembly [--aot-dir DIRECTORY]\n"
             <<"roots runtime rcp-probe FILE [--capacity | --bandwidth-mb-s N --decode-us N]\n"
             <<"roots runtime rct-probe FILE [--allow-error N]\n"
             <<"Probe files: little-endian u32 or f32; bounded, read-only, no model conversion.\n";
}
static double number(std::string_view s) {
    double value=0;auto r=std::from_chars(s.data(),s.data()+s.size(),value);
    if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||!std::isfinite(value)||value<0)
        throw std::invalid_argument("invalid nonnegative number");
    return value;
}
static std::vector<uint32_t> read_words(const std::filesystem::path& p,size_t limit) {
    auto size=std::filesystem::file_size(p);
    if(!size||size%4||size/4>limit)throw std::length_error("file must contain 1..bounded complete 32-bit words");
    std::ifstream f(p,std::ios::binary);
    if(!f)throw std::runtime_error("open probe file");
    std::vector<uint32_t> out;out.reserve(static_cast<size_t>(size/4));
    for(uintmax_t i=0;i<size/4;++i) {
        unsigned char b[4];if(!f.read(reinterpret_cast<char*>(b),4))throw std::runtime_error("short probe read");
        out.push_back(uint32_t(b[0])|(uint32_t(b[1])<<8)|(uint32_t(b[2])<<16)|(uint32_t(b[3])<<24));
    }
    if(f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("probe file grew");
    return out;
}
static int run(const std::vector<std::string>& args) {
    rt::Runtime runtime;
    if(args.empty()||args[0]=="--help"||args[0]=="help"){help();return 0;}
    const auto& action=args[0];
    if(action=="info"&&args.size()==1) {
        std::cout<<"roots_runtime=yes assembly=existing_tensor_isa rcp=local_page_oracle rct=local_bitplane_oracle "
                 <<"aot=ptx_inventory jit=existing_cuda_adapter gpu_dispatch_in_cli=no\n";return 0;
    }
    if(action=="assembly") {
        if(args.size()!=1&&(args.size()!=3||args[1]!="--aot-dir"))throw std::invalid_argument("assembly arguments");
        rt::ProgramBuilder b;
        auto x=b.bind({{1,0,16},t::dtype::f32,1,{4,0,0,0}});
        auto y=b.bind({{2,0,16},t::dtype::f32,1,{4,0,0,0}});
        auto z=b.bind({{3,0,4},t::dtype::f32,1,{1,0,0,0}});
        b.emit({t::op::scale,y,x,t::none,2}).emit({t::op::relu,y,y}).emit({t::op::sum,z,y});
        auto compiled=runtime.compiler().compile(b.build());
        auto graph=runtime.planner().dependencies(compiled);
        float in[]={1,-2,3,-4},out[4]={},sum=0;
        runtime.execute_reference(compiled,{{1,reinterpret_cast<unsigned char*>(in),sizeof(in),false},
            {2,reinterpret_cast<unsigned char*>(out),sizeof(out),true},
            {3,reinterpret_cast<unsigned char*>(&sum),sizeof(sum),true}});
        if(sum!=8)throw std::runtime_error("assembly reference parity");
        if(args.size()==3)runtime.compiler().emit_aot(compiled,std::filesystem::u8path(args[2]));
        std::cout<<"roots_assembly=yes instructions="<<compiled.assembly().code.size()
                 <<" passes="<<compiled.plan().passes.size()<<" waves="<<graph.waves.size()
                 <<" result="<<sum<<" aot_inventory="<<(args.size()==3?"yes":"no")<<"\n";
        return 0;
    }
    if(action=="rcp-probe"&&args.size()>=2) {
        rt::CompressionPolicy p;
        bool have_bandwidth=false,have_decode=false,capacity=false;
        for(size_t i=2;i<args.size();++i) {
            if(args[i]=="--capacity"&&!capacity){capacity=true;p.objective=rt::Objective::capacity;}
            else if(args[i]=="--bandwidth-mb-s"&&!have_bandwidth&&i+1<args.size()){
                p.transfer_bytes_per_us=number(args[++i]);have_bandwidth=true;
            } else if(args[i]=="--decode-us"&&!have_decode&&i+1<args.size()){
                p.decode_us=number(args[++i]);have_decode=true;
            } else throw std::invalid_argument("RCP arguments");
        }
        if(capacity?(have_bandwidth||have_decode):(!have_bandwidth||!have_decode||p.transfer_bytes_per_us<=0))
            throw std::invalid_argument("choose capacity or supply both measured bandwidth and decode time");
        auto words=read_words(std::filesystem::u8path(args[1]),1u<<20);
        auto d=runtime.compression().rcp_auto(words,p);
        std::cout<<"roots_rcp_probe=yes selected="<<(d.image?"yes":"no")<<" source_bytes="<<d.source_bytes
                 <<" packed_bytes="<<d.packed_bytes<<" reason="<<d.reason<<"\n";return 0;
    }
    if(action=="rct-probe"&&(args.size()==2||args.size()==4)) {
        rt::RctPolicy p;p.packed_dot_supported=true; // existing reference dot only
        if(args.size()==4){if(args[2]!="--allow-error")throw std::invalid_argument("RCT arguments");p.allow_approximate=true;p.max_absolute_error=number(args[3]);}
        auto words=read_words(std::filesystem::u8path(args[1]),rt::rct::block_size);
        std::vector<float> values;for(auto w:words)values.push_back(std::bit_cast<float>(w));
        auto d=runtime.compression().rct_auto(values,p);
        std::cout<<"roots_rct_probe=yes candidate="<<(d.block?"yes":"no")<<" source_bytes="<<d.source_bytes
                 <<" packed_bytes="<<d.packed_bytes<<" exact="<<(d.exact?"yes":"no")
                 <<" max_absolute_error="<<d.max_absolute_error<<" model_qualified=no reason="<<d.reason<<"\n";return 0;
    }
    throw std::invalid_argument("unknown runtime command or invalid arguments");
}
int main(int argc,char** argv) {
    try {
        // roots.cmd forwards its original argument vector without SHIFT/requoting.
        int first=argc>1&&std::string_view(argv[1])=="runtime"?2:1;
        return run(std::vector<std::string>(argv+first,argv+argc));
    }
    catch(const std::exception& e){std::cerr<<"roots-runtime: "<<e.what()<<"\n";return 1;}
}

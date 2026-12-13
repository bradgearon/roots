#include "tensor-cuda-executor.h"
#include "tensor-ggml-lowering.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
using namespace roots::memory;
namespace t=compute::tensor;
namespace fs=std::filesystem;
struct object_record{uint64_t bytes;bool writable,initial;address a{};bool allocated=false;};
static void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static t::op parse_op(const std::string& name){
    static const std::map<std::string,t::op> ops={{"copy",t::op::copy},{"add",t::op::add},{"mul",t::op::mul},
        {"scale",t::op::scale},{"gelu",t::op::gelu},{"tanh",t::op::tanh},{"rmsnorm",t::op::rmsnorm},
        {"rope_split",t::op::rope_split},{"matmul_quantized",t::op::matmul_quantized},
        {"matmul_f32_t",t::op::matmul_f32_t},{"matmul_f32",t::op::matmul_f32},{"softmax",t::op::softmax}};
    return ops.at(name);
}
struct stage{t::program p;std::vector<uint16_t> checks,logits;};
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        require(argc==2||argc==3,"usage: roots-gemma-native-check directory [--graph]");
        bool graph=argc==3;require(!graph||std::string(argv[2])=="--graph","unknown option");
        fs::path dir=fs::u8path(argv[1]);std::ifstream manifest(dir/"model.txt");
        std::string magic;size_t nobj=0,nstage=0;require(bool(manifest>>magic>>nobj>>nstage)&&magic=="ROOTS_GEMMA_V1"&&nobj&&nobj<=100000&&nstage&&nstage<=8192,"model manifest");
        std::vector<object_record> objects(nobj+1);uint64_t budget=0;
        for(size_t j=1;j<=nobj;++j){
            uint64_t id,b;int w,i;require(bool(manifest>>id>>b>>w>>i)&&id==j&&b&&b<=uint64_t(1)<<31&&(w==0||w==1)&&(i==0||i==1)&&(i||w),"object record");
            require(b<=UINT64_MAX-budget,"model budget overflow");budget+=b;
            objects[j]={b,bool(w),bool(i)};
        }
        manifest>>std::ws;require(manifest.eof(),"extra manifest data");
        std::vector<stage> stages;stages.reserve(nstage);std::vector<size_t> last(nobj+1,0);
        for(size_t j=0;j<nstage;++j){
            std::ifstream in(dir/("stage-"+std::to_string(j)+".txt"));
            size_t nr,nc,nt,nl;require(bool(in>>nr>>nc>>nt>>nl)&&nr&&nr<=t::max_registers&&nc&&nc<=t::max_instructions&&nt<=nr&&nl<=nr,"stage header");
            stage s;s.p.work_budget=t::max_program_work;
            for(size_t k=0;k<nr;++k){
                uint64_t id,offset,bytes,rows,cols;int type,rank;
                require(bool(in>>id>>offset>>bytes>>type>>rank>>rows>>cols)&&id&&id<=nobj&&(rank==1||rank==2),"stage view");
                auto& o=objects[id];require(offset<=o.bytes&&bytes<=o.bytes-offset,"object extent");
                s.p.registers.push_back({{id,offset,bytes},t::ggml_dtype(type),uint8_t(rank),{rows,cols,0,0}});
                last[id]=j;
            }
            for(size_t k=0;k<nc;++k){
                std::string name;unsigned d,a,b;float imm;
                require(bool(in>>name>>d>>a>>b>>imm)&&d<nr&&(a<nr||a==t::none)&&(b<nr||b==t::none)&&std::isfinite(imm),"stage instruction");
                require(objects[s.p.registers[d].address.object].writable,"immutable output");
                s.p.code.push_back({parse_op(name),uint16_t(d),uint16_t(a),uint16_t(b),imm});
            }
            for(size_t k=0;k<nt+nl;++k){unsigned reg;require(bool(in>>reg)&&reg<nr,"stage output");auto& v=s.p.registers[reg];require(v.type==t::dtype::f32,"output type");(k<nt?s.checks:s.logits).push_back(uint16_t(reg));}
            in>>std::ws;require(in.eof(),"extra stage data");
            (void)t::validate(s.p);stages.push_back(std::move(s));
        }
        // No reads of uninitialized object ranges: track writes across stages,
        // including partial cache rows and aliases, before touching hardware.
        std::vector<std::vector<std::pair<uint64_t,uint64_t>>> initialized(nobj+1);
        for(size_t id=1;id<=nobj;++id)if(objects[id].initial)initialized[id].push_back({0,objects[id].bytes});
        auto ready=[&](const t::view& v){
            uint64_t at=v.address.offset,end=at+v.address.bytes;
            for(auto span:initialized[v.address.object]){
                if(span.first>at)break;
                if(span.second>at)at=span.second;
                if(at>=end)return true;
            }return false;
        };
        auto mark=[&](const t::view& v){
            auto& spans=initialized[v.address.object];spans.push_back({v.address.offset,v.address.offset+v.address.bytes});
            std::sort(spans.begin(),spans.end());size_t n=0;
            for(auto span:spans){if(n&&span.first<=spans[n-1].second)spans[n-1].second=std::max(spans[n-1].second,span.second);else spans[n++]=span;}spans.resize(n);
        };
        for(auto& s:stages){
            for(auto i:s.p.code){
                for(auto a:{i.a,i.b})if(a!=t::none)require(ready(t::reg(s.p,a)),"read of uninitialized model/cache range");
                mark(t::reg(s.p,i.dst));
            }
            for(auto r:s.checks)require(ready(t::reg(s.p,r)),"uninitialized oracle output");
            for(auto r:s.logits)require(ready(t::reg(s.p,r)),"uninitialized logits");
        }
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
        t::cuda_executor exec(ctx);uint64_t uploaded=0,checked=0;double gpu_ms=0,wall_ms=0;
        uint64_t logit_index=0,best_index=0;float best=-std::numeric_limits<float>::infinity();
        for(size_t j=0;j<stages.size();++j){
            auto& s=stages[j];std::vector<t::cuda_binding> binds;std::set<uint64_t> ids;
            for(auto& v:s.p.registers)ids.insert(v.address.object);
            for(auto id:ids){
                auto& o=objects[id];
                if(!o.allocated){
                    o.a=mem.allocate("gpu",o.bytes);o.allocated=true;
                    if(o.initial){
                        auto path=dir/("object-"+std::to_string(id)+".bin");
                        require(fs::file_size(path)==o.bytes,"input byte extent");
                        std::ifstream in(path,std::ios::binary);
                        std::vector<unsigned char> buf(host_size(std::min<uint64_t>(o.bytes,8u<<20)));
                        for(uint64_t at=0;at<o.bytes;at+=buf.size()){
                            auto n=host_size(std::min<uint64_t>(buf.size(),o.bytes-at));
                            require(bool(in.read(reinterpret_cast<char*>(buf.data()),n)),"read model object");
                            mem.upload(fabric::offset(o.a,at),buf.data(),n);uploaded+=n;
                        }
                    }
                }
                binds.push_back({id,o.a,o.bytes,o.writable});
            }
            t::execution_options opts;opts.graph=graph;opts.fuse_graph=graph;
            auto stats=exec.execute(mem,s.p,binds,t::cuda_route::automatic,true,opts);
            require(!stats.payload_h2d&&!stats.payload_d2h,"execution residency");
            gpu_ms+=stats.kernel_ms;wall_ms+=stats.wall_ms;
            auto download=[&](uint16_t reg){
                const auto& v=t::reg(s.p,reg);std::vector<float> data(host_size(v.elements()));
                mem.download(fabric::offset(objects[v.address.object].a,v.address.offset),data.data(),host_size(v.address.bytes));
                for(auto x:data)require(std::isfinite(x),"nonfinite output");
                return data;
            };
            for(auto reg:s.checks){
                auto data=download(reg);auto path=dir/("ref-"+std::to_string(j)+"-"+std::to_string(reg)+".bin");
                require(fs::file_size(path)==data.size()*4,"oracle extent");std::ifstream in(path,std::ios::binary);
                std::vector<float> ref(data.size());require(bool(in.read(reinterpret_cast<char*>(ref.data()),ref.size()*4)),"oracle read");
                double err=0,den=0,max_abs=0;size_t bad=0;
                for(size_t k=0;k<data.size();++k){require(std::isfinite(ref[k]),"nonfinite oracle");
                    double d=double(data[k])-ref[k];err+=d*d;den+=double(ref[k])*ref[k];max_abs=std::max(max_abs,std::abs(d));
                    if(std::abs(d)>0.003*(1+std::abs(ref[k])))++bad;
                }
                std::cout<<"stage="<<j<<" reg="<<reg<<" values="<<data.size()<<" max_abs="<<max_abs<<" relative_l2="<<std::sqrt(err/std::max(den,1e-30))<<" mismatches="<<bad<<std::endl;
                require(!bad,"Gemma reference mismatch");checked+=data.size();
            }
            for(auto reg:s.logits){auto data=download(reg);for(float value:data){if(value>best){best=value;best_index=logit_index;}++logit_index;}}
            std::cout<<"stage="<<j<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms<<" launches="<<stats.launches
                <<" aot_loads="<<stats.aot_loads<<" ptx_loads="<<stats.ptx_loads<<" payload_h2d=0 payload_d2h=0 executed=yes"<<std::endl;
            for(auto id:ids)if(last[id]==j){mem.release(objects[id].a);objects[id].allocated=false;}
        }
        std::cout<<"native_gemma stages="<<stages.size()<<" checked_values="<<checked<<" upload_bytes="<<uploaded
            <<" gpu_ms="<<gpu_ms<<" executor_wall_ms="<<wall_ms<<" logits="<<logit_index;
        if(logit_index)std::cout<<" greedy_token_id="<<best_index<<" greedy_logit="<<best;
        std::cout<<" validated="<<(checked?"reference_checked":"execution_only")<<std::endl;return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}

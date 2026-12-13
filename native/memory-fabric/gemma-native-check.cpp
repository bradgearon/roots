#include "tensor-cuda-executor.h"
#include "tensor-ggml-lowering.h"
#include "tensor-program-aot.h"
#include "striped-storage.h"
#include <random>
#include <numeric>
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
struct row_source{
    uint64_t base=0,stride=0,rows=0,width=0;int type=0;uint64_t first=0,count=0;float scale=0;int64_t token=-1;
};
struct generation_step{size_t end=0,pos=0;int64_t input=-1,eos=-1;uint64_t vocab=0;};
static uint64_t row_bytes(int type,uint64_t width){
    if(type==30){require(width<=UINT64_MAX/2,"BF16 extent");return width*2;}
    return t::storage_bytes(t::ggml_dtype(type),width);
}
static float row_value(int type,const unsigned char* data,uint64_t at){
    if(type==30){uint16_t h;std::memcpy(&h,data+at*2,2);uint32_t bits=uint32_t(h)<<16;float f;std::memcpy(&f,&bits,4);return f;}
    auto dt=t::ggml_dtype(type);
    if(dt==t::dtype::f32)return t::read_f32(data,at);
    if(dt==t::dtype::f16)return t::read_f16(data,at);
    return t::read_quantized(dt,data,at);
}
static size_t sample_token(const std::vector<float>& logits,double temperature,std::mt19937_64& rng){
    require(!logits.empty(),"empty logits");
    auto best=std::max_element(logits.begin(),logits.end());
    if(temperature==0)return size_t(best-logits.begin());
    double total=0;for(float x:logits)total+=std::exp((double(x)-*best)/temperature);
    auto draw=std::generate_canonical<double,53>(rng)*total;
    double cumulative=0;for(size_t j=0;j<logits.size();++j){
        cumulative+=std::exp((double(logits[j])-*best)/temperature);
        if(draw<cumulative)return j;
    }
    return size_t(best-logits.begin());
}
int main(int argc,char** argv){
    try{
        require(argc>=2,"usage: roots-gemma-native-check directory [--graph] [--gguf FILE] [--emit-ptx DIR] [--logits FILE] [--temperature N] [--seed N] [--no-attention-fusion]");
        bool graph=false,fuse_attention=true;fs::path gguf,emit,logit_file;double temperature=0;uint64_t seed=42;
        for(int j=2;j<argc;++j){
            std::string flag=argv[j];
            if(flag=="--graph"){graph=true;continue;}
            if(flag=="--no-attention-fusion"){fuse_attention=false;continue;}
            require(j+1<argc,"missing option value");std::string value=argv[++j];
            if(flag=="--gguf")gguf=fs::u8path(value);
            else if(flag=="--emit-ptx")emit=fs::u8path(value);
            else if(flag=="--logits")logit_file=fs::u8path(value);
            else if(flag=="--temperature"){size_t n=0;temperature=std::stod(value,&n);require(n==value.size()&&std::isfinite(temperature)&&temperature>=0&&temperature<=100,"temperature");}
            else if(flag=="--seed"){size_t n=0;seed=std::stoull(value,&n);require(n==value.size(),"seed");}
            else throw std::invalid_argument("unknown option "+flag);
        }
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
        if(!emit.empty()){
            std::vector<t::program> programs;programs.reserve(stages.size());
            for(auto& s:stages)programs.push_back(std::move(s.p));
            t::emit_program_modules(programs,emit);std::cout<<"model_aot_inventory_ready stages="<<stages.size()<<std::endl;return 0;
        }
        std::map<uint64_t,uint64_t> direct_ranges;
        std::map<uint64_t,row_source> row_sources;
        std::unique_ptr<striped::file> source;
        uint64_t source_bytes=0,source_read=0,raw_read=0;
        if(fs::exists(dir/"gguf-source.txt")){
            require(!gguf.empty(),"range manifest requires --gguf FILE");
            std::ifstream in(dir/"gguf-source.txt");std::string magic,hash;size_t ranges=0,rows=0;
            require(bool(in>>magic>>source_bytes>>hash>>ranges>>rows)&&magic=="ROOTS_GGUF_RANGES_V1"&&ranges<=nobj&&rows<=nobj-ranges&&source_bytes>=4&&source_bytes<=INT64_MAX&&fs::file_size(gguf)==source_bytes,"GGUF source identity/extent");
            source=std::make_unique<striped::file>(gguf,false);
            std::vector<unsigned char> prefix(host_size(std::min<uint64_t>(65536,source_bytes)));
            source->read(0,prefix.data(),prefix.size());
            require(std::memcmp(prefix.data(),"GGUF",4)==0&&t::tensor_source_id(std::string_view(reinterpret_cast<const char*>(prefix.data()),prefix.size()))==hash,"GGUF source fingerprint");
            for(size_t j=0;j<ranges;++j){
                uint64_t id,offset,n;require(bool(in>>id>>offset>>n)&&id&&id<=nobj&&objects[id].initial&&!objects[id].writable&&n==objects[id].bytes&&offset<=source_bytes&&n<=source_bytes-offset&&direct_ranges.emplace(id,offset).second,"GGUF range");
            }
            for(size_t j=0;j<rows;++j){
                uint64_t id;row_source a;
                require(bool(in>>id>>a.base>>a.stride>>a.rows>>a.width>>a.type>>a.first>>a.count>>a.scale>>a.token)&&id&&id<=nobj&&objects[id].initial&&!objects[id].writable&&!direct_ranges.count(id)&&a.rows&&a.width&&a.width<=t::max_work&&a.first<a.width&&a.count&&a.count<=a.width-a.first&&a.count*4==objects[id].bytes&&a.token>=-1&&(a.token<0||uint64_t(a.token)<a.rows)&&std::isfinite(a.scale),"embedding source");
                require(a.type==0||a.type==1||a.type==30||t::is_quantized(t::ggml_dtype(a.type)),"embedding format");
                require(a.stride==row_bytes(a.type,a.width)&&a.stride<=64u<<20&&a.base<=source_bytes&&a.rows<=(source_bytes-a.base)/a.stride&&row_sources.emplace(id,a).second,"embedding extent");
            }
            in>>std::ws;require(in.eof(),"extra GGUF range data");
        }else require(gguf.empty(),"--gguf requires a source manifest");
        std::vector<generation_step> steps;
        if(fs::exists(dir/"steps.txt")){
            std::ifstream in(dir/"steps.txt");std::string magic;size_t count;
            require(bool(in>>magic>>count)&&magic=="ROOTS_GENERATE_V1"&&count&&count<=32,"generation steps");
            for(size_t j=0;j<count;++j){
                generation_step s;
                require(bool(in>>s.end>>s.pos>>s.input>>s.eos>>s.vocab)&&s.end<nstage&&s.pos<32&&s.vocab&&s.vocab<=t::max_work&&s.eos>=-1&&(s.eos<0||uint64_t(s.eos)<s.vocab)&&s.input>=-1&&(s.input<0||uint64_t(s.input)<s.vocab)&&(!j?s.input>=0:(s.end>steps.back().end&&s.pos==steps.back().pos+1&&s.vocab==steps.back().vocab&&s.input==-1)),"generation step record");
                steps.push_back(s);
            }
            in>>std::ws;require(in.eof()&&steps.back().end==nstage-1,"generation final stage");
            size_t step=0;uint64_t count_logits=0;
            for(size_t j=0;j<stages.size();++j){
                for(auto reg:stages[j].logits)count_logits+=t::reg(stages[j].p,reg).elements();
                require(count_logits<=steps[step].vocab,"generation logit extent");
                if(j==steps[step].end){require(count_logits==steps[step].vocab,"incomplete vocabulary");count_logits=0;++step;}
            }
        }
        int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
        t::cuda_executor exec(ctx);uint64_t uploaded=0,checked=0;double gpu_ms=0,wall_ms=0;
        uint64_t logit_index=0,best_index=0,fused_heads=0,launches=0,generated=0;
        float best=-std::numeric_limits<float>::infinity();std::vector<float> logits;
        std::mt19937_64 rng(seed);int64_t feedback=-1;size_t step_index=0,executed=0;
        uint64_t peak_resident=0;
        auto upload_row=[&](const row_source& row,const address& dest){
            auto id=row.token<0?feedback:row.token;require(id>=0&&uint64_t(id)<row.rows,"generated embedding token unavailable");
            std::vector<unsigned char> packed(host_size(row.stride));
            source->read(row.base+uint64_t(id)*row.stride,packed.data(),packed.size());source_read+=row.stride;
            std::vector<float> data(host_size(row.count));
            for(uint64_t k=0;k<row.count;++k){data[k]=row_value(row.type,packed.data(),row.first+k)*row.scale;require(std::isfinite(data[k]),"nonfinite embedding");}
            mem.upload(dest,data.data(),host_size(row.count*4));uploaded+=row.count*4;
        };
        const auto run_start=std::chrono::steady_clock::now();
        for(size_t j=0;j<stages.size();++j){
            auto& s=stages[j];std::vector<t::cuda_binding> binds;std::set<uint64_t> ids;
            for(auto& v:s.p.registers)ids.insert(v.address.object);
            for(auto id:ids){
                auto& o=objects[id];
                if(!o.allocated){
                    o.a=mem.allocate("gpu",o.bytes);o.allocated=true;
                    if(o.initial){
                        auto row=row_sources.find(id);
                        auto range=direct_ranges.find(id);
                        if(row!=row_sources.end())upload_row(row->second,o.a);
                        else if(range!=direct_ranges.end()){
                            striped::scratch buffer(std::min<uint64_t>(o.bytes,8u<<20));
                            for(uint64_t at=0;at<o.bytes;){
                                auto n=host_size(std::min<uint64_t>(8u<<20,o.bytes-at));
                                if(source->read(range->second+at,buffer.data(),n))raw_read+=n;
                                source_read+=n;mem.upload(fabric::offset(o.a,at),buffer.data(),n);uploaded+=n;at+=n;
                            }
                        }else{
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
                }
                binds.push_back({id,o.a,o.bytes,o.writable});
            }
            peak_resident=std::max<uint64_t>(peak_resident,mem.stats("gpu").allocated);
            t::execution_options opts;opts.graph=graph;opts.fuse_graph=graph;opts.fuse_attention=fuse_attention;
            auto stats=exec.execute(mem,s.p,binds,t::cuda_route::automatic,true,opts);
            require(!stats.payload_h2d&&!stats.payload_d2h,"execution residency");
            gpu_ms+=stats.kernel_ms;wall_ms+=stats.wall_ms;fused_heads+=stats.fused_attention_heads;launches+=stats.launches;++executed;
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
            for(auto reg:s.logits){auto data=download(reg);logits.insert(logits.end(),data.begin(),data.end());}
            bool prediction=!steps.empty()?j==steps[step_index].end:j==stages.size()-1&&!logits.empty();
            bool stop=false;
            if(prediction){
                logit_index=logits.size();
                auto greedy=std::max_element(logits.begin(),logits.end());require(greedy!=logits.end(),"missing vocabulary");
                best=*greedy;best_index=uint64_t(greedy-logits.begin());feedback=int64_t(sample_token(logits,temperature,rng));++generated;
                double sum=0;for(float x:logits)sum+=std::exp(double(x)-best);
                double logz=double(best)+std::log(sum);
                std::vector<size_t> top(logits.size());std::iota(top.begin(),top.end(),size_t(0));
                auto n=std::min<size_t>(10,top.size());std::partial_sort(top.begin(),top.begin()+n,top.end(),[&](size_t a,size_t b){return logits[a]!=logits[b]?logits[a]>logits[b]:a<b;});
                std::cout<<"prediction="<<generated<<" token_id="<<feedback<<" greedy_token_id="<<best_index<<" greedy_logit="<<best<<" logprob="<<double(logits[size_t(feedback)])-logz<<std::endl;
                for(size_t k=0;k<n;++k)std::cout<<"top_token="<<top[k]<<" logit="<<logits[top[k]]<<" logprob="<<double(logits[top[k]])-logz<<std::endl;
                if(!logit_file.empty()){
                    auto path=logit_file;
                    if(!steps.empty()&&steps.size()>1)path+=std::string(".")+std::to_string(generated);
                    std::ofstream out(path,std::ios::binary|std::ios::trunc);
                    out.write(reinterpret_cast<const char*>(logits.data()),static_cast<std::streamsize>(logits.size()*4));
                    out.close();require(bool(out),"write logits");
                }
                logits.clear();
                if(!steps.empty()){stop=steps[step_index].eos==feedback;++step_index;}
            }
            std::cout<<"stage="<<j<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms<<" launches="<<stats.launches
                <<" fused_attention_heads="<<stats.fused_attention_heads<<" aot_loads="<<stats.aot_loads<<" ptx_loads="<<stats.ptx_loads<<" payload_h2d=0 payload_d2h=0 executed=yes"<<std::endl;
            for(auto id:ids)if(last[id]==j){mem.release(objects[id].a);objects[id].allocated=false;}
            if(stop)break;
        }
        for(auto& o:objects)if(o.allocated){mem.release(o.a);o.allocated=false;}
        double total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-run_start).count();
        std::cout<<"native_gemma stages="<<executed<<" checked_values="<<checked<<" upload_bytes="<<uploaded
            <<" gguf_read_bytes="<<source_read<<" gguf_unbuffered_bytes="<<raw_read<<" peak_resident_bytes="<<peak_resident
            <<" fused_attention_heads="<<fused_heads<<" launches="<<launches<<" predictions="<<generated<<" total_run_ms="<<total_ms
            <<" gpu_ms="<<gpu_ms<<" executor_wall_ms="<<wall_ms<<" logits="<<logit_index;
        if(logit_index)std::cout<<" greedy_token_id="<<best_index<<" greedy_logit="<<best;
        std::cout<<" validated="<<(checked?"reference_checked":"execution_only")<<std::endl;return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}

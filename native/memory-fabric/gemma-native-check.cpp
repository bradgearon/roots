#include "tensor-cuda-executor.h"
#include "tensor-ggml-lowering.h"
#include "tensor-program-aot.h"
#include "striped-storage.h"
#include "gguf-cuda-range-loader.h"
#include "tensor-batch.h"
#include "tensor-token-ops.h"
#include "tensor-position-ops.h"
#include <tuple>
#include <sstream>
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
        {"rope_split",t::op::rope_split},{"kv_store",t::op::kv_store},{"matmul_quantized",t::op::matmul_quantized},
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
        require(argc>=2,"usage: roots-gemma-native-check directory [--graph] [--gguf FILE] [--emit-ptx DIR] [--logits FILE] [--temperature N] [--seed N] [--no-attention-fusion] [--whole-token|--batch-stages N] [--stream-load] [--repeat N|--session] [--prepared] [--gpu-embeddings] [--gpu-greedy] [--no-shared-weights] [--fast-gemv] [--fuse-epilogues] [--vector-gemv] [--multi-row-gemv] [--dynamic-attention] [--gpu-positions] [--quiet]");
        bool graph=false,fuse_attention=true,stream_load=false,session=false,quiet=false,prepared_replay=false,gpu_embeddings=false,gpu_greedy=false,shared_weights=true,fast_gemv=false,fuse_epilogues=false,vector_gemv=false,multi_row_gemv=false,dynamic_attention=false,gpu_positions=false;size_t batch_stages=1,repeats=1;fs::path gguf,emit,logit_file;double temperature=0;uint64_t seed=42;
        for(int j=2;j<argc;++j){
            std::string flag=argv[j];
            if(flag=="--graph"){graph=true;continue;}
            if(flag=="--stream-load"){stream_load=true;continue;}
            if(flag=="--session"){session=true;continue;}
            if(flag=="--quiet"){quiet=true;continue;}
            if(flag=="--prepared"){prepared_replay=true;graph=true;continue;}
            if(flag=="--gpu-embeddings"){gpu_embeddings=true;continue;}
            if(flag=="--gpu-greedy"){gpu_greedy=true;continue;}
            if(flag=="--no-shared-weights"){shared_weights=false;continue;}
            if(flag=="--fast-gemv"){fast_gemv=true;continue;}
            if(flag=="--vector-gemv"){vector_gemv=true;continue;}
            if(flag=="--multi-row-gemv"){vector_gemv=true;multi_row_gemv=true;continue;}
            if(flag=="--dynamic-attention"){dynamic_attention=true;continue;}
            if(flag=="--gpu-positions"){gpu_positions=true;continue;}
            if(flag=="--fuse-epilogues"){fuse_epilogues=true;continue;}
            if(flag=="--whole-token"){batch_stages=128;graph=true;continue;}
            if(flag=="--no-attention-fusion"){fuse_attention=false;continue;}
            require(j+1<argc,"missing option value");std::string value=argv[++j];
            if(flag=="--batch-stages"||flag=="--repeat"){
                size_t used=0;auto n=std::stoull(value,&used);
                require(used==value.size()&&n>=1&&n<=128,"batch/repeat extent");
                if(flag=="--batch-stages"){batch_stages=size_t(n);graph=true;}else repeats=size_t(n);
            }
            else if(flag=="--gguf")gguf=fs::u8path(value);
            else if(flag=="--emit-ptx")emit=fs::u8path(value);
            else if(flag=="--logits")logit_file=fs::u8path(value);
            else if(flag=="--temperature"){size_t n=0;temperature=std::stod(value,&n);require(n==value.size()&&std::isfinite(temperature)&&temperature>=0&&temperature<=100,"temperature");}
            else if(flag=="--seed"){size_t n=0;seed=std::stoull(value,&n);require(n==value.size(),"seed");}
            else throw std::invalid_argument("unknown option "+flag);
        }
        require(!session||repeats==1,"session and repeat are mutually exclusive");
        fs::path dir=fs::u8path(argv[1]);std::ifstream manifest(dir/"model.txt");
        std::string magic;size_t nobj=0,nstage=0;require(bool(manifest>>magic>>nobj>>nstage)&&magic=="ROOTS_GEMMA_V1"&&nobj&&nobj<=250000&&nstage&&nstage<=8192,"model manifest");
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
                if(i.code==t::op::kv_store)require(ready(t::reg(s.p,i.dst)),"KV backing must be initialized");
                mark(t::reg(s.p,i.dst));
            }
            for(auto r:s.checks)require(ready(t::reg(s.p,r)),"uninitialized oracle output");
            for(auto r:s.logits)require(ready(t::reg(s.p,r)),"uninitialized logits");
        }
        std::map<uint64_t,uint64_t> direct_ranges;
        std::map<uint64_t,row_source> row_sources;
        std::unique_ptr<striped::file> source;
        uint64_t source_bytes=0,source_read=0,raw_read=0;
        if(emit.empty()&&fs::exists(dir/"gguf-source.txt")){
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
        }else if(emit.empty())require(gguf.empty(),"--gguf requires a source manifest");
        std::vector<generation_step> steps;
        if(fs::exists(dir/"steps.txt")){
            std::ifstream in(dir/"steps.txt");std::string magic;size_t count;
            require(bool(in>>magic>>count)&&magic=="ROOTS_GENERATE_V1"&&count&&count<=64,"generation steps");
            for(size_t j=0;j<count;++j){
                generation_step s;
                require(bool(in>>s.end>>s.pos>>s.input>>s.eos>>s.vocab)&&s.end<nstage&&s.pos<64&&s.vocab&&s.vocab<=t::max_work&&s.eos>=-1&&(s.eos<0||uint64_t(s.eos)<s.vocab)&&s.input>=-1&&(s.input<0||uint64_t(s.input)<s.vocab)&&(!j?s.input>=0:(s.end>steps.back().end&&s.pos==steps.back().pos+1&&s.vocab==steps.back().vocab&&s.input==-1)),"generation step record");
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
        std::set<size_t> boundaries;
        std::map<uint64_t,size_t> row_positions;
        std::vector<int64_t> position_inputs;
        if(fs::exists(dir/"positions.txt")){
            std::ifstream in(dir/"positions.txt");std::string magic;size_t count=0,rows=0;
            require(bool(in>>magic>>count>>rows)&&magic=="ROOTS_POSITIONS_V1"&&count&&count<=64&&rows<=nobj,"position header");
            size_t prev=0;
            for(size_t i=0;i<count;++i){
                size_t pos,end;int64_t token;
                require(bool(in>>pos>>end>>token)&&pos==i&&end<nstage&&(!i||end>prev)&&token>=-1,"position extent");
                boundaries.insert(end);prev=end;position_inputs.push_back(token);
            }
            require(prev==nstage-1,"position end");
            for(size_t i=0;i<rows;++i){
                uint64_t id;size_t pos;require(bool(in>>id>>pos)&&id&&id<=nobj&&pos<count&&row_positions.emplace(id,pos).second,"row position");
                if(emit.empty())require(row_sources.count(id)&&row_sources.at(id).token==position_inputs[pos],"row position source");
            }
            in>>std::ws;require(in.eof(),"position trailing data");
        }
        size_t capacity=0;bool reusable=false;
        std::map<uint64_t,std::vector<float>> position_data;std::set<uint64_t> kv_objects;
        if(fs::exists(dir/"context.txt")){
            std::ifstream in(dir/"context.txt");std::string magic;
            require(bool(in>>magic>>capacity)&&capacity>=1&&capacity<=64,"context capacity");
            reusable=magic=="ROOTS_REUSABLE_CONTEXT_V1";
            require((reusable||magic=="ROOTS_CONTEXT_V1")&&!steps.empty()&&steps.front().pos==0&&
                    (reusable?(position_inputs.size()==1&&steps.size()==1):(capacity==position_inputs.size()&&capacity==steps.size())),"context geometry");
            in>>std::ws;require(in.eof(),"context trailing data");
            if(reusable){
                std::ifstream inputs(dir/"position-inputs.txt");size_t count=0;
                require(bool(inputs>>magic>>count)&&magic=="ROOTS_POSITION_INPUTS_V1"&&count&&count<=1024,"position input manifest");
                uint64_t total=0;
                for(size_t i=0;i<count;++i){
                    uint64_t id;require(bool(inputs>>id)&&id&&id<=nobj&&objects[id].initial&&!objects[id].writable&&objects[id].bytes%4==0&&
                        !direct_ranges.count(id)&&!row_sources.count(id)&&!position_data.count(id),"position input object");
                    uint64_t extent=objects[id].bytes*capacity;require(extent<=uint64_t(64)<<20&&total+extent<=uint64_t(256)<<20,"position data budget");
                    total+=extent;auto path=dir/("position-input-"+std::to_string(id)+".bin");
                    require(fs::file_size(path)==extent,"position data extent");
                    auto& data=position_data[id];data.resize(host_size(extent/4));std::ifstream file(path,std::ios::binary);
                    require(bool(file.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(extent))),"position data read");
                    for(float x:data)require(std::isfinite(x),"nonfinite position data");
                }
                inputs>>std::ws;require(inputs.eof(),"position data trailing input");
                for(auto& s:stages)for(auto ins:s.p.code)if(ins.code==t::op::kv_store){
                    auto dst=t::reg(s.p,ins.dst),pos=t::reg(s.p,ins.b);
                    require(dst.shape[0]==capacity&&dst.address.offset==0&&dst.address.bytes==objects[dst.address.object].bytes&&
                            pos.address.offset==0&&pos.address.bytes==4&&position_data.count(pos.address.object),"reusable KV geometry");
                    auto& values=position_data.at(pos.address.object);
                    require(values.size()==capacity,"position scalar size");
                    for(size_t j=0;j<capacity;++j)require(values[j]==float(j),"invalid mutable position");
                    kv_objects.insert(dst.address.object);
                }
                require(!kv_objects.empty(),"reusable plan has no dynamic KV stores");
            }
        }
        if(dynamic_attention){
            require(reusable,"dynamic attention requires reusable context");
            size_t masks=0;
            for(auto& s:stages)for(size_t j=0;j+3<s.p.code.size();++j){
                auto x=s.p.code[j],m=s.p.code[j+1],y=s.p.code[j+2],z=s.p.code[j+3];
                if(x.code!=t::op::matmul_f32_t||m.code!=t::op::add||m.a!=x.dst||m.dst!=x.dst||
                    y.code!=t::op::softmax||y.a!=x.dst||z.code!=t::op::matmul_f32||z.a!=y.dst)continue;
                auto v=t::reg(s.p,m.b);
                require(v.address.offset==0&&v.address.bytes==objects[v.address.object].bytes&&v.elements()==capacity&&
                    position_data.count(v.address.object),"dynamic attention mask source");
                auto& data=position_data.at(v.address.object);
                for(size_t pos=0;pos<capacity;++pos){
                    bool any=false,seen_valid=false,seen_end=false;
                    for(size_t k=0;k<capacity;++k){
                        float value=data[pos*capacity+k];
                        require(value==0.f||value==-1e30f,"dynamic attention mask sentinel");
                        if(value==0.f){require(k<=pos&&!seen_end,"dynamic mask causal/contiguous");any=true;seen_valid=true;}
                        else if(seen_valid)seen_end=true;
                    }
                    require(any&&data[pos*capacity+pos]==0.f,"dynamic mask current position");
                }
                ++masks;
            }
            require(masks>0,"no dynamic attention masks");
        }
        for(auto step:steps)boundaries.insert(step.end);
        if(batch_stages>1){
            for(auto& s:stages)require(s.checks.empty(),"batch mode requires a plan without intermediate oracle checks");
            std::vector<stage> merged;std::vector<size_t> remap(stages.size());
            stage current;size_t count=0;
            auto flush=[&](){if(count){(void)t::validate(current.p);merged.push_back(std::move(current));current=stage{};count=0;}};
            for(size_t j=0;j<stages.size();++j){
                auto& s=stages[j];
                if(count&&(current.p.registers.size()+s.p.registers.size()>t::max_batch_registers||current.p.code.size()+s.p.code.size()>t::max_instructions))flush();
                auto base=current.p.registers.size();t::append_batch(current.p,s.p);
                for(auto reg:s.logits)current.logits.push_back(uint16_t(base+reg));
                ++count;remap[j]=merged.size();
                if(count>=batch_stages||boundaries.count(j))flush();
            }
            flush();for(auto& step:steps)step.end=remap[step.end];
            stages=std::move(merged);std::fill(last.begin(),last.end(),0);
            for(size_t j=0;j<stages.size();++j)for(auto v:stages[j].p.registers)last[v.address.object]=j;
            std::cout<<"batched_stages="<<stages.size()<<" original_stages="<<nstage<<std::endl;
        }
        if(!emit.empty()){
            std::vector<t::program> programs;programs.reserve(stages.size());
            for(auto& s:stages)programs.push_back(std::move(s.p));
            t::emit_program_modules(programs,emit);std::cout<<"model_aot_inventory_ready stages="<<stages.size()<<std::endl;return 0;
        }
        require(!reusable||(session&&batch_stages>1&&stages.size()==1),"reusable context requires --session and a single whole-token graph");
        const bool retain=session||repeats>1;
        require(!capacity||session,"variable-length context requires --session");
        require(!gpu_greedy||(quiet&&temperature==0&&logit_file.empty()&&batch_stages>1),"GPU greedy requires --quiet, whole-position batching, temperature 0 and no logit dump");
        require(!gpu_embeddings||bool(source),"GPU embeddings require original GGUF");
        if(gpu_greedy){
            require(!steps.empty(),"GPU greedy requires generation plan");
            size_t step=0;
            for(size_t j=0;j<stages.size();++j){
                require(stages[j].checks.empty(),"GPU greedy is incompatible with oracle checkpoints");
                if(!stages[j].logits.empty())require(j==steps[step].end,"GPU greedy needs a complete vocabulary in one graph");
                if(j==steps[step].end)++step;
            }
        }
        if(session){
            require(!steps.empty()&&row_positions.size()==row_sources.size()&&!row_positions.empty()&&steps.size()>=1&&position_inputs.size()>0,"session requires a fresh direct generation plan with positions");
            bool generated_position=false;size_t fixed=0;
            for(auto id:position_inputs){if(id<0)generated_position=true;else{require(!generated_position,"noncontiguous prompt");++fixed;}}
            require(fixed==steps.front().pos+1,"session prompt extent");
            for(auto& row:row_sources)require(row.second.rows==steps.front().vocab,"session vocab geometry");
        }
        int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
        // Tables are owner-private read-only packed allocations, separate
        // from projection bindings. Load only if explicitly requested.
        using table_key=std::tuple<uint64_t,uint64_t,uint64_t,uint64_t,int>;
        struct resident_table{address a{};bool ready=false;};
        std::map<table_key,resident_table> tables;
        auto table_of=[](const row_source& s){return table_key{s.base,s.stride,s.rows,s.width,s.type};};
        uint64_t table_bytes=0;
        if(gpu_embeddings)for(auto& item:row_sources){
            auto& row=item.second;
            if(tables.try_emplace(table_of(row)).second){
                auto n=row.stride*row.rows;
                require(n<=uint64_t(8)<<30&&table_bytes<=(uint64_t(8)<<30)-n&&budget<=UINT64_MAX-n,"embedding table budget");
                table_bytes+=n;budget+=n;
            }
        }
        std::map<uint64_t,table_key> shared_ranges;
        uint64_t shared_bytes=0;
        if(gpu_embeddings&&shared_weights)for(auto range:direct_ranges){
            auto id=range.first,off=range.second,n=objects[id].bytes;
            for(auto& item:tables){
                auto [base,stride,rows,width,type]=item.first;
                uint64_t length=stride*rows;
                if(off>=base&&off-base<=length&&n<=length-(off-base)&&(off-base)%stride==0&&n%stride==0){
                    shared_ranges.emplace(id,item.first);shared_bytes+=n;break;
                }
            }
        }
        require(shared_bytes<=budget,"shared allocation budget");budget-=shared_bytes;
        uint64_t position_table_bytes=0;std::map<uint64_t,uint64_t> position_offsets;
        if(gpu_positions){
            require(reusable&&!position_data.empty(),"GPU positions require reusable context");
            for(auto& entry:position_data){
                position_offsets.emplace(entry.first,position_table_bytes);
                position_table_bytes+=entry.second.size()*sizeof(float);
            }
            require(position_table_bytes<=UINT64_MAX-budget,"position table budget");budget+=position_table_bytes;
        }
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
        t::cuda_executor exec(ctx);
        std::unique_ptr<gguf_cuda_range_loader> loader;
        if(stream_load||gpu_embeddings){require(bool(source),"stream loading requires original GGUF");loader=std::make_unique<gguf_cuda_range_loader>(ctx);}
        std::unique_ptr<t::resident_token_ops> token_ops;
        if(gpu_embeddings||gpu_greedy)token_ops=std::make_unique<t::resident_token_ops>(ctx);
        address position_table{};bool position_ready=false;
        std::unique_ptr<t::resident_position_ops> pos_ops;
        std::vector<int64_t> prompt;
        for(auto id:position_inputs)if(id>=0)prompt.push_back(id);
        size_t requested_predictions=capacity?1:steps.size();
        if(session)std::cout<<"session_ready prompt_tokens="<<prompt.size()<<" predictions="<<(reusable?capacity:steps.size())<<" vocab="<<steps.front().vocab<<" context_capacity="<<capacity<<" reusable_position="<<(reusable?1:0)<<std::endl;
        std::vector<t::cuda_executor::prepared_graph> prepared(stages.size());
        std::vector<std::vector<uint64_t>> stage_ids(stages.size());
        for(size_t j=0;j<stages.size();++j){std::set<uint64_t> ids;for(auto& v:stages[j].p.registers)ids.insert(v.address.object);stage_ids[j].assign(ids.begin(),ids.end());}
        for(size_t run=0;session||run<repeats;++run){
            if(session){
                std::string line;if(!std::getline(std::cin,line)||line=="quit")break;
                if(line.size()>4096){std::cout<<"session_error invalid_request"<<std::endl;continue;}
                if(line!="run"){
                    std::istringstream in(line);std::vector<int64_t> requested;std::string word;bool valid=true;
                    size_t next_predictions=requested_predictions;
                    if(capacity){
                        std::string command,count;
                        if(!(in>>command>>count)||command!="complete"){std::cout<<"session_error expected_complete_count_tokens"<<std::endl;continue;}
                        try{size_t n=0;auto v=std::stoull(count,&n);if(n!=count.size()||!v||v>capacity)valid=false;else next_predictions=size_t(v);}
                        catch(...){valid=false;}
                    }
                    while(in>>word){
                        try{size_t n=0;auto id=std::stoll(word,&n);if(n!=word.size()||requested.size()>=(capacity?capacity:prompt.size())){valid=false;break;}requested.push_back(id);}
                        catch(...){valid=false;break;}
                    }
                    valid=valid&&(capacity?(!requested.empty()&&requested.size()<=capacity&&next_predictions<=capacity-requested.size()+1):requested.size()==prompt.size());
                    for(auto token:requested)if(token<0||uint64_t(token)>=steps.front().vocab)valid=false;
                    if(!valid){std::cout<<"session_error invalid_prompt"<<std::endl;continue;}
                    prompt=std::move(requested);requested_predictions=next_predictions;
                }
            }
            uint64_t uploaded=0,checked=0,graph_hits=0,geglu=0,aot_loads=0,ptx_loads=0,graph_launches=0,prepared_hits=0,norm_residual=0,norm_rope=0,fast_gemv_launches=0,vector_launches=0,multi_row_launches=0,dynamic_heads=0,dynamic_groups=0,position_table_upload=0,position_meta=0,position_launches=0,position_aot=0,position_ptx=0;
            double gpu_ms=0,wall_ms=0;
            uint64_t initial_read=source_read,initial_raw=raw_read;
            uint64_t initial_physical=loader?loader->physical_read:0,initial_unbuffered=loader?loader->unbuffered:0;
            uint64_t initial_meta=token_ops?token_ops->metadata_bytes:0,initial_scalar=token_ops?token_ops->scalar_bytes:0;
            uint64_t initial_gather=token_ops?token_ops->gather_launches:0,initial_greedy=token_ops?token_ops->greedy_launches:0,multi_groups=0;

        uint64_t logit_index=0,best_index=0,fused_heads=0,launches=0,generated=0;
        float best=-std::numeric_limits<float>::infinity();std::vector<float> logits;
        std::mt19937_64 rng(seed);int64_t feedback=-1;size_t step_index=0,executed=0;
        uint64_t peak_resident=0,position_upload_bytes=0;size_t active_pos=0;
        auto row_token=[&](uint64_t object,const row_source& row){
            auto id=row.token<0?feedback:row.token;
            if(reusable)id=active_pos<prompt.size()?prompt[active_pos]:feedback;
            else if(capacity){auto pos=row_positions.at(object);id=pos<prompt.size()?prompt[pos]:feedback;}
            else if(session&&row.token>=0){auto pos=row_positions.at(object);require(pos<prompt.size(),"prompt position");id=prompt[pos];}
            require(id>=0&&uint64_t(id)<row.rows,"generated embedding token unavailable");return id;
        };
        auto upload_row=[&](uint64_t object,const row_source& row,const address& dest){
            auto id=row_token(object,row);
            std::vector<unsigned char> packed(host_size(row.stride));
            source->read(row.base+uint64_t(id)*row.stride,packed.data(),packed.size());source_read+=row.stride;
            std::vector<float> data(host_size(row.count));
            for(uint64_t k=0;k<row.count;++k){data[k]=row_value(row.type,packed.data(),row.first+k)*row.scale;require(std::isfinite(data[k]),"nonfinite embedding");}
            mem.upload(dest,data.data(),host_size(row.count*4));uploaded+=row.count*4;
        };
        auto ensure_table=[&](const table_key& key)->address{
            auto [base,stride,rows,width,type]=key;auto& table=tables.at(key);
            if(!table.ready){
                table.a=mem.allocate("gpu",stride*rows);
                loader->load(mem,table.a,stride*rows,*source,base,source_bytes);
                table.ready=true;source_read+=stride*rows;uploaded+=stride*rows;
            }
            return table.a;
        };
        const auto run_start=std::chrono::steady_clock::now();
        for(size_t iteration=0;iteration<(reusable?capacity:stages.size());++iteration){
            size_t j=reusable?0:iteration;active_pos=iteration;
            auto& s=stages[j];std::vector<t::cuda_binding> binds;const auto& ids=stage_ids[j];
            std::map<std::pair<table_key,int64_t>,std::vector<t::embedding_slice>> gathers;
            std::vector<fabric::native_binding> reset_cache;
            std::vector<t::position_slice> position_slices;
            for(auto id:ids){
                auto& o=objects[id];
                if(!o.allocated&&shared_ranges.count(id)){
                    auto key=shared_ranges.at(id);o.a=fabric::offset(ensure_table(key),direct_ranges.at(id)-std::get<0>(key));o.allocated=true;
                }else if(!o.allocated){
                    o.a=mem.allocate("gpu",o.bytes);o.allocated=true;
                    if(o.initial){
                        auto row=row_sources.find(id);
                        auto range=direct_ranges.find(id);
                        if(row!=row_sources.end()){if(!gpu_embeddings)upload_row(id,row->second,o.a);}
                        else if(gpu_positions&&position_data.count(id)){} // initialized by resident gather before execution
                        else if(range!=direct_ranges.end()&&loader){
                            loader->load(mem,o.a,o.bytes,*source,range->second,source_bytes);source_read+=o.bytes;uploaded+=o.bytes;
                        }else if(range!=direct_ranges.end()){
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
                else if(retain&&!gpu_embeddings&&row_sources.count(id))upload_row(id,row_sources.at(id),o.a);
                if(reusable&&position_data.count(id)){
                    auto& data=position_data.at(id);auto n=host_size(o.bytes);
                    if(gpu_positions)position_slices.push_back({o.a,position_offsets.at(id),o.bytes});
                    else{mem.upload(o.a,data.data()+active_pos*(n/4),n);position_upload_bytes+=n;uploaded+=n;}
                }
                // Zero stale history at the start of an unrelated request.
                // Device memset only, no host KV payload.
                if(reusable&&active_pos==0&&kv_objects.count(id))reset_cache.push_back({o.a,o.bytes,true});
                if(gpu_embeddings&&row_sources.count(id)){
                    auto& row=row_sources.at(id);gathers[{table_of(row),row_token(id,row)}].push_back({o.a,uint32_t(row.first),uint32_t(row.count),row.scale});
                }
                binds.push_back({id,o.a,o.bytes,o.writable});
            }
            if(gpu_positions){
                if(!position_ready){
                    position_table=mem.allocate("gpu",position_table_bytes);
                    for(auto& entry:position_data){
                        auto n=entry.second.size()*sizeof(float);
                        mem.upload(fabric::offset(position_table,position_offsets.at(entry.first)),entry.second.data(),n);
                        uploaded+=n;position_table_upload+=n;
                    }
                    pos_ops=std::make_unique<t::resident_position_ops>(ctx);
                    position_aot+=pos_ops->aot_loads;position_ptx+=pos_ops->ptx_loads;
                    position_ready=true;
                }
                auto before=pos_ops->metadata_bytes;
                pos_ops->apply(mem,position_table,position_table_bytes,uint32_t(capacity),uint32_t(active_pos),position_slices);
                position_meta+=pos_ops->metadata_bytes-before;++position_launches;
            }
            if(!reset_cache.empty())mem.with_allocations(reset_cache,[&](const std::vector<fabric::native_span>& spans){
                native_cuda_context::scope scope(*ctx);
                try{
                    for(auto span:spans){
                        auto* gpu=dynamic_cast<native_cuda_buffer*>(span.data);require(gpu&&gpu->context()==ctx.get(),"KV reset context");
                        native_cuda_check(cuMemsetD8(gpu->native_range(span.offset,span.length),0,host_size(span.length)),"KV reset");
                    }
                    native_cuda_check(cuCtxSynchronize(),"KV reset retirement");
                }catch(...){if(cuCtxSynchronize()!=CUDA_SUCCESS)std::abort();throw;}
            });
            for(auto& group:gathers){
                auto key=group.first.first;auto token=group.first.second;
                auto [base,stride,rows,width,type]=key;auto table=ensure_table(key);
                auto dt=type==30?t::dtype::f32:t::ggml_dtype(type);
                token_ops->gather(mem,fabric::offset(table,uint64_t(token)*stride),stride,uint32_t(width),type,dt,group.second);
            }
            peak_resident=std::max<uint64_t>(peak_resident,mem.stats("gpu").allocated);
            t::execution_options opts;opts.graph=graph;opts.fuse_graph=graph;opts.fuse_attention=fuse_attention;opts.graph_cache_limit=retain?128:16;opts.shared_readonly=!shared_ranges.empty();opts.fast_gemv=fast_gemv;opts.fuse_epilogues=fuse_epilogues;opts.vector_gemv=vector_gemv;opts.multi_row_gemv=multi_row_gemv;opts.dynamic_attention=dynamic_attention;
            t::cuda_stats stats;
            bool prepare=prepared_replay&&retain;
            if(!prepare||!exec.replay(mem,prepared[j],stats))
                stats=exec.execute(mem,s.p,binds,t::cuda_route::automatic,true,opts,nullptr,prepare?&prepared[j]:nullptr);
            prepared_hits+=stats.prepared_hits;multi_groups+=stats.multi_attention_groups;norm_residual+=stats.fused_norm_residual;norm_rope+=stats.fused_norm_rope;fast_gemv_launches+=stats.fast_gemv_launches;vector_launches+=stats.vector_gemv_launches;multi_row_launches+=stats.multi_row_gemv_launches;dynamic_heads+=stats.dynamic_attention_heads;dynamic_groups+=stats.dynamic_attention_groups;
            require(!stats.payload_h2d&&!stats.payload_d2h,"execution residency");
            gpu_ms+=stats.kernel_ms;wall_ms+=stats.wall_ms;fused_heads+=stats.fused_attention_heads;launches+=stats.launches;++executed;graph_hits+=stats.graph_hits;graph_launches+=stats.graph_launches;geglu+=stats.fused_geglu;aot_loads+=stats.aot_loads;ptx_loads+=stats.ptx_loads;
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
            std::vector<t::logit_slice> resident_logits;
            bool prefill_only=reusable?active_pos+1<prompt.size():capacity&&step_index<steps.size()&&steps[step_index].pos+1<prompt.size();
            if(!prefill_only)for(auto reg:s.logits){
                if(gpu_greedy){const auto& v=t::reg(s.p,reg);resident_logits.push_back({fabric::offset(objects[v.address.object].a,v.address.offset),uint32_t(v.elements())});}
                else{auto data=download(reg);logits.insert(logits.end(),data.begin(),data.end());}
            }
            bool prediction=!steps.empty()?j==steps[step_index].end:j==stages.size()-1&&(!logits.empty()||!resident_logits.empty());
            bool stop=false;
            if(gpu_greedy&&!resident_logits.empty())require(prediction,"GPU greedy requires all vocabulary slices in one position graph");
            if(prediction&&prefill_only){if(!reusable)++step_index;}
            else if(prediction&&gpu_greedy){
                auto selected=token_ops->greedy(mem,resident_logits);
                logit_index=0;for(auto slice:resident_logits)logit_index+=slice.count;
                if(!steps.empty())require(logit_index==steps[step_index].vocab,"GPU greedy vocabulary extent");
                best=selected.logit;best_index=selected.token;feedback=selected.token;++generated;
                std::cout<<"prediction="<<generated<<" token_id="<<feedback<<" greedy_token_id="<<best_index<<" greedy_logit="<<best<<" gpu_greedy=yes"<<std::endl;
                if(!steps.empty()){stop=steps[step_index].eos==feedback||(capacity&&generated>=requested_predictions);if(!reusable)++step_index;}
            }else if(prediction){
                logit_index=logits.size();
                auto greedy=std::max_element(logits.begin(),logits.end());require(greedy!=logits.end(),"missing vocabulary");
                best=*greedy;best_index=uint64_t(greedy-logits.begin());feedback=int64_t(sample_token(logits,temperature,rng));++generated;
                double sum=0;for(float x:logits)sum+=std::exp(double(x)-best);
                double logz=double(best)+std::log(sum);
                std::vector<size_t> top(logits.size());std::iota(top.begin(),top.end(),size_t(0));
                auto n=std::min<size_t>(10,top.size());std::partial_sort(top.begin(),top.begin()+n,top.end(),[&](size_t a,size_t b){return logits[a]!=logits[b]?logits[a]>logits[b]:a<b;});
                std::cout<<"prediction="<<generated<<" token_id="<<feedback<<" greedy_token_id="<<best_index<<" greedy_logit="<<best<<" logprob="<<double(logits[size_t(feedback)])-logz<<std::endl;
                if(!quiet)for(size_t k=0;k<n;++k)std::cout<<"top_token="<<top[k]<<" logit="<<logits[top[k]]<<" logprob="<<double(logits[top[k]])-logz<<std::endl;
                if(!logit_file.empty()){
                    auto path=logit_file;
                    if(!steps.empty()&&(capacity?requested_predictions>1:steps.size()>1))path+=std::string(".")+std::to_string(generated);
                    std::ofstream out(path,std::ios::binary|std::ios::trunc);
                    out.write(reinterpret_cast<const char*>(logits.data()),static_cast<std::streamsize>(logits.size()*4));
                    out.close();require(bool(out),"write logits");
                }
                logits.clear();
                if(!steps.empty()){stop=steps[step_index].eos==feedback||(capacity&&generated>=requested_predictions);if(!reusable)++step_index;}
            }
            if(!quiet)std::cout<<"stage="<<j<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms<<" launches="<<stats.launches
                <<" fused_attention_heads="<<stats.fused_attention_heads<<" aot_loads="<<stats.aot_loads<<" ptx_loads="<<stats.ptx_loads<<" payload_h2d=0 payload_d2h=0 executed=yes"<<std::endl;
            for(auto id:ids)if(!retain&&last[id]==j){if(!shared_ranges.count(id))mem.release(objects[id].a);objects[id].allocated=false;}
            if(stop)break;
        }
        double total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-run_start).count();
        std::cout<<"native_gemma stages="<<executed<<" checked_values="<<checked<<" upload_bytes="<<uploaded
            <<" gguf_read_bytes="<<source_read-initial_read<<" gguf_unbuffered_bytes="<<raw_read-initial_raw+(loader?loader->unbuffered-initial_unbuffered:0)
            <<" run="<<run+1<<" stream_physical_bytes="<<(loader?loader->physical_read-initial_physical:0)<<" peak_resident_bytes="<<peak_resident
            <<" fused_attention_heads="<<fused_heads<<" multi_attention_groups="<<multi_groups<<" shared_weight_bytes="<<shared_bytes<<" embedding_table_bytes="<<table_bytes
            <<" token_metadata_bytes="<<(token_ops?token_ops->metadata_bytes-initial_meta:0)<<" token_scalar_bytes="<<(token_ops?token_ops->scalar_bytes-initial_scalar:0)
            <<" embedding_gathers="<<(token_ops?token_ops->gather_launches-initial_gather:0)<<" greedy_launches="<<(token_ops?token_ops->greedy_launches-initial_greedy:0)<<" fused_norm_residual="<<norm_residual<<" fused_norm_rope="<<norm_rope<<" fast_gemv_launches="<<fast_gemv_launches<<" vector_gemv_launches="<<vector_launches<<" multi_row_gemv_launches="<<multi_row_launches<<" dynamic_attention_heads="<<dynamic_heads<<" dynamic_attention_groups="<<dynamic_groups<<" fused_geglu="<<geglu<<" graph_hits="<<graph_hits<<" prepared_hits="<<prepared_hits<<" graph_launches="<<graph_launches<<" aot_loads="<<aot_loads<<" ptx_loads="<<ptx_loads<<" launches="<<launches<<" reusable_position="<<(reusable?1:0)<<" position_upload_bytes="<<position_upload_bytes<<" position_table_bytes="<<position_table_bytes<<" position_table_upload_bytes="<<position_table_upload<<" position_metadata_bytes="<<position_meta<<" position_gather_launches="<<position_launches<<" position_aot_loads="<<position_aot<<" position_ptx_loads="<<position_ptx<<" context_capacity="<<capacity<<" predictions="<<generated<<" total_run_ms="<<total_ms
            <<" gpu_ms="<<gpu_ms<<" executor_wall_ms="<<wall_ms<<" logits="<<logit_index;
        if(logit_index)std::cout<<" greedy_token_id="<<best_index<<" greedy_logit="<<best;
        std::cout<<" validated="<<(checked?"reference_checked":"execution_only")<<std::endl;
        if(session)std::cout<<"session_result predictions="<<generated<<" total_ms="<<total_ms<<std::endl;
        }
        exec.clear_graphs();
        pos_ops.reset();if(position_ready)mem.release(position_table);
        for(auto& item:tables)if(item.second.ready)mem.release(item.second.a);
        for(size_t id=1;id<objects.size();++id)if(objects[id].allocated){if(!shared_ranges.count(id))mem.release(objects[id].a);objects[id].allocated=false;}
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}

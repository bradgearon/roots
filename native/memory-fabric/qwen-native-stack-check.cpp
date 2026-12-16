#include "tensor-audio.h"
#include "qwen-shared-dac.h"
#include "tensor-cuda-executor.h"
#ifdef ROOTS_AUDIO_HOST_RAX_MEMO
#include "audio-host-operation-memo.h"
#endif
#include "tensor-ggml-lowering.h"
#include "gguf-cuda-range-loader.h"
#include <fstream>
#include <iostream>
#include <chrono>
#include <iomanip>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
using namespace roots::memory;
namespace t=compute::tensor;
namespace a=t::audio;
static void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct reader{
    std::ifstream f;uint64_t remaining;
    explicit reader(const std::filesystem::path& p):f(p,std::ios::binary),remaining(std::filesystem::file_size(p)){require(bool(f),"open Qwen fixture");}
    void read(void* p,uint64_t n){require(n<=remaining&&n<=uint64_t(INT64_MAX)&&bool(f.read(static_cast<char*>(p),std::streamsize(n))),"truncated Qwen fixture");remaining-=n;}
    uint32_t u32(){unsigned char b[4];read(b,4);return uint32_t(b[0])|uint32_t(b[1])<<8|uint32_t(b[2])<<16|uint32_t(b[3])<<24;}
    uint64_t u64(){uint64_t lo=u32();return lo|(uint64_t(u32())<<32);}
    float scalar(){uint32_t bits=u32();float x;std::memcpy(&x,&bits,4);return x;}
    std::vector<float> floats(uint64_t n){std::vector<float> v(host_size(n));read(v.data(),n*4);for(float x:v)require(std::isfinite(x),"nonfinite Qwen fixture");return v;}
};
struct object{
    uint64_t bytes,offset=0;bool source=false,writable=false;
    std::vector<float> initial;
    address allocation{};
};
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        const bool shared=argc>=6&&argc<=10&&std::string(argv[4])=="--serve-shared-dac";
        const bool serve=shared||(argc==5&&std::string(argv[4])=="--serve");
        require(argc==4||serve,"usage: roots-qwen-native-stack-check MODEL FIXTURE REPEAT [--serve | --serve-shared-dac DAC_FIXTURE [PREFIX_ROWS ...]]");
#ifdef _WIN32
        if(serve){_setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);}
#endif
        std::ostream& diag=serve?std::cerr:std::cout;
        const auto model=std::filesystem::u8path(argv[1]);auto size=std::filesystem::file_size(model);
        reader r(std::filesystem::u8path(argv[2]));char magic[8];r.read(magic,8);const bool codes=!std::memcmp(magic,"RFQST03",8);const bool codec=codes||!std::memcmp(magic,"RFQST02",8);require(codec||!std::memcmp(magic,"RFQST01",8),"Qwen fixture magic");
        const uint64_t rows=r.u32(),d=r.u32(),ff=r.u32(),nq=r.u32(),nk=r.u32(),hd=r.u32(),layers=r.u32(),vocab=r.u32();
        const float eps=r.scalar(),theta=r.scalar();const auto repeat=std::stoul(argv[3]);
        const uint64_t input_width=codec?r.u32():d,window=codec?r.u32():rows;
        require(input_width&&input_width<=4096&&window&&window<=2048,"codec window or input geometry");
        require(rows&&rows<=(serve&&codes?32:8)&&d&&d<=4096&&ff&&ff<=32768&&nq&&nq<=64&&nk&&nk<=nq&&nq%nk==0&&hd&&hd<=256&&hd%2==0&&layers&&layers<=48&&vocab&&vocab<=65536&&repeat&&repeat<=100&&std::isfinite(eps)&&eps>0&&std::isfinite(theta)&&theta>0,"Qwen geometry");
        const uint64_t qw=nq*hd,kw=nk*hd;
        t::program p;p.register_budget=t::max_batch_registers;p.work_budget=t::max_program_work;
        std::vector<object> objects;
        struct oracle{uint16_t reg;std::vector<float> expected;};
        std::vector<oracle> checks;
        auto allocate=[&](t::dtype type,uint64_t nr,uint64_t nc,std::vector<float> data={},bool rank1=false,bool source=false,uint64_t offset=0){
            require(p.registers.size()<p.register_budget&&nr&&nc&&nr<=t::max_work/nc,"Qwen allocation geometry");
            auto bytes=t::storage_bytes(type,nr*nc);
            auto id=uint16_t(p.registers.size());
            bool writable=!source&&data.empty();
            require(source||writable||data.size()==nr*nc,"Qwen input geometry");
            p.registers.push_back({{objects.size()+1,0,bytes},type,uint8_t(rank1?1:2),
                rank1?std::array<uint64_t,4>{nc,0,0,0}:std::array<uint64_t,4>{nr,nc,0,0}});
            objects.push_back({bytes,offset,source,writable,std::move(data)});
            return id;
        };
        auto out=[&](uint64_t nr,uint64_t nc){return allocate(t::dtype::f32,nr,nc);};
        auto norm=[&](uint16_t input,uint64_t nr,uint64_t nc){
            auto weight=allocate(t::dtype::f32,1,nc,r.floats(nc),true),dest=out(nr,nc);
            a::emit(p,t::op::rmsnorm,dest,input,weight,eps);return dest;
        };
        auto projection=[&](uint16_t input,uint64_t n){
            auto iv=t::reg(p,input);auto k=iv.shape[1],m=iv.shape[0];
            auto type=t::ggml_dtype(r.u32());auto offset=r.u64(),bytes=r.u64();
            require((type==t::dtype::f32||type==t::dtype::f16||type==t::dtype::q8_0)&&bytes==t::storage_bytes(type,n*k)&&(!t::is_quantized(type)||k%32==0),"Qwen projection format");
            check_range(size,offset,bytes);
            auto w=allocate(type,n,k,{},false,true,offset),dest=out(m,n);
            auto op=type==t::dtype::f16?t::op::matmul_f16_weight:type==t::dtype::f32?t::op::matmul_f32_t:t::op::matmul_quantized;
            a::emit(p,op,dest,input,w);return dest;
        };
        auto rope_table=[&](uint64_t heads){
            std::vector<float> table(rows*heads*hd);
            for(uint64_t pos=0;pos<rows;++pos)for(uint64_t h=0;h<heads;++h)for(uint64_t j=0;j<hd/2;++j){
                double angle=double(pos)*std::pow(double(theta),-2.0*double(j)/double(hd));
                auto index=(pos*heads+h)*hd+2*j;table[index]=float(std::cos(angle));table[index+1]=float(std::sin(angle));
            }
            return allocate(t::dtype::f32,rows*heads,hd,std::move(table));
        };
        auto qtable=rope_table(nq),ktable=rope_table(nk);
        auto qk=[&](uint16_t input,uint64_t heads,uint16_t table){
            auto heads_view=a::slice(p,input,0,rows*heads*hd,rows*heads,hd);
            auto normalized=codec?heads_view:norm(heads_view,rows*heads,hd);
            auto rotated=out(rows*heads,hd);
            a::emit(p,t::op::rope_split,rotated,normalized,table);
            return a::slice(p,rotated,0,rows*heads*hd,rows,heads*hd);
        };
        auto expand_kv=[&](uint16_t input){
            if(nq==nk)return input;
            auto result=out(rows,qw);
            for(uint64_t i=0;i<rows;++i)for(uint64_t h=0;h<nq;++h){
                auto src=a::slice(p,input,i*kw+(h/(nq/nk))*hd,hd);
                auto dst=a::slice(p,result,i*qw+h*hd,hd);
                a::emit(p,t::op::copy,dst,src);
            }
            return result;
        };
        auto attention=[&](uint16_t q,uint16_t k,uint16_t v){
            auto dest=out(rows,qw);
            for(uint64_t pos=0;pos<rows;++pos){
                const uint64_t begin=pos+1>window?pos+1-window:0,count=pos+1-begin;
                auto packed=out(1+2*count,qw);
                auto qsrc=a::slice(p,q,pos*qw,qw,1,qw);
                auto ksrc=a::slice(p,k,begin*qw,count*qw,count,qw);
                auto vsrc=a::slice(p,v,begin*qw,count*qw,count,qw);
                auto qdst=a::slice(p,packed,0,qw,1,qw);
                auto kdst=a::slice(p,packed,qw,count*qw,count,qw);
                auto vdst=a::slice(p,packed,(count+1)*qw,count*qw,count,qw);
                auto dst=a::slice(p,dest,pos*qw,qw,1,qw);
                a::emit(p,t::op::copy,qdst,qsrc);a::emit(p,t::op::copy,kdst,ksrc);a::emit(p,t::op::copy,vdst,vsrc);
                a::emit(p,t::op::attention_window,dst,packed,t::none,float(nq));
            }
            return dest;
        };
        auto residual=[&](uint16_t input,uint16_t delta){auto dest=out(rows,d);a::emit(p,t::op::add,dest,input,delta);return dest;};
        auto affine=[&](uint16_t input,t::op op){
            auto shape=t::reg(p,input).shape;auto gain=r.floats(shape[1]);std::vector<float> repeated;
            for(uint64_t i=0;i<shape[0];++i)repeated.insert(repeated.end(),gain.begin(),gain.end());
            auto weight=allocate(t::dtype::f32,shape[0],shape[1],std::move(repeated)),dest=out(shape[0],shape[1]);
            a::emit(p,op,dest,input,weight);return dest;
        };
        uint16_t x=t::none,live_codes=t::none;
        require(!serve||codes,"codec session requires RVQ fixture");
        if(codes){
            auto ids=r.floats(rows*16);
            for(float id:ids)require(id>=0&&id<2048&&std::floor(id)==id,"RVQ code ID");
            auto all_ids=allocate(t::dtype::f32,rows,16,std::move(ids));live_codes=all_ids;
            std::vector<uint16_t> groups;
            for(uint64_t group=0;group<2;++group){
                const uint64_t first=group?1:0,count=group?15:1;
                auto acc=out(rows,256);
                a::emit(p,t::op::fill,acc);
                for(uint64_t book=0;book<count;++book){
                    auto table=allocate(t::dtype::f32,2048,256,r.floats(2048*256));
                    auto gathered=out(rows,256);
                    for(uint64_t row=0;row<rows;++row){
                        auto id=a::slice(p,all_ids,row*16+first+book,1,1,1);
                        auto dst=a::slice(p,gathered,row*256,256,1,256);
                        a::emit(p,t::op::token_gather,dst,table,id);
                    }
                    a::emit(p,t::op::add,acc,acc,gathered);
                }
                groups.push_back(projection(acc,512));
            }
            auto rvq=out(rows,512);a::emit(p,t::op::add,rvq,groups[0],groups[1]);
            checks.push_back({rvq,r.floats(rows*512)});
            auto kernel=r.floats(input_width*512*3);
            // The source conv is widened from FP16 in the reference. Q8_0
            // model conv weights are stored F16 already.
            auto padded=out(rows+2,512);a::emit(p,t::op::fill,padded);
            auto interior=a::slice(p,padded,1024,rows*512,rows,512);
            a::emit(p,t::op::copy,interior,rvq);
            x=out(rows,input_width);auto temp=out(rows,input_width);a::emit(p,t::op::fill,x);
            for(uint64_t tap=0;tap<3;++tap){
                std::vector<float> weight(input_width*512);
                for(uint64_t j=0;j<weight.size();++j)weight[j]=kernel[j*3+tap];
                auto w=allocate(t::dtype::f32,input_width,512,std::move(weight));
                auto src=a::slice(p,padded,tap*512,rows*512,rows,512);
                a::emit(p,t::op::matmul_f32_t,temp,src,w);a::emit(p,t::op::add,x,x,temp);
            }
            x=affine(x,t::op::add);checks.push_back({x,r.floats(rows*input_width)});
        }else x=allocate(t::dtype::f32,rows,input_width,r.floats(rows*input_width));
        if(codec)x=affine(projection(x,d),t::op::add);
        for(uint64_t layer=0;layer<layers;++layer){
            auto h=norm(x,rows,d);
            auto q=projection(h,qw),k=projection(h,kw),v=projection(h,kw);
            q=qk(q,nq,qtable);k=qk(k,nk,ktable);
            k=expand_kv(k);v=expand_kv(v);
            auto projected=projection(attention(q,k,v),d);
            if(codec)projected=affine(projected,t::op::mul);
            x=residual(x,projected);
            h=norm(x,rows,d);
            auto gate=projection(h,ff),up=projection(h,ff);
            a::emit(p,t::op::silu,gate,gate);
            a::emit(p,t::op::mul,gate,gate,up);
            projected=projection(gate,d);
            if(codec)projected=affine(projected,t::op::mul);
            x=residual(x,projected);
            checks.push_back({x,r.floats(rows*d)});
        }
        auto hidden=norm(x,rows,d);
        auto last=a::slice(p,hidden,(rows-1)*d,d,1,d);
        auto logits=projection(codec?hidden:last,vocab);
        if(codec)logits=affine(logits,t::op::add);
        checks.push_back({hidden,r.floats(rows*d)});checks.push_back({logits,r.floats((codec?rows:1)*vocab)});
        uint16_t token=t::none;if(!codec){token=out(1,1);a::emit(p,t::op::argmax_token,token,logits);}
        require(!r.remaining,"Qwen fixture trailing bytes");
        auto work=t::validate(p);auto scheduled=t::schedule_subgraph(p);
        a::shared_dac dac;
        if(shared){
            require(codes&&vocab==1024,"shared DAC codec geometry");
            dac.add(argv[5]);
            for(int arg=6;arg<argc;++arg){
                size_t used=0;const auto n=std::stoul(argv[arg],&used);
                require(used==std::strlen(argv[arg])&&n>=1&&n<rows,"shared DAC shape argument");
                dac.add(argv[5],uint32_t(n));
            }
        }
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        uint64_t total=0;for(const auto& o:objects)total+=o.bytes;total+=dac.budget();
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),total+objects.size()*65536ull+64ull*1024*1024);
        std::vector<gguf_cuda_range_loader::range_request> weights;
        std::vector<t::cuda_binding> bindings;
        const auto start=std::chrono::steady_clock::now();
        for(size_t i=0;i<objects.size();++i){
            auto& o=objects[i];o.allocation=mem.allocate("gpu",o.bytes);
            if(o.source)weights.push_back({o.allocation,o.offset,o.bytes});
            else if(!o.writable)mem.upload(o.allocation,o.initial.data(),o.bytes);
            bindings.push_back({i+1,o.allocation,o.bytes,o.writable});
        }
        const auto loader=gguf_cuda_range_loader::load_batch(ctx,mem,model,weights,
            gguf_cuda_range_loader::configured_workers(),gguf_cuda_range_loader::configured_map(model));
        diag<<"qwen_weight_ingress workers="<<loader.workers<<" lanes="<<loader.lanes
            <<" bytes="<<loader.uploaded<<" physical_read="<<loader.physical_read<<" unbuffered="<<loader.unbuffered
            <<" requests="<<loader.requests<<" ms="<<loader.ms<<" GBps="<<(loader.ms?loader.uploaded/loader.ms/1e6:0)<<"\n";
        diag<<"qwen_filesystem_array="<<(loader.array_reader?"yes":"no")<<" queue_requests="<<loader.queue_requests
            <<" worker_jobs="<<loader.worker_jobs<<" read_ahead_bytes="<<loader.read_ahead<<" fallback_bytes="<<loader.queue_fallback<<"\n";
        if(shared){
            const auto v=t::reg(p,logits);
            const auto latent=fabric::offset(objects.at(v.address.object-1).allocation,v.address.offset);
            mem.publish("qwen.codec.latent",latent);
            dac.bind(mem,mem.resolve("qwen.codec.latent"),rows);
        }
        diag<<"qwen_stack_setup bytes="<<total<<" checkpoint_dma_bytes="<<loader.uploaded<<" work="<<work<<" instructions="<<p.code.size()
            <<" setup_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
        // All model loads may overlap; the controller releases graph warmup
        // only after every resident model has completed ingress.
        if(serve&&std::getenv("ROOTS_AUDIO_DEFER_WARMUP")){
            std::cout.write("RQL1",4).flush();
            char go=0;require(bool(std::cin.get(go))&&go=='G',"audio warmup gate");
        }
        t::cuda_executor exec(ctx);t::execution_options opts;opts.graph=true;opts.graph_cache_limit=32;
        t::cuda_executor::prepared_graph prepared;
        for(unsigned i=0;i<repeat;++i){
            t::cuda_stats stats{};
            if(!prepared.ready()||!exec.replay(mem,prepared,stats))
                stats=exec.execute(mem,scheduled,bindings,t::cuda_route::compiled,true,opts,nullptr,&prepared);
            require(!stats.payload_h2d&&!stats.payload_d2h,"Qwen execution payload transfer");
            if(i==0||i+1==repeat){
                for(size_t j=0;j<checks.size();++j){
                    const auto& c=checks[j];auto view=t::reg(p,c.reg);
                    std::vector<float> actual(c.expected.size());
                    mem.download(fabric::offset(objects.at(view.address.object-1).allocation,view.address.offset),actual.data(),view.address.bytes);
                    double sse=0,denom=0,max_error=0;size_t bad=0;
                    for(size_t k=0;k<actual.size();++k){
                        require(std::isfinite(actual[k]),"Qwen nonfinite output");
                        double diff=double(actual[k])-c.expected[k];sse+=diff*diff;denom+=double(c.expected[k])*c.expected[k];
                        max_error=std::max(max_error,std::abs(diff));
                        if(std::abs(diff)>.03*(1+std::abs(c.expected[k])))++bad;
                    }
                    auto rel=std::sqrt(sse/std::max(denom,1e-30));
                    diag<<"qwen_stack_check stage="<<j<<" relative_l2="<<rel<<" max_abs="<<max_error<<" mismatches="<<bad<<"\n";
                    require(rel<=.015&&bad==0,"Qwen stack parity");
                }
                if(!codec){
                    float id=-1;mem.download(objects.at(t::reg(p,token).address.object-1).allocation,&id,4);
                    const auto& expected=checks.back().expected;
                    require(id==float(std::distance(expected.begin(),std::max_element(expected.begin(),expected.end()))),"Qwen raw argmax mismatch");
                }
            }
            diag<<"qwen_stack_iteration="<<i+1<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms<<" prepared_hit="<<stats.prepared_hits<<" payload_h2d=0 payload_d2h=0\n";
        }
        diag<<"qwen_native_stack_validated=yes layers="<<layers<<" rows="<<rows<<" heads="<<nq<<"/"<<nk<<" head_dim="<<hd<<" output_width="<<vocab<<" codec="<<codec<<"\n";
        if(codes)diag<<"qwen_rvq_codec_validated=yes codebooks=16 rows="<<rows<<" output_width="<<vocab<<"\n";
        if(serve){
            require(prepared.ready(),"codec graph warmup failed");
            std::vector<float> ids(rows*16),latent(rows*vocab);
            auto addr=[&](uint16_t reg){auto v=t::reg(p,reg);return fabric::offset(objects.at(v.address.object-1).allocation,v.address.offset);};
            if(shared)dac.qualify(exec,*ctx);
#ifdef ROOTS_AUDIO_HOST_RAX_MEMO
            a::audio_graph_memo operation;
            std::vector<std::filesystem::path> identity_inputs{std::filesystem::u8path(argv[0]),model,std::filesystem::u8path(argv[2])};
            if(shared)identity_inputs.push_back(std::filesystem::u8path(argv[5]));
            operation.open(*ctx,std::filesystem::u8path(argv[2]),identity_inputs,
                           shared?dac.memo_route_identity():"codec");
            std::cerr<<"qwen_host_operation_telemetry=v1\n";
#endif
            std::cout.write(shared?"RQS1":"RQC1",4).flush();
            std::vector<float> pcm;
            for(char command;std::cin.get(command)&&command!='Q';){
#ifdef ROOTS_AUDIO_HOST_RAX_MEMO
                if(command=='I'){operation.reply_stats();continue;}
#endif
                require(command=='S',"codec session command");
                uint32_t valid=uint32_t(rows);
                if(shared)require(bool(std::cin.read(reinterpret_cast<char*>(&valid),4))&&valid&&valid<=rows,"shared codec frame count");
                require(bool(std::cin.read(reinterpret_cast<char*>(ids.data()),ids.size()*4)),"codec session input");
                for(float id:ids)require(std::isfinite(id)&&id>=0&&id<2048&&std::floor(id)==id,"codec session code");
#ifdef ROOTS_AUDIO_HOST_RAX_MEMO
                // Exact inputs to these stateless graphs are already in host
                // memory. A hit avoids the upload, graph launch and readback.
                if(shared&&operation.lookup(ids,std::size_t(valid)*1920,pcm)){
                    const auto shape=dac.memo_output_shape(valid);
                    const std::array<double,2> timing{};
                    std::cout.put('K');std::cout.write(reinterpret_cast<const char*>(&shape),4);
                    std::cout.write(reinterpret_cast<const char*>(timing.data()),sizeof(timing));
                    std::cout.write(reinterpret_cast<const char*>(pcm.data()),pcm.size()*4).flush();continue;
                }
                if(!shared&&operation.lookup(ids,latent.size(),latent)){
                    std::cout.put('K');std::cout.write(reinterpret_cast<const char*>(latent.data()),latent.size()*4).flush();continue;
                }
#endif
                auto start=std::chrono::steady_clock::now();
                mem.upload(addr(live_codes),ids.data(),ids.size()*4);
                t::cuda_stats stats{};require(exec.replay(mem,prepared,stats)&&!stats.payload_h2d&&!stats.payload_d2h,"codec graph replay");
                if(shared){
                    const auto mid=std::chrono::steady_clock::now();
                    const uint32_t shape=dac.run(valid,pcm);
#ifdef ROOTS_AUDIO_HOST_RAX_MEMO
                    operation.save(ids,pcm);
#endif
                    const std::array<double,2> timing{std::chrono::duration<double,std::milli>(mid-start).count(),
                        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-mid).count()};
                    std::cout.put('K');std::cout.write(reinterpret_cast<const char*>(&shape),4);
                    std::cout.write(reinterpret_cast<const char*>(timing.data()),sizeof(timing));
                    std::cout.write(reinterpret_cast<const char*>(pcm.data()),pcm.size()*4).flush();
                    continue;
                }
                mem.download(addr(logits),latent.data(),latent.size()*4);
                for(float v:latent)require(std::isfinite(v),"codec session nonfinite latent");
#ifdef ROOTS_AUDIO_HOST_RAX_MEMO
                operation.save(ids,latent);
#endif
                std::cout.put('K');std::cout.write(reinterpret_cast<char*>(latent.data()),latent.size()*4).flush();
            }
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}

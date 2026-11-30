// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Native Inworld v1 realtime via the pinned audio.cpp C ABI. RVI1 binary pipe.
// One warm model/session. No Python, microphone, audio files, or network.
#include <audiocpp.h>
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t rate=48000, maxBlock=4800, maxPending=rate*2;
constexpr uint32_t latency=2048+480*2;
// v0.9.6's generic session also collects all previously emitted PCM for its
// final result. Reuse the warm session, finalize at silence after 60s and
// cap a segment at 120s. This bounds that upstream buffer without dropping
// samples or pretending it is an unlimited-memory-free streaming interface.
constexpr uint64_t softLimit=uint64_t(rate)*60, hardLimit=uint64_t(rate)*120;
void check(audiocpp_status status){
    if(status!=AUDIOCPP_OK)throw std::runtime_error("audio.cpp inference/setup failed");
}
void readExact(void* data,size_t bytes){
    if(bytes&&fread(data,1,bytes,stdin)!=bytes)throw std::runtime_error("truncated PCM");
}
void writeExact(const void* data,size_t bytes){
    if(bytes&&fwrite(data,1,bytes,stdout)!=bytes)throw std::runtime_error("PCM pipe closed");
}
std::string utf8(const wchar_t* s){
    int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s,-1,nullptr,0,nullptr,nullptr);
    if(n<=1)throw std::runtime_error("invalid model path");
    std::string out(static_cast<size_t>(n),'\0');
    if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s,-1,out.data(),n,nullptr,nullptr))
        throw std::runtime_error("invalid model path");
    out.pop_back();return out;
}
template<class T,void(*Free)(T*)> using Owned=std::unique_ptr<T,decltype(Free)>;
class Isolator {
    Owned<audiocpp_registry,audiocpp_registry_free> registry_{nullptr,audiocpp_registry_free};
    Owned<audiocpp_model,audiocpp_model_free> model_{nullptr,audiocpp_model_free};
    Owned<audiocpp_session,audiocpp_session_free> session_{nullptr,audiocpp_session_free};
    uint64_t segmentIn_=0,segmentOut_=0,quiet_=0;
    bool active_=false;
    void append(const audiocpp_result* r,std::vector<float>& out,bool final){
        if(!r)return;
        const float* p=nullptr;size_t n=0;int sr=0,ch=0;
        const auto status=audiocpp_result_audio(r,&p,&n,&sr,&ch);
        if(status==AUDIOCPP_ERR_NOT_AVAILABLE){
            if(final&&segmentIn_!=segmentOut_)throw std::runtime_error("missing final PCM");
            return;
        }
        check(status);
        if(sr!=rate||ch!=1||(n&&!p))throw std::runtime_error("unexpected Inworld format");
        size_t begin=0;
        if(final){
            // Final result contains the entire segment, including emitted events.
            if(n!=segmentIn_||n<segmentOut_)throw std::runtime_error("unaligned final PCM");
            begin=static_cast<size_t>(segmentOut_);
        }else if(n>segmentIn_-segmentOut_)throw std::runtime_error("unaligned streaming PCM");
        if(n-begin>maxPending||out.size()+n-begin>maxPending)
            throw std::runtime_error("Inworld output backlog");
        if(n>begin)out.insert(out.end(),p+begin,p+n);
        segmentOut_+=n-begin;
    }
    void finish(std::vector<float>& out){
        if(!active_)return;
        audiocpp_result* p=nullptr;check(audiocpp_stream_finish(session_.get(),&p));
        Owned<audiocpp_result,audiocpp_result_free> result{p,audiocpp_result_free};
        append(result.get(),out,true);
        if(segmentIn_!=segmentOut_)throw std::runtime_error("Inworld flush mismatch");
        // The final event duplicates the tail present in the final result.
        for(;;){
            audiocpp_event* e=nullptr;check(audiocpp_stream_next_event(session_.get(),&e));
            if(!e)break;
            audiocpp_event_free(e);
        }
        active_=false;segmentIn_=segmentOut_=quiet_=0;
    }
public:
    Isolator(const std::string& path,const std::string& backend,int device,int threads){
        if(audiocpp_abi_version()!=0x00000400u||std::strcmp(audiocpp_build_version(),"0.9.6")!=0)
            throw std::runtime_error("unexpected audio.cpp version");
        audiocpp_log_set(nullptr,nullptr); // library logs remain on stderr
        audiocpp_registry* r=nullptr;check(audiocpp_registry_create(nullptr,&r));registry_.reset(r);
        audiocpp_model_config mc{"voice_isolator",nullptr,nullptr,nullptr};
        audiocpp_model* m=nullptr;check(audiocpp_model_load(r,path.c_str(),&mc,nullptr,&m));model_.reset(m);
        if(!audiocpp_model_supports(m,"s2s","streaming"))throw std::runtime_error("realtime checkpoint required");
        Owned<audiocpp_options,audiocpp_options_free> opts{audiocpp_options_create(),audiocpp_options_free};
        if(!opts)throw std::runtime_error("options allocation");
        check(audiocpp_options_set(opts.get(),"voice_isolator.lookahead_frames","2"));
        check(audiocpp_options_set(opts.get(),"voice_isolator.block_frames","4"));
        audiocpp_backend_config bc{backend.c_str(),device,threads};
        audiocpp_session* s=nullptr;check(audiocpp_session_create(m,"s2s","streaming",&bc,opts.get(),&s));session_.reset(s);
        start();
        // Exercise lazy graph setup before RVI1 starts the capture owner.
        // No user audio is involved; discard all synthetic warmup PCM.
        const std::vector<float> silence(1920,0.f);
        for(int i=0;i<6;++i)(void)push(silence);
        (void)flush();start();
    }
    void start(){
        check(audiocpp_stream_start(session_.get(),nullptr));active_=true;
    }
    std::vector<float> push(const std::vector<float>& pcm){
        if(!active_)start();
        std::vector<float> out;
        const auto offset=segmentIn_;segmentIn_+=pcm.size();
        for(float v:pcm){quiet_=std::abs(v)<0.002f?quiet_+1:0;}
        audiocpp_event* e=nullptr;
        check(audiocpp_stream_push(session_.get(),pcm.data(),pcm.size(),rate,1,static_cast<int64_t>(offset),&e));
        if(e){
            Owned<audiocpp_event,audiocpp_event_free> event{e,audiocpp_event_free};
            append(audiocpp_event_as_result(e),out,false);
        }
        for(;;){
            e=nullptr;check(audiocpp_stream_next_event(session_.get(),&e));if(!e)break;
            Owned<audiocpp_event,audiocpp_event_free> event{e,audiocpp_event_free};
            append(audiocpp_event_as_result(e),out,false);
        }
        if(segmentIn_>=hardLimit||(segmentIn_>=softLimit&&quiet_>=rate/2))finish(out);
        return out;
    }
    std::vector<float> flush(){std::vector<float> out;finish(out);return out;}
    void reset(){
        check(audiocpp_stream_reset(session_.get()));
        active_=false;segmentIn_=segmentOut_=quiet_=0;
    }
};
void serve(Isolator& model){
    const char magic[4]={'R','V','I','1'};
    writeExact(magic,4);writeExact(&rate,4);writeExact(&latency,4);fflush(stdout);
    std::deque<float> pending;
    uint64_t first=0;
    for(;;){
        uint32_t n=0;
        const size_t got=fread(&n,1,sizeof(n),stdin);
        if(got==0&&feof(stdin))return; // cancel without synthesizing a tail
        if(got==sizeof(n)&&n==UINT32_MAX){
            // A discontinuity deliberately drops only the uncommitted tail.
            // Keep the model warm; never splice two unrelated capture intervals.
            model.reset();pending.clear();first=0;
            const char ack[4]={'R','V','R','1'};writeExact(ack,4);fflush(stdout);
            continue;
        }
        if(got!=sizeof(n)||n>maxBlock||pending.size()+n>maxPending)
            throw std::runtime_error("invalid PCM block");
        std::vector<float> pcm(n);
        readExact(pcm.data(),size_t(n)*sizeof(float));
        for(float v:pcm){if(!std::isfinite(v))throw std::runtime_error("nonfinite PCM");pending.push_back(v);}
        const auto voice=n?model.push(pcm):model.flush();
        if(voice.size()>pending.size())throw std::runtime_error("unmatched Inworld output");
        std::vector<float> pairs; pairs.reserve(voice.size()*2);
        for(float v:voice){
            const float residual=pending.front()-v;pending.pop_front();
            if(!std::isfinite(v)||!std::isfinite(residual))throw std::runtime_error("nonfinite estimate");
            pairs.push_back(v);pairs.push_back(residual);
        }
        if(!n&&!pending.empty())throw std::runtime_error("unmatched final input");
        const auto count=static_cast<uint32_t>(voice.size());
        writeExact(&first,8);writeExact(&count,4);writeExact(pairs.data(),pairs.size()*sizeof(float));fflush(stdout);
        first+=count;
        if(!n)return;
    }
}
}
int wmain(int argc,wchar_t** argv){
    if(argc!=5)return 2;
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
    try{
        const auto model=utf8(argv[1]),backend=utf8(argv[2]);
        wchar_t* end=nullptr;long device=wcstol(argv[3],&end,10);
        if(!end||*end||device<0||device>32)return 2;
        long threads=wcstol(argv[4],&end,10);
        if(!end||*end||threads<1||threads>128||(backend!="cpu"&&backend!="cuda"&&backend!="vulkan"))return 2;
        Isolator isolator(model,backend,static_cast<int>(device),static_cast<int>(threads));
        serve(isolator);
        return 0;
    }catch(const std::exception&){
        std::fputs("Roots native Inworld worker failed (model, backend, or PCM protocol).\n",stderr);
        return 3;
    }
}

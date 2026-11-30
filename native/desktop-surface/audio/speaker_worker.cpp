// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "speaker_regions.hpp"
#include <nemo_speech/diar.h>
#include <sherpa-onnx/c-api/c-api.h>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace roots::audio;
namespace {
constexpr uint32_t maxInput=48000; // up to one second of 48k mono input
constexpr size_t pendingLimit=12*rate;
constexpr size_t embedSamples=2*rate;
FILE* wire=stdout;
void require(bool ok,const char* error){if(!ok)throw std::runtime_error(error);}
template<class T> bool read(T* value,size_t n=1){return std::fread(value,sizeof(T),n,stdin)==n;}
template<class T> void write(const T* value,size_t n=1){
    require(std::fwrite(value,sizeof(T),n,wire)==n,"write failed");
}
void check(nemo_speech_asr_status status){require(static_cast<int>(status)==0,"NeMo diarization failure");}

struct Result {
    Region region;
    std::vector<float> embedding;
};
class Worker {
    nemo_speech_diar_model* model=nullptr;
    nemo_speech_diar_stream* stream=nullptr;
    const SherpaOnnxSpeakerEmbeddingExtractor* extractor=nullptr;
    std::array<std::vector<int16_t>,slots> clean;
    std::array<unsigned,slots> cadence{};
    std::array<bool,slots> embedded{};
    std::array<VoiceTexture,slots> texture{};
    std::array<unsigned,slots> drift{};
    std::vector<int16_t> pending;
    std::vector<float> probs;
    uint64_t base=0,nextFrame=0;
    Decimator resampler;
    Regions regions{rate};
    void close(){
        if(stream)nemo_speech_diar_stream_close(stream);
        if(model)nemo_speech_diar_destroy(model);
        if(extractor)SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
        stream=nullptr;model=nullptr;extractor=nullptr;
    }
    std::vector<float> embedding(const std::vector<int16_t>& pcm){
        std::vector<float> samples; samples.reserve(pcm.size());
        for(int16_t s:pcm)samples.push_back(s/32768.f);
        auto* raw=SherpaOnnxSpeakerEmbeddingExtractorCreateStream(extractor);
        require(raw!=nullptr,"embedding stream");
        std::unique_ptr<const SherpaOnnxOnlineStream,decltype(&SherpaOnnxDestroyOnlineStream)>
            in(raw,SherpaOnnxDestroyOnlineStream);
        SherpaOnnxOnlineStreamAcceptWaveform(in.get(),rate,samples.data(),int32_t(samples.size()));
        SherpaOnnxOnlineStreamInputFinished(in.get());
        if(!SherpaOnnxSpeakerEmbeddingExtractorIsReady(extractor,in.get()))return {};
        auto* vec=SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(extractor,in.get());
        if(!vec)return {};
        std::unique_ptr<const float,decltype(&SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding)>
            holder(vec,SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding);
        int dim=SherpaOnnxSpeakerEmbeddingExtractorDim(extractor);
        require(dim>0&&dim<=4096,"embedding dimension");
        std::vector<float> out(vec,vec+dim);
        double norm=0;for(float x:out){require(std::isfinite(x),"embedding value");norm+=double(x)*x;}
        if(norm<1e-12)return {};
        norm=std::sqrt(norm);for(float& x:out)x=float(x/norm);
        return out;
    }
    void emit(const Region& r,std::vector<Result>& results){
        Result out{r,{}};
        if(r.label>0){
            auto index=size_t(r.label-1);auto& buffer=clean[index];
            // Diarization supplies the current assumed slot. Keep its
            // latest two seconds of exclusive speech and a cheap texture
            // profile. A sustained texture change prompts confirmation,
            // not an identity change; ordinary phonemes do not run CAM++.
            cadence[index]+=unsigned(r.pcm.size());
            size_t n=std::min(embedSamples,r.pcm.size());
            if(buffer.size()+n>embedSamples)
                buffer.erase(buffer.begin(),buffer.begin()+(buffer.size()+n-embedSamples));
            buffer.insert(buffer.end(),r.pcm.end()-n,r.pcm.end());
            auto current=voiceTexture(r.pcm);
            if(current.valid&&texture[index].valid){
                if(textureDistance(current,texture[index])>.24f)
                    drift[index]=std::min(unsigned(2*rate),drift[index]+unsigned(n));
                else drift[index]=0;
            }
            bool changed=drift[index]>=unsigned(rate/2);
            if(buffer.size()>=embedSamples&&(!embedded[index]||
                (cadence[index]>=2*rate&&changed)||cadence[index]>=8*rate)){
                out.embedding=embedding(buffer);
                if(!out.embedding.empty()){
                    embedded[index]=true;
                    texture[index]=voiceTexture(buffer);
                    drift[index]=0;
                }else embedded[index]=false;
                buffer.clear();cadence[index]=0;
            }
        }
        results.push_back(std::move(out));
    }
    void consume(std::vector<Result>& results){
        int64_t count=nemo_speech_diar_frame_count(stream);
        int64_t start=nemo_speech_diar_frame_probs_start(stream);
        require(start>=0&&count>=start&&uint64_t(start)<=nextFrame&&uint64_t(count)>=nextFrame,"probability timeline");
        // The public ABI returns the retained probability array, not a slice.
        // Its retention is bounded by the upstream stream compaction horizon.
        size_t n=size_t(count-start)*slots;
        require(n<=16*1024*1024,"probability retention limit");
        if(uint64_t(count)==nextFrame)return;
        probs.resize(n);
        check(nemo_speech_diar_frame_probs(stream,probs.data(),probs.size()));
        while(nextFrame<uint64_t(count)){
            uint64_t first=nextFrame*frame;
            if(first<base||first+frame>base+pending.size())break;
            const auto* row=probs.data()+size_t(nextFrame-uint64_t(start))*slots;
            regions.push(first,activity(row),pending.data()+size_t(first-base),
                [&](const Region& r){emit(r,results);});
            ++nextFrame;
        }
        auto used=size_t(nextFrame*frame-base);
        if(used){pending.erase(pending.begin(),pending.begin()+used);base+=used;}
        require(pending.size()<=pendingLimit,"diarization backlog");
    }
public:
    Worker(const char* diar,const char* cam,int gpu){
        try{
            nemo_speech_diar_model_config cfg{};
            cfg.size=sizeof(cfg);cfg.model_path=diar;cfg.gpu=gpu;
            cfg.preset="v3-streaming";cfg.chunk_frames=3;cfg.right_context_frames=1;
            cfg.left_context_frames=1;
            check(nemo_speech_diar_create(&cfg,&model));
            require(model&&nemo_speech_diar_num_speakers(model)==slots&&
                std::abs(nemo_speech_diar_seconds_per_frame(model)-.01)<1e-6,"expected V3 8x10ms model");
            check(nemo_speech_diar_stream_open(model,&stream));
            require(stream!=nullptr,"diarization stream");
            SherpaOnnxSpeakerEmbeddingExtractorConfig ec{};
            ec.model=cam;ec.num_threads=1;ec.provider="cpu";
            extractor=SherpaOnnxCreateSpeakerEmbeddingExtractor(&ec);
            require(extractor!=nullptr,"CAM++ extractor");
        }catch(...){close();throw;}
    }
    ~Worker(){close();}
    void reset(){
        if(stream)nemo_speech_diar_stream_close(stream);
        stream=nullptr;
        check(nemo_speech_diar_stream_open(model,&stream));
        require(stream!=nullptr,"diarization stream reset");
        for(auto& sample:clean)sample.clear();
        cadence.fill(0);embedded.fill(false);texture.fill(VoiceTexture{});drift.fill(0);
        pending.clear();probs.clear();
        base=nextFrame=0;resampler=Decimator{};regions=Regions{rate};
    }
    std::vector<Result> push(const std::vector<int16_t>& in){
        std::vector<int16_t> mono;mono.reserve(in.size()/3+1);
        resampler.push(in.data(),in.size(),mono);
        pending.insert(pending.end(),mono.begin(),mono.end());
        std::vector<float> f;f.reserve(mono.size());
        for(int16_t s:mono)f.push_back(s/32768.f);
        if(!f.empty())check(nemo_speech_diar_stream_push_f32(stream,f.data(),f.size(),rate));
        std::vector<Result> results;consume(results);return results;
    }
    std::vector<Result> finish(){
        check(nemo_speech_diar_stream_finish(stream));
        std::vector<Result> results;consume(results);
        regions.finishAll([&](const Region& r){emit(r,results);});
        if(!pending.empty()){
            // A final partial/unscored frame is never assigned a known voice.
            results.push_back({Region{base,-1,0,std::move(pending)},{}});
        }
        return results;
    }
};
void send(const std::vector<Result>& results){
    uint32_t count=uint32_t(results.size());write(&count);
    for(const auto& r:results){
        uint64_t first=r.region.first;
        uint32_t n=uint32_t(r.region.pcm.size()),d=uint32_t(r.embedding.size()),dirty=r.region.dirty;
        int32_t slot=r.region.label;
        write(&first);write(&n);write(&slot);write(&d);write(&dirty);
        write(r.region.pcm.data(),n);if(d)write(r.embedding.data(),d);
    }
    require(std::fflush(wire)==0,"flush failed");
}
}
int main(int argc,char** argv){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
    // Keep the binary protocol separate even if an upstream library prints to stdout.
    int fd=_dup(_fileno(stdout));if(fd<0)return 2;
    wire=_fdopen(fd,"wb");if(!wire)return 2;
    if(_dup2(_fileno(stderr),_fileno(stdout))!=0)return 2;
#endif
    try{
        require(argc==4,"usage: roots-speaker-worker DIAR.gguf CAM.onnx GPU(-1=CPU)");
        int gpu=std::stoi(argv[3]);require(gpu>=-1,"gpu index");
        // Libraries must keep stdout clean; diagnostics belong on stderr.
        Worker worker(argv[1],argv[2],gpu);
        const char magic[]={'R','S','V','2'};write(magic,4);std::fflush(wire);
        uint32_t n=0;
        while(read(&n)){
            if(n==UINT32_MAX){
                worker.reset();
                const char ack[4]={'R','S','R','1'};write(ack,4);std::fflush(wire);
                continue;
            }
            // Finish the active speech interval and park without unloading models.
            if(n==UINT32_MAX-1u){send(worker.finish());continue;}
            require(n<=maxInput,"invalid input count");
            if(n==0){send(worker.finish());return 0;}
            std::vector<int16_t> in(n);require(read(in.data(),n),"truncated PCM");
            send(worker.push(in));
        }
        return std::feof(stdin)?0:1;
    }catch(const std::exception&){std::fputs("Roots speaker worker failed.\n",stderr);return 2;}
}

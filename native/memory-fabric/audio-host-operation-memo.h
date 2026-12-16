#pragma once
// Common adapter for pure audio graph boundaries. It uses the exact RAX
// host-operation records, not a different quantization or waveform oracle.
#include "../rax-reference/host-operation-memo.h"
#include "tensor-cuda-executor.h"
namespace roots::memory::compute::tensor::audio {
class audio_graph_memo {
    using Cache=roots::rax2::projection::HostOperationMemo;
    std::unique_ptr<Cache> memo_;
    static std::vector<std::uint32_t> bits(const std::vector<float>& v){
        if(v.empty()||v.size()>UINT32_MAX)throw std::invalid_argument("audio memo input extent");
        std::vector<std::uint32_t> words(v.size());std::memcpy(words.data(),v.data(),v.size()*4);return words;
    }
public:
    void open(const native_cuda_context& ctx,const std::filesystem::path& plan,
              const std::vector<std::filesystem::path>& inputs,const std::string& route){
        namespace rp=roots::rax2::persist;
        if(const char* off=std::getenv("ROOTS_RAX_OPERATION_MEMO_MIB");off&&std::string_view(off)=="0")return;
        std::uint64_t mib=64;
        if(const char* value=std::getenv("ROOTS_RAX_HOST_OPERATION_MEMO_MIB")){
            const std::string raw(value);std::size_t used=0;mib=std::stoull(raw,&used);
            if(used!=raw.size()||raw.empty()||raw[0]=='-'||mib>SIZE_MAX/(1024ull*1024))
                throw std::invalid_argument("audio host memo budget");
        }
        if(!mib)return;
        std::string identity;
        if(const char* key=std::getenv("ROOTS_RAX_AUDIO_IDENTITY"))identity=key;
#ifdef _WIN32
        if(identity.empty()){
            rp::Sha sha;const std::string schema="RAX_AUDIO_GRAPH_V1";
            sha.add(schema.data(),schema.size());
            for(const auto& path:inputs){
                const auto n=std::filesystem::file_size(path);
                roots::rax2::fixture::Source source(path,n);sha.add(&n,sizeof(n));sha.source(source,n);
            }
            identity=sha.finish();
        }
#endif
        if(identity.size()!=64||!std::all_of(identity.begin(),identity.end(),[](char c){
            return (c>='0'&&c<='9')||(c>='a'&&c<='f');}))
            throw std::runtime_error("audio graph model/build identity required");
        std::string hardware;
        {
            native_cuda_context::scope scope(ctx);
            CUdevice device{};CUuuid uuid{};int driver=0;
            native_cuda_check(cuCtxGetDevice(&device),"audio memo CUDA device");
            native_cuda_check(cuDeviceGetUuid(&uuid,device),"audio memo CUDA UUID");
            native_cuda_check(cuDriverGetVersion(&driver),"audio memo CUDA driver");
            hardware=std::to_string(driver)+"-";
            constexpr char hex[]="0123456789abcdef";
            for(unsigned char c:uuid.bytes){hardware+=hex[c>>4];hardware+=hex[c&15];}
        }
        std::filesystem::path root=plan.parent_path()/"rax-operation-cache";
        if(const char* local=std::getenv("LOCALAPPDATA"))
            root=std::filesystem::u8path(local)/"Roots"/"RaxModelCache"/"v1";
        if(const char* dir=std::getenv("ROOTS_RAX_PERSIST_DIR");dir&&*dir&&std::string_view(dir)!="0")
            root=std::filesystem::u8path(dir);
        root/="audio-graph-v1";root/=identity;root/=hardware;root/=route;
        memo_=std::make_unique<Cache>(root,identity,std::size_t(mib)*1024*1024);
        std::cerr<<"roots_audio_graph_memo=yes route="<<route<<" path="<<root.string()<<"\n";
    }
    bool lookup(const std::vector<float>& input,std::size_t count,std::vector<float>& output){
        if(!memo_||!count||count>UINT32_MAX)return false;
        std::vector<std::uint32_t> result;
        if(!memo_->lookup(bits(input),unsigned(count),result))return false;
        output.resize(count);std::memcpy(output.data(),result.data(),count*4);return true;
    }
    void save(const std::vector<float>& input,const std::vector<float>& output){
        if(memo_)memo_->save(bits(input),bits(output));
    }
    std::array<std::uint64_t,8> stats()const{return memo_?memo_->stats():std::array<std::uint64_t,8>{};}
    void reply_stats()const{
        const auto counters=stats();std::cout.put('K');
        std::cout.write(reinterpret_cast<const char*>(counters.data()),sizeof(counters)).flush();
    }
};
} // namespace roots::memory::compute::tensor::audio

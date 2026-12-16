#include <jni.h>
#include <android/log.h>
#include <link.h>
#include <elf.h>
#include <sys/resource.h>
#include <sched.h>
#include <mutex>
#include <sstream>
#include <roots/plamo-resident.hpp>

namespace {
namespace plamo=roots::runtime::plamo;
using Clock=std::chrono::steady_clock;
constexpr const char* tag="RootsRax";
std::mutex gate;
std::unique_ptr<plamo::Resident> resident;
bool used=false;
int build_anchor=0;

void fail(JNIEnv* env,const std::exception& error){
    std::string message=error.what();
    for(char& c:message)if(static_cast<unsigned char>(c)>127||c=='\r'||c=='\n')c='?';
    __android_log_write(ANDROID_LOG_ERROR,tag,message.c_str());
    if(!env->ExceptionCheck()){
        auto cls=env->FindClass("java/lang/IllegalStateException");
        if(cls){env->ThrowNew(cls,message.c_str());env->DeleteLocalRef(cls);}
    }
}
void fail_unknown(JNIEnv* env){fail(env,std::runtime_error("Unknown native RAX failure"));}
std::string java_string(JNIEnv* env,jstring value){
    if(!value)throw std::invalid_argument("Missing RAX string");
    auto chars=env->GetStringUTFChars(value,nullptr);
    if(!chars)throw std::runtime_error("RAX JNI string allocation");
    struct Release{JNIEnv* e;jstring s;const char* p;~Release(){e->ReleaseStringUTFChars(s,p);}} release{env,value,chars};
    return std::string(chars);
}
jbyteArray bytes(JNIEnv* env,std::string_view value){
    if(value.size()>INT32_MAX)throw std::length_error("RAX JNI result length");
    auto result=env->NewByteArray(static_cast<jsize>(value.size()));
    if(result&&!value.empty())env->SetByteArrayRegion(result,0,static_cast<jsize>(value.size()),
        reinterpret_cast<const jbyte*>(value.data()));
    return result;
}
// Android can load a shared object straight from an APK. Hashing
// /proc/self/exe would identify app_process, not this runtime. Read the
// linked module's GNU build ID from its mapped ELF notes instead.
std::string build_identity(){
    std::string id;
    dl_iterate_phdr([](dl_phdr_info* info,size_t,void* opaque)->int{
        const uintptr_t target=reinterpret_cast<uintptr_t>(&build_anchor);
        bool contains=false;
        for(size_t i=0;i<info->dlpi_phnum;++i){
            const auto& p=info->dlpi_phdr[i];
            const auto start=uintptr_t(info->dlpi_addr)+p.p_vaddr;
            if(p.p_type==PT_LOAD&&target>=start&&target-start<p.p_memsz)contains=true;
        }
        if(!contains)return 0;
        for(size_t i=0;i<info->dlpi_phnum;++i){
            const auto& p=info->dlpi_phdr[i];
            if(p.p_type!=PT_NOTE||p.p_filesz>1024*1024)continue;
            const auto begin=uintptr_t(info->dlpi_addr)+p.p_vaddr;
            bool mapped=false;
            for(size_t j=0;j<info->dlpi_phnum;++j){
                const auto& load=info->dlpi_phdr[j];const auto start=uintptr_t(info->dlpi_addr)+load.p_vaddr;
                if(load.p_type==PT_LOAD&&(load.p_flags&PF_R)&&begin>=start&&begin-start<=load.p_memsz&&
                   p.p_filesz<=load.p_memsz-(begin-start))mapped=true;
            }
            if(!mapped)continue;
            auto* data=reinterpret_cast<const unsigned char*>(begin);
            size_t at=0,n=size_t(p.p_filesz);
            while(n-at>=sizeof(ElfW(Nhdr))){
                ElfW(Nhdr) note{};std::memcpy(&note,data+at,sizeof(note));at+=sizeof(note);
                const uint64_t name=(uint64_t(note.n_namesz)+3)&~3ull,desc=(uint64_t(note.n_descsz)+3)&~3ull;
                if(name>n-at||desc>n-at-name)break;
                if(note.n_type==NT_GNU_BUILD_ID&&note.n_namesz==4&&note.n_descsz>0&&note.n_descsz<=64&&
                   !std::memcmp(data+at,"GNU",4)){
                    roots::mobile::Sha256 hash;hash.add(data+at+name,note.n_descsz);
                    *static_cast<std::string*>(opaque)=hash.finish();return 1;
                }
                at+=size_t(name+desc);
            }
        }
        return 1;
    },&id);
    if(id.empty())throw std::runtime_error("RAX shared library build identity unavailable");
    return id;
}
std::string info(){
    if(!resident)return "runtime=roots-rax-native backend=unloaded";
    std::ostringstream out;
    out<<"runtime=roots-rax-native backend="<<resident->route()
       <<" workers="<<resident->workers()<<" batch_capacity="<<resident->session().model().batch_capacity()
       <<" resident_bytes="<<resident->session().model().resident_bytes()
       <<" kv_bytes="<<resident->session().model().kv_bytes()
       <<" ram_weight_bytes="<<resident->memory().ram_used<<" gpu_weight_bytes="<<resident->memory().gpu_used
       <<" persistent_cache="<<(resident->persistent_cache_enabled()?"yes":"no")
       <<" kv_restored="<<resident->restored_checkpoints()
       <<" operation_records_restored="<<resident->restored_operation_records();
    return out.str();
}
// Send native planner logs to Android logcat as they occur. The shared
// runtime only emits lifecycle and numerical telemetry, never source text.
class AndroidLogBuffer:public std::streambuf{
    std::string line_;
    void flush(){if(!line_.empty()){__android_log_write(ANDROID_LOG_INFO,tag,line_.c_str());line_.clear();}}
protected:
    int overflow(int c)override{
        if(c==traits_type::eof()){flush();return traits_type::not_eof(c);}
        if(c=='\n')flush();else if(line_.size()<8192)line_.push_back(char(c));
        return c;
    }
    int sync()override{flush();return 0;}
public:
    ~AndroidLogBuffer()override{flush();}
};
}
extern "C" JNIEXPORT jstring JNICALL Java_com_wds_sixstars_contextoverlay_RootsRaxTranslationNative_revision(JNIEnv* e,jclass){
    return e->NewStringUTF("roots-rax-native");
}
extern "C" JNIEXPORT jboolean JNICALL Java_com_wds_sixstars_contextoverlay_RootsRaxTranslationNative_vulkanBuilt(JNIEnv*,jclass){
#ifdef ROOTS_MOBILE_VULKAN
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}
extern "C" JNIEXPORT jstring JNICALL Java_com_wds_sixstars_contextoverlay_RootsRaxTranslationNative_accelerationInfo(JNIEnv* e,jclass){
    std::lock_guard lock(gate);
    try{return e->NewStringUTF(info().c_str());}catch(const std::exception& ex){fail(e,ex);return nullptr;}catch(...){fail_unknown(e);return nullptr;}
}
extern "C" JNIEXPORT void JNICALL Java_com_wds_sixstars_contextoverlay_RootsRaxTranslationNative_load(
        JNIEnv* e,jclass,jstring path,jstring cache,jboolean automatic,jint threads){
    std::lock_guard lock(gate);
    try{
        auto model=java_string(e,path),directory=java_string(e,cache);
        if(model.empty()||directory.empty()||threads<0||threads>16)throw std::invalid_argument("Invalid native RAX load settings");
        resident.reset();used=false;
        AndroidLogBuffer buffer;std::ostream log(&buffer);
        // 512 is a workload cap, not a context limit. Long inputs still
        // prefill in the largest fitting chunks without a 2048-token arena.
        plamo::ResidentOptions options{directory,build_identity(),512,true};
        // Retain the old translation contract: up to 3000 prompt tokens
        // plus 512 output tokens. No fixed 512-token CLI smoke-test limit.
        unsigned context=4096;
        {
            roots::runtime::GgufDirectory dir(model);
            context=std::min(4096u,plamo::Metadata(dir).u32("plamo3.context_length"));
        }
        resident=std::make_unique<plamo::Resident>(model,
            automatic?"gpu@auto+elastic+workers":"cpu@auto+elastic+workers",0,unsigned(threads),context,log,options);
        __android_log_write(ANDROID_LOG_INFO,tag,info().c_str());
    }catch(const std::exception& ex){resident.reset();fail(e,ex);}catch(...){resident.reset();fail_unknown(e);}
}
extern "C" JNIEXPORT void JNICALL Java_com_wds_sixstars_contextoverlay_RootsRaxTranslationNative_unload(JNIEnv*,jclass){
    std::lock_guard lock(gate);resident.reset();used=false;
}
extern "C" JNIEXPORT jbyteArray JNICALL Java_com_wds_sixstars_contextoverlay_RootsRaxTranslationNative_generateStreaming(
        JNIEnv* e,jclass,jbyteArray input,jlongArray timings,jobject listener){
    std::lock_guard lock(gate);
    try{
        if(!resident)throw std::runtime_error("Native RAX model not loaded");
        if(!input||!timings||e->GetArrayLength(timings)!=12)throw std::invalid_argument("Missing RAX inference buffers");
        auto n=e->GetArrayLength(input);
        if(n<=0||n>32768)throw std::invalid_argument("RAX prompt byte extent");
        std::string prompt(size_t(n),'\0');
        e->GetByteArrayRegion(input,0,n,reinterpret_cast<jbyte*>(prompt.data()));
        if(e->ExceptionCheck())return nullptr;
        auto begin=Clock::now();
        const auto count=resident->session().tokenizer().encode(prompt,true,true).size();
        if(!count||count>3000||count>=resident->session().model().config().context)
            throw std::invalid_argument("RAX prompt exceeds supported context");
        const auto limit=unsigned(std::min<size_t>(512,resident->session().model().config().context-count));
        const auto validation_ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        jmethodID callback=nullptr;
        if(listener){
            auto cls=e->GetObjectClass(listener);
            if(!cls)return nullptr;
            callback=e->GetMethodID(cls,"onPrefix","([B)V");e->DeleteLocalRef(cls);
            if(!callback||e->ExceptionCheck())return nullptr;
        }
        size_t sent=0;auto last=Clock::now();double callback_ms=0;
        auto emit=[&](std::string_view text,bool final){
            if(!callback||text.size()<=sent||(!final&&sent&&Clock::now()-last<std::chrono::milliseconds(40)))return;
            const auto callback_start=Clock::now();
            auto payload=bytes(e,text);
            if(!payload||e->ExceptionCheck())throw std::runtime_error("RAX stream allocation");
            e->CallVoidMethod(listener,callback,payload);e->DeleteLocalRef(payload);
            if(e->ExceptionCheck())throw std::runtime_error("RAX stream callback");
            sent=text.size();last=Clock::now();
            callback_ms+=std::chrono::duration<double,std::milli>(last-callback_start).count();
        };
        const auto& exec=resident->execution();
        const auto hits=exec.operation_memo().hits(),lookups=exec.operation_memo().lookups(),gpu=exec.gpu_calls(),cpu=exec.cpu_rows();
        const auto cpu_ms=exec.cpu_ms(),gpu_ms=exec.gpu_ms(),attn_ms=resident->session().model().attention_ms();
        const auto residual=exec.residual_calls(),qualified=exec.qualified_cpu_shapes();
        auto r=resident->complete(prompt,limit,{},[&](std::string_view text){emit(text,false);});
        emit(r.text,true);
        jlong stats[12]={used?1:0,0,jlong(std::lround(validation_ms+r.tokenize_ms)),jlong(std::lround(r.prefill_ms)),
            jlong(std::lround(r.decode_ms)),jlong(r.prompt_tokens.size()),jlong(r.tokens.size()),jlong(resident->workers()),
            jlong(r.prefill_tokens_reused),jlong(exec.operation_memo().hits()-hits),
            jlong(exec.operation_memo().lookups()-lookups),jlong(exec.gpu_calls()-gpu)};
        used=true;
        e->SetLongArrayRegion(timings,0,12,stats);
        if(e->ExceptionCheck())return nullptr;
        __android_log_print(ANDROID_LOG_INFO,tag,"completion backend=%s prompt_tokens=%lld reused=%lld operation_hits=%lld/%lld gpu_dispatches=%lld cpu_rows=%llu prefill_ms=%.3f decode_ms=%.3f",
            resident->route().c_str(),(long long)stats[5],(long long)stats[8],(long long)stats[9],(long long)stats[10],(long long)stats[11],
            (unsigned long long)(exec.cpu_rows()-cpu),r.prefill_ms,r.decode_ms);
        cpu_set_t mask;CPU_ZERO(&mask);const int allowed=sched_getaffinity(0,sizeof(mask),&mask)==0?CPU_COUNT(&mask):-1;
        __android_log_print(ANDROID_LOG_INFO,tag,"profile generated_tokens=%zu projection_cpu_ms=%.3f projection_gpu_ms=%.3f attention_ms=%.3f persistence_enqueue_ms=%.3f callback_ms=%.3f residual_calls=%llu new_qualified_shapes=%llu context=%u batch=%u allowed_cpus=%d caller_nice=%d",
            r.tokens.size(),exec.cpu_ms()-cpu_ms,exec.gpu_ms()-gpu_ms,resident->session().model().attention_ms()-attn_ms,r.persist_ms,callback_ms,
            (unsigned long long)(exec.residual_calls()-residual),(unsigned long long)(exec.qualified_cpu_shapes()-qualified),resident->session().model().config().context,resident->session().model().batch_capacity(),allowed,getpriority(PRIO_PROCESS,0));
        return bytes(e,r.text);
    }catch(const std::exception& ex){fail(e,ex);return nullptr;}catch(...){fail_unknown(e);return nullptr;}
}

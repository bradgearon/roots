// Windows native HTTP host. Reuses qwentts.cpp's actual shared server
// handlers, cpp-httplib transport, yyjson and WAV encoder. The inference
// adapter currently speaks a private framed pipe to the resident Roots
// controller; no HTTP proxy, no Python HTTP listener, no ggml inference.
#include "tts-server.h"
#include <windows.h>
#include <filesystem>
#include <stdexcept>
#include <limits>
#include <cwchar>
#include <chrono>
#include <array>
#include <utility>

void qt_log(enum qt_log_level, const char* fmt,...){
    va_list ap;va_start(ap,fmt);std::vfprintf(stderr,fmt,ap);va_end(ap);
    std::fputc('\n',stderr);
}

namespace {
struct handle{
    HANDLE h=nullptr;
    handle()=default;explicit handle(HANDLE x):h(x){}
    ~handle(){reset();}
    handle(const handle&)=delete;handle& operator=(const handle&)=delete;
    void reset(HANDLE x=nullptr){if(h&&h!=INVALID_HANDLE_VALUE)CloseHandle(h);h=x;}
};
void checked(bool ok,const char* what){
    if(!ok)throw std::runtime_error(std::string(what)+": "+std::to_string(GetLastError()));
}
std::wstring quote(const std::wstring& s){
    std::wstring out=L"\"";size_t slash=0;
    for(wchar_t c:s){
        if(c==L'\\'){++slash;continue;}
        out.append(c==L'"'?slash*2+1:slash,L'\\');slash=0;out+=c;
    }
    out.append(slash*2,L'\\');out+=L'"';return out;
}
std::string utf8(const std::wstring& s){
    if(s.empty())return {};
    int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s.data(),int(s.size()),nullptr,0,nullptr,nullptr);
    checked(n>0,"UTF-8 conversion");std::string out(n,'\0');
    checked(WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s.data(),int(s.size()),out.data(),n,nullptr,nullptr)==n,"UTF-8 conversion");
    return out;
}
void transfer(HANDLE h,void* data,size_t n,bool write){
    auto* p=static_cast<unsigned char*>(data);
    while(n){DWORD done=0,limit=DWORD(std::min<size_t>(n,1u<<20));
        BOOL ok=write?WriteFile(h,p,limit,&done,nullptr):ReadFile(h,p,limit,&done,nullptr);
        checked(ok&&done,write?"audio pipe write":"audio pipe read");p+=done;n-=done;
    }
}
class channel{
    handle job_,process_,input_,output_;
    std::mutex mutex_;
    std::atomic<bool> healthy_{false};
    void write(const void* p,size_t n){transfer(input_.h,const_cast<void*>(p),n,true);}
    void read(void* p,size_t n){transfer(output_.h,p,n,false);}
public:
    explicit channel(const std::vector<std::wstring>& args){
        SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
        HANDLE a=nullptr,b=nullptr;handle child_in,child_out,child_err,thread;
        checked(CreatePipe(&a,&b,&sa,0),"stdin pipe");child_in.reset(a);input_.reset(b);
        checked(SetHandleInformation(input_.h,HANDLE_FLAG_INHERIT,0),"stdin inheritance");
        checked(CreatePipe(&a,&b,&sa,0),"stdout pipe");output_.reset(a);child_out.reset(b);
        checked(SetHandleInformation(output_.h,HANDLE_FLAG_INHERIT,0),"stdout inheritance");
        HANDLE err=GetStdHandle(STD_ERROR_HANDLE);
        checked(DuplicateHandle(GetCurrentProcess(),err,GetCurrentProcess(),&a,0,TRUE,DUPLICATE_SAME_ACCESS),"stderr inheritance");
        child_err.reset(a);
        job_.reset(CreateJobObjectW(nullptr,nullptr));checked(job_.h!=nullptr,"audio process job");
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        checked(SetInformationJobObject(job_.h,JobObjectExtendedLimitInformation,&limits,sizeof(limits)),"audio process job limits");
        STARTUPINFOEXW si{};si.StartupInfo.cb=sizeof(si);
        si.StartupInfo.dwFlags=STARTF_USESTDHANDLES;si.StartupInfo.hStdInput=child_in.h;si.StartupInfo.hStdOutput=child_out.h;si.StartupInfo.hStdError=child_err.h;
        SIZE_T attr_size=0;InitializeProcThreadAttributeList(nullptr,1,0,&attr_size);
        std::vector<unsigned char> attr(attr_size);si.lpAttributeList=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr.data());
        checked(InitializeProcThreadAttributeList(si.lpAttributeList,1,0,&attr_size),"audio process attribute list");
        struct attr_guard{LPPROC_THREAD_ATTRIBUTE_LIST p;~attr_guard(){DeleteProcThreadAttributeList(p);}} guard{si.lpAttributeList};
        HANDLE allowed[]={child_in.h,child_out.h,child_err.h};
        checked(UpdateProcThreadAttribute(si.lpAttributeList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,allowed,sizeof(allowed),nullptr,nullptr),"audio process inherited handles");
        std::wstring cmd;
        for(auto& arg:args){if(!cmd.empty())cmd+=L' ';cmd+=quote(arg);}
        PROCESS_INFORMATION pi{};
        checked(CreateProcessW(nullptr,cmd.data(),nullptr,nullptr,TRUE,EXTENDED_STARTUPINFO_PRESENT|CREATE_SUSPENDED|CREATE_NEW_PROCESS_GROUP,
                               nullptr,nullptr,&si.StartupInfo,&pi),"start resident Roots controller");
        process_.reset(pi.hProcess);thread.reset(pi.hThread);
        if(!AssignProcessToJobObject(job_.h,process_.h)){auto error=GetLastError();TerminateProcess(process_.h,1);SetLastError(error);checked(false,"assign audio process job");}
        checked(ResumeThread(thread.h)!=DWORD(-1),"resume resident Roots controller");
        child_in.reset();child_out.reset();child_err.reset();
        const auto start=std::chrono::steady_clock::now();
        // Startup timeout includes first-run cache preparation.
        for(;;){
            DWORD available=0;checked(PeekNamedPipe(output_.h,nullptr,0,nullptr,&available,nullptr),"controller readiness pipe");
            if(available>=4)break;
            if(WaitForSingleObject(process_.h,0)==WAIT_OBJECT_0)throw std::runtime_error("controller exited before readiness");
            if(std::chrono::steady_clock::now()-start>std::chrono::minutes(10))throw std::runtime_error("controller startup timeout");
            Sleep(20);
        }
        char magic[4];read(magic,4);
        if(std::memcmp(magic,"RQA1",4)!=0)throw std::runtime_error("invalid Roots audio channel magic");
        healthy_=true;
    }
    ~channel(){
        if(healthy_){try{write("Q",1);}catch(...){}}
        input_.reset();
        if(process_.h&&WaitForSingleObject(process_.h,60000)==WAIT_TIMEOUT)
            std::fprintf(stderr,"roots_audio_shutdown=timeout persistent_archive_may_have_pending_records=yes\n");
        job_.reset();
    }
    bool healthy()const{return healthy_.load();}
    int synthesize(const tts_request& req,const tts_sink& sink,std::string& err){
        const auto arrived=std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mutex_);
        const auto started=std::chrono::steady_clock::now();
        auto elapsed=[](auto begin){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();};
        if(!healthy_){err="resident audio engine unavailable";return -3;}
        // Unsupported sampling/voice controls are rejected, not ignored.
        if(req.input.empty()||req.input.size()>4096||req.input.find('\0')!=std::string::npos||
           req.lang.size()>64||req.lang.find('\0')!=std::string::npos||
           (!req.voice.empty()&&req.voice!="elusiaa")||!req.instructions.empty()||req.speed!=1.f||
           req.max_new_tokens!=-1||req.top_k!=-1||req.subtalker_top_k!=-1||
           !std::isnan(req.temperature)||!std::isnan(req.top_p)||!std::isnan(req.repetition_penalty)||
           !std::isnan(req.subtalker_temperature)||!std::isnan(req.subtalker_top_p)||
           req.seed < -1 || req.seed > std::numeric_limits<uint32_t>::max()){
            err="unsupported voice, instructions, speed, sampling controls, or request bounds";return -1;
        }
        try{
            write("S",1);uint32_t fields[]={uint32_t(req.input.size()),uint32_t(req.lang.size()),req.seed<0?42u:uint32_t(req.seed)};
            write(fields,sizeof(fields));unsigned char streaming=req.format=="pcm";write(&streaming,1);
            write(req.input.data(),req.input.size());if(!req.lang.empty())write(req.lang.data(),req.lang.size());
            bool cancelled=false;size_t total=0,chunks=0;double first_pcm=0.;
            for(;;){
                char kind=0;read(&kind,1);
                if(kind=='D'){
                    if(!total)throw std::runtime_error("empty audio reply");
                    std::fprintf(stderr,"roots_audio_host_request=yes format=%s samples=%zu chunks=%zu queue_ms=%.3f first_pcm_ms=%.3f elapsed_ms=%.3f cancelled=%s\n",
                        req.format.c_str(),total,chunks,std::chrono::duration<double,std::milli>(started-arrived).count(),first_pcm,elapsed(started),cancelled?"yes":"no");
                    return cancelled?-3:0;
                }
                if(kind=='I'&&!total){err="invalid input, language, or context length";return -1;}
                if(kind=='E')throw std::runtime_error("resident inference failed");
                if(kind!='P')throw std::runtime_error("invalid audio reply");
                uint32_t n=0;read(&n,4);
                if(!n||n>32*1920||total+n>32*1920)throw std::runtime_error("audio reply bounds");
                std::vector<float> pcm(n);read(pcm.data(),size_t(n)*4);total+=n;
                for(float x:pcm)if(!std::isfinite(x))throw std::runtime_error("nonfinite PCM");
                // If the client disconnects, drain the bounded current
                // utterance before accepting another; never desynchronize.
                if(!chunks)first_pcm=elapsed(started);
                ++chunks;
                if(!cancelled&&!sink(pcm.data(),int(n)))cancelled=true;
            }
        }catch(const std::exception&){healthy_=false;err="resident Roots audio channel failed; restart required";return -3;}
    }
};
}
int wmain(int argc,wchar_t** argv){
    try{
        const auto boot=std::chrono::steady_clock::now();
        std::wstring python=L"python",script=L"tests/qwen-native-session.py";
        std::string alias="roots-qwen";int port=8086;
        std::vector<std::wstring> backend;
        for(int i=1;i<argc;++i){
            std::wstring arg=argv[i];
            if(arg==L"--help"){
                std::puts("roots-rct-audio-server --python PYTHON --controller SCRIPT --port 8086 --alias roots-qwen [native session options]");
                return 0;
            }
            if(arg==L"--python"||arg==L"--controller"||arg==L"--port"||arg==L"--alias"){
                if(i+1==argc)throw std::invalid_argument("missing host option value");
                std::wstring value=argv[++i];
                if(arg==L"--python")python=value;else if(arg==L"--controller")script=value;
                else if(arg==L"--alias")alias=utf8(value);
                else{size_t used=0;port=std::stoi(value,&used);if(used!=value.size())throw std::invalid_argument("invalid port");}
            }else{
                if(arg==L"--serve"||arg==L"--interactive"||arg==L"--stream-test"||arg==L"--native-channel"||arg==L"--host")
                    throw std::invalid_argument("host uses its own native channel and loopback binding");
                backend.push_back(arg);
            }
        }
        if(port<1||port>65535||alias.empty()||alias.size()>128)throw std::invalid_argument("invalid host settings");
        std::vector<std::wstring> command{python,L"-u",std::filesystem::absolute(script).wstring(),L"--native-channel"};
        command.insert(command.end(),backend.begin(),backend.end());
        channel engine(command);
        tts_backend be;be.model_id=alias;be.voices={"elusiaa"};
        be.synthesize=[&](const tts_request& req,const tts_sink& sink,std::string& err){return engine.synthesize(req,sink,err);};
        // Use the actual Qwen handlers, but not its permissive browser CORS
        // policy. The local cloned voice must not be exposed cross-origin.
        httplib::Server svr;g_svr=&svr;
        svr.set_read_timeout(60);svr.set_write_timeout(120);svr.set_payload_max_length(16384);svr.set_tcp_nodelay(true);
        svr.set_pre_routing_handler([](const httplib::Request& req,httplib::Response& res){
            auto host=req.get_header_value("Host");
            auto at=host.find(':');host=host.substr(0,at);
            if(req.has_header("Origin")||(host!="localhost"&&host!="127.0.0.1")){
                tts_json_error(res,403,"invalid_request_error","local native clients only");return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });
        svr.Get("/health",[&](const httplib::Request& req,httplib::Response& res){
            if(engine.healthy())tts_handle_health(req,res);else tts_json_error(res,503,"server_error","audio engine unavailable");
        });
        svr.Get("/v1/models",[&](const httplib::Request& req,httplib::Response& res){tts_handle_models(be,req,res);});
        svr.Get("/v1/audio/voices",[&](const httplib::Request& req,httplib::Response& res){tts_handle_voices(be,req,res);});
        svr.Post("/v1/audio/speech",[&](const httplib::Request& req,httplib::Response& res){
            // The shared Qwen parser does not check model aliases. Enforce
            // the single loaded model here before invoking its handler.
            yyjson_doc* doc=yyjson_read(req.body.data(),req.body.size(),0);
            if(!doc){tts_json_error(res,400,"invalid_request_error","invalid JSON");return;}
            yyjson_val* root=yyjson_doc_get_root(doc);yyjson_val* model=yyjson_obj_get(root,"model");
            bool valid=yyjson_is_obj(root)&&(!model||(yyjson_is_str(model)&&std::string(yyjson_get_str(model),yyjson_get_len(model))==be.model_id));
            for(const char* field:{"input","voice","language","instructions","response_format"}){
                if(auto* v=yyjson_obj_get(root,field))valid=valid&&yyjson_is_str(v)&&std::strlen(yyjson_get_str(v))==yyjson_get_len(v);
            }
            if(auto* speed=yyjson_obj_get(root,"speed"))valid=valid&&yyjson_is_num(speed);
            yyjson_doc_free(doc);
            if(!valid){tts_json_error(res,400,"invalid_request_error","unknown model or invalid request");return;}
            tts_handle_speech(be,req,res);
        });
        signal(SIGINT,tts_on_signal);signal(SIGTERM,tts_on_signal);
        if(!svr.bind_to_port("127.0.0.1",port)){g_svr=nullptr;throw std::runtime_error("native audio HTTP bind failed");}
        std::fprintf(stderr,"roots_rct_audio_server_ready=yes host=127.0.0.1 port=%d http_core=qwentts.cpp backend=resident_roots_channel startup_ms=%.3f\n",port,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-boot).count());
        bool ok=svr.listen_after_bind();g_svr=nullptr;
        return ok?0:1;
    }catch(const std::exception& e){std::fprintf(stderr,"roots-rct-audio-server: %s\n",e.what());return 1;}
}

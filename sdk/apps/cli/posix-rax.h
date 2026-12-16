#pragma once
// POSIX transport for the existing resident native RAX wire protocol.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
namespace roots_posix {
namespace fs=std::filesystem;
using Args=std::vector<std::string>;
using Fields=std::map<std::string,std::string>;
inline std::string hex(std::string_view s){
    constexpr char d[]="0123456789abcdef";std::string out;out.reserve(s.size()*2);
    for(unsigned char c:s){out+=d[c>>4];out+=d[c&15];}return out;
}
inline std::string unhex(std::string_view s){
    if(s=="-")return {};if(s.size()%2)throw std::runtime_error("invalid native payload");
    auto digit=[](char c)->unsigned{if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("invalid native hex");};
    std::string out;out.reserve(s.size()/2);for(size_t i=0;i<s.size();i+=2)out+=char(digit(s[i])*16+digit(s[i+1]));return out;
}
inline std::string json(std::string_view s){
    std::string out="\"";for(unsigned char c:s){
        if(c=='"'||c=='\\'){out+='\\';out+=char(c);}
        else if(c<32){out+="\\u00";out+=hex(std::string_view(reinterpret_cast<const char*>(&c),1));}
        else out+=char(c);
    }return out+'"';
}
inline std::string history(const Args& turns){
    std::string out="[";for(size_t i=0;i<turns.size();++i){
        if(i)out+=',';out+="{\"role\":\"";out+=i%2?"assistant":"user";out+="\",\"content\":"+json(turns[i])+"}";
    }return out+"]";
}
inline Fields fields(const std::string& s){
    Fields f;std::istringstream in(s);std::string p;in>>p;
    while(in>>p){auto n=p.find('=');if(n!=p.npos)f.emplace(p.substr(0,n),p.substr(n+1));}return f;
}
inline std::string get(const Fields& f,const char* k){auto it=f.find(k);return it==f.end()?"":it->second;}
inline bool starts(std::string_view s,std::string_view p){return s.size()>=p.size()&&s.substr(0,p.size())==p;}
inline void print(Fields f){f.erase("content_hex");f.erase("tokens");for(auto& [k,v]:f)std::cout<<k<<'='<<v<<'\n';}
inline void set(const char* k,const std::string& v){if(setenv(k,v.c_str(),1))throw std::runtime_error("cannot set RAX environment");}
inline unsigned number(const std::string& s,unsigned lo,unsigned hi){
    if(s.empty()||s.find_first_not_of("0123456789")!=s.npos)throw std::invalid_argument("invalid numeric option");
    auto n=std::stoull(s);if(n<lo||n>hi)throw std::invalid_argument("numeric option out of range");return unsigned(n);
}
class Child {
    pid_t pid_=-1;FILE* input_=nullptr;FILE* output_=nullptr;
public:
    explicit Child(Args cmd){
        std::vector<char*> av;for(auto& a:cmd)av.push_back(a.data());av.push_back(nullptr);
        int in[2],out[2];if(pipe(in))throw std::runtime_error("RAX input pipe");
        if(pipe(out)){close(in[0]);close(in[1]);throw std::runtime_error("RAX output pipe");}
        pid_=fork();
        if(pid_==0){
            if(dup2(in[0],STDIN_FILENO)<0||dup2(out[1],STDOUT_FILENO)<0)_exit(126);
            close(in[0]);close(in[1]);close(out[0]);close(out[1]);
            execv(av[0],av.data());_exit(127);
        }
        close(in[0]);close(out[1]);
        if(pid_<0){close(in[1]);close(out[0]);throw std::runtime_error("RAX fork");}
        input_=fdopen(in[1],"w");output_=fdopen(out[0],"r");
        if(!input_||!output_){
            if(input_)fclose(input_);else close(in[1]);
            if(output_)fclose(output_);else close(out[0]);
            kill(pid_,SIGTERM);while(waitpid(pid_,nullptr,0)<0&&errno==EINTR){}
            throw std::runtime_error("RAX pipe stream");
        }
    }
    Child(const Child&)=delete;
    ~Child(){if(pid_>0){if(input_)fclose(input_);if(output_)fclose(output_);kill(pid_,SIGTERM);while(waitpid(pid_,nullptr,0)<0&&errno==EINTR){}}}
    void send(const std::string& s){if(fputs((s+"\n").c_str(),input_)<0||fflush(input_))throw std::runtime_error("RAX host input closed");}
    Fields receive(const std::string& prefix,bool verbose,bool stream=false){
        char* buf=nullptr;size_t cap=0;
        struct Cleanup{char*& p;~Cleanup(){free(p);}}cleanup{buf};
        for(;;){
            auto n=getline(&buf,&cap,output_);if(n<0)throw std::runtime_error("RAX host exited; inspect stderr");
            std::string line(buf,size_t(n));
            if(starts(line,prefix+" "))return fields(line);
            if(starts(line,"rax_api_error "))throw std::runtime_error("RAX request rejected: "+get(fields(line),"code"));
            if(stream&&starts(line,"rax_api_delta ")){
                auto s=unhex(get(fields(line),"content_hex"));
                for(unsigned char c:s)if(c>=32||c=='\n'||c=='\t')std::cout<<char(c);
                std::cout.flush();
            }else if(verbose)std::cerr<<line;
        }
    }
    int finish(){
        send("quit");fclose(input_);input_=nullptr;
        // Drain host diagnostics during persistent writer shutdown.
        char b[4096];while(fgets(b,sizeof(b),output_))std::cerr<<b;
        fclose(output_);output_=nullptr;int status=0;pid_t got;
        do{got=waitpid(pid_,&status,0);}while(got<0&&errno==EINTR);
        pid_=-1;return got<0||!WIFEXITED(status)?1:WEXITSTATUS(status);
    }
};
inline int run(fs::path host,const Args& a){
    std::string model,prompt="Write a short C++ hello world.",mode="chat",selection="gpu@auto+elastic+workers",attention;
    unsigned layers=30,context=0,threads=20,batch=24,tokens=0,benchmark=0;
    bool interactive=false,elastic=false,verbose=false,memo=false,prompt_set=false;
    for(size_t i=0;i<a.size();++i){
        auto k=a[i];auto eq=k.find('=');std::string assigned;if(eq!=k.npos){assigned=k.substr(eq+1);k.resize(eq);}
        auto val=[&]{if(eq!=std::string::npos)return assigned;if(++i>=a.size())throw std::invalid_argument("missing "+k);return a[i];};
        if(k=="--help"||k=="-h"){std::cout<<"roots run --model GGUF [--interactive|--prompt TEXT|--benchmark N] --elastic-kv --attention stock|recursive|mesh [--context N --tokens auto|N --gpu-layers N --threads N --threads-batch N --operation-memo-mib N --partial-memo-mib N --selection ROUTE --host EXE --prompt-mode chat|raw|formatted --verbose]\n";return 0;}
        if(k=="--model")model=val();else if(k=="--host")host=val();else if(k=="--prompt"){prompt=val();prompt_set=true;}
        else if(k=="--prompt-mode")mode=val();else if(k=="--selection")selection=val();
        else if(k=="--attention")attention=val();else if(k=="--gpu-layers")layers=number(val(),1,2147483647);
        else if(k=="--context")context=number(val(),128,131072);else if(k=="--threads")threads=number(val(),1,128);
        else if(k=="--threads-batch")batch=number(val(),1,128);else if(k=="--benchmark")benchmark=number(val(),1,20);
        else if(k=="--tokens"){auto v=val();tokens=v=="auto"||v=="-1"?0:number(v,0,131072);}
        else if(k=="--operation-memo-mib"){auto v=val();number(v,0,UINT32_MAX);set("ROOTS_RAX_OPERATION_MEMO_MIB",v);memo=true;}
        else if(k=="--partial-memo-mib"){auto v=val();number(v,0,UINT32_MAX);set("ROOTS_RAX_PARTIAL_MEMO_MIB",v);}
        else if(k=="--interactive")interactive=true;else if(k=="--elastic-kv")elastic=true;else if(k=="--verbose"||k=="-v")verbose=true;
        else throw std::invalid_argument("unsupported option "+k);
    }
    if(!fs::is_regular_file(host)||!fs::is_regular_file(model)||fs::path(model).extension()!=".gguf")throw std::invalid_argument("local host and GGUF required");
    if(interactive&&(prompt_set||benchmark))throw std::invalid_argument("interactive conflicts with prompt/benchmark");
    if(mode!="chat"&&mode!="raw"&&mode!="formatted")throw std::invalid_argument("prompt mode");
    if(!attention.empty()&&attention!="stock"&&attention!="recursive"&&attention!="mesh")throw std::invalid_argument("attention policy");
    if(!context)context=elastic?8192:2048;if(tokens>context)throw std::invalid_argument("token budget");
    if(elastic)set("ROOTS_RAX_KV_VMM","1");if(!attention.empty())set("ROOTS_RAX_ATTENTION",attention);
    const auto* budget=std::getenv("ROOTS_RAX_OPERATION_MEMO_MIB");
    const auto* archive=std::getenv("ROOTS_RAX_PERSIST_ARCHIVE");
    bool ready=false;for(auto suffix:{"+ready","+elastic","+elastic+workers","+workers+elastic","+compact"}){
        std::string_view end=suffix;
        if(selection.size()>=end.size()&&selection.compare(selection.size()-end.size(),end.size(),end)==0)ready=true;
    }
    if(!memo&&ready&&(!archive||!*archive)&&(!budget||!*budget||std::string_view(budget)=="0"))set("ROOTS_RAX_OPERATION_MEMO_MIB","256");
    set("ROOTS_RAX_SKIP_CHAT_PROBE",mode=="chat"?"":"1");std::signal(SIGPIPE,SIG_IGN);
    Child child({fs::absolute(host).string(),fs::absolute(model).string(),std::to_string(layers),std::to_string(context),std::to_string(threads),std::to_string(batch),selection});
    auto status=child.receive("rax_api_ready",verbose);
    if(get(status,"token_streaming")!="yes"||get(status,"context_capacity")!=std::to_string(context))throw std::runtime_error("incompatible native host");
    if(elastic&&get(status,"kv_owner")!="rax_vmm")throw std::runtime_error("elastic KV unavailable");
    if(!attention.empty()&&get(status,"rax_attention_policy")!=attention)throw std::runtime_error("attention route not active");
    if(interactive&&mode=="chat"&&(get(status,"chat_template_supported")!="yes"||get(status,"chat_history")!="yes"))throw std::runtime_error("chat history unavailable");
    if(!tokens&&get(status,"automatic_prediction_budget")!="yes")throw std::runtime_error("automatic token budget unavailable");
    if(get(status,"model_route")=="paged_routed"){const auto* m=std::getenv("ROOTS_RAX_OPERATION_MEMO_MIB");if(m&&*m&&std::string_view(m)!="0"&&(get(status,"operation_memo_qualified")!="yes"||get(status,"operation_memo_bytes")=="0"||get(status,"operation_memo_bytes").empty()))throw std::runtime_error("requested exact memo not qualified");}
    print(status);Args turns;Fields last;
    auto complete=[&](const std::string& text){
        auto next=turns;auto payload=text;auto op=mode=="raw"?"complete":mode;
        if(interactive&&mode=="chat"){next.push_back(text);payload=history(next);while(payload.size()>65536&&next.size()>1){next.erase(next.begin(),next.begin()+2);payload=history(next);}op="history";}
        if(payload.empty()||payload.size()>65536||payload.find('\0')!=payload.npos)throw std::invalid_argument("prompt extent");
        child.send("stream_"+op+" "+std::to_string(tokens)+" "+hex(payload));
        last=child.receive("rax_api_result",verbose,true);std::cout<<"\n";
        if(interactive&&mode=="chat"){next.push_back(unhex(get(last,"content_hex")));turns=std::move(next);}
        std::cout<<"ROOTS / "<<get(last,"tokens_per_second")<<" tok/s\n";if(verbose)print(last);
    };
    if(interactive){std::string line;while(std::cout<<"You > "<<std::flush,std::getline(std::cin,line)){
        if(line=="/quit"||line=="/exit")break;
        if(line=="/clear"){turns.clear();continue;}
        if(line=="/stats"){print(last);continue;}
        if(line=="/status"){child.send("status");print(child.receive("rax_api_status",verbose));continue;}
        if(line=="/help"){std::cout<<"/clear /stats /status /quit\n";continue;}
        if(!line.empty())complete(line);
    }}else{for(unsigned i=0;i<(benchmark?benchmark:1);++i)complete(prompt);}
    return child.finish();
}
}

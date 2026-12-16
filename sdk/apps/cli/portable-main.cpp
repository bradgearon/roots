// Small platform adapter: route to sibling native executables. No model
// arithmetic or allocator here. Windows CUDA retains the existing console.
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>
#include <cstdint>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif
#ifdef ROOTS_SDK_RETAINED_CUDA
#include "posix-rax.h"
#endif
namespace fs=std::filesystem;
using Args=std::vector<std::string>;
static fs::path module(){
#ifdef _WIN32
    std::wstring b(32768,L'\0');auto n=GetModuleFileNameW(nullptr,b.data(),DWORD(b.size()));
    if(!n||n>=b.size())throw std::runtime_error("cannot locate Roots executable");
    b.resize(n);return fs::path(b);
#elif defined(__APPLE__)
    uint32_t n=1;char small[1];_NSGetExecutablePath(small,&n);std::string b(n,'\0');
    if(_NSGetExecutablePath(b.data(),&n))throw std::runtime_error("cannot locate Roots executable");
    return fs::canonical(b.c_str());
#else
    return fs::read_symlink("/proc/self/exe");
#endif
}
#ifdef _WIN32
static std::wstring quote(const std::wstring& arg){
    std::wstring out=L"\"";size_t slash=0;
    for(auto c:arg){if(c==L'\\'){++slash;continue;}
        if(c==L'"'){out.append(2*slash+1,L'\\');out+=c;}
        else{out.append(slash,L'\\');out+=c;}slash=0;}
    out.append(2*slash,L'\\');return out+L'"';
}
#endif
static int launch(const fs::path& path,const Args& args,bool search=false){
    if(!search&&!fs::is_regular_file(path))throw std::runtime_error("missing installed component: "+path.string());
#ifdef _WIN32
    std::wstring cmd=quote(path.wstring());
    for(auto& a:args)cmd+=L" "+quote(fs::u8path(a).wstring());
    STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};
    if(!CreateProcessW(search?nullptr:path.c_str(),cmd.data(),nullptr,nullptr,TRUE,0,nullptr,nullptr,&si,&pi))
        throw std::runtime_error("cannot start installed component");
    CloseHandle(pi.hThread);WaitForSingleObject(pi.hProcess,INFINITE);
    DWORD code=1;GetExitCodeProcess(pi.hProcess,&code);CloseHandle(pi.hProcess);return int(code);
#else
    auto exe=path.string();Args all{exe};all.insert(all.end(),args.begin(),args.end());
    std::vector<char*> av;for(auto& a:all)av.push_back(a.data());av.push_back(nullptr);
    if(search)execvp(exe.c_str(),av.data());else execv(exe.c_str(),av.data());
    throw std::runtime_error("cannot start "+exe);
#endif
}
static fs::path sibling(const fs::path& bin,std::string name){
#ifdef _WIN32
    name+=".exe";
#endif
    return bin/name;
}
static bool flag(const Args& a,const std::string& key){
    for(auto& s:a)if(s==key||s.rfind(key+"=",0)==0)return true;
    return false;
}
static int run(Args a){
    const auto bin=module().parent_path();
    if(a.empty()||a[0]=="--help"||a[0]=="-h"){
        std::cout<<"Roots SDK backend: "<<ROOTS_SDK_BACKEND_NAME<<"\n"
                 <<"  roots runtime info\n  roots run --model MODEL.gguf --prompt TEXT [--context N --tokens N]\n";
#ifdef ROOTS_SDK_RETAINED_CUDA
        std::cout<<"  roots run --model MODEL.gguf --interactive --elastic-kv --attention stock|recursive|mesh\n"
                 <<"  roots serve --model MODEL.gguf [--port N] (Python transport)\n";
#elif defined(ROOTS_SDK_TENSOR_ONLY)
        std::cout<<"  Tensor runtime only; no model host installed.\n";
#else
        std::cout<<"  Stock GGUF raw one-shot generation; no resident RAX or elastic KV on this backend.\n";
#endif
        return 0;
    }
    if(a[0]=="runtime")return launch(sibling(bin,"roots-runtime-cli"),a);
#ifdef ROOTS_SDK_RETAINED_CUDA
    if(a[0]=="rax-host"){a.erase(a.begin());return launch(sibling(bin,"roots-rax-host"),a);}
    if(a[0]=="serve"){
        a.erase(a.begin());
        Args cmd{(bin.parent_path()/"share/roots/http/roots-serve.py").string(),"--installed-host",sibling(bin,"roots-rax-host").string()};
        cmd.insert(cmd.end(),a.begin(),a.end());return launch("python3",cmd,true);
    }
    if(a[0]=="run")return roots_posix::run(sibling(bin,"roots-rax-host"),Args(a.begin()+1,a.end()));
#elif !defined(ROOTS_SDK_TENSOR_ONLY)
    if(a[0]=="run"){
        if(flag(a,"--help")||flag(a,"-h"))return launch(sibling(bin,"roots-llama"),{"--help"});
        for(auto* key:{"--interactive","--elastic-kv","--attention","--operation-memo-mib","--partial-memo-mib","--selection","--benchmark","--prompt-mode","--host"})
            if(flag(a,key))throw std::invalid_argument(std::string(key)+" requires the resident CUDA model host");
        if(!flag(a,"--device")){a.push_back("--device");a.push_back(std::string(ROOTS_SDK_BACKEND_NAME)=="Vulkan"?"Vulkan0":"CPU");}
        return launch(sibling(bin,"roots-llama"),a);
    }
#endif
    throw std::invalid_argument("command unavailable in this SDK profile; see roots --help");
}
#ifdef _WIN32
int wmain(int argc,wchar_t** argv)try{
    Args a;for(int i=1;i<argc;++i)a.push_back(fs::path(argv[i]).u8string());return run(std::move(a));
#else
int main(int argc,char** argv)try{
    return run(Args(argv+1,argv+argc));
#endif
}catch(const std::exception& e){std::cerr<<"roots: "<<e.what()<<'\n';return 1;}

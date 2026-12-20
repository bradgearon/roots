// Native Linux entry point. Keep the same parser, streaming and wire
// protocol as roots.exe; only OS process/file/terminal handling differs.
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <codecvt>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
std::wstring utf8_to_wide(std::string_view s){
    std::wstring_convert<std::codecvt_utf8<wchar_t>> c;
    return c.from_bytes(s.data(),s.data()+s.size());
}
std::string wide_to_utf8(std::wstring_view s){
    if(s.empty())return {};
    std::wstring_convert<std::codecvt_utf8<wchar_t>> c;
    return c.to_bytes(s.data(),s.data()+s.size());
}
fs::path path_from_wide(std::wstring_view s){return fs::u8path(wide_to_utf8(s));}
std::wstring path_wide(const fs::path& p){return utf8_to_wide(p.string());}
fs::path module_path(){return fs::read_symlink("/proc/self/exe");}
fs::path temporary_file(){
    auto name=(fs::temp_directory_path()/"roots-rax-XXXXXX").string();
    const auto fd=::mkstemp(name.data());
    if(fd<0)throw std::system_error(errno,std::generic_category(),"create diagnostic file");
    ::close(fd);return fs::path(name);
}
#include "roots-native-run.h"

int unified(int argc,char** argv){
    if(argc<2||std::string_view(argv[1])=="--help"||std::string_view(argv[1])=="-h"){
        std::cout<<"roots run --model MODEL.gguf|MODEL.rootsmap [options]\n"
                 <<"roots rax-host [native host arguments]\n"
                 <<"roots --self-test-native-run\n";
        native_run::help();return 0;
    }
    const std::string_view action=argv[1];
    if(action=="rax-host"){
        auto host=module_path().parent_path()/"roots-rax-host";
        auto name=host.string();
        std::vector<char*> args{name.data()};
        for(int i=2;i<argc;++i)args.push_back(argv[i]);
        args.push_back(nullptr);
        ::execv(host.c_str(),args.data());
        throw std::system_error(errno,std::generic_category(),"launch roots-rax-host");
    }
    std::vector<std::wstring> wide;
    for(int i=0;i<argc;++i)wide.push_back(utf8_to_wide(argv[i]));
    std::vector<wchar_t*> args;for(auto& a:wide)args.push_back(a.data());args.push_back(nullptr);
    if(action=="--native-run-fixture")return native_run::fixture(argc,args.data());
    if(action=="--self-test-native-run")return native_run::self_test();
    if(action=="run")return native_run::run(argc,args.data(),module_path().parent_path(),{});
    throw std::runtime_error("unsupported Linux command: "+std::string(action));
}
}
int main(int argc,char** argv)try{
    // Turn a broken child input pipe into a normal write error.
    ::signal(SIGPIPE,SIG_IGN);
    return unified(argc,argv);
}catch(const std::exception& e){std::cerr<<"roots: "<<e.what()<<'\n';return 1;}

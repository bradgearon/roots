#include "fixture-source.h"
#include <array>
#include <chrono>
#include <iostream>
#include <string_view>
using roots::rax2::fixture::Source;
static void need(bool b,const char* why){if(!b)throw std::runtime_error(why);}
int main()try{
    auto dir=std::filesystem::temp_directory_path()/("rax-source-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    need(std::filesystem::create_directory(dir),"temporary directory");
    struct cleanup{std::filesystem::path p;~cleanup(){std::error_code ec;std::filesystem::remove_all(p,ec);}} guard{dir};
    auto path=dir/"source.bin";
    {std::ofstream out(path,std::ios::binary);out<<"0123456789";need(bool(out),"write fixture");}
    bool mismatch=false;
    try{Source bad(path,11);}catch(const std::exception& e){
        mismatch=std::string_view(e.what()).find("RFX/model size mismatch: expected_bytes=11 actual_bytes=10")!=std::string_view::npos;
    }
    need(mismatch,"initial size mismatch diagnostic");
    {
        Source good(path,10);std::array<char,4> buf{};
        good.read(3,buf.data(),buf.size());need(std::string_view(buf.data(),4)=="3456","range bytes");
        good.read(0,buf.data(),buf.size());need(std::string_view(buf.data(),4)=="0123","persistent seek");
        bool bounds=false;try{good.read(8,buf.data(),4);}catch(const std::out_of_range&){bounds=true;}
        need(bounds,"invalid range");
        good.check();
#ifdef _WIN32
        HANDLE writer=CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                                  nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(writer!=INVALID_HANDLE_VALUE){CloseHandle(writer);throw std::runtime_error("writer admitted during fixture");}
        need(GetLastError()==ERROR_SHARING_VIOLATION,"writer sharing diagnostic");
#else
        {std::ofstream out(path,std::ios::binary|std::ios::app);out<<"x";}
        bool changed=false;try{good.check();}catch(const std::exception& e){
            changed=std::string_view(e.what()).find("size changed during fixture")!=std::string_view::npos;
        }
        need(changed,"changed size diagnostic");
#endif
    }
    std::cout<<"rax_fixture_source_validated=yes range_bounds=yes size_diagnostic=yes persistent_handle=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"rax-fixture-source-check: "<<e.what()<<'\n';return 1;}

#pragma once
// Explicit, cooperative single-reader frame export. Names are supplied by
// the producer, never enumerated from unrelated processes or GPU addresses.
#include "gpu-video-layout.h"
#include <windows.h>
#include <fstream>
#include <sstream>
#include <string>
#include <iomanip>
#include <array>
#include <utility>
namespace roots::memory::gl_preview {
struct shared_descriptor {
    std::string name,uuid;
    frame_layout frame;
    uint64_t memory_bytes=0;
    bool dedicated=true;
};
inline std::wstring object_name(const std::string& name,const wchar_t* suffix){
    if(name.empty()||name.size()>64||name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)
        throw std::invalid_argument("share name must be 1..64 ASCII alphanumeric, underscore or hyphen");
    return L"Local\\RootsVideo-"+std::wstring(name.begin(),name.end())+suffix;
}
inline std::string uuid_hex(const void* p){
    const auto* b=static_cast<const unsigned char*>(p);std::ostringstream out;
    for(unsigned i=0;i<16;++i)out<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b[i]);
    return out.str();
}
inline void validate_share(const shared_descriptor& d){
    (void)object_name(d.name,L"");
    if(d.uuid.size()!=32||d.uuid.find_first_not_of("0123456789abcdef")!=std::string::npos)
        throw std::invalid_argument("invalid device UUID");
    validate(d.frame);
    if(d.memory_bytes<d.frame.allocation_bytes||d.memory_bytes>256ull*1024*1024)throw std::invalid_argument("invalid exported memory extent");
    if(!d.dedicated)throw std::invalid_argument("only dedicated external buffers supported");
}
inline shared_descriptor parse_share(std::istream& in){
    shared_descriptor d;std::string magic,fmt,extra;unsigned dedicated=0;
    auto& f=d.frame;
    if(!(in>>magic>>d.name>>d.uuid>>fmt>>f.width>>f.height>>f.allocation_bytes
          >>f.first.offset>>f.first.pitch>>f.second.offset>>f.second.pitch>>d.memory_bytes>>dedicated)||magic!="RGV1"||(in>>extra)||dedicated!=1)
        throw std::invalid_argument("invalid RGV1 manifest");
    if(fmt=="RGBA")f.format=layout::rgba;
    else if(fmt=="BGRA")f.format=layout::bgra;
    else if(fmt=="NV12")f.format=layout::nv12;
    else throw std::invalid_argument("unsupported shared frame format");
    validate_share(d);return d;
}
inline shared_descriptor read_share(const char* path){
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    const auto size=in.tellg();
    if(size<=0||size>4096)throw std::runtime_error("shared frame manifest unavailable or oversized");
    in.seekg(0);return parse_share(in);
}
inline void write_share(std::ostream& out,const shared_descriptor& d){
    validate_share(d);const auto& f=d.frame;
    out<<"RGV1 "<<d.name<<' '<<d.uuid<<' '<<format_name(f.format)<<' '<<f.width<<' '<<f.height<<' '
       <<f.allocation_bytes<<' '<<f.first.offset<<' '<<f.first.pitch<<' '<<f.second.offset<<' '<<f.second.pitch<<' '<<d.memory_bytes<<" 1\n";
    if(!out)throw std::runtime_error("write frame manifest failed");
}
struct win_handle {
    HANDLE value=nullptr;
    win_handle()=default;
    explicit win_handle(HANDLE h):value(h){
        if(!h||h==INVALID_HANDLE_VALUE){value=nullptr;throw std::runtime_error("shared Win32 handle: "+std::to_string(GetLastError()));}
    }
    win_handle(win_handle&& o)noexcept:value(std::exchange(o.value,nullptr)){}
    win_handle& operator=(win_handle&& o)noexcept{if(this!=&o){if(value)CloseHandle(value);value=std::exchange(o.value,nullptr);}return *this;}
    win_handle(const win_handle&)=delete;
    ~win_handle(){if(value)CloseHandle(value);}
};
inline win_handle new_event(const std::string& name,const wchar_t* suffix,bool manual=false){
    auto h=CreateEventW(nullptr,manual,FALSE,object_name(name,suffix).c_str());auto error=GetLastError();
    win_handle out(h);if(error==ERROR_ALREADY_EXISTS)throw std::runtime_error("share name already in use");return out;
}
inline void set_event(HANDLE h){if(!SetEvent(h))throw std::runtime_error("shared event signal failed");}
}

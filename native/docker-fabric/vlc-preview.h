#pragma once
// Explicit VLC 3.x playback sources. No packet interception, process injection,
// automatic URL discovery, or access to other applications' private memory.
#include <windows.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace roots::memory::vlc_preview {
struct instance;
struct media;
struct player;
inline std::filesystem::path default_directory(){
    wchar_t p[32768]{};
    auto n=GetEnvironmentVariableW(L"ProgramFiles",p,32768);
    if(!n||n>=32768)throw std::runtime_error("ProgramFiles not available; specify --vlc-dir");
    return std::filesystem::path(p)/L"VideoLAN"/L"VLC";
}
inline std::string utf8_path(const std::filesystem::path& p){
    const auto s=p.u8string();
    return std::string(reinterpret_cast<const char*>(s.data()),s.size());
}
inline bool stream_location(std::string_view s){
    for(auto prefix:{"http://","https://","rtsp://","rtsps://","udp://","rtp://"})
        if(s.substr(0,std::string_view(prefix).size())==prefix)return true;
    return false;
}
class vlc_library {
    HMODULE handle_=nullptr;
public:
    explicit vlc_library(const std::filesystem::path& dir){
        const auto path=std::filesystem::absolute(dir)/L"libvlc.dll";
        handle_=LoadLibraryExW(path.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if(!handle_)throw std::runtime_error("Cannot load 64-bit VLC 3.x libvlc.dll; install VLC or specify --vlc-dir (Win32 error "+std::to_string(GetLastError())+")");
    }
    ~vlc_library(){if(handle_)FreeLibrary(handle_);}
    vlc_library(const vlc_library&)=delete;
    template<class F> F resolve(const char* name){
        auto p=GetProcAddress(handle_,name);
        if(!p)throw std::runtime_error(std::string("VLC export missing: ")+name);
        return reinterpret_cast<F>(p);
    }
};
class source {
    vlc_library lib_;
    instance* context_=nullptr;
    player* player_=nullptr;
#define ROOTS_VLC_FN(ret,field,args,symbol) using field##_t=ret(__cdecl*) args; field##_t field=lib_.resolve<field##_t>(symbol)
    ROOTS_VLC_FN(const char*,version_,(),"libvlc_get_version");
    ROOTS_VLC_FN(instance*,create_,(int,const char* const*),"libvlc_new");
    ROOTS_VLC_FN(void,release_,(instance*),"libvlc_release");
    ROOTS_VLC_FN(media*,path_,(instance*,const char*),"libvlc_media_new_path");
    ROOTS_VLC_FN(media*,location_,(instance*,const char*),"libvlc_media_new_location");
    ROOTS_VLC_FN(void,release_media_,(media*),"libvlc_media_release");
    ROOTS_VLC_FN(player*,new_player_,(instance*),"libvlc_media_player_new");
    ROOTS_VLC_FN(void,release_player_,(player*),"libvlc_media_player_release");
    ROOTS_VLC_FN(void,set_media_,(player*,media*),"libvlc_media_player_set_media");
    ROOTS_VLC_FN(void,hwnd_,(player*,void*),"libvlc_media_player_set_hwnd");
    ROOTS_VLC_FN(void,key_input_,(player*,unsigned),"libvlc_video_set_key_input");
    ROOTS_VLC_FN(void,mouse_input_,(player*,unsigned),"libvlc_video_set_mouse_input");
    ROOTS_VLC_FN(int,play_,(player*),"libvlc_media_player_play");
    ROOTS_VLC_FN(void,stop_,(player*),"libvlc_media_player_stop");
    ROOTS_VLC_FN(void,pause_,(player*,int),"libvlc_media_player_set_pause");
    ROOTS_VLC_FN(int,state_,(player*),"libvlc_media_player_get_state");
#undef ROOTS_VLC_FN
public:
    explicit source(const std::filesystem::path& directory,HWND output):lib_(directory){
        const auto* version=version_();
        if(!version||std::string_view(version).substr(0,2)!="3.")throw std::runtime_error("This preview requires the VLC 3.x ABI");
        const char* args[]={"--no-audio","--no-video-title-show","--no-osd","--no-interact"};
        context_=create_(4,args);
        if(!context_)throw std::runtime_error("libvlc_new failed");
        player_=new_player_(context_);
        if(!player_){release_(context_);context_=nullptr;throw std::runtime_error("VLC player creation failed");}
        hwnd_(player_,output);
        key_input_(player_,0);mouse_input_(player_,0);
    }
    ~source(){if(player_){stop_(player_);release_player_(player_);}if(context_)release_(context_);}
    source(const source&)=delete;
    void tune(const std::string& input){
        stop_(player_);
        media* m=nullptr;
        if(stream_location(input))m=location_(context_,input.c_str());
        else{
            const auto p=std::filesystem::absolute(std::filesystem::path(input));
            if(!std::filesystem::is_regular_file(p))throw std::runtime_error("Selected local media file not found");
            const auto utf8=utf8_path(p);m=path_(context_,utf8.c_str());
        }
        if(!m)throw std::runtime_error("VLC media open failed");
        set_media_(player_,m);release_media_(m);
        if(play_(player_)!=0)throw std::runtime_error("VLC could not start selected source");
    }
    void pause(bool value){pause_(player_,value?1:0);}
    const char* state()const{
        switch(state_(player_)){
        case 0:return "idle";case 1:return "opening";case 2:return "buffering";
        case 3:return "playing";case 4:return "paused";case 5:return "stopped";
        case 6:return "ended";case 7:return "decoder/source error";default:return "unknown";
        }
    }
};
}

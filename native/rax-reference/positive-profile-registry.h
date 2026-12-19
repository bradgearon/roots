#pragma once
// Local positive profile evidence is a performance hint, never numerical
// authorization. The full identity is checked even on a filename collision.
#include "fixed-admission.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace roots::rax2::profile_registry {
struct Evidence {
    fixed_admission::Profile profile;
    double stock_ms,native_ms;
};
inline std::filesystem::path root(){
    const auto* local=std::getenv("LOCALAPPDATA");
    const auto* xdg=std::getenv("XDG_CACHE_HOME");
    const auto* home=std::getenv("HOME");
    if(local&&*local)return std::filesystem::u8path(local)/"Roots"/"rax-qualified-profiles-v1";
    if(xdg&&*xdg)return std::filesystem::u8path(xdg)/"roots"/"rax-qualified-profiles-v1";
    if(home&&*home)return std::filesystem::u8path(home)/".cache"/"roots"/"rax-qualified-profiles-v1";
    return {};
}
inline std::filesystem::path entry(const std::filesystem::path& dir,const std::string& key){
    return dir/std::to_string(std::hash<std::string>{}(key));
}
inline std::optional<Evidence> load(const std::filesystem::path& dir,const std::string& key) noexcept{
    if(dir.empty()||key.empty()||key.size()>65536)return {};
    try{
        const auto p=entry(dir,key);
        if(!std::filesystem::is_regular_file(p)||std::filesystem::file_size(p)>key.size()+256)return {};
        const auto age=std::filesystem::file_time_type::clock::now()-std::filesystem::last_write_time(p);
        if(age<decltype(age)::zero()||age>std::chrono::hours(24*30))return {};
        std::ifstream in(p,std::ios::binary);
        std::string line,profile,extra;
        if(!std::getline(in,line)||line.size()>256)return {};
        std::istringstream header(line);header.imbue(std::locale::classic());
        double stock=0,native=0;
        if(!(header>>profile>>stock>>native)||(header>>extra))return {};
        const auto parsed=fixed_admission::parse(profile);
        if(!parsed||!std::isfinite(stock)||!std::isfinite(native)||stock<=0||native<=0)return {};
        std::string saved(key.size(),'\0');
        if(!in.read(saved.data(),std::streamsize(saved.size()))||saved!=key||in.peek()!=std::char_traits<char>::eof())return {};
        return Evidence{*parsed,stock,native};
    }catch(...){return {};}
}
inline bool save(const std::filesystem::path& dir,const std::string& key,Evidence e) noexcept{
    if(dir.empty()||key.empty()||key.size()>65536||!fixed_admission::parse(fixed_admission::name(e.profile))||
        !std::isfinite(e.stock_ms)||!std::isfinite(e.native_ms)||e.stock_ms<=0||e.native_ms<=0)return false;
    try{
        std::filesystem::create_directories(dir);
        // Incomplete/concurrent writes can only lose a hint: load verifies
        // the complete identity and all evidence before accepting it.
        std::ofstream out(entry(dir,key),std::ios::binary|std::ios::trunc);
        out.imbue(std::locale::classic());
        out<<fixed_admission::name(e.profile)<<' '<<std::setprecision(17)<<e.stock_ms<<' '<<e.native_ms<<'\n';
        out.write(key.data(),std::streamsize(key.size()));out.close();
        return bool(out);
    }catch(...){return false;}
}
}

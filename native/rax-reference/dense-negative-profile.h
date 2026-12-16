#pragma once
// Persist only a rejected optimization decision, never numerical approval.
// A stale or tampered entry can at most choose stock arithmetic for 24 hours.
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
namespace roots::rax2::dense_profile {
inline std::filesystem::path entry(const std::string& key){
    const auto* local=std::getenv("LOCALAPPDATA");
    auto root=local&&*local?std::filesystem::u8path(local):std::filesystem::temp_directory_path();
    return root/"Roots"/"rax-rejected-v1"/std::to_string(std::hash<std::string>{}(key));
}
inline bool rejected(const std::string& key)noexcept{
    if(key.empty())return false;
    try{
        const auto p=entry(key);
        if(!std::filesystem::is_regular_file(p)||std::filesystem::file_size(p)!=key.size())return false;
        const auto age=std::filesystem::file_time_type::clock::now()-std::filesystem::last_write_time(p);
        if(age<decltype(age)::zero()||age>std::chrono::hours(24))return false;
        std::ifstream in(p,std::ios::binary);
        std::string saved(key.size(),'\0');
        return bool(in.read(saved.data(),std::streamsize(saved.size())))&&saved==key;
    }catch(...){return false;}
}
inline void remember(const std::string& key)noexcept{
    if(key.empty())return;
    try{
        const auto p=entry(key);
        std::filesystem::create_directories(p.parent_path());
        std::ofstream out(p,std::ios::binary|std::ios::trunc);
        out.write(key.data(),std::streamsize(key.size()));
    }catch(...){}
}
}

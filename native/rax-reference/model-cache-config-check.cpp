#include "model-cache-config.h"
#include <chrono>
#include <iostream>
using namespace roots::rax2::model_cache_config;
static void need(bool ok){if(!ok)throw std::runtime_error("model cache config regression");}
int main()try{
    const auto dir=fs::temp_directory_path()/("roots-model-cache-config-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup{fs::path dir;~Cleanup(){std::error_code ec;fs::remove_all(dir,ec);}}cleanup{dir};
    fs::create_directories(dir);
    const auto gguf=dir/"Laguna.gguf",map=dir/"Laguna.gguf.rootsmap";
    need(sidecar(gguf)!=sidecar(map)&&!read(gguf)&&!read(map));
    {std::ofstream f(sidecar(gguf));f<<"version=1\nsource_kind=gguf\ncache_dir=cache gguf\n";}
    {std::ofstream f(sidecar(map));f<<"version=1\r\nsource_kind=rootsmap\r\ncache_dir=cache map\r\n";}
    need(read(gguf)==utf8(dir/"cache gguf")&&read(map)==utf8(dir/"cache map"));
    {std::ofstream f(sidecar(map));f<<"source_kind=gguf\ncache_dir=cache gguf\n";}
    bool rejected=false;try{(void)read(map);}catch(const std::runtime_error&){rejected=true;}need(rejected);
    {std::ofstream f(sidecar(map));f<<"cache_dir=0\n";}
    need(read(map)=="0");
#ifdef _WIN32
    need(!write_default(gguf,dir/"other")&&read(gguf)==utf8(dir/"cache gguf"));
    fs::remove(sidecar(map));
    need(write_default(map,dir/"cache map")&&read(map)==utf8(dir/"cache map"));
#endif
    std::cout<<"rax_model_cache_config=yes separate_sources=yes relative_paths=yes explicit_disable=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

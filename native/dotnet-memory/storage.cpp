#include "roots/file_provider.hpp"
#include <limits>
using namespace roots::memory;
#define API extern "C" __declspec(dllexport)
namespace {
thread_local char error_text[512]{};
template<class F> int guard(F&& f) noexcept {
    try{f();error_text[0]=0;return 0;}
    catch(const std::exception& e){std::strncpy(error_text,e.what(),sizeof(error_text)-1);error_text[sizeof(error_text)-1]=0;return -1;}
    catch(...){std::strcpy(error_text,"unknown storage error");return -1;}
}
}
API const char* rs_error() noexcept{return error_text;}
API int rs_open(const wchar_t* directory,uint64_t budget,mesh** out) noexcept {
    return guard([&]{
        *out=nullptr;
        if(!directory||!*directory||!budget)throw std::invalid_argument("storage configuration");
        auto m=std::make_unique<mesh>();policy p;
        m->add_device("storage",std::make_shared<mapped_file_provider>(std::filesystem::path(directory),p),budget);
        *out=m.release();
    });
}
API void rs_close(mesh* m) noexcept{delete m;}
API int rs_alloc(mesh* m,uint64_t n,uint64_t* id) noexcept{return guard([&]{*id=m->allocate("storage",n).id;});}
API int rs_write(mesh* m,uint64_t id,uint64_t offset,const void* p,size_t n) noexcept{return guard([&]{m->upload({id},offset,p,n);});}
API int rs_read(mesh* m,uint64_t id,uint64_t offset,void* p,size_t n) noexcept{return guard([&]{m->download({id},offset,p,n);});}
API int rs_free(mesh* m,uint64_t id) noexcept{return guard([&]{m->release({id});});}

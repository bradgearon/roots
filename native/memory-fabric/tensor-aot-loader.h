#pragma once
#include "tensor-source-id.h"
#include "native-cuda-provider.h"
#include <filesystem>
#include <fstream>
#include <cstdlib>
namespace roots::memory::compute::tensor {
// Owner-selected LOCAL build artifacts only; do not point this at an
// untrusted or writable-by-peers directory. CUBINs execute native GPU code.
enum class module_load_policy { hybrid, aot_only, jit_only };
class tensor_module_loader {
    const module_load_policy policy_;
    std::filesystem::path directory_;
    static std::vector<unsigned char> read(const std::filesystem::path& path,uint64_t limit){
        std::error_code error;auto size=std::filesystem::file_size(path,error);
        if(error||!size||size>limit)return {};
        std::ifstream in(path,std::ios::binary);if(!in)return {};
        std::vector<unsigned char> data(static_cast<size_t>(size));
        if(!in.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(data.size())))return {};
        if(in.peek()!=std::char_traits<char>::eof())return {};
        return data;
    }
public:
    size_t aot_loads=0,ptx_loads=0,aot_misses=0;
    explicit tensor_module_loader(module_load_policy policy=module_load_policy::hybrid):policy_(policy){
        if(policy!=module_load_policy::hybrid&&policy!=module_load_policy::aot_only&&policy!=module_load_policy::jit_only)
            throw std::invalid_argument("tensor module loading policy");
        if(policy_!=module_load_policy::jit_only)
            if(auto* p=std::getenv("ROOTS_TENSOR_AOT_DIR");p&&*p)directory_=std::filesystem::u8path(p);
    }
    module_load_policy policy()const noexcept{return policy_;}
    bool available(std::string_view source)const{
        if(directory_.empty())return false;
        CUdevice dev;int major=0,minor=0;
        native_cuda_check(cuCtxGetDevice(&dev),"AOT device");
        native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"AOT major");
        native_cuda_check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev),"AOT minor");
        auto id=tensor_source_id(source);std::error_code error;
        return std::filesystem::is_regular_file(directory_/(id+"-sm_"+std::to_string(major*10+minor)+".cubin"),error);
    }
    void load(CUmodule* module,std::string_view source){
        if(!directory_.empty()){
            CUdevice dev;int major=0,minor=0;
            native_cuda_check(cuCtxGetDevice(&dev),"AOT device");
            native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"AOT major");
            native_cuda_check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev),"AOT minor");
            auto id=tensor_source_id(source);
            auto text=read(directory_/(id+".ptx"),4u<<20);
            if(text.size()==source.size()&&std::memcmp(text.data(),source.data(),source.size())==0){
                auto image=read(directory_/(id+"-sm_"+std::to_string(major*10+minor)+".cubin"),32u<<20);
                if(image.size()>=4&&std::memcmp(image.data(),"\x7f""ELF",4)==0){
                    // An exact-source, exact-architecture image should load.
                    // Report corrupt/incompatible images rather than silently
                    // treating a failed trusted artifact as successful AOT.
                    native_cuda_check(cuModuleLoadData(module,image.data()),"load tensor AOT CUBIN");
                    ++aot_loads;return;
                }
            }
            ++aot_misses;
        }
        if(policy_==module_load_policy::aot_only)
            throw std::runtime_error("strict tensor AOT: missing exact-source architecture CUBIN");
        std::string ptx(source);
        native_cuda_check(cuModuleLoadData(module,ptx.c_str()),"load tensor PTX");
        ++ptx_loads;
    }
};
}

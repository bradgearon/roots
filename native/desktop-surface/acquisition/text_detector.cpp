// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "text_detector.h"
#include <iostream>
#ifdef ROOTS_SURFACE_DETECTOR
#include <windows.h>
#include <array>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#endif
namespace roots::surface {
struct TextDetector::Impl {
#ifdef ROOTS_SURFACE_DETECTOR
    HMODULE module{};
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::filesystem::path model;
    std::string input,output;
    bool gpu=false;
    using AppendDml=OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*,int);
    AppendDml appendDml{};
    ~Impl(){session.reset();env.reset();if(module)FreeLibrary(module);}
    static std::filesystem::path executableDirectory(){
        std::wstring path(32768,L'\0');DWORD n=GetModuleFileNameW(nullptr,path.data(),DWORD(path.size()));
        if(!n||n>=path.size())return {};path.resize(n);return std::filesystem::path(path).parent_path();
    }
    void openSession(bool directml){
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetIntraOpNumThreads(2);
        if(directml){
            options.DisableMemPattern();options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            Ort::ThrowOnError(appendDml(options,0));
        }
        auto next=std::make_unique<Ort::Session>(*env,model.c_str(),options);
        Ort::AllocatorWithDefaultOptions allocator;
        if(next->GetInputCount()!=1||next->GetOutputCount()<1)throw std::runtime_error("Unexpected model interface");
        input=next->GetInputNameAllocated(0,allocator).get();
        output=next->GetOutputNameAllocated(0,allocator).get();
        auto shape=next->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if(shape.size()!=4||(shape[1]!=3&&shape[1]!=-1))throw std::runtime_error("Unexpected detector input shape");
        gpu=directml;session=std::move(next);
        std::cerr<<"Surface: detector PP-OCRv6 medium "<<(gpu?"DirectML":"CPU")<<" ready\n";
    }
    Impl(){
        try{
            std::wstring local(32768,L'\0');
            DWORD n=GetEnvironmentVariableW(L"LOCALAPPDATA",local.data(),DWORD(local.size()));
            if(!n||n>=local.size())return;local.resize(n);
            model=std::filesystem::path(local)/L"Roots"/L"models"/L"PP-OCRv6_medium_det_onnx"/L"inference.onnx";
            if(!std::filesystem::is_regular_file(model)){std::cerr<<"Surface: detector model not installed; full OCR fallback\n";return;}
            auto dir=executableDirectory();if(dir.empty())return;
            module=LoadLibraryExW((dir/L"onnxruntime.dll").c_str(),nullptr,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if(!module){std::cerr<<"Surface: detector runtime unavailable; full OCR fallback\n";return;}
            using GetBase=const OrtApiBase*(ORT_API_CALL*)();
            auto getBase=reinterpret_cast<GetBase>(GetProcAddress(module,"OrtGetApiBase"));
            if(!getBase)throw std::runtime_error("Missing ORT API");
            auto api=getBase()->GetApi(ORT_API_VERSION);if(!api)throw std::runtime_error("Unsupported ORT API");
            Ort::InitApi(api);
            env=std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING,"RootsSurfaceDetector");
            appendDml=reinterpret_cast<AppendDml>(GetProcAddress(module,"OrtSessionOptionsAppendExecutionProvider_DML"));
            if(appendDml){try{openSession(true);}catch(...){session.reset();}}
            if(!session)openSession(false);
        }catch(...){session.reset();std::cerr<<"Surface: detector initialization failed; full OCR fallback\n";}
    }
    bool run(DetectorImage const& image,std::vector<DetectedRegion>& regions){
        if(!session||image.width<=0||image.height<=0||image.sourceWidth<=0||image.sourceHeight<=0)return false;
        const size_t pixels=size_t(image.width)*image.height;
        if(image.bgr.size()!=pixels*3||pixels>4194304)return false;
        // Official inference.yml: BGR, ImageNet mean/std, scale 1/255, NCHW.
        constexpr float mean[]={.485f,.456f,.406f},sd[]={.229f,.224f,.225f};
        std::vector<float> tensor(pixels*3);
        for(size_t i=0;i<pixels;++i)for(size_t ch=0;ch<3;++ch)
            tensor[ch*pixels+i]=(image.bgr[i*3+ch]/255.f-mean[ch])/sd[ch];
        std::array<int64_t,4> shape{1,3,image.height,image.width};
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto value=Ort::Value::CreateTensor<float>(memory,tensor.data(),tensor.size(),shape.data(),shape.size());
        const char* in=input.c_str();const char* out=output.c_str();
        auto result=session->Run(Ort::RunOptions{nullptr},&in,&value,1,&out,1);
        if(result.size()!=1||!result[0].IsTensor())return false;
        auto info=result[0].GetTensorTypeAndShapeInfo();auto dims=info.GetShape();
        if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||dims.size()!=4||dims[0]!=1||dims[1]<1||
           dims[2]<1||dims[3]<1||dims[2]>8192||dims[3]>8192||dims[2]*dims[3]>16777216)return false;
        regions=decodeTextMap(result[0].GetTensorData<float>(),int(dims[3]),int(dims[2]),image.sourceWidth,image.sourceHeight);
        return true;
    }
    bool detect(DetectorImage const& image,std::vector<DetectedRegion>& regions){
        auto started=std::chrono::steady_clock::now();
        try{
            if(!run(image,regions))return false;
        }catch(...){
            if(!gpu){session.reset();return false;}
            try{session.reset();openSession(false);if(!run(image,regions))return false;}
            catch(...){session.reset();return false;}
        }
        auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-started).count();
        std::cerr<<"Surface: detector "<<regions.size()<<" regions; "<<ms<<" ms; "<<(gpu?"DirectML":"CPU")<<"\n";
        return true;
    }
#else
    bool detect(DetectorImage const&,std::vector<DetectedRegion>&){return false;}
#endif
};
TextDetector::TextDetector():impl(std::make_unique<Impl>()){}
TextDetector::~TextDetector()=default;
bool TextDetector::available()const noexcept {
#ifdef ROOTS_SURFACE_DETECTOR
    return bool(impl->session);
#else
    return false;
#endif
}
bool TextDetector::detect(DetectorImage const& image,std::vector<DetectedRegion>& regions){regions.clear();return impl->detect(image,regions);}
}

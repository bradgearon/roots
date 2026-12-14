#pragma once
// C++ ONNX Runtime adapter; uses matched headers/library from Android AAR.
// Never claim unsupported nodes run on NPU or Vulkan.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace roots::mobile {
struct FloatTensor{std::string name;std::vector<int64_t> shape;std::vector<float> data;};
inline size_t elements(const std::vector<int64_t>& dims){
    size_t n=1;if(dims.size()>8)throw std::invalid_argument("tensor rank");
    for(auto d:dims){if(d<=0||uint64_t(d)>16777216/n)throw std::invalid_argument("tensor extent");n*=size_t(d);}
    return n;
}
class OnnxSession {
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"Roots"};
    Ort::Session session_{nullptr};
    std::string requested_;
public:
    OnnxSession(const std::string& path,unsigned threads,std::string provider):requested_(std::move(provider)){
        if(!threads||threads>32)throw std::invalid_argument("ONNX threads");
        Ort::SessionOptions opts;opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);opts.SetInterOpNumThreads(1);
        opts.SetIntraOpNumThreads(int(threads));
        if(requested_=="xnnpack"){
            opts.SetIntraOpNumThreads(1);
            opts.AddConfigEntry("session.intra_op.allow_spinning","0");
            opts.AppendExecutionProvider("XNNPACK",{{"intra_op_num_threads",std::to_string(threads)}});
        }else if(requested_!="cpu")throw std::invalid_argument("ONNX provider must be cpu or xnnpack");
        session_=Ort::Session(env_,path.c_str(),opts);
    }
    const std::string& requested_provider()const{return requested_;}
    std::vector<FloatTensor> run(std::vector<FloatTensor>& input){
        if(input.empty()||input.size()!=session_.GetInputCount()||input.size()>32)throw std::invalid_argument("ONNX input count");
        Ort::AllocatorWithDefaultOptions alloc;
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::vector<const char*> names,outs;
        std::vector<Ort::Value> values;std::vector<std::string> output_names;
        size_t total=0;
        for(size_t i=0;i<input.size();++i){
            auto& t=input[i];auto expected=session_.GetInputNameAllocated(i,alloc);
            if(t.name!=expected.get())throw std::invalid_argument("ONNX input names/order");
            auto type=session_.GetInputTypeInfo(i);
            auto info=type.GetTensorTypeAndShapeInfo();
            if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)throw std::invalid_argument("this API accepts float32 ONNX inputs only");
            auto shape=info.GetShape();
            if(shape.size()!=t.shape.size())throw std::invalid_argument("ONNX input rank");
            for(size_t j=0;j<shape.size();++j)if(shape[j]>=0&&shape[j]!=t.shape[j])throw std::invalid_argument("ONNX static dimension");
            auto n=elements(t.shape);if(n!=t.data.size()||n>16777216-total)throw std::invalid_argument("ONNX input extent");total+=n;
            for(auto v:t.data)if(!std::isfinite(v))throw std::invalid_argument("ONNX nonfinite input");
            names.push_back(t.name.c_str());values.push_back(Ort::Value::CreateTensor<float>(mem,t.data.data(),n,t.shape.data(),t.shape.size()));
        }
        const auto count=session_.GetOutputCount();
        if(!count||count>32)throw std::invalid_argument("ONNX output count");
        for(size_t i=0;i<count;++i)output_names.emplace_back(session_.GetOutputNameAllocated(i,alloc).get());
        for(auto& s:output_names)outs.push_back(s.c_str());
        auto result=session_.Run(Ort::RunOptions{nullptr},names.data(),values.data(),values.size(),outs.data(),outs.size());
        std::vector<FloatTensor> out;total=0;
        for(size_t i=0;i<result.size();++i){
            auto info=result[i].GetTensorTypeAndShapeInfo();
            if(info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)throw std::runtime_error("this API accepts float32 ONNX outputs only");
            auto shape=info.GetShape();const auto n=elements(shape);
            if(n!=info.GetElementCount()||n>16777216-total)throw std::runtime_error("ONNX output extent");total+=n;
            const auto* p=result[i].GetTensorData<float>();
            out.push_back({output_names[i],std::move(shape),std::vector<float>(p,p+n)});
        }
        return out;
    }
};
}

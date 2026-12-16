#pragma once
// Matched native ONNX Runtime from Android AAR. The provider may partition
// a graph between XNNPACK and CPU; this is not a Vulkan or NPU guarantee.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace roots::mobile {
using DType=ONNXTensorElementDataType;
struct Tensor{std::string name;std::vector<int64_t> shape;DType type=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;std::vector<uint8_t> bytes;};
inline size_t type_size(DType t){
    switch(t){
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:return 8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:return 2;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:return 1;
    default:throw std::invalid_argument("unsupported ONNX tensor dtype");
    }
}
inline size_t elements(const std::vector<int64_t>& dims){
    size_t n=1;if(dims.size()>8)throw std::invalid_argument("tensor rank");
    for(auto d:dims){if(d<=0||uint64_t(d)>16777216/n)throw std::invalid_argument("tensor extent");n*=size_t(d);}
    return n;
}
class OnnxSession {
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"Roots"};
    Ort::Session session_{nullptr};
    std::string requested_,selected_;
public:
    OnnxSession(const std::string& path,unsigned threads,std::string provider):requested_(std::move(provider)),selected_(requested_){
        if(!threads||threads>32)throw std::invalid_argument("ONNX threads");
        Ort::SessionOptions opts;opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);opts.SetInterOpNumThreads(1);
        opts.SetIntraOpNumThreads(int(threads));
        if(selected_=="auto"){
            auto available=Ort::GetAvailableProviders();
            selected_=std::find(available.begin(),available.end(),"XnnpackExecutionProvider")!=available.end()?"xnnpack":"cpu";
        }
        if(selected_=="xnnpack"){
            opts.SetIntraOpNumThreads(1);
            opts.AddConfigEntry("session.intra_op.allow_spinning","0");
            opts.AppendExecutionProvider("XNNPACK",{{"intra_op_num_threads",std::to_string(threads)}});
        }else if(selected_!="cpu")throw std::invalid_argument("ONNX provider must be auto, cpu or xnnpack");
        session_=Ort::Session(env_,path.c_str(),opts);
    }
    const std::string& requested_provider()const{return requested_;}
    const std::string& selected_provider()const{return selected_;}
    std::vector<Tensor> run(std::vector<Tensor>& input){
        if(input.empty()||input.size()!=session_.GetInputCount()||input.size()>32)throw std::invalid_argument("ONNX input count");
        Ort::AllocatorWithDefaultOptions alloc;
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::vector<const char*> names,outs;
        std::vector<Ort::Value> values;std::vector<std::string> output_names;
        size_t total=0;
        constexpr size_t budget=64*1024*1024;
        for(size_t i=0;i<input.size();++i){
            auto& t=input[i];auto expected=session_.GetInputNameAllocated(i,alloc);
            if(t.name!=expected.get())throw std::invalid_argument("ONNX input names/order");
            auto type=session_.GetInputTypeInfo(i);
            auto info=type.GetTensorTypeAndShapeInfo();
            if(info.GetElementType()!=t.type)throw std::invalid_argument("ONNX input dtype mismatch");
            auto shape=info.GetShape();
            if(shape.size()!=t.shape.size())throw std::invalid_argument("ONNX input rank");
            for(size_t j=0;j<shape.size();++j)if(shape[j]>=0&&shape[j]!=t.shape[j])throw std::invalid_argument("ONNX static dimension");
            auto n=elements(t.shape)*type_size(t.type);
            if(n!=t.bytes.size()||n>budget-total)throw std::invalid_argument("ONNX input extent");total+=n;
            names.push_back(t.name.c_str());
            values.push_back(Ort::Value::CreateTensor(mem,t.bytes.data(),n,t.shape.data(),t.shape.size(),t.type));
        }
        const auto count=session_.GetOutputCount();
        if(!count||count>32)throw std::invalid_argument("ONNX output count");
        for(size_t i=0;i<count;++i)output_names.emplace_back(session_.GetOutputNameAllocated(i,alloc).get());
        for(auto& s:output_names)outs.push_back(s.c_str());
        auto result=session_.Run(Ort::RunOptions{nullptr},names.data(),values.data(),values.size(),outs.data(),outs.size());
        std::vector<Tensor> out;total=0;
        for(size_t i=0;i<result.size();++i){
            auto info=result[i].GetTensorTypeAndShapeInfo();
            auto shape=info.GetShape();auto dtype=info.GetElementType();
            const auto n=elements(shape),bytes=n*type_size(dtype);
            if(n!=info.GetElementCount()||bytes>budget-total)throw std::runtime_error("ONNX output extent");total+=bytes;
            auto* p=static_cast<const uint8_t*>(result[i].GetTensorRawData());
            out.push_back({output_names[i],std::move(shape),dtype,std::vector<uint8_t>(p,p+bytes)});
        }
        return out;
    }
};
}

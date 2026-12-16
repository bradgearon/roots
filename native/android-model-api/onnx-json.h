#pragma once
#include "onnx-session.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <type_traits>
namespace roots::mobile {
using Json=nlohmann::json;
inline DType dtype(const std::string& s){
    if(s=="float32")return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if(s=="float64")return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
    if(s=="int64")return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    if(s=="uint64")return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64;
    if(s=="int32")return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    if(s=="uint32")return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;
    if(s=="int16")return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
    if(s=="uint16")return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
    if(s=="int8")return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    if(s=="uint8")return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    if(s=="bool")return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    if(s=="float16_bits")return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    if(s=="bfloat16_bits")return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    throw std::invalid_argument("ONNX dtype name");
}
inline const char* dtype_name(DType t){
    switch(t){
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:return "float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:return "float64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:return "int64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:return "uint64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:return "int32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:return "uint32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:return "int16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:return "uint16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:return "int8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:return "uint8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:return "bool";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:return "float16_bits";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:return "bfloat16_bits";
    default:throw std::invalid_argument("ONNX dtype");
    }
}
template<class T> inline T json_number(const Json& v){
    if constexpr(std::is_floating_point_v<T>){
        if(!v.is_number())throw std::invalid_argument("ONNX expected number");
        T x=v.get<T>();if(!std::isfinite(x))throw std::invalid_argument("ONNX nonfinite number");return x;
    }else{
        if(v.is_number_unsigned()){
            auto n=v.get<uint64_t>();if(n>uint64_t(std::numeric_limits<T>::max()))throw std::invalid_argument("ONNX integer bounds");return T(n);
        }
        if(!v.is_number_integer())throw std::invalid_argument("ONNX expected integer");
        auto n=v.get<int64_t>();
        if constexpr(std::is_signed_v<T>){
            if(n<int64_t(std::numeric_limits<T>::min())||n>int64_t(std::numeric_limits<T>::max()))throw std::invalid_argument("ONNX integer bounds");
        }else if(n<0||uint64_t(n)>uint64_t(std::numeric_limits<T>::max()))throw std::invalid_argument("ONNX unsigned bounds");
        return T(n);
    }
}
template<class F> inline decltype(auto) visit_dtype(DType t,F&& f){
    switch(t){
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:return f.template operator()<float>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:return f.template operator()<double>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:return f.template operator()<int64_t>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:return f.template operator()<uint64_t>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:return f.template operator()<int32_t>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:return f.template operator()<uint32_t>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:return f.template operator()<int16_t>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:return f.template operator()<uint16_t>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:return f.template operator()<int8_t>();
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:return f.template operator()<uint8_t>();
    default:throw std::invalid_argument("ONNX dtype");
    }
}
inline Tensor read_tensor(const Json& v){
    Tensor t;t.name=v.at("name").get<std::string>();t.shape=v.at("shape").get<std::vector<int64_t>>();
    t.type=dtype(v.value("dtype",std::string("float32")));const auto n=elements(t.shape);
    const auto& data=v.at("data");if(!data.is_array()||data.size()!=n||n>262144)throw std::invalid_argument("HTTP tensor extent");
    t.bytes.resize(n*type_size(t.type));
    visit_dtype(t.type,[&]<class T>(){
        for(size_t i=0;i<n;++i){
            T x;
            if(t.type==ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL){
                if(!data[i].is_boolean())throw std::invalid_argument("ONNX expected bool");
                x=T(data[i].get<bool>());
            }else x=json_number<T>(data[i]);
            std::memcpy(t.bytes.data()+i*sizeof(T),&x,sizeof(T));
        }
    });return t;
}
inline Json write_tensor(const Tensor& t){
    Json values=Json::array();const size_t n=elements(t.shape);
    if(n>262144||t.bytes.size()!=n*type_size(t.type))throw std::invalid_argument("HTTP output extent");
    visit_dtype(t.type,[&]<class T>(){
        for(size_t i=0;i<n;++i){
            T v;std::memcpy(&v,t.bytes.data()+i*sizeof(T),sizeof(T));
            if(t.type==ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)values.push_back(bool(v));
            else {
                if constexpr(std::is_floating_point_v<T>){if(!std::isfinite(v))throw std::runtime_error("ONNX nonfinite output");}
                values.push_back(v);
            }
        }
    });
    return {{"name",t.name},{"shape",t.shape},{"dtype",dtype_name(t.type)},{"data",std::move(values)}};
}
}

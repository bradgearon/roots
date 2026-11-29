// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace roots::surface {
using ContentResults=std::vector<std::pair<std::wstring,std::wstring>>;
// Local pipe message only. Each field uses the same UTF-8 hex encoding
// and independent byte bound as the original single-content message.
inline constexpr std::size_t contentBatchLimit=262144;
template<class Decode>
std::optional<ContentResults> decodeContentBatch(std::string_view line,Decode decode){
    if(!line.starts_with("B\t")||line.size()>contentBatchLimit)return {};
    ContentResults out;
    std::size_t at=2;
    while(at<line.size()&&out.size()<256){
        auto split=line.find('\t',at);
        if(split==std::string_view::npos||split==at||split-at>16384)return {};
        auto end=line.find('\t',split+1);
        if(end==std::string_view::npos)end=line.size();
        if(end-split-1>16384)return {};
        auto a=decode(std::string(line.substr(at,split-at)));
        auto encoded=line.substr(split+1,end-split-1);
        auto b=decode(std::string(encoded));
        if(a.empty()||a.size()>8192||b.size()>8192||
           a.find(L'\0')!=std::wstring::npos||b.find(L'\0')!=std::wstring::npos||
           (!encoded.empty()&&b.empty()))return {};
        out.emplace_back(std::move(a),std::move(b));
        if(end==line.size())return out;
        at=end+1;
    }
    // Reject incomplete or oversized batches rather than applying a subset.
    return {};
}
}

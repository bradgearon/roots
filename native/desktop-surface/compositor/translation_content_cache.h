// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <cstddef>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>

namespace roots::surface {
// One target language per Surface process. Hash the exact recognized source
// text; unordered_map also checks equality, so collisions cannot alias labels.
// Empty replacement is a resolved Original, not an unresolved cache miss.
// Caller owns synchronization. No persistence or pixel/geometry data.
class TranslationContentCache {
    struct Entry {std::wstring replacement;std::list<std::wstring>::iterator age;};
    std::list<std::wstring> recent;
    std::unordered_map<std::wstring,Entry> entries;
    std::size_t units=0;
    const std::size_t maxEntries,maxUnits;
    static std::size_t cost(std::wstring const& key,std::wstring const& value){
        return key.size()*2+value.size(); // key in map and LRU list
    }
    void touch(Entry& e){recent.splice(recent.begin(),recent,e.age);}
public:
    explicit TranslationContentCache(std::size_t count=2048,std::size_t budget=4*1024*1024):
        maxEntries(count),maxUnits(budget){}
    TranslationContentCache(TranslationContentCache const&)=delete;
    TranslationContentCache& operator=(TranslationContentCache const&)=delete;
    const std::wstring* find(std::wstring const& key){
        auto it=entries.find(key);
        if(it==entries.end())return nullptr;
        touch(it->second);return &it->second.replacement;
    }
    void put(std::wstring const& key,std::wstring value){
        if(key.empty()||!maxEntries||cost(key,value)>maxUnits)return;
        auto it=entries.find(key);
        if(it!=entries.end()){
            units-=cost(key,it->second.replacement);
            it->second.replacement=std::move(value);
            units+=cost(key,it->second.replacement);touch(it->second);
        }else{
            recent.push_front(key);
            units+=cost(key,value);
            entries.emplace(key,Entry{std::move(value),recent.begin()});
        }
        while(entries.size()>maxEntries||units>maxUnits){
            auto old=entries.find(recent.back());
            units-=cost(old->first,old->second.replacement);
            entries.erase(old);recent.pop_back();
        }
    }
    std::size_t size()const noexcept{return entries.size();}
};
}

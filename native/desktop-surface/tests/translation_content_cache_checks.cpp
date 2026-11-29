// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "translation_content_cache.h"
#include <cstdlib>
#include <iostream>
using roots::surface::TranslationContentCache;
static void check(bool ok){if(!ok)std::exit(1);}
int main(){
    TranslationContentCache cache(3,100);
    check(cache.find(L"魔石")==nullptr);
    cache.put(L"魔石",L"Magic Stone");
    check(cache.find(L"魔石")&&*cache.find(L"魔石")==L"Magic Stone");
    // Exact content equality, no color, geometry, confidence or element ID.
    std::wstring rediscovered=L"魔石";
    check(*cache.find(rediscovered)==L"Magic Stone");
    check(cache.find(L"魔力")==nullptr);
    cache.put(L"Map",L"");
    check(cache.find(L"Map")&&cache.find(L"Map")->empty());
    cache.put(L"記憶",L"Memory");
    check(cache.find(L"魔石")!=nullptr); // recently used
    cache.put(L"次",L"Next");
    check(cache.size()==3&&cache.find(L"Map")==nullptr);
    check(*cache.find(L"魔石")==L"Magic Stone");
    cache.put(L"魔石",L"Magic Gem");
    check(*cache.find(L"魔石")==L"Magic Gem");
    TranslationContentCache bounded(100,10);
    bounded.put(L"abc",L"de");
    bounded.put(L"xyz",L"de");
    check(bounded.size()==1&&bounded.find(L"abc")==nullptr);
    bounded.put(L"too long",L"too long");
    check(bounded.size()==1);
    std::cout<<"content translation cache checks passed\n";
}

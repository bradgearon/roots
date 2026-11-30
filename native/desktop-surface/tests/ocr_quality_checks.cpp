#include "ocr_quality.h"
#include <cstdint>
#include <vector>
using namespace roots::surface;

int main(){
    // Preserve actual Japanese menu labels, including short single-glyph
    // controls; leave numeric HUD counters available for Experience only.
    if(!plausibleOcr(L"南の洞窟へ向かう",91,180,22)||
       !translationCandidate(L"南の洞窟へ向かう",91,true))return 1;
    if(!translationCandidate(L"次",92,true)||translationCandidate(L"次",48,true))return 2;
    if(!plausibleOcr(L"2026/11/28 00:43",93,220,18)||
       translationCandidate(L"2026/11/28 00:43",93,true))return 3;
    if(translationCandidate(L"X",98,true)||translationCandidate(L"□□◇",98,true)||
       plausibleOcr(L"llllllllllll",90,120,12)||translationCandidate(L"Ab",49,true))return 4;
    if(!translationCandidate(L"Continue",90,true)||!translationCandidate(L"OK",90,false))return 5;
    if(plausibleOcr(L"草木",20,60,20)||translationCandidate(L"草木",44,true))return 6;

    // Strong neural region evidence helps low-confidence Japanese titles,
    // but does not admit numeric-only or non-letter fragments.
    if(!translationCandidate(L"冒険家",45,true,.85f)||translationCandidate(L"冒険家",45,true)||
        translationCandidate(L"805 / 6414",99,true,.99f)||!plausibleOcr(L"千年物語",38,400,320,.85f))return 12;
    // Weak detector regions must not paint OCR guesses from scenery.
    if(translationCandidate(L"草木",60,true,.50f)||translationCandidate(L"草木",49,true,.90f)||
       translationCandidate(L"Abcd",-1,true,.50f)||!translationCandidate(L"草木",89,true,.50f)||
       !translationCandidate(L"エリオット",90,true,.75f)||!translationCandidate(L"次",90,true,.52f))return 14;
    if(canonicalOcrText(L" 冒 険 家  エリオット ")!=L"冒険家エリオット"||
       canonicalOcrText(L" A  normal word ")!=L"A normal word")return 13;
    constexpr int w=96,h=32;
    std::vector<uint8_t> pixels(w*h,32);
    for(int y=6;y<26;++y)for(int x=12;x<84;++x)
        if(x%12<4&&y%8<5)pixels[y*w+x]=224;
    auto first=signature(pixels.data(),w,h,w,8,4,88,28);
    if(!first.valid)return 7;
    for(auto& v:pixels)v=uint8_t(v+4);
    auto same=signature(pixels.data(),w,h,w,8,4,88,28);
    if(!sameSignature(first,same))return 8;
    std::fill(pixels.begin(),pixels.end(),32);
    if(sameSignature(first,signature(pixels.data(),w,h,w,8,4,88,28)))return 9;
    for(int y=6;y<26;++y)for(int x=12;x<84;++x)
        if(x%12>=6&&y%8<5)pixels[y*w+x]=224;
    if(sameSignature(first,signature(pixels.data(),w,h,w,8,4,88,28)))return 10;
    if(signature(pixels.data(),w,h,w,-1,4,88,28).valid)return 11;
    return 0;
}

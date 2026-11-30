#include "ocr_quality.h"
#include <cstdint>
#include <vector>
using namespace roots::surface;

int main(){
    // Every nonblank reading reaches FastText; no script, letter-count,
    // repetition, punctuation ratio or language-specific confidence gate.
    for(auto text:{L"次",L"草木",L"千年物語",L"装備変更",L"Abcd",L"OK",L"X",
                   L"□□◇",L"llllllllllll",L"805 / 6414",L"…？！"}){
        if(!translationCandidate(text,25,true,.50f)||
           !plausibleOcr(text,25,180,22,.50f))return 1;
    }
    if(!translationCandidate(L"冒険家",0,true,.85f)||
       !translationCandidate(L"千年物語",-1,true,.50f))return 2;
    if(translationCandidate(L"  \t\u3000",95,true)||
       plausibleOcr(L" ",95,180,22)||plausibleOcr(L"草木",19,60,20)||
       plausibleOcr(L"草木",95,2,20)||plausibleOcr(L"草木",95,60,4))return 3;
    if(!plausibleOcr(L"千年物語",38,400,320,.50f))return 4;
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

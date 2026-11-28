// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <windows.h>
#include <string>

namespace roots::surface {
inline std::wstring environment(const wchar_t* key){
    DWORD size=GetEnvironmentVariableW(key,nullptr,0);
    if(!size||size>32768)return {};
    std::wstring value(size,L'\0');
    DWORD n=GetEnvironmentVariableW(key,value.data(),size);
    if(!n||n>=size)return {};
    value.resize(n);return value;
}
inline std::wstring ocrLanguages(){
    auto value=environment(L"ROOTS_OCR_LANG");
    if(value==L"ja"||value==L"jpn")return L"jpn+eng";
    if(value==L"en")return L"eng";
    return value;
}
inline std::wstring windowsOcrLanguage(std::wstring const& requested){
    auto primary=requested.substr(0,requested.find(L'+'));
    if(primary==L"eng")return L"en-US";
    if(primary==L"jpn"||primary==L"jpn_vert")return L"ja-JP";
    if(primary==L"kor")return L"ko-KR";
    if(primary==L"chi_sim")return L"zh-Hans";
    if(primary==L"chi_tra")return L"zh-Hant";
    if(primary==L"fra")return L"fr-FR";
    if(primary==L"deu")return L"de-DE";
    if(primary==L"spa")return L"es-ES";
    if(primary==L"rus")return L"ru-RU";
    if(primary==L"ara")return L"ar-SA";
    if(primary==L"heb")return L"he-IL";
    if(primary==L"ita")return L"it-IT";
    if(primary==L"por")return L"pt-PT";
    if(primary==L"nld")return L"nl-NL";
    if(primary.size()==2)return primary;
    return {};
}
}

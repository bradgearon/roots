#include "tesseract.h"
#include "ocr_language.h"
#include "tesseract_cli.h"
#include <iostream>
#include <algorithm>
#include <cstring>
#include <cwctype>
#include <utility>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace fs=std::filesystem;
namespace {
std::wstring environment(const wchar_t* name) {
    DWORD count=GetEnvironmentVariableW(name,nullptr,0);
    if(!count||count>32768)return {};
    std::wstring value(count,L'\0');
    DWORD actual=GetEnvironmentVariableW(name,value.data(),count);
    if(!actual||actual>=count)return {};
    value.resize(actual);return value;
}
std::string utf8(const std::wstring& value) {
    int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,value.data(),static_cast<int>(value.size()),nullptr,0,nullptr,nullptr);
    if(n<=0)return {};
    std::string out(n,'\0');
    if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,value.data(),static_cast<int>(value.size()),out.data(),n,nullptr,nullptr))return {};
    return out;
}
std::wstring wide(const char* value) {
    if(!value)return {};
    const auto len=std::strlen(value);
    if(!len||len>8192)return {};
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,value,static_cast<int>(len),nullptr,0);
    if(n<=0||n>2000)return {};
    std::wstring result(n,L'\0');
    if(!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,value,static_cast<int>(len),result.data(),n))return {};
    while(!result.empty()&&(result.back()==L'\n'||result.back()==L'\r'))result.pop_back();
    return result;
}
}
struct TesseractOcr::Impl {
    HMODULE library{};
    void* api{};
    fs::path cli,cliData;
    std::wstring cliLanguage;
    using Create=void* (__cdecl*)();
    using Delete=void (__cdecl*)(void*);
    using Init=int (__cdecl*)(void*,const char*,const char*);
    using Version=const char* (__cdecl*)();
    using SetMode=void (__cdecl*)(void*,int);
    using SetImage=void (__cdecl*)(void*,const unsigned char*,int,int,int,int);
    using SetVariable=int (__cdecl*)(void*,const char*,const char*);
    using Recognize=int (__cdecl*)(void*,void*);
    using Iterator=void* (__cdecl*)(void*);
    using IteratorNext=int (__cdecl*)(void*,int);
    using Text=char* (__cdecl*)(const void*,int);
    using Confidence=float (__cdecl*)(const void*,int);
    using DeleteText=void (__cdecl*)(const char*);
    using Page=const void* (__cdecl*)(const void*);
    using Box=int (__cdecl*)(const void*,int,int*,int*,int*,int*);
    Create create{};Delete destroy{},clear{},deleteIterator{};Init init{};Version version{};
    SetMode mode{},resolution{};SetImage image{};SetVariable variable{};Recognize run{};
    Iterator iterator{};IteratorNext next{};Text text{};Confidence confidence{};DeleteText deleteText{};Page page{};Box box{};
    template<class T> bool symbol(T& fn,const char* name) {
        fn=reinterpret_cast<T>(GetProcAddress(library,name));
        if(!fn)std::cerr<<"Surface: Tesseract missing C API "<<name<<"\n";
        return fn!=nullptr;
    }
    bool bind() {
        return symbol(create,"TessBaseAPICreate")&&symbol(destroy,"TessBaseAPIDelete")&&
            symbol(clear,"TessBaseAPIClear")&&symbol(init,"TessBaseAPIInit3")&&
            symbol(version,"TessVersion")&&symbol(mode,"TessBaseAPISetPageSegMode")&&
            symbol(resolution,"TessBaseAPISetSourceResolution")&&symbol(image,"TessBaseAPISetImage")&&symbol(variable,"TessBaseAPISetVariable")&&
            symbol(run,"TessBaseAPIRecognize")&&symbol(iterator,"TessBaseAPIGetIterator")&&
            symbol(deleteIterator,"TessResultIteratorDelete")&&symbol(next,"TessResultIteratorNext")&&
            symbol(text,"TessResultIteratorGetUTF8Text")&&symbol(deleteText,"TessDeleteText")&&
            symbol(page,"TessResultIteratorGetPageIteratorConst")&&symbol(box,"TessPageIteratorBoundingBox");
    }
    void close() noexcept {
        if(api&&destroy)destroy(api);api=nullptr;
        if(library)FreeLibrary(library);library=nullptr;
    }
    ~Impl(){close();}
    Impl(){
        try{
            auto configured=environment(L"ROOTS_TESSERACT_DIR");
            fs::path dir;
            if(!configured.empty())dir=configured;
            else{
                auto programFiles=environment(L"ProgramFiles");
                if(programFiles.empty())return;
                dir=fs::path(programFiles)/L"Tesseract-OCR";
            }
            if(!dir.is_absolute()||!fs::is_directory(dir)){std::cerr<<"Surface: Tesseract installation directory unavailable\n";return;}
            auto requested=roots::surface::ocrLanguages();
            if(requested.empty())requested=L"eng";
            auto language=utf8(requested);
            if(language.size()>96||language.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+")!=std::string::npos)return;
            auto complete=[&](const fs::path& dataDir){
                if(!fs::is_directory(dataDir))return false;
                size_t start=0;
                while(start<requested.size()){
                    size_t end=requested.find(L'+',start);
                    auto lang=requested.substr(start,end==std::wstring::npos?end:end-start);
                    if(lang.empty()||!fs::is_regular_file(dataDir/(lang+L".traineddata")))return false;
                    if(end==std::wstring::npos)return true;
                    start=end+1;
                }
                return false;
            };
            fs::path dataDir=dir/L"tessdata";
            const auto customData=environment(L"ROOTS_TESSDATA_DIR");
            if(!customData.empty()){
                dataDir=customData;
                if(!dataDir.is_absolute())return;
            }else if(!complete(dataDir)){
                auto local=environment(L"LOCALAPPDATA");
                if(!local.empty()){
                    auto cached=fs::path(local)/L"Roots"/L"models"/L"tessdata";
                    if(complete(cached))dataDir=std::move(cached);
                }
            }
            if(!complete(dataDir)){
                std::cerr<<"Surface: Tesseract missing OCR data for "<<language<<"\n";return;
            }
            auto executable=dir/L"tesseract.exe";
            if(fs::is_regular_file(executable)){cli=executable;cliData=dataDir;cliLanguage=requested;}
            auto data=utf8(dataDir.wstring());
            if(data.empty())return;
            if(data.back()!='/'&&data.back()!='\\')data+='/';
            std::vector<fs::path> candidates;
            for(const auto& entry:fs::directory_iterator(dir)){
                if(!entry.is_regular_file())continue;
                auto name=entry.path().filename().wstring();
                for(auto& ch:name)ch=static_cast<wchar_t>(towlower(ch));
                if(name.ends_with(L".dll")&&(name.starts_with(L"libtesseract")||name.starts_with(L"tesseract")))
                    candidates.push_back(entry.path());
            }
            std::sort(candidates.begin(),candidates.end());
            if(candidates.empty())std::cerr<<"Surface: Tesseract no candidate C API DLL\n";
            for(const auto& candidate:candidates){
                // Never search the working directory or load an arbitrary DLL
                // named in captured text. Only the explicitly configured/installed directory.
                library=LoadLibraryExW(candidate.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                if(!library){
                    std::cerr<<"Surface: Tesseract DLL load failed Win32="<<GetLastError()<<"\n";continue;
                }
                const bool exports=bind();
                const char* rawVersion=exports?version():nullptr;
                std::string_view reported=rawVersion?std::string_view(rawVersion):std::string_view{};
                auto parsed=reported;
                if(parsed.starts_with("tesseract "))parsed.remove_prefix(10);
                if(parsed.starts_with("v")||parsed.starts_with("V"))parsed.remove_prefix(1);
                if(exports&&parsed.starts_with("5.")){
                    // Optional evidence: don't reject valid older v5 DLLs that omit it.
                    confidence=reinterpret_cast<Confidence>(GetProcAddress(library,"TessResultIteratorConfidence"));
                    api=create();
                    int result=api?init(api,data.c_str(),language.c_str()):-1;
                    if(api&&result==0){
                        mode(api,11); // sparse text, suitable for UI/screens
                        variable(api,"tessedit_write_images","0");
                        variable(api,"debug_file","NUL");
                        std::cerr<<"Surface: Tesseract "<<version()<<" initialized language "<<language<<"\n";
                        return;
                    }
                    std::cerr<<"Surface: Tesseract initialization failed code="<<result<<" language="<<language<<"\n";
                }else if(!exports)std::cerr<<"Surface: Tesseract DLL is missing required C API exports\n";
                else std::cerr<<"Surface: Tesseract DLL reported unsupported version "<<reported.substr(0,64)<<"\n";
                close();
            }
            if(!cli.empty())std::cerr<<"Surface: Tesseract executable compatibility path available\n";
        }catch(...){std::cerr<<"Surface: Tesseract initialization exception\n";close();}
    }
    bool recognize(const uint8_t* pixels,int w,int h,int stride,std::vector<SurfaceText>& rows,int pageMode){
        if(!api||!pixels||w<=0||h<=0||stride<w)return false;
        mode(api,pageMode);
        image(api,pixels,w,h,1,stride);resolution(api,144);
        struct Cleanup{Impl* owner;void* it{};~Cleanup(){if(it)owner->deleteIterator(it);owner->clear(owner->api);}} cleanup{this};
        if(run(api,nullptr)!=0)return false;
        cleanup.it=iterator(api);
        if(!cleanup.it)return true;
        constexpr int line=2; // RIL_TEXTLINE
        do{
            int l=0,t=0,r=0,b=0;
            const void* pi=page(cleanup.it);
            if(!pi||!box(pi,line,&l,&t,&r,&b)||l<0||t<0||r>w||b>h||r<=l||b<=t)continue;
            char* result=text(cleanup.it,line);
            if(result){
                std::wstring value;
                try{value=wide(result);}catch(...){deleteText(result);throw;}
                deleteText(result);
                if(!value.empty()){
                    SurfaceText row{std::move(value),{l,t,r,b}};
                    if(confidence)row.confidence=confidence(cleanup.it,line);
                    rows.push_back(std::move(row));
                }
            }
            if(rows.size()>=512)break;
        }while(next(cleanup.it,line));
        return true;
    }
};
TesseractOcr::TesseractOcr():impl(std::make_unique<Impl>()){}
TesseractOcr::~TesseractOcr()=default;
bool TesseractOcr::available()const noexcept{return nativeAvailable()||cliAvailable();}
bool TesseractOcr::nativeAvailable()const noexcept{return impl&&impl->api;}
bool TesseractOcr::cliAvailable()const noexcept{return impl&&!impl->cli.empty();}
bool TesseractOcr::recognizeCli(const uint8_t* pixels,int width,int height,int stride,std::vector<SurfaceText>& rows){
    return cliAvailable()&&tesseractCli(impl->cli,impl->cliData,impl->cliLanguage,pixels,width,height,stride,rows);
}
bool TesseractOcr::recognize(const uint8_t* pixels,int width,int height,int stride,std::vector<SurfaceText>& rows,int pageMode){
    return impl->recognize(pixels,width,height,stride,rows,pageMode);
}

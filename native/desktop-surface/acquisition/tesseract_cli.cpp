// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "tesseract_cli.h"
#include <array>
#include <cmath>
#include <charconv>
#include <map>
#include <string_view>
#include <thread>
#include <tuple>
#include <atomic>
#include <algorithm>
#include <vector>

namespace {
struct Handle {
    HANDLE value{};
    ~Handle(){close();}
    void close(){if(value&&value!=INVALID_HANDLE_VALUE)CloseHandle(value);value=nullptr;}
};
bool writeAll(HANDLE pipe,const void* data,size_t n){
    auto p=static_cast<const uint8_t*>(data);
    while(n){
        DWORD done=0,part=static_cast<DWORD>(std::min<size_t>(n,65536));
        if(!WriteFile(pipe,p,part,&done,nullptr)||!done)return false;
        p+=done;n-=done;
    }
    return true;
}
bool number(std::string_view s,int& value){
    auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),value);
    return e==std::errc{}&&p==s.data()+s.size();
}
std::wstring wide(std::string_view s){
    if(s.empty()||s.size()>8192)return {};
    int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),static_cast<int>(s.size()),nullptr,0);
    if(n<=0||n>2000)return {};
    std::wstring result(n,L'\0');
    if(!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),static_cast<int>(s.size()),result.data(),n))return {};
    return result;
}
bool cjk(wchar_t c){return (c>=0x3000&&c<=0x9fff)||(c>=0xac00&&c<=0xd7af);}
bool parseTsv(std::string_view text,int w,int h,std::vector<SurfaceText>& rows){
    if(text.starts_with("\xef\xbb\xbf"))text.remove_prefix(3);
    if(!text.starts_with("level\tpage_num\tblock_num\tpar_num\tline_num\t"))return false;
    using Key=std::tuple<int,int,int,int>;
    struct LineEvidence{SurfaceText row;double score{};unsigned weight{};};
    std::map<Key,LineEvidence> lines;
    size_t position=0;
    while(position<text.size()){
        size_t end=text.find('\n',position);
        if(end==std::string_view::npos)end=text.size();
        auto line=text.substr(position,end-position);position=end+1;
        if(!line.empty()&&line.back()=='\r')line.remove_suffix(1);
        std::array<std::string_view,12> fields{};
        bool complete=true;
        for(size_t i=0;i<11;++i){
            auto tab=line.find('\t');
            if(tab==std::string_view::npos){complete=false;break;}
            fields[i]=line.substr(0,tab);line.remove_prefix(tab+1);
        }
        if(!complete)continue;
        fields[11]=line;
        if(fields[0]!="5")continue;
        int page=0,block=0,paragraph=0,linen=0,x=0,y=0,ww=0,hh=0;
        if(!number(fields[1],page)||!number(fields[2],block)||!number(fields[3],paragraph)||
           !number(fields[4],linen)||!number(fields[6],x)||!number(fields[7],y)||
           !number(fields[8],ww)||!number(fields[9],hh)||x<0||y<0||ww<=0||hh<=0||
           x>w||y>h||ww>w-x||hh>h-y)continue;
        auto word=wide(fields[11]);if(word.empty())continue;
        float confidence=-1.f;
        auto parsed=std::from_chars(fields[10].data(),fields[10].data()+fields[10].size(),confidence);
        if(parsed.ec!=std::errc{}||parsed.ptr!=fields[10].data()+fields[10].size()||!std::isfinite(confidence))confidence=-1.f;
        const unsigned weight=static_cast<unsigned>(word.size());
        if(confidence>=0&&confidence<15.f)continue;
        Key key{page,block,paragraph,linen};
        auto it=lines.find(key);
        if(it==lines.end()){
            if(lines.size()>=512)continue;
            LineEvidence item{SurfaceText{std::move(word),{x,y,x+ww,y+hh}}};
            if(confidence>=0){item.score=double(confidence)*weight;item.weight=weight;}
            lines.emplace(key,std::move(item));
        }else{
            auto& item=it->second;auto& row=item.row;
            if(row.text.size()+word.size()+1>2000)continue;
            if(!row.text.empty()&&!(cjk(row.text.back())&&cjk(word.front())))row.text+=L' ';
            row.text+=word;
            if(confidence>=0){item.score+=double(confidence)*weight;item.weight+=weight;}
            row.bounds.left=std::min<LONG>(row.bounds.left,x);
            row.bounds.top=std::min<LONG>(row.bounds.top,y);
            row.bounds.right=std::max<LONG>(row.bounds.right,x+ww);
            row.bounds.bottom=std::max<LONG>(row.bounds.bottom,y+hh);
        }
    }
    for(auto& [key,item]:lines){
        if(item.weight)item.row.confidence=static_cast<float>(item.score/item.weight);
        rows.push_back(std::move(item.row));
    }
    return true;
}
}
bool tesseractCli(const std::filesystem::path& executable,const std::filesystem::path& data,
    const std::wstring& language,const uint8_t* gray,int w,int h,int stride,std::vector<SurfaceText>& rows){
    if(!gray||w<=0||h<=0||w>4096||h>4096||stride<w||language.empty()||
       language.find_first_not_of(L"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+")!=std::wstring::npos)
        return false;
    // Full paths come only from the validated installed/configured OCR directory.
    // No shell invocation and no captured content in arguments.
    auto exe=executable.wstring(),dir=data.wstring();
    if(exe.find(L'"')!=std::wstring::npos||dir.find(L'"')!=std::wstring::npos)return false;
    while(!dir.empty()&&(dir.back()==L'\\'||dir.back()==L'/'))dir.pop_back();
    if(dir.empty())return false;
    std::wstring cmd=L"\""+exe+L"\" stdin stdout --tessdata-dir \""+dir+
        L"\" -l "+language+L" --psm 11 --dpi 144 -c tessedit_write_images=0 -c debug_file=NUL tsv";
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    Handle inRead,inWrite,outRead,outWrite,nul,process,thread;
    if(!CreatePipe(&inRead.value,&inWrite.value,&sa,0)||
       !CreatePipe(&outRead.value,&outWrite.value,&sa,0)||
       !SetHandleInformation(inWrite.value,HANDLE_FLAG_INHERIT,0)||
       !SetHandleInformation(outRead.value,HANDLE_FLAG_INHERIT,0))return false;
    nul.value=CreateFileW(L"NUL",GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,nullptr);
    if(nul.value==INVALID_HANDLE_VALUE)return false;
    SIZE_T size=0;InitializeProcThreadAttributeList(nullptr,1,0,&size);
    if(!size)return false;
    std::vector<uint8_t> memory(size);
    auto attrs=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(memory.data());
    if(!InitializeProcThreadAttributeList(attrs,1,0,&size))return false;
    struct Cleanup {LPPROC_THREAD_ATTRIBUTE_LIST value;~Cleanup(){DeleteProcThreadAttributeList(value);}} cleanup{attrs};
    HANDLE inherited[]{inRead.value,outWrite.value,nul.value};
    if(!UpdateProcThreadAttribute(attrs,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,inherited,sizeof(inherited),nullptr,nullptr))return false;
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb=sizeof(startup);
    startup.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput=inRead.value;startup.StartupInfo.hStdOutput=outWrite.value;
    startup.StartupInfo.hStdError=nul.value;startup.lpAttributeList=attrs;
    PROCESS_INFORMATION pi{};
    if(!CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW|EXTENDED_STARTUPINFO_PRESENT,
        nullptr,executable.parent_path().c_str(),&startup.StartupInfo,&pi))return false;
    process.value=pi.hProcess;thread.value=pi.hThread;
    inRead.close();outWrite.close();nul.close();
    std::string tsv;std::atomic<bool> failed=false;
    std::thread writer,reader;
    try{
        writer=std::thread([&]{
            try{
            std::string header="P5\n"+std::to_string(w)+" "+std::to_string(h)+"\n255\n";
            bool ok=writeAll(inWrite.value,header.data(),header.size());
            for(int y=0;y<h&&ok;++y)ok=writeAll(inWrite.value,gray+size_t(y)*stride,size_t(w));
            if(!ok)failed=true;
            }catch(...){failed=true;TerminateProcess(process.value,1);}
            inWrite.close(); // EOF
        });
        reader=std::thread([&]{
            try{
            char buffer[8192];DWORD got=0;
            while(ReadFile(outRead.value,buffer,sizeof(buffer),&got,nullptr)&&got){
                if(tsv.size()+got>2*1024*1024){failed=true;TerminateProcess(process.value,1);break;}
                tsv.append(buffer,got);
            }
            }catch(...){failed=true;TerminateProcess(process.value,1);}
        });
    }catch(...){failed=true;TerminateProcess(process.value,1);}
    if(WaitForSingleObject(process.value,8000)!=WAIT_OBJECT_0){
        failed=true;TerminateProcess(process.value,1);WaitForSingleObject(process.value,1000);
        if(writer.joinable())CancelSynchronousIo(writer.native_handle());
        if(reader.joinable())CancelSynchronousIo(reader.native_handle());
    }
    if(writer.joinable())writer.join();
    if(reader.joinable())reader.join();
    DWORD exitCode=1;
    if(failed||!GetExitCodeProcess(process.value,&exitCode)||exitCode!=0)return false;
    return parseTsv(tsv,w,h,rows);
}

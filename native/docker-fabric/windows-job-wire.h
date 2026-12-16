#pragma once
// Local, current-user-only Windows named pipe. Message framing matches RFJ1/RFW1.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#include <string>
#include <string_view>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <system_error>
namespace roots::memory::local_job {
inline constexpr size_t packet_limit=128*1024;
inline constexpr std::string_view magic="RFJ1";
inline void check(bool ok,const char* what){if(!ok)throw std::system_error(static_cast<int>(GetLastError()),std::system_category(),what);}
struct fd{
    HANDLE value;
    explicit fd(HANDLE h):value(h){check(h&&h!=INVALID_HANDLE_VALUE,"Windows handle");}
    ~fd(){CloseHandle(value);}
    fd(const fd&)=delete;fd& operator=(const fd&)=delete;
};
inline std::wstring pipe_name(std::string_view name){
    if(name.empty()||name.size()>64||name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string_view::npos)
        throw std::invalid_argument("pipe name: 1..64 ASCII letters, numbers, underscore or hyphen");
    return L"\\\\.\\pipe\\RootsFabric-"+std::wstring(name.begin(),name.end());
}
inline std::vector<unsigned char> user_sid(HANDLE process){
    HANDLE token=nullptr;check(OpenProcessToken(process,TOKEN_QUERY,&token)!=0,"process token");fd t(token);
    DWORD n=0;GetTokenInformation(t.value,TokenUser,nullptr,0,&n);
    if(!n)throw std::runtime_error("token user size");
    std::vector<unsigned char> info(n);
    check(GetTokenInformation(t.value,TokenUser,info.data(),n,&n)!=0,"token user");
    auto sid=reinterpret_cast<TOKEN_USER*>(info.data())->User.Sid;
    std::vector<unsigned char> out(GetLengthSid(sid));
    check(CopySid(static_cast<DWORD>(out.size()),out.data(),sid)!=0,"copy SID");return out;
}
struct listener{
    fd pipe;
    static HANDLE create(std::string_view name){
        auto sid=user_sid(GetCurrentProcess());
        EXPLICIT_ACCESSW entry{};
        entry.grfAccessPermissions=GENERIC_READ|GENERIC_WRITE|SYNCHRONIZE;
        entry.grfAccessMode=SET_ACCESS;entry.grfInheritance=NO_INHERITANCE;
        entry.Trustee.TrusteeForm=TRUSTEE_IS_SID;entry.Trustee.TrusteeType=TRUSTEE_IS_USER;
        entry.Trustee.ptstrName=reinterpret_cast<LPWSTR>(sid.data());
        PACL acl=nullptr;auto code=SetEntriesInAclW(1,&entry,nullptr,&acl);
        if(code!=ERROR_SUCCESS)throw std::system_error(static_cast<int>(code),std::system_category(),"pipe ACL");
        struct cleanup{PACL p;~cleanup(){LocalFree(p);}} guard{acl};
        SECURITY_DESCRIPTOR sd{};
        check(InitializeSecurityDescriptor(&sd,SECURITY_DESCRIPTOR_REVISION)!=0,"pipe security descriptor");
        check(SetSecurityDescriptorDacl(&sd,TRUE,acl,FALSE)!=0,"pipe DACL");
        SECURITY_ATTRIBUTES sa{sizeof(sa),&sd,FALSE};
        auto path=pipe_name(name);
        return CreateNamedPipeW(path.c_str(),PIPE_ACCESS_DUPLEX|FILE_FLAG_OVERLAPPED|FILE_FLAG_FIRST_PIPE_INSTANCE,
            PIPE_TYPE_MESSAGE|PIPE_READMODE_MESSAGE|PIPE_WAIT|PIPE_REJECT_REMOTE_CLIENTS,
            1,static_cast<DWORD>(packet_limit),static_cast<DWORD>(packet_limit),1000,&sa);
    }
    explicit listener(std::string_view name):pipe(create(name)){}
};
inline DWORD complete(HANDLE h,OVERLAPPED& ov,DWORD timeout_ms){
    auto w=WaitForSingleObject(ov.hEvent,timeout_ms);
    if(w!=WAIT_OBJECT_0){
        CancelIoEx(h,&ov);DWORD ignored=0;GetOverlappedResult(h,&ov,&ignored,TRUE);
        SetLastError(w==WAIT_TIMEOUT?ERROR_TIMEOUT:ERROR_OPERATION_ABORTED);check(false,"pipe timeout");
    }
    DWORD n=0;check(GetOverlappedResult(h,&ov,&n,FALSE)!=0,"pipe completion");return n;
}
inline void accept(HANDLE h){
    fd event(CreateEventW(nullptr,TRUE,FALSE,nullptr));OVERLAPPED ov{};ov.hEvent=event.value;
    if(ConnectNamedPipe(h,&ov))return;
    auto error=GetLastError();
    if(error==ERROR_PIPE_CONNECTED)return;
    if(error!=ERROR_IO_PENDING)check(false,"connect pipe");
    (void)complete(h,ov,INFINITE);
}
inline bool server_is_current_user(HANDLE h){
    ULONG pid=0;check(GetNamedPipeServerProcessId(h,&pid)!=0,"pipe server PID");
    fd process(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION,FALSE,pid));
    return user_sid(process.value)==user_sid(GetCurrentProcess());
}
inline fd open(std::string_view name){
    auto path=pipe_name(name);
    auto h=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_EXISTING,
                       FILE_FLAG_OVERLAPPED|SECURITY_SQOS_PRESENT|SECURITY_IDENTIFICATION,nullptr);
    if(h==INVALID_HANDLE_VALUE&&GetLastError()==ERROR_PIPE_BUSY){
        check(WaitNamedPipeW(path.c_str(),5000)!=0,"wait pipe");
        h=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_EXISTING,
                      FILE_FLAG_OVERLAPPED|SECURITY_SQOS_PRESENT|SECURITY_IDENTIFICATION,nullptr);
    }
    fd guard(h);
    if(!server_is_current_user(h))throw std::runtime_error("pipe server user mismatch");
    DWORD mode=PIPE_READMODE_MESSAGE;
    check(SetNamedPipeHandleState(h,&mode,nullptr,nullptr)!=0,"message mode");
    HANDLE copy=nullptr;
    check(DuplicateHandle(GetCurrentProcess(),h,GetCurrentProcess(),&copy,0,FALSE,DUPLICATE_SAME_ACCESS)!=0,"duplicate pipe");
    return fd(copy);
}
inline void timeout(HANDLE,int){} // individual overlapped operations have explicit deadlines
inline void send(HANDLE h,std::string_view p,DWORD ms=2000){
    if(p.empty()||p.size()>packet_limit)throw std::length_error("pipe packet size");
    fd event(CreateEventW(nullptr,TRUE,FALSE,nullptr));OVERLAPPED ov{};ov.hEvent=event.value;DWORD n=0;
    if(!WriteFile(h,p.data(),static_cast<DWORD>(p.size()),&n,&ov)){
        check(GetLastError()==ERROR_IO_PENDING,"pipe write");n=complete(h,ov,ms);
    }
    if(n!=p.size())throw std::runtime_error("short pipe write");
}
inline std::string receive(HANDLE h,DWORD ms=5000){
    std::string p(packet_limit,'\0');fd event(CreateEventW(nullptr,TRUE,FALSE,nullptr));
    OVERLAPPED ov{};ov.hEvent=event.value;DWORD n=0;
    if(!ReadFile(h,p.data(),static_cast<DWORD>(p.size()),&n,&ov)){
        check(GetLastError()==ERROR_IO_PENDING,"pipe read");n=complete(h,ov,ms);
    }
    if(!n||n>p.size())throw std::runtime_error("invalid pipe packet");p.resize(n);return p;
}
inline std::string read_source(const char* path,size_t limit){
    std::ifstream f(path,std::ios::binary|std::ios::ate);auto n=f.tellg();
    if(n<=0||n>static_cast<std::streamoff>(limit))throw std::runtime_error("source unavailable or too large");
    std::string s(static_cast<size_t>(n),'\0');f.seekg(0);
    if(!f.read(s.data(),static_cast<std::streamsize>(s.size())))throw std::runtime_error("source read failed");return s;
}
inline std::string submit(std::string_view path,std::string_view source){
    if(source.empty()||source.size()>packet_limit-magic.size())throw std::length_error("job source size");
    auto h=open(path);std::string p(magic);p.append(source);send(h.value,p);auto reply=receive(h.value,120000);send(h.value,"ACK");return reply;
}
}

// Ordinary command-line progress; no window or external UI dependencies.
#include <windows.h>
#include <process.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <climits>
#include <cstring>
#include <string_view>
#include <iostream>
#include <filesystem>
#include <stdexcept>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
std::atomic<bool> cancelled{false};
BOOL WINAPI control(DWORD event){
    if(event==CTRL_C_EVENT||event==CTRL_BREAK_EVENT){cancelled=true;return TRUE;}
    return FALSE;
}
struct Handle{
    HANDLE h;
    explicit Handle(HANDLE v=nullptr):h(v){}
    ~Handle(){close();}
    void close(){if(h&&h!=INVALID_HANDLE_VALUE)CloseHandle(h);h=nullptr;}
    Handle(const Handle&)=delete;Handle& operator=(const Handle&)=delete;
};
std::wstring quote(const std::wstring& arg){
    std::wstring out=L"\"";size_t slash=0;
    for(auto c:arg){
        if(c==L'\\'){++slash;continue;}
        if(c==L'"'){out.append(2*slash+1,L'\\');out+=c;}
        else{out.append(slash,L'\\');out+=c;}
        slash=0;
    }
    out.append(2*slash,L'\\');return out+L'"';
}
// MSVCRT spawn joins its argv strings without escaping embedded spaces.
std::wstring command_line(const std::vector<const wchar_t*>& args){
    std::wstring command;
    for(auto arg:args){if(!arg)break;if(!command.empty())command+=L' ';command+=quote(arg);}
    return command;
}
int run_plain(const std::vector<const wchar_t*>& args){
    auto command=command_line(args);
    STARTUPINFOW startup{};startup.cb=sizeof(startup);
    // Explicitly propagate redirected handles to the Python adapter. A
    // GUI/no-console parent must not silently lose native stdout/stderr.
    startup.dwFlags=STARTF_USESTDHANDLES;
    startup.hStdInput=GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput=GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError=GetStdHandle(STD_ERROR_HANDLE);
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    Handle nullInput(CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,nullptr));
    if(!startup.hStdInput||startup.hStdInput==INVALID_HANDLE_VALUE)startup.hStdInput=nullInput.h;
    PROCESS_INFORMATION pi{};
    if(!CreateProcessW(nullptr,command.data(),nullptr,nullptr,TRUE,0,nullptr,nullptr,&startup,&pi)){
        std::cerr<<"Could not start child executable: "<<GetLastError()<<"\n";return 1;
    }
    Handle process(pi.hProcess),thread(pi.hThread);
    if(WaitForSingleObject(process.h,INFINITE)!=WAIT_OBJECT_0)return 1;
    DWORD code=1;if(!GetExitCodeProcess(process.h,&code))return 1;
    return static_cast<int>(code);
}
int argv_self_test(){
    const std::vector<const wchar_t*> args{L"python",L"-c",
        L"import sys; assert sys.argv[1:] == ['Explain how gravity works.', 'C:\\\\some path\\\\', 'say \"hello\"', '']; print('roots_progress_argv_self_test=yes')",
        L"Explain how gravity works.",L"C:\\some path\\",L"say \"hello\"",L"",nullptr};
    return run_plain(args);
}
std::vector<std::string> split(const std::string& line){
    std::vector<std::string> result;size_t at=0;
    for(;;){auto end=line.find('\t',at);result.push_back(line.substr(at,end-at));
        if(end==std::string::npos)return result;at=end+1;}
}
uint64_t num(const std::string& v){try{return std::stoull(v);}catch(...){return 0;}}
std::string safe(std::string s){
    for(auto& c:s)if(static_cast<unsigned char>(c)<32||c==127)c=' ';
    return s;
}
std::string clip(std::string s,size_t n){
    s=safe(std::move(s));if(s.size()<=n)return s;
    if(n<=3)return std::string(n,'.');
    size_t i=n-3;while(i&&(static_cast<unsigned char>(s[i])&0xc0)==0x80)--i;
    return s.substr(0,i)+"...";
}
std::string duration(double sec){
    auto n=static_cast<uint64_t>(std::max(0.,sec));
    std::ostringstream o;o<<n/3600<<':'<<std::setfill('0')<<std::setw(2)<<(n/60)%60<<':'<<std::setw(2)<<n%60;return o.str();
}
struct Matrix{std::string name,state="queued",phase;uint64_t done=0,total=0;};
struct State{
    std::mutex mutex;
    uint64_t stage=0,count=10,done=0,total=0;
    std::string title="Initializing",detail="Starting model planner",units,unit_kind="bytes",activity,receipt,error,completed,last;
    std::map<uint64_t,Matrix> matrices;
    void consume(std::string line){
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        std::lock_guard<std::mutex> guard(mutex);
        auto f=split(line);
        if(f.size()>1&&f[0]=="roots_progress"){
            const auto& k=f[1];
            if(k=="stage"&&f.size()>=6){
                stage=num(f[2]);count=std::max<uint64_t>(1,num(f[3]));title=f[4];detail=f[5];
                done=total=0;units.clear();unit_kind="bytes";activity.clear();
            }else if(k=="units"&&f.size()>=5){done=num(f[2]);total=num(f[3]);units=f[4];unit_kind=f.size()>=6?f[5]:"bytes";}
            else if(k=="matrix"&&f.size()>=6){auto& m=matrices[num(f[2])];m.name=f[3];m.total=num(f[4]);m.state=f[5];}
            else if(k=="matrix_state"&&f.size()>=4){auto& m=matrices[num(f[2])];m.state=f[3];if(m.state=="complete")m.done=m.total;}
            else if(k=="tile"&&f.size()>=6){auto& m=matrices[num(f[2])];m.done=num(f[3]);m.total=num(f[4]);m.phase=f[5];}
            else if(k=="detail"&&f.size()>=4)activity=f[2]+": "+f[3];
            else if(k=="log"&&f.size()>=4)activity="Log: "+f[3];
            else if(k=="complete"&&f.size()>=3)completed=f[2];
            else if(k=="failure"&&f.size()>=3)error=f[2];
            return;
        }
        if(line.rfind("roots_model_plan=",0)==0){receipt=line;return;}
        if(line.rfind("roots-model:",0)==0)error=line;
        if(!line.empty())last=safe(line);
    }
};
using Lines=std::array<std::string,3>;
// Cursor starts and finishes at column zero immediately below the reserved
// rows. Update only changed rows, in a single output batch. Do not erase a
// line before writing its replacement; erase only a stale trailing suffix.
std::string patch_rows(const Lines& before,const Lines& after,bool force=false){
    std::string out;
    for(size_t i=0;i<after.size();++i){
        if(!force&&before[i]==after[i])continue;
        const auto distance=std::to_string(after.size()-i);
        out+="\x1b["+distance+"A\r";
        out+=after[i];
        if(force||before[i].size()>after[i].size())out+="\x1b[K";
        out+="\r\x1b["+distance+"B";
    }
    return out;
}
struct Renderer{
    bool vt;
    bool initialized=false;
    Lines previous{};
    size_t width=0;
    uint64_t last_stage=UINT64_MAX;
    Clock::time_point last_plain{};
    explicit Renderer(bool use_vt):vt(use_vt){}
    void write(const Lines& lines,size_t columns,uint64_t stage,bool final){
        if(vt){
            const auto patch=patch_rows(previous,lines,!initialized||width!=columns);
            if(!patch.empty())std::cout.write(patch.data(),static_cast<std::streamsize>(patch.size())).flush();
        }else{
            // Legacy console: one carriage-return progress row. Print the
            // description once at stage transitions, not on every tick.
            const bool new_stage=!initialized||stage!=last_stage;
            if(new_stage){
                if(initialized)std::cout<<"\r"<<std::string(std::min(previous[0].size(),columns),' ')<<"\r\n";
                std::cout<<lines[1]<<"\n";
            }
            const auto now=Clock::now();
            if(new_stage||final||(lines[0]!=previous[0]&&now-last_plain>=std::chrono::seconds(1))){
                std::cout<<"\r"<<lines[0];
                if(!new_stage&&previous[0].size()>lines[0].size())
                    std::cout<<std::string(std::min(previous[0].size(),columns)-std::min(lines[0].size(),columns),' ');
                std::cout.flush();last_plain=now;
                previous[0]=lines[0];
            }
            if(final)std::cout<<"\n"<<lines[2]<<"\n";
        }
        if(vt)previous=lines;
        width=columns;last_stage=stage;initialized=true;
    }
};
int render_self_test(){
    const Lines a{"ROOTS [===---] 50%","Encoding","tile 2"};
    const Lines b{"ROOTS [====--] 66%","Encoding","tile 3"};
    if(!patch_rows(a,a).empty())return 1;
    const auto delta=patch_rows(a,b);
    if(delta.find("Encoding")!=std::string::npos||delta.find("\x1b[2K")!=std::string::npos||
       delta.find('\n')!=std::string::npos||delta.find("tile 3")==std::string::npos)return 1;
    auto shorter=b;shorter[2]="ok";
    if(patch_rows(b,shorter)!="\x1b[1A\rok\x1b[K\r\x1b[1B")return 1;
    if(patch_rows(a,a,true).empty()||clip("abcde",1)!=".")return 1;
    std::cout<<"roots_progress_render_self_test=yes changed_rows_only=yes no_clear_before_write=yes stable_cursor=yes\n";
    return 0;
}
void render(State& s,Clock::time_point started,Renderer& renderer,bool final=false,bool success=false){
    std::unique_lock<std::mutex> guard(s.mutex);
    CONSOLE_SCREEN_BUFFER_INFO info{};size_t width=100;
    if(GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE),&info))
        width=static_cast<size_t>(std::max<int>(1,info.srWindow.Right-info.srWindow.Left));
    double secs=std::chrono::duration<double>(Clock::now()-started).count();
    uint64_t d=s.done,t=s.total,active=0,complete=0;
    if(s.stage==4){
        d=t=0;
        for(auto& pair:s.matrices){auto& m=pair.second;d+=std::min(m.done,m.total);t+=m.total;
            if(m.state=="encoding")++active;if(m.state=="complete")++complete;}
    }
    if(final&&success)d=t=1;
    size_t bw=std::max<size_t>(8,std::min<size_t>(30,width/4));
    std::string bar(bw,'-');
    if(t){auto n=static_cast<size_t>(bw*std::min(1.,double(d)/double(t)));std::fill_n(bar.begin(),n,'=');}
    else if(!final)bar[0]='>'; // no artificial animation while waiting
    std::ostringstream top;top<<"ROOTS ["<<bar<<"] ";
    if(final)top<<(success?"COMPLETE":"FAILED");
    else if(t)top<<std::fixed<<std::setprecision(0)<<100.*std::min(1.,double(d)/double(t))<<"% stage";
    else top<<"working";
    top<<" | "<<s.stage<<"/"<<s.count<<" "<<s.title<<" | "<<duration(secs);
    std::string desc=s.units.empty()?s.detail:s.units;
    if(s.stage==4){
        desc=std::to_string(active)+" active | "+std::to_string(complete)+"/"+std::to_string(s.matrices.size())+" matrices | "+std::to_string(d)+"/"+std::to_string(t)+" verified tiles";
        for(auto& pair:s.matrices){auto& m=pair.second;if(m.state=="encoding"){desc+=" | "+m.name+" "+m.phase;break;}}
    }else if(t>0&&!final){
        if(s.unit_kind=="bytes")desc+=" | "+std::to_string(d/1048576)+"/"+std::to_string(t/1048576)+" MiB";
        else desc+=" | "+std::to_string(d)+"/"+std::to_string(t)+" "+s.unit_kind;
    }
    std::string last=s.activity.empty()?s.detail:s.activity;
    if(final){if(!s.error.empty())last=s.error;else if(success)last="Model "+s.completed;else if(!s.last.empty())last=s.last;}
    const Lines lines{clip(top.str(),width),clip(desc,width),clip(last,width)};
    const auto stage=s.stage;
    guard.unlock(); // Never block the native output reader on console I/O.
    renderer.write(lines,width,stage,final);
}
int run(int argc,wchar_t** argv){
    if(argc==2&&std::wstring(argv[1])==L"--self-test-render")return render_self_test();
    if(argc==2&&std::wstring(argv[1])==L"--self-test-argv")return argv_self_test();
    if(argc<2){std::cerr<<"Usage: roots-progress PLANNER [arguments]\n";return 2;}
    std::vector<const wchar_t*> args{L"python",L"-u"};
    for(int i=1;i<argc;++i)args.push_back(argv[i]);args.push_back(nullptr);
    HANDLE console=GetStdHandle(STD_OUTPUT_HANDLE);DWORD mode=0;
    bool interactive=GetConsoleMode(console,&mode)!=0;
    bool compile=argc>=3&&(std::wstring(argv[2])==L"compile"||std::wstring(argv[2])==L"prepare"||std::wstring(argv[2])==L"optimize"||std::wstring(argv[2])==L"requalify");
    for(int i=2;i<argc;++i)if(std::wstring(argv[i])==L"--help"||std::wstring(argv[i])==L"-h")compile=false;
    if(!interactive||!compile||GetEnvironmentVariableW(L"ROOTS_NO_PROGRESS",nullptr,0)){
        return run_plain(args);
    }
    bool vt=SetConsoleMode(console,mode|ENABLE_VIRTUAL_TERMINAL_PROCESSING)!=0;
    struct Restore{HANDLE h;DWORD mode;~Restore(){SetConsoleMode(h,mode);SetConsoleCtrlHandler(control,FALSE);}} restore{console,mode};
    SetConsoleCtrlHandler(control,TRUE);
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    HANDLE read=nullptr,write=nullptr;
    if(!CreatePipe(&read,&write,&sa,0))return 1;
    Handle reader(read),writer(write);
    if(!SetHandleInformation(reader.h,HANDLE_FLAG_INHERIT,0))return 1;
    Handle job(CreateJobObjectW(nullptr,nullptr));
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if(!job.h||!SetInformationJobObject(job.h,JobObjectExtendedLimitInformation,&limits,sizeof(limits)))return 1;
    Handle input(CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,nullptr));
    if(input.h==INVALID_HANDLE_VALUE)return 1;
    STARTUPINFOW startup{};startup.cb=sizeof(startup);startup.dwFlags=STARTF_USESTDHANDLES;
    startup.hStdInput=input.h;startup.hStdOutput=writer.h;startup.hStdError=writer.h;
    auto command=command_line(args);
    PROCESS_INFORMATION pi{};
    SetEnvironmentVariableW(L"ROOTS_PROGRESS",L"1");SetEnvironmentVariableW(L"PYTHONIOENCODING",L"utf-8");
    if(!CreateProcessW(nullptr,command.data(),nullptr,nullptr,TRUE,CREATE_SUSPENDED|CREATE_NEW_PROCESS_GROUP,nullptr,nullptr,&startup,&pi)){
        std::cerr<<"Could not start Python planner: "<<GetLastError()<<"\n";return 1;
    }
    Handle process(pi.hProcess),thread(pi.hThread);
    if(!AssignProcessToJobObject(job.h,process.h)||ResumeThread(thread.h)==DWORD(-1)){
        TerminateProcess(process.h,1);WaitForSingleObject(process.h,INFINITE);return 1;
    }
    writer.close();input.close();
    State state;
    std::thread drain([&]{
        char buffer[4096];DWORD got=0;std::string pending;
        while(ReadFile(reader.h,buffer,sizeof(buffer),&got,nullptr)&&got){
            pending.append(buffer,got);size_t start=0;
            for(;;){auto end=pending.find('\n',start);if(end==std::string::npos)break;
                state.consume(pending.substr(start,end-start));start=end+1;}
            pending.erase(0,start);
            if(pending.size()>65536)pending.erase(0,pending.size()-65536);
        }
        if(!pending.empty())state.consume(pending);
    });
    auto start=Clock::now(),last=start-std::chrono::seconds(10);
    Renderer renderer(vt);
    if(vt)std::cout<<"\n\n\n"<<std::flush;
    render(state,start,renderer);
    for(;;){
        if(WaitForSingleObject(process.h,125)!=WAIT_TIMEOUT)break;
        if(cancelled){TerminateJobObject(job.h,130);WaitForSingleObject(process.h,INFINITE);break;}
        auto now=Clock::now();
        if(now-last>=std::chrono::milliseconds(250)){render(state,start,renderer);last=now;}
    }
    DWORD code=1;GetExitCodeProcess(process.h,&code);
    // Closing job also closes any orphaned worker pipe writers.
    job.close();drain.join();
    bool ok=code==0&&!state.receipt.empty()&&!state.completed.empty();
    render(state,start,renderer,true,ok);
    if(!state.receipt.empty())std::cout<<state.receipt<<"\n";
    if(!ok&&!state.error.empty())std::cerr<<safe(state.error)<<"\n";
    if(cancelled)std::cerr<<"Compilation cancelled; unpublished attempt retained for inspection.\n";
    return cancelled?130:ok?0:code?static_cast<int>(code):1;
}
}
#ifdef ROOTS_UNIFIED_CLI
namespace {
namespace fs=std::filesystem;
fs::path module_path(){
    std::vector<wchar_t> b(32768);
    const auto n=GetModuleFileNameW(nullptr,b.data(),static_cast<DWORD>(b.size()));
    if(!n||n>=b.size())throw std::runtime_error("cannot resolve roots.exe location");
    return fs::path(std::wstring(b.data(),n));
}
fs::path find_root(fs::path p){
    for(;!p.empty();){
        if(fs::is_regular_file(p/"roots.cmd")&&fs::is_directory(p/"native"))return p;
        auto parent=p.parent_path();if(parent==p)break;p=std::move(parent);
    }
    return {};
}
int native_child(const fs::path& path,int argc,wchar_t** argv,int first){
    if(!fs::is_regular_file(path)){
        std::wcerr<<L"Roots native component not built: "<<path.wstring()<<L'\n';return 1;
    }
    auto exe=path.wstring();std::vector<const wchar_t*> args{exe.c_str()};
    for(int i=first;i<argc;++i)args.push_back(argv[i]);
    args.push_back(nullptr);return run_plain(args);
}
#include "roots-native-run.h"
int unified(int argc,wchar_t** argv){
    auto bin=module_path().parent_path(),root=find_root(bin);
    if(argc<2||std::wstring(argv[1])==L"--help"||std::wstring(argv[1])==L"-h"){
        std::cout<<"roots.exe compile MODEL.gguf [options] (adaptive resident RCT by default)\n"
            <<"  --legacy-compile selects the previous limited-matrix compiler\n"
            <<"roots.exe compile-compute --model MODEL.gguf|MODEL.rootsmap [--device N] [--plan-only]\n"
            <<"roots.exe rootsmap MODEL.gguf [--check | --repair] [--map PATH]\n"
            <<"roots.exe model-cache [DIRECTORY]\n"
            <<"roots.exe models [--json]\n"
            <<"roots.exe check NAME [--full] (compare compiled and original model)\n"
            <<"roots.exe pack [NAME] [--name NAME] (publish existing plan as one .rct file)\n"
            <<"roots.exe serve --model MODEL.gguf [--elastic-kv] [--attention stock|recursive|mesh] [--verbose] [--port N]\n"
            <<"roots.exe serve [NAME] [--threads N] [--port N] [--auth none|key] (compiled model)\n"
            <<"roots.exe requalify --plan PLAN [--rax auto|all|q6|off]\n"
            <<"roots.exe run --model MODEL.gguf|MODEL.rootsmap [--prompt TEXT | --interactive] [--benchmark N] [--check-args] (native C++)\n"
            <<"roots.exe run --plan PLAN [--rax all|q6|off|plan] (legacy plan orchestration)\n"
            <<"roots.exe rct [native RCT engine options]\n"
            <<"roots.exe rax-host [native RAX host arguments]\n"
            <<"roots.exe runtime [native assembly and mixed runtime commands]\n"
            <<"roots.exe self-test | --self-test-argv | --self-test-render\n"
            <<"Raw GGUF run is entirely C++; legacy compilation/plan management still uses the existing planner.\n";
        return 0;
    }
    auto action=std::wstring(argv[1]);
    if(action==L"--native-run-fixture")return native_run::fixture(argc,argv);
    if(action==L"--self-test-native-run")return native_run::self_test();
    if(action==L"run"){
        // Never send a raw GGUF run through the legacy Python planner.
        bool legacy_plan=false,raw_model=false;
        for(int i=2;i<argc;++i){
            const std::wstring_view a=argv[i];
            if(a==L"--model"||a.rfind(L"--model=",0)==0)raw_model=true;
            if(a==L"--plan"||a.rfind(L"--plan=",0)==0||a==L"--name"||a.rfind(L"--name=",0)==0)legacy_plan=true;
        }
        if(raw_model||!legacy_plan)return native_run::run(argc,argv,bin,root);
    }
    if(action==L"--self-test-render"||action==L"--self-test-argv")return run(argc,argv);
    if(action==L"rct"){
        auto rct=bin/"roots-rct.exe";
        if(!fs::is_regular_file(rct)&&!root.empty())rct=root/"build"/"rct"/"Release"/"roots-rct.exe";
        return native_child(rct,argc,argv,2);
    }
    if(action==L"compile-compute"){
        const auto host=bin/"roots-rax-host.exe";
        if(!fs::is_regular_file(host)){
            std::wcerr<<L"Roots native component not built: "<<host.wstring()<<L'\n';return 1;
        }
        const auto exe=host.wstring();
        std::vector<const wchar_t*> args{exe.c_str(),L"--compile-compute"};
        for(int i=2;i<argc;++i)args.push_back(argv[i]);
        args.push_back(nullptr);
        return run_plain(args);
    }
    if(action==L"rax-host")return native_child(bin/"roots-rax-host.exe",argc,argv,2);
    if(action==L"runtime"){
        auto runtime=bin/"roots-runtime-cli.exe";
        if(!fs::is_regular_file(runtime)&&!root.empty())runtime=root/"build"/"roots-runtime"/"Release"/"roots-runtime-cli.exe";
        if(!fs::is_regular_file(runtime)&&!root.empty())runtime=root/"build"/"roots-runtime"/"roots-runtime-cli.exe";
        return native_child(runtime,argc,argv,1);
    }
    std::wstring planner;
    std::vector<wchar_t> env(32768);
    auto n=GetEnvironmentVariableW(L"ROOTS_MODEL_PLANNER",env.data(),static_cast<DWORD>(env.size()));
    if(n&&n<env.size())planner.assign(env.data(),n);
    else if(!root.empty())planner=(root/"scripts"/"roots-model.py").wstring();
    if(planner.empty()||!fs::is_regular_file(fs::path(planner))){
        std::cerr<<"Cannot locate scripts/roots-model.py; set ROOTS_MODEL_PLANNER to its full path.\n";return 1;
    }
    std::vector<wchar_t*> forwarded{argv[0],planner.data()};
    for(int i=1;i<argc;++i)forwarded.push_back(argv[i]);
    forwarded.push_back(nullptr);
    return run(argc+1,forwarded.data());
}
}
int wmain(int argc,wchar_t** argv)try{return unified(argc,argv);}
catch(const std::exception& e){std::cerr<<"roots: "<<e.what()<<'\n';return 1;}
#else
int wmain(int argc,wchar_t** argv){return run(argc,argv);}
#endif


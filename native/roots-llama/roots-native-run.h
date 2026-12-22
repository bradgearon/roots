// Native Windows front end to the existing retained C++ RAX wire API.
// Included inside the unified CLI namespace, after Handle/quote/module_path.
// No interpreter, HTTP listener, model reload, or second inference path.
namespace native_run {
using Fields=std::map<std::string,std::string>;
static std::string utf8(std::wstring_view s){
    if(s.empty())return {};
    if(s.size()>INT_MAX)throw std::runtime_error("argument too long");
    const int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s.data(),int(s.size()),nullptr,0,nullptr,nullptr);
    if(!n)throw std::runtime_error("invalid Unicode argument");
    std::string out(n,'\0');
    if(!WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,s.data(),int(s.size()),out.data(),n,nullptr,nullptr))
        throw std::runtime_error("Unicode conversion failed");
    return out;
}
static std::wstring env(const wchar_t* name){
    const auto n=GetEnvironmentVariableW(name,nullptr,0);
    if(!n)return {};
    std::wstring v(n,L'\0');const auto got=GetEnvironmentVariableW(name,v.data(),n);
    if(got>=n)throw std::runtime_error("environment changed during read");
    v.resize(got);return v;
}
struct Environment {
    std::map<std::wstring,std::wstring> old;
    void set(const wchar_t* key,const std::wstring& value){
        if(!old.count(key))old.emplace(key,env(key));
        if(value.empty()&&env(key).empty())return;
        if(!SetEnvironmentVariableW(key,value.empty()?nullptr:value.c_str()))
            throw std::runtime_error("cannot set native runtime environment");
    }
    ~Environment(){for(const auto& kv:old)SetEnvironmentVariableW(kv.first.c_str(),kv.second.empty()?nullptr:kv.second.c_str());}
};
static std::uint64_t integer(std::wstring_view s,std::uint64_t maximum,const char* name){
    std::uint64_t n=0;
    if(s.empty())throw std::runtime_error(std::string("missing ")+name);
    for(auto c:s){
        if(c<L'0'||c>L'9'||std::uint64_t(c-L'0')>maximum||n>(maximum-std::uint64_t(c-L'0'))/10)
            throw std::runtime_error(std::string("invalid ")+name);
        n=n*10+std::uint64_t(c-L'0');
    }
    return n;
}
struct Options {
    fs::path model,host,fabric_observe,web_spool,room_dir;
    bool web_auto=false;
    unsigned fabric_interval_ms=2000;
    std::wstring selection=L"gpu@auto+elastic+workers",mode=L"chat",prompt=L"Write a short C++ hello world.";
    std::wstring memo,partial,attention,seed,temperature,top_p,top_k,familiar;
    bool kv_publish_async=false,mesh_value_early=false;
    unsigned layers=30,context=0,threads=20,batch=24,tokens=0,benchmark=0,routed_prefill_width=0;
    bool interactive=false,meow=false,meow_think=false,elastic=false,verbose=false,has_prompt=false,has_memo=false,has_partial=false,check_args=false,check_model=false,accept_cache_upgrade=false,greedy=false,full_sample=false,anchored=false;
};
static void help(){
    std::cout<<"roots run --model MODEL.gguf|MODEL.rootsmap [--interactive | --prompt TEXT | --benchmark N]\n"
        <<"  --meow: docked interactive input; send user updates during generation\n"
        <<"  --web-spool DIR [--web-auto]: native /search and /fetch, optional model-initiated web requests\n"
        <<"  --fabric-observe FILE --fabric-interval-ms N: bounded local Fabric JSONL observations (MEOW chat only)\n"
        <<"  --room-dir DIR: attach to an owner-registered live Lotus room (MEOW chat)\n"
        <<"  --meow-think: experimental bounded internal thoughts (requires --meow)\n"
        <<"  Default: interactive; --check-args reports options; --check-model validates the model path without loading it.\n"
        <<"  --elastic-kv --context N --tokens N|auto --prompt-mode chat|raw|formatted\n"
        <<"  --gpu-layers N --threads N --threads-batch N --selection ROUTE --host EXE\n"
        <<"  --operation-memo-mib N --partial-memo-mib N --attention stock|recursive|mesh --verbose\n"
        <<"  --kv-publish-async --mesh-value-early (independent experimental mesh switches)\n"
        <<"  --routed-prefill-width N (1..32, default 8; 1 selects serial prefill)\n"
        <<"  --seed N | --temperature N | --top-p N | --top-k N (0 disables top-k)\n"
        <<"  --greedy (exact replay) | --sample (default) | --anchored (deterministic variants)\n"
        <<"  --familiar 0..100: how often sampling stays on earlier answers it could leave (default 50; 0 is plain sampling)\n"
        <<"  Benchmarks default to greedy unless sampling is explicitly requested.\n"
        <<"Native C++ console and retained C++ RAX host; no Python required.\n";
}
static Options parse(int argc,wchar_t** argv){
    Options o;
    for(int i=2;i<argc;++i){
        std::wstring key=argv[i],inline_value;const auto eq=key.find(L'=');
        const bool assigned=eq!=std::wstring::npos;
        if(assigned){inline_value=key.substr(eq+1);key.resize(eq);}
        auto value=[&]()->std::wstring{
            // PowerShell can omit a null variable entirely. Never consume
            // the following switch as a path or other option value. Literal
            // values beginning with "--" can use --option=VALUE instead.
            if(assigned){
                if(inline_value.empty())throw std::runtime_error("empty value for "+utf8(key));
                return inline_value;
            }
            if(i+1>=argc||std::wstring_view(argv[i+1]).empty()||
               std::wstring_view(argv[i+1]).rfind(L"--",0)==0)
                throw std::runtime_error("missing value for "+utf8(key)+" (use --option=VALUE; check empty shell variables)");
            return argv[++i];
        };
        auto number=[&](unsigned min,unsigned max,const char* name){
            const auto n=integer(value(),max,name);
            if(n<min)throw std::runtime_error(std::string("invalid ")+name);
            return unsigned(n);
        };
        if(key==L"--model")o.model=value();
        else if(key==L"--host")o.host=value();
        else if(key==L"--room-dir"){o.room_dir=value();if(o.room_dir.empty())throw std::runtime_error("empty room directory");}
        else if(key==L"--web-spool"){o.web_spool=value();if(o.web_spool.empty())throw std::runtime_error("empty web spool");}
        else if(!assigned&&key==L"--web-auto")o.web_auto=true;
        else if(key==L"--fabric-observe"){o.fabric_observe=value();if(o.fabric_observe.empty())throw std::runtime_error("empty Fabric observation path");}
        else if(key==L"--fabric-interval-ms")o.fabric_interval_ms=number(500,60000,"Fabric interval");
        else if(key==L"--selection")o.selection=value();
        else if(key==L"--prompt"){o.prompt=value();o.has_prompt=true;}
        else if(key==L"--prompt-mode")o.mode=value();
        else if(key==L"--seed"){o.seed=value();integer(o.seed,UINT32_MAX-1,"sampling seed");}
        else if(key==L"--temperature"||key==L"--top-p"){
            const auto v=value();
            // Validate decimal syntax without depending on the user's locale.
            bool digit=false,point=false;double n=0,scale=1;
            for(auto c:v){
                if(c==L'.'&&!point){point=true;continue;}
                if(c<L'0'||c>L'9')throw std::runtime_error("invalid sampling decimal");
                digit=true;
                if(point){scale*=0.1;n+=(c-L'0')*scale;}else n=n*10+(c-L'0');
                if(n>100)throw std::runtime_error("sampling decimal out of range");
            }
            if(!digit||(key==L"--top-p"&&(n<0.000001||n>1)))throw std::runtime_error("invalid sampling decimal");
            (key==L"--temperature"?o.temperature:o.top_p)=v;
        }
        else if(key==L"--top-k"){o.top_k=value();integer(o.top_k,1048576,"top-k");}
        else if(key==L"--familiar"){o.familiar=value();integer(o.familiar,100,"familiar percentage");}
        else if(!assigned&&key==L"--anchored")o.anchored=true;
        else if(!assigned&&key==L"--greedy")o.greedy=true;
        else if(!assigned&&key==L"--sample")o.full_sample=true;
        else if(key==L"--gpu-layers")o.layers=number(1,INT_MAX,"GPU layers");
        else if(key==L"--context")o.context=number(128,131072,"context");
        else if(key==L"--threads")o.threads=number(1,128,"threads");
        else if(key==L"--threads-batch")o.batch=number(1,128,"batch threads");
        else if(key==L"--routed-prefill-width")o.routed_prefill_width=number(1,32,"routed prefill width");
        else if(key==L"--benchmark")o.benchmark=number(1,20,"benchmark");
        else if(key==L"--tokens"){const auto v=value();o.tokens=v==L"auto"||v==L"-1"?0:unsigned(integer(v,131072,"tokens"));}
        else if(key==L"--operation-memo-mib"){o.memo=value();integer(o.memo,UINT64_MAX/(1ull<<20),"operation memo MiB");o.has_memo=true;}
        else if(key==L"--partial-memo-mib"){o.partial=value();integer(o.partial,UINT64_MAX/(1ull<<20),"partial memo MiB");o.has_partial=true;}
        else if(key==L"--attention"){o.attention=value();if(o.attention!=L"stock"&&o.attention!=L"recursive"&&o.attention!=L"mesh")throw std::runtime_error("invalid attention policy");}
        else if(key==L"--rax"){auto v=value();if(v!=L"plan"&&v!=L"all")throw std::runtime_error("raw RAX requires --rax plan or all");}
        else if(!assigned&&key==L"--check-args")o.check_args=true;
        else if(!assigned&&key==L"--check-model")o.check_model=true;
        else if(!assigned&&key==L"--accept-cache-upgrade")o.accept_cache_upgrade=true;
        else if(!assigned&&key==L"--interactive")o.interactive=true;
        else if(!assigned&&key==L"--meow"){o.meow=true;o.interactive=true;}
        else if(!assigned&&key==L"--meow-think")o.meow_think=true;
        else if(!assigned&&key==L"--elastic-kv")o.elastic=true;
        else if(!assigned&&key==L"--kv-publish-async")o.kv_publish_async=true;
        else if(!assigned&&key==L"--mesh-value-early")o.mesh_value_early=true;
        else if(!assigned&&(key==L"--verbose"||key==L"-v"))o.verbose=true;
        else throw std::runtime_error("unsupported native run option: "+utf8(key));
    }
    if(o.web_auto&&o.web_spool.empty())
        throw std::runtime_error("--web-auto requires a nonempty --web-spool DIR");
    if(!o.web_spool.empty()&&!o.meow)
        throw std::runtime_error("--web-spool requires --meow (parsed meow=no; check missing option values)");
    if(!o.web_spool.empty()&&o.mode!=L"chat")
        throw std::runtime_error("--web-spool requires --prompt-mode chat (parsed mode="+utf8(o.mode)+")");
    if(!o.fabric_observe.empty()&&(!o.meow||o.mode!=L"chat"))throw std::runtime_error("--fabric-observe requires --meow and chat mode");
    if(!o.room_dir.empty()&&(!o.meow||o.mode!=L"chat"))throw std::runtime_error("--room-dir requires MEOW chat");
    if(o.meow_think&&!o.meow)throw std::runtime_error("--meow-think requires --meow");
    if(o.model.empty())throw std::runtime_error("--model GGUF or RootsMap is required");
    if(o.interactive&&(o.has_prompt||o.benchmark))throw std::runtime_error("--interactive conflicts with --prompt or --benchmark");
    if(o.has_prompt&&o.prompt.empty())throw std::runtime_error("--prompt requires nonempty text");
    // Never silently generate the benchmark prompt for an ordinary run.
    if(!o.has_prompt&&!o.benchmark)o.interactive=true;
    if(o.mode!=L"chat"&&o.mode!=L"raw"&&o.mode!=L"formatted")throw std::runtime_error("invalid prompt mode");
    if(o.selection.empty())throw std::runtime_error("empty selection");
    if(!o.context)o.context=o.elastic?8192:2048;
    if(o.tokens>o.context)throw std::runtime_error("token budget exceeds context");
    const bool custom=!o.temperature.empty()||!o.top_p.empty()||!o.top_k.empty();
    if((o.greedy&&(!o.seed.empty()||o.full_sample||o.anchored||custom))||
       (o.anchored&&(o.full_sample||custom)))throw std::runtime_error("conflicting sampling modes");
    // Interactive and prompt runs default to full sampling; only benchmark
    // runs default to deterministic replay unless explicitly overridden.
    if(o.benchmark&&o.seed.empty()&&!o.full_sample&&!o.anchored&&!custom)o.greedy=true;
    if(!o.familiar.empty()&&(o.greedy||o.anchored))throw std::runtime_error("--familiar requires --sample");
    // Ordinary sampling stays on text the memo already holds about half
    // the time it would leave it. A fixed seed or benchmark stays plain.
    if(o.familiar.empty())o.familiar=o.greedy||o.anchored||o.benchmark||!o.seed.empty()?L"0":L"50";
    return o;
}
static void print_options(const Options& o){
    std::cout<<" ROOTS / options  |  mode="<<(o.meow?"meow":o.interactive?"interactive":o.benchmark?"benchmark":"prompt")
        <<"  |  context="<<o.context<<"  |  elastic_kv="<<(o.elastic?"yes":"no")
        <<"  |  prompt_mode="<<utf8(o.mode)<<"  |  explicit_prompt="<<(o.has_prompt?"yes":"no")
        <<"  |  prompt_bytes="<<(o.interactive?0:utf8(o.prompt).size())
        <<"  |  sampling="<<(o.greedy?"greedy":o.anchored?"anchored":"sample")
        <<"  |  seed="<<(o.greedy?"none":o.seed.empty()?"auto":utf8(o.seed))
        <<"  |  familiar="<<utf8(o.familiar)
        <<"  |  room="<<(o.room_dir.empty()?"no":"yes")
        <<"  |  web_spool="<<(o.web_spool.empty()?"no":"yes")
        <<"  |  web_auto="<<(o.web_auto?"yes":"no")<<"\n"<<std::flush;
}
// Report the actual UTF-16 argument, including invisible shell characters.
static std::string path_display(std::wstring_view input){
    std::wstring escaped;
    for(wchar_t c:input){
        if(c<32||c==127||c==0x00a0||c==0x200b||c==0xfeff){
            constexpr wchar_t digits[]=L"0123456789abcdef";
            escaped+=L"\\u";
            for(int shift=12;shift>=0;shift-=4)escaped+=digits[(unsigned(c)>>shift)&15];
        }else if(c==L'"')escaped+=L"\\\"";
        else escaped+=c;
    }
    return "\""+utf8(escaped)+"\"";
}
static bool argument_edge(wchar_t c){
    return c==L' '||c==L'\t'||c==L'\r'||c==L'\n'||c==0x00a0||c==0x200b||c==0xfeff;
}
static std::wstring clean_model_argument(std::wstring s){
    auto trim=[&](){
        while(!s.empty()&&argument_edge(s.front()))s.erase(0,1);
        while(!s.empty()&&argument_edge(s.back()))s.pop_back();
    };
    trim();
    // A literal PowerShell continuation character can leak through a
    // wrapper. Only strip it at the argument edge, never inside a name.
    if(!s.empty()&&s.back()==wchar_t(0x60)){s.pop_back();trim();}
    if(s.size()>=2&&s.front()==L'"'&&s.back()==L'"'){
        s=s.substr(1,s.size()-2);trim();
    }
    return s;
}
struct ModelPathProbe{
    fs::path absolute;
    std::string error;
    bool ok=false;
};
static ModelPathProbe probe_model_path(const std::wstring& value){
    ModelPathProbe result;
    if(value.empty()){result.error="empty model path";return result;}
    if(std::any_of(value.begin(),value.end(),[](wchar_t c){return c<32||c==L'"';})){
        result.error="control character or literal quote in model argument";return result;
    }
    std::error_code ec;
    result.absolute=fs::absolute(fs::path(value),ec);
    if(ec){result.error="cannot resolve absolute path: "+ec.message()+" ("+std::to_string(ec.value())+")";return result;}
    if(_wcsicmp(result.absolute.extension().c_str(),L".gguf")&&_wcsicmp(result.absolute.extension().c_str(),L".rootsmap")){
        result.error="expected .gguf or .rootsmap extension; received "+path_display(result.absolute.extension().wstring());return result;
    }
    // Readable regular disk files are the actual requirement. Do not
    // reject a usable model solely on std::filesystem's classification
    // of a reparse point, mounted volume or redirected filesystem.
    Handle file(CreateFileW(result.absolute.c_str(),GENERIC_READ,
        FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr));
    if(file.h==INVALID_HANDLE_VALUE){
        const DWORD error=GetLastError();
        result.error="cannot open model for reading: Win32 "+std::to_string(error)+
            " ("+std::error_code(int(error),std::system_category()).message()+")";
        return result;
    }
    if(GetFileType(file.h)!=FILE_TYPE_DISK){result.error="model is not a disk file";return result;}
    result.ok=true;return result;
}
static fs::path resolve_model_path(const fs::path& supplied,bool report=true){
    const auto raw=supplied.wstring();
    auto original=probe_model_path(raw);
    if(original.ok)return original.absolute;
    const auto clean=clean_model_argument(raw);
    // Preserve exact filenames whenever they work. No fuzzy matching,
    // directory scanning, extension guessing or model substitution.
    std::string detail="model argument "+path_display(raw)+"; "+original.error;
    if(!original.absolute.empty())detail+="; resolved "+path_display(original.absolute.wstring());
    if(clean!=raw&&!clean.empty()){
        auto normalized=probe_model_path(clean);
        if(normalized.ok){
            if(report)std::cerr<<" ROOTS / normalized model argument "<<path_display(raw)
                <<" -> "<<path_display(normalized.absolute.wstring())<<'\n';
            return normalized.absolute;
        }
        detail+="; normalized candidate "+path_display(clean)+": "+normalized.error;
    }
    throw std::runtime_error(detail);
}
static fs::path locate_host(const Options& o,const fs::path& bin,const fs::path& root){
    if(!o.host.empty()){
        if(!fs::is_regular_file(o.host))throw std::runtime_error("specified RAX host does not exist");
        return fs::absolute(o.host);
    }
    // A CLI built in an explicitly configured directory must use the
    // host from that same build, not a stale rax-live/rct executable.
    const auto sibling=bin/"roots-rax-host.exe";
    if(fs::is_regular_file(sibling))return fs::absolute(sibling);
    if(o.meow)throw std::runtime_error("MEOW requires roots-rax-host.exe beside roots.exe; build both targets or pass --host EXE");
    for(const auto& build:{bin,bin.parent_path()}){
        if(fs::is_regular_file(build/"CMakeCache.txt"))
            throw std::runtime_error("matching RAX host missing; build roots-rax-host in "+utf8(build.wstring())+" or pass --host");
    }
    if(!root.empty())for(const auto* dir:{"rax-live","rct"}){
        const auto build=root/"build"/dir;
        for(const auto& candidate:{build/"Release"/"roots-rax-host.exe",build/"roots-rax-host.exe"})
            if(fs::is_regular_file(candidate))return fs::absolute(candidate);
        if(fs::is_regular_file(build/"CMakeCache.txt"))
            throw std::runtime_error("configured RAX host missing; build roots-rax-host in "+utf8(build.wstring()));
    }
    throw std::runtime_error("roots-rax-host.exe missing; build it or pass --host");
}
static std::string hex(std::string_view s){
    static constexpr char digits[]="0123456789abcdef";
    std::string out;out.reserve(s.size()*2);
    for(unsigned char c:s){out+=digits[c>>4];out+=digits[c&15];}
    return out;
}
static std::string unhex(std::string_view s){
    if(s=="-")return {};
    if(s.size()%2)throw std::runtime_error("invalid native hex payload");
    auto digit=[](char c)->unsigned{
        if(c>='0'&&c<='9')return unsigned(c-'0');
        if(c>='a'&&c<='f')return unsigned(c-'a'+10);
        throw std::runtime_error("invalid native hex payload");
    };
    std::string out(s.size()/2,'\0');
    for(std::size_t i=0;i<out.size();++i)out[i]=char(digit(s[2*i])*16+digit(s[2*i+1]));
    return out;
}
static std::string json_string(std::string_view s){
    std::string out="\"";
    for(unsigned char c:s){
        if(c=='"'||c=='\\'){out+='\\';out+=char(c);}
        else if(c<32){out+="\\u00";out+=hex(std::string_view(reinterpret_cast<const char*>(&c),1));}
        else out+=char(c);
    }
    return out+'"';
}
static std::string history_json(const std::vector<std::string>& turns,std::string_view runtime_prefix={}){
    std::string out="[";
    for(std::size_t i=0;i<turns.size();++i){
        if(i)out+=',';
        out+="{\"role\":\"";out+=(i%2?"assistant":"user");
        out+="\",\"content\":"+json_string(turns[i]);
        // The host applies this once to the first retained user turn,
        // even if older complete pairs have to be dropped for context.
        if(!i&&!runtime_prefix.empty())out+=",\"runtime_prefix\":"+json_string(runtime_prefix);
        out+="}";
    }
    return out+"]";
}
static Fields fields(const std::string& line){
    Fields result;std::istringstream in(line);std::string part;in>>part;
    while(in>>part){const auto at=part.find('=');if(at!=std::string::npos)result.emplace(part.substr(0,at),part.substr(at+1));}
    return result;
}
static std::string get(const Fields& f,const char* k,const char* fallback=""){
    const auto it=f.find(k);return it==f.end()?fallback:it->second;
}
static std::uint64_t u64(const Fields& f,const char* k){
    const auto s=get(f,k,"0");std::uint64_t n=0;
    for(char c:s){if(c<'0'||c>'9'||n>(UINT64_MAX-unsigned(c-'0'))/10)throw std::runtime_error("invalid native counter");n=n*10+unsigned(c-'0');}
    return n;
}
static double real(const Fields& f,const char* k){return std::stod(get(f,k,"0"));}
static bool prefix(const std::string& s,const char* p){return s.rfind(p,0)==0;}
static void write_all(HANDLE file,std::string_view data){
    while(!data.empty()){
        const auto count=DWORD(std::min<std::size_t>(data.size(),65536));DWORD wrote=0;
        if(!WriteFile(file,data.data(),count,&wrote,nullptr)||!wrote)throw std::runtime_error("native pipe write failed");
        data.remove_prefix(wrote);
    }
}
struct RequestRejected:std::runtime_error{using std::runtime_error::runtime_error;};
struct Child {
    Handle input,output,process,log;
    fs::path log_path;
    std::string pending,operation_archive_path;
    bool verbose=false,closed=false,ready_announced=false,docked=false;
    Child(const fs::path& host,const Options& o,bool show):verbose(show){
        wchar_t temp[MAX_PATH+1]{},name[MAX_PATH+1]{};
        const auto n=GetTempPathW(MAX_PATH,temp);
        if(!n||n>=MAX_PATH||!GetTempFileNameW(temp,L"rax",0,name))throw std::runtime_error("cannot create native diagnostic log");
        log_path=name;
        SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
        log.h=CreateFileW(name,FILE_APPEND_DATA,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(log.h==INVALID_HANDLE_VALUE)throw std::runtime_error("cannot open native diagnostic log");
        Handle child_in,child_out;
        if(!CreatePipe(&child_in.h,&input.h,&sa,0)||!CreatePipe(&output.h,&child_out.h,&sa,0)||
            !SetHandleInformation(input.h,HANDLE_FLAG_INHERIT,0)||!SetHandleInformation(output.h,HANDLE_FLAG_INHERIT,0))
            throw std::runtime_error("cannot create native transport pipes");
        std::vector<std::wstring> arguments{host.wstring(),o.model.wstring(),std::to_wstring(o.layers),
            std::to_wstring(o.context),std::to_wstring(o.threads),std::to_wstring(o.batch),o.selection};
        if(o.meow)arguments.push_back(L"--meow");
        if(o.meow_think)arguments.push_back(L"--meow-think");
        std::vector<const wchar_t*> argv;for(const auto& a:arguments)argv.push_back(a.c_str());
        argv.push_back(nullptr);auto command=command_line(argv);
        STARTUPINFOW startup{};startup.cb=sizeof(startup);startup.dwFlags=STARTF_USESTDHANDLES;
        startup.hStdInput=child_in.h;startup.hStdOutput=child_out.h;startup.hStdError=log.h;
        PROCESS_INFORMATION pi{};
        if(!CreateProcessW(host.c_str(),command.data(),nullptr,nullptr,TRUE,0,nullptr,nullptr,&startup,&pi))
            throw std::runtime_error("cannot launch native RAX host: "+std::to_string(GetLastError()));
        process.h=pi.hProcess;Handle thread(pi.hThread);
        child_in.close();child_out.close();
    }
    ~Child(){
        // The input EOF is a normal host shutdown signal. On an exceptional
        // path close the output too so the host cannot deadlock writing it.
        input.close();output.close();
        if(process.h&&WaitForSingleObject(process.h,0)==WAIT_TIMEOUT){
            if(WaitForSingleObject(process.h,5000)==WAIT_TIMEOUT){
                TerminateProcess(process.h,1);WaitForSingleObject(process.h,INFINITE);
            }
        }
    }
    bool line(std::string& out){
        for(;;){
            const auto end=pending.find('\n');
            if(end!=std::string::npos){out=pending.substr(0,end);pending.erase(0,end+1);if(!out.empty()&&out.back()=='\r')out.pop_back();return true;}
            char b[16384];DWORD n=0;
            if(!ReadFile(output.h,b,sizeof(b),&n,nullptr)||!n){
                if(pending.empty())return false;out.swap(pending);pending.clear();return true;
            }
            pending.append(b,n);
        }
    }
    void diagnostic(const std::string& s){
        write_all(log.h,s+"\r\n");
        if(prefix(s,"rax_persistent_archive_path "))operation_archive_path=s.substr(std::strlen("rax_persistent_archive_path "));
        if(docked)return;
        if(verbose&&(!ready_announced||prefix(s,"rax_sampling ")||prefix(s,"rax_sampling_branch=")||
            prefix(s,"rax_sampling_backend=")||prefix(s,"rax_attention_request=")||prefix(s,"rax_segment_memo_request=")||prefix(s,"rax_prompt_checkpoint_save=")))std::cerr<<s<<'\n';
        else if(prefix(s,"rax_startup_phase="))std::cout<<" ROOTS / "<<s.substr(18)<<'\n'<<std::flush;
    }
    void send(const std::string& s){write_all(input.h,s+"\n");}
    template<class Sink,class Event> Fields receive_events(const char* expected,Sink&& sink,Event&& event){
        std::string s;
        while(line(s)){
            if(prefix(s,"rax_api_delta ")){sink(unhex(get(fields(s),"content_hex")));continue;}
            event(s);
            if(prefix(s,"rax_api_error ")){
                diagnostic(s);throw RequestRejected(get(fields(s),"code","unknown native request error"));
            }
            if(prefix(s,expected)&&(s.size()==std::strlen(expected)||s[std::strlen(expected)]==' ')){
                diagnostic(s);
                if(prefix(s,"rax_api_ready"))ready_announced=true;
                return fields(s);
            }
            diagnostic(s);
        }
        DWORD code=0;GetExitCodeProcess(process.h,&code);
        throw std::runtime_error("native RAX host exited ("+std::to_string(code)+"); diagnostics: "+utf8(log_path.wstring()));
    }
    template<class Sink> Fields receive(const char* expected,Sink&& sink){return receive_events(expected,sink,[](const std::string&){});}
    Fields status(const char* expected){return receive(expected,[](const std::string&){});}
    int close(){
        send("quit");input.close();
        std::string s;while(line(s))diagnostic(s);
        WaitForSingleObject(process.h,INFINITE);DWORD code=1;GetExitCodeProcess(process.h,&code);closed=true;
        return int(code);
    }
};
// Preserve UTF-8 codepoints across token boundaries and filter terminal
// control sequences. The wire can split any multibyte character.
class Stream {
    std::string pending_;
public:
    void push(std::string_view data,bool final=false){
        pending_.append(data);std::size_t i=0;
        while(i<pending_.size()){
            const auto c=static_cast<unsigned char>(pending_[i]);
            unsigned n=c<128?1:c>=0xc2&&c<=0xdf?2:c>=0xe0&&c<=0xef?3:c>=0xf0&&c<=0xf4?4:0;
            if(n&&i+n>pending_.size()&&!final)break;
            if(!n||i+n>pending_.size()){std::cout<<"\xef\xbf\xbd";++i;continue;}
            std::uint32_t cp=n==1?c:c&((1u<<(7-n))-1);
            bool ok=true;for(unsigned j=1;j<n;++j){const auto b=static_cast<unsigned char>(pending_[i+j]);if((b&0xc0)!=0x80){ok=false;break;}cp=(cp<<6)|(b&63);}
            if(!ok||(n==2&&cp<128)||(n==3&&cp<2048)||(n==4&&cp<65536)||(cp>=0xd800&&cp<=0xdfff)||cp>0x10ffff){
                std::cout<<"\xef\xbf\xbd";++i;continue;
            }
            if(cp==9||cp==10||(cp>=32&&!(cp>=127&&cp<=159)))std::cout.write(pending_.data()+i,n);
            i+=n;
        }
        pending_.erase(0,i);std::cout.flush();
    }
};
struct ConsoleCP {
    UINT input=GetConsoleCP(),output=GetConsoleOutputCP();
    ConsoleCP(){SetConsoleCP(CP_UTF8);SetConsoleOutputCP(CP_UTF8);}
    ~ConsoleCP(){if(input)SetConsoleCP(input);if(output)SetConsoleOutputCP(output);}
};
static bool read_prompt(std::string& line){
    DWORD mode=0;const auto in=GetStdHandle(STD_INPUT_HANDLE);
    if(!GetConsoleMode(in,&mode))return bool(std::getline(std::cin,line));
    static std::wstring pending;
    for(;;){
        const auto end=pending.find(L'\n');
        if(end!=std::wstring::npos){
            auto value=pending.substr(0,end);
            pending.erase(0,end+1);
            if(!value.empty()&&value.back()==L'\r')value.pop_back();
            line=utf8(value);return true;
        }
        wchar_t buffer[4096];DWORD n=0;
        if(!ReadConsoleW(in,buffer,4096,&n,nullptr)||!n){
            if(pending.empty())return false;
            line=utf8(pending);pending.clear();return true;
        }
        pending.append(buffer,n);
    }
}
static void print_fields(const Fields& f){for(const auto& kv:f)std::cout<<" "<<kv.first<<" = "<<kv.second<<'\n';std::cout.flush();}
static bool ready_route(const std::wstring& s){
    for(const auto* suffix:{L"+ready",L"+elastic",L"+elastic+workers",L"+workers+elastic",L"+compact"}){
        const std::wstring_view v=suffix;
        if(s.size()>=v.size()&&s.compare(s.size()-v.size(),v.size(),v)==0)return true;
    }
    return false;
}
#include "roots-meow-console.h"
static int run(int argc,wchar_t** argv,const fs::path& bin,const fs::path& root){
    for(int i=2;i<argc;++i)if(std::wstring_view(argv[i])==L"--help"||std::wstring_view(argv[i])==L"-h"){help();return 0;}
    auto o=parse(argc,argv);
    print_options(o);
    if(o.check_args&&!o.check_model)return 0;
    o.model=resolve_model_path(o.model);
    if(o.check_model||o.verbose)
        std::cout<<" ROOTS / model path  |  "<<path_display(o.model.wstring())<<"  |  readable=yes\n"<<std::flush;
    if(o.check_model)return 0;
    const auto host=locate_host(o,bin,root);
    std::cout<<" ROOTS / host path  |  "<<path_display(host.wstring())<<"\n"<<std::flush;
    Environment settings;
    // Legacy --accept-cache-upgrade is accepted as a no-op.
    // The pinned operation owner is build-independent.
    if(o.has_memo)settings.set(L"ROOTS_RAX_OPERATION_MEMO_MIB",o.memo);
    // Unspecified budget is owned by the native adaptive policy.
    // Do not synthesize a fixed ceiling or override explicit zero.
    if(o.has_partial)settings.set(L"ROOTS_RAX_PARTIAL_MEMO_MIB",o.partial);
    if(o.routed_prefill_width)settings.set(L"ROOTS_RAX_ROUTED_PREFILL_WIDTH",std::to_wstring(o.routed_prefill_width));
    if(o.elastic)settings.set(L"ROOTS_RAX_KV_VMM",L"1");
    if(!o.attention.empty())settings.set(L"ROOTS_RAX_ATTENTION",o.attention);
    settings.set(L"ROOTS_RAX_KV_PUBLISH_ASYNC",o.kv_publish_async?L"1":L"0");
    settings.set(L"ROOTS_RAX_MESH_VALUE_EARLY",o.mesh_value_early?L"1":L"0");
    settings.set(L"ROOTS_RAX_SKIP_CHAT_PROBE",o.mode==L"chat"?L"":L"1");
    settings.set(L"ROOTS_RAX_SAMPLING",o.greedy?L"greedy":o.anchored?L"anchored":L"sample");
    settings.set(L"ROOTS_RAX_SEED",o.seed);
    settings.set(L"ROOTS_RAX_FAMILIAR",o.familiar);
    if(!o.temperature.empty())settings.set(L"ROOTS_RAX_TEMPERATURE",o.temperature);
    if(!o.top_p.empty())settings.set(L"ROOTS_RAX_TOP_P",o.top_p);
    if(!o.top_k.empty())settings.set(L"ROOTS_RAX_TOP_K",o.top_k);
    ConsoleCP cp;
    std::cout<<"\n ROOTS / RAX  |  "<<utf8(o.model.stem().wstring())<<"\n Loading model (native C++)...\n"<<std::flush;
    const auto start=Clock::now();
    Child child(host,o,o.verbose);
    std::cout<<" Diagnostics: "<<utf8(child.log_path.wstring())<<'\n'<<std::flush;
    Fields status;
    try{status=child.status("rax_api_ready");}
    catch(const std::exception& e){
        if(o.meow)throw std::runtime_error(std::string("MEOW host failed before Ready: ")+e.what()+
            "; selected host: "+utf8(host.wstring())+"; rebuild roots and roots-rax-host together");
        throw;
    }
    if(o.meow&&get(status,"meow_protocol")!="1")
        throw std::runtime_error("selected host lacks MEOW protocol 1: "+utf8(host.wstring())+"; rebuild roots-rax-host");
    if(o.meow_think&&get(status,"meow_think")!="1")throw std::runtime_error("selected host lacks autonomous MEOW; rebuild both targets");
    if(get(status,"token_streaming")!="yes")throw std::runtime_error("rebuild roots-rax-host for streaming");
    if(!o.tokens&&get(status,"automatic_prediction_budget")!="yes")throw std::runtime_error("rebuild roots-rax-host for automatic generation");
    if(o.elastic&&get(status,"kv_owner")!="rax_vmm")throw std::runtime_error(
        "elastic KV unavailable: model_route="+get(status,"model_route","unknown")+
        " kv_owner="+get(status,"kv_owner","not_reported")+"; inspect the native host diagnostics");
    if(!o.attention.empty()&&get(status,"rax_attention_policy")!=utf8(o.attention))
        throw std::runtime_error("requested attention policy is not active; rebuild roots-rax-host");
    if(o.interactive&&o.mode==L"chat"&&(get(status,"chat_template_supported")!="yes"||get(status,"chat_history")!="yes"))
        throw std::runtime_error("native chat history or model chat template unavailable");
    const auto cap=unsigned(u64(status,"context_capacity"));
    if(cap!=o.context)throw std::runtime_error("unexpected native context capacity");
    const auto memo=env(L"ROOTS_RAX_OPERATION_MEMO_MIB");
    if(get(status,"model_route")=="paged_routed"&&!memo.empty()&&memo!=L"0"&&
        (!u64(status,"operation_memo_bytes")||get(status,"operation_memo_qualified")!="yes"))
        throw std::runtime_error("requested exact operation memo is not qualified");
    const auto elapsed=std::chrono::duration<double>(Clock::now()-start).count();
    std::cout<<std::fixed<<std::setprecision(1)<<" Ready in "<<elapsed<<"s  |  "<<cap<<" context  |  "<<utf8(o.mode)<<" mode\n";
    if(get(status,"model_route")=="paged_routed"){
        std::cout<<" RAX paged experts  |  "<<double(u64(status,"pool_bytes"))/(1ull<<30)<<" GiB GPU pool  |  "
            <<double(u64(status,"gpu_free_bytes"))/(1ull<<30)<<" GiB VRAM still free, keeps "<<double(u64(status,"floor_bytes"))/(1ull<<30)<<"  |  "<<get(status,"workers","?")<<" workers  |  live KV "<<get(status,"live_chat_kv","no")<<'\n';
        std::cout<<" Operation memo  |  "<<(u64(status,"operation_memo_bytes")?"enabled":"disabled")
            <<"  |  "<<double(u64(status,"operation_memo_bytes"))/(1ull<<20)<<" MiB RAM  |  "
            <<u64(status,"persistent_operation_records_restored")+u64(status,"persistent_operation_records_imported")<<" restored records\n";
        if(!child.operation_archive_path.empty())std::cout<<" Operation archive  |  "<<child.operation_archive_path<<'\n';
        std::cout<<" Memo coverage  |  "<<u64(status,"operation_memo_slots_per_tensor")<<" slots/projection  |  "<<get(status,"operation_memo_policy","legacy")<<'\n';
        std::cout<<" Routing memo  |  restored "<<get(status,"persistent_profile_restored","no")<<"  |  persistence "<<get(status,"persistent_routing_cache",get(status,"persistent_cache","no").c_str())<<'\n';
    }else{
        std::cout<<" "<<get(status,"model_route","resident")<<"  |  RAX projections "<<get(status,"rax_admitted","unknown")<<'\n';
        if(status.count("dense_memo_enabled"))std::cout<<" Dense memo  |  "<<get(status,"dense_memo_enabled","no")
            <<"  |  "<<get(status,"dense_memo_storage","none")<<"  |  "<<double(u64(status,"dense_memo_bytes"))/(1ull<<20)<<" MiB"
            <<"  |  "<<u64(status,"dense_memo_records_per_tensor")<<" slots/tensor"
            <<"  |  "<<u64(status,"dense_memo_restored_records")<<" restored  |  persistence "<<get(status,"dense_memo_persistent","no")<<'\n';
    }
    if(get(status,"kv_owner")=="rax_vmm")std::cout<<" KV / RAX VMM  |  "<<double(u64(status,"kv_committed_bytes"))/(1ull<<20)
        <<" MiB physical  |  "<<double(u64(status,"kv_reserved_bytes"))/(1ull<<20)
        <<" MiB virtual  |  "<<u64(status,"kv_prepared_cells")<<" cells committed\n";
    std::cout<<" RAX attention  |  "<<get(status,"rax_attention_policy","not_reported")<<'\n';
    if(o.meow){meow_console(child,o,cap);return child.close();}
    Fields last;std::vector<std::string> history;
    auto complete=[&](const std::string& prompt){
        std::vector<std::string> next=history;
        std::string payload=prompt,op=o.mode==L"raw"?"complete":utf8(o.mode);
        if(o.mode==L"chat"){
            // A single prompt is a one-message history, exactly like the
            // first interactive turn. Do not choose a different host route.
            next.push_back(prompt);payload=history_json(next);
            while(payload.size()>65536&&next.size()>1){next.erase(next.begin(),next.begin()+2);payload=history_json(next);}
            op="history";
        }
        if(payload.empty()||payload.size()>65536||payload.find('\0')!=std::string::npos)throw RequestRejected("prompt exceeds native wire extent");
        const auto begin=Clock::now();double first=-1;
        std::cout<<"\n ROOTS  /  generating...\n\n"<<std::flush;
        child.send("stream_"+op+" "+std::to_string(o.tokens)+" "+hex(payload));
        Stream stream;
        auto result=child.receive("rax_api_result",[&](const std::string& s){
            if(!s.empty()&&first<0)first=std::chrono::duration<double>(Clock::now()-begin).count();
            stream.push(s);
        });
        stream.push("",true);
        auto content=unhex(get(result,"content_hex","-"));
        if(o.interactive&&o.mode==L"chat"){next.push_back(std::move(content));history=std::move(next);}
        result["first_token_s"]=std::to_string(first);
        const auto slots=u64(result,"expert_slots"),memo_slots=u64(result,"expert_memo_slots");
        const auto executed=slots>=memo_slots?slots-memo_slots:0;
        const double hit=executed?100.0*double(u64(result,"expert_gpu_slots"))/double(executed):0;
        std::cout<<"\n\n ROOTS  /  "<<std::setprecision(1)<<real(result,"tokens_per_second")<<" tok/s  |  "<<u64(result,"generated")<<" tokens";
        if(first>=0)std::cout<<"  |  first "<<std::setprecision(2)<<first<<"s";
        std::cout<<"\n\n KV reused "<<u64(result,"prefill_tokens_reused")<<" / "<<u64(result,"prompt_tokens")<<" prompt tokens  |  new prefill "
            <<std::setprecision(0)<<real(result,"prefill_ms")<<" ms";
        if(slots)std::cout<<"  |  GPU expert hits "<<std::setprecision(1)<<hit<<"%";
        // The number that decides speed: every one of these is a fetch
        // across PCIe. Memo hits and resident experts cost about the same.
        const auto evaluated=u64(result,"prompt_tokens")-u64(result,"prefill_tokens_reused")+u64(result,"decoded_tokens");
        const auto gpu_slots=u64(result,"expert_gpu_slots");
        if(slots&&evaluated&&executed>=gpu_slots)std::cout<<"  |  from RAM "<<double(executed-gpu_slots)/double(evaluated)<<" experts/token";
        std::cout<<"  |  operation memo "<<u64(result,result.count("operation_memo_hits")?"operation_memo_hits":"dense_memo_hits")
            <<"/"<<u64(result,result.count("operation_memo_lookups")?"operation_memo_lookups":"dense_memo_lookups")
            <<"  |  bypassed "<<u64(result,"operation_memo_bypassed_nodes")<<"  |  shared prep "<<u64(result,"routed_prepared_reuses")<<'\n';
        if(result.count("known_path_tokens"))std::cout<<" Earlier answers  |  "<<u64(result,"known_path_tokens")<<" of "<<u64(result,"generated")
            <<" tokens followed one  |  "<<u64(result,"known_path_kept")<<" kept by --familiar "<<utf8(o.familiar)<<'\n';
        if(result.count("dense_memo_persistent"))std::cout<<" Dense persistence  |  "<<get(result,"dense_memo_persistent")
            <<"  |  "<<u64(result,"dense_memo_restored_records")<<" restored  |  "<<u64(result,"dense_memo_queued_records")
            <<" queued  |  "<<u64(result,"dense_memo_saved_records")<<" written\n";
        if(result.count("operation_memo_stores"))std::cout<<" Memo retention  |  "<<u64(result,"operation_memo_stores")
            <<" stored  |  "<<u64(result,"operation_memo_admission_rejected")<<" cold misses not admitted"
            <<"  |  prefill hits "<<u64(result,"prefill_operation_hits")<<"/"<<u64(result,"prefill_operation_lookups")
            <<"  |  setup "<<std::setprecision(0)<<real(result,"request_setup_ms")<<" ms\n";
        if(result.count("restored_operation_hits"))std::cout<<" Archive reuse  |  "<<u64(result,"restored_operation_hits")
            <<" restored hits  |  "<<u64(result,"restored_operation_overwrites")<<" restored slots overwritten"
            <<"  |  "<<(u64(result,"operation_memo_hits")-std::min(u64(result,"operation_memo_hits"),u64(result,"restored_operation_hits")))<<" new-record hits\n";
        if(result.count("operation_live_records"))std::cout<<" Live memo  |  "<<u64(result,"operation_live_records")<<" resident records"
            <<"  |  "<<u64(result,"operation_new_slots")<<" new slots  |  "<<u64(result,"operation_overwrites")<<" replaced"
            <<"  |  "<<u64(result,"prior_turn_hits")<<" previous-turn hits\n"
            <<" Disk memo  |  "<<u64(result,"operation_submitted")<<" submitted  |  "<<u64(result,"operation_written")<<" written"
            <<"  |  "<<u64(result,"operation_flushed")<<" flushed  |  "<<u64(result,"operation_dirty")<<" pending RAM"
            <<"  |  writer failed "<<get(result,"operation_writer_failed","unknown")<<'\n';
        if(u64(result,"partial_memo_tensors"))std::cout<<" Partial memo  |  unchanged pairs "<<u64(result,"partial_unchanged_pairs")
            <<"  |  delta pairs "<<u64(result,"partial_delta_pairs")<<"  |  reused experts "<<u64(result,"partial_reused_experts")<<'\n';
        if(get(result,"stopped")!="yes")std::cout<<" [Response limit or context capacity reached.]\n";
        result.erase("content_hex");result.erase("tokens");last=std::move(result);std::cout.flush();
    };
    if(o.interactive){
        std::cout<<" /help for commands  |  /quit to exit\n\n";
        std::string line;
        while(std::cout<<" You > "<<std::flush,read_prompt(line)){
            if(line.empty())continue;
            if(line=="/quit"||line=="/exit")break;
            if(line=="/help"){std::cout<<" /stats  last generation metrics\n /status  live allocation and route\n /log  native diagnostics\n /tokens auto|N  response budget\n /clear  new conversation; retains model and memo\n /quit  exit\n";continue;}
            if(line=="/clear"){history.clear();last.clear();std::cout<<" Conversation cleared. Model and operation memo remain loaded.\n";continue;}
            if(line=="/log"){std::cout<<utf8(child.log_path.wstring())<<'\n';continue;}
            if(line=="/stats"){if(last.empty())std::cout<<" No generation yet.\n";else print_fields(last);continue;}
            if(line=="/status"){child.send("status");status=child.status("rax_api_status");print_fields(status);continue;}
            if(prefix(line,"/tokens ")){
                try{auto v=line.substr(8);o.tokens=v=="auto"?0:unsigned(integer(std::wstring(v.begin(),v.end()),cap-1,"tokens"));std::cout<<" Response budget: "<<(o.tokens?std::to_string(o.tokens):"automatic")<<'\n';}
                catch(const std::exception&){std::cout<<" Use /tokens auto or /tokens N.\n";}continue;
            }
            try{complete(line);}catch(const RequestRejected& e){std::cout<<" Request rejected: "<<e.what()<<'\n';}
        }
    }else{
        std::vector<double> rates;
        const unsigned n=o.benchmark?o.benchmark:1;
        for(unsigned i=0;i<n;++i){if(o.benchmark)std::cout<<" ROOTS / benchmark "<<i+1<<"/"<<n<<'\n';complete(utf8(o.prompt));rates.push_back(real(last,"tokens_per_second"));}
        if(o.benchmark){std::sort(rates.begin(),rates.end());const double median=(rates[(n-1)/2]+rates[n/2])/2;
            std::cout<<"roots_resident_benchmark={\"samples\":"<<n<<",\"decode_tps_median\":"<<median<<",\"decode_tps_min\":"<<rates.front()
                <<",\"decode_tps_max\":"<<rates.back()<<",\"same_retained_model\":true}\n";}
    }
    const auto closing=Clock::now();
    const auto dirty=u64(last,"operation_dirty");
    const auto queued=u64(last,"operation_submitted")>u64(last,"operation_flushed")?
        u64(last,"operation_submitted")-u64(last,"operation_flushed"):0;
    if(dirty||queued)std::cout<<" ROOTS / saving operation cache  |  "<<dirty
        <<" pending RAM  |  "<<queued<<" submitted, not yet flushed\n"<<std::flush;
    const auto code=child.close();
    if(o.verbose||dirty||queued)std::cout<<" ROOTS / shutdown  |  "
        <<std::chrono::duration<double>(Clock::now()-closing).count()<<"s\n"<<std::flush;
    return code;
}
// A GPU-independent native subprocess exercises the exact transport
// used by the real host. It never invokes a shell or interpreter.
static int fixture(int argc,wchar_t** argv){
    if(argc!=7||std::wstring_view(argv[2])!=L"30"||std::wstring_view(argv[3])!=L"8192"||
        std::wstring_view(argv[6])!=L"gpu@auto+elastic+workers"||env(L"ROOTS_NATIVE_FIXTURE")!=L"cpp-only")
        return 2;
    std::cout<<"rax_api_ready context_capacity=8192 token_streaming=yes automatic_prediction_budget=yes"<<std::endl;
    std::string s;
    while(std::getline(std::cin,s)){
        if(s=="quit")return 0;
        if(s=="status"){std::cout<<"rax_api_status context_capacity=8192 requests=1"<<std::endl;continue;}
        if(prefix(s,"live_steer ")){
            const std::string id(32,'1');
            if(s!="live_steer "+id+" 512 stream_chat 0 "+hex("first"))return 4;
            std::cout<<"rax_api_delta content_hex="<<hex("before ")<<std::endl;
            std::string update;
            if(!std::getline(std::cin,update)||update!="steer "+id+" 1 "+hex("change"))return 5;
            std::cout<<"rax_meow_applied sequence=1 revision=8 origin=4 activation=255 novelty=255 priority=255"<<std::endl;
            std::cout<<"rax_api_delta content_hex="<<hex("after")<<std::endl;
            std::cout<<"rax_api_result generated=2 content_hex="<<hex("before after")
                <<" stopped=yes knowledge_receipts=1:4:4:1:fixture"<<std::endl;continue;
        }
        if(s=="stream_chat 0 "+hex("say \"hello\"")){
            std::cout<<"rax_api_delta content_hex=e697"<<std::endl;
            std::cout<<"rax_api_delta content_hex=a5"<<std::endl;
            std::cout<<"rax_api_result generated=1 content_hex=e697a5 stopped=yes"<<std::endl;continue;
        }
        std::cout<<"rax_api_error code=invalid_request"<<std::endl;
    }
    return 3;
}
static int self_test(){
    SYSTEMTIME date{};date.wYear=2026;date.wMonth=1;date.wDay=2;
    date.wHour=3;date.wMinute=4;date.wSecond=5;
    if(meow_utc_date(date)!="2026-01-02T03:04:05Z")
        throw std::runtime_error("MEOW UTC ISO 8601 date regression");
    // Stable runtime context across requests, with one daily date anchor.
    const auto primer=meow_web_prefix(date);
    auto later=date;later.wHour=23;later.wMinute=59;later.wSecond=59;
    if(primer!=meow_web_prefix(later)||primer.find("date: 2026-01-02T00:00:00Z")==std::string::npos)
        throw std::runtime_error("MEOW runtime prefix changed within UTC day");
    later.wDay=3;
    if(primer==meow_web_prefix(later))
        throw std::runtime_error("MEOW runtime date did not roll over");
    const std::vector<std::string> turns{"first","reply","second"};
    const auto wire=history_json(turns,primer);
    const auto field=std::string("\"runtime_prefix\":")+json_string(primer);
    if(wire.find(field)==std::string::npos||wire.find(field,wire.find(field)+field.size())!=std::string::npos||
       wire.find("\"content\":\"first\"")==std::string::npos||
       wire.find("\"content\":\"second\"")==std::string::npos||
       history_json(turns).find("\"runtime_prefix\"")!=std::string::npos||
       history_json(turns,meow_web_prefix(date))!=wire)
        throw std::runtime_error("MEOW runtime prefix wire regression");
    std::wstring args[]={L"roots",L"run",L"--model",L"R:\\a path\\model.gguf",L"--interactive",L"--elastic-kv",L"--operation-memo-mib=256"};
    wchar_t* argv[7];for(int i=0;i<7;++i)argv[i]=args[i].data();
    const auto o=parse(7,argv);
    if(!o.interactive||!o.elastic||o.context!=8192||!o.has_memo||o.memo!=L"256"||o.model!=fs::path(args[3]))throw std::runtime_error("native option regression");
    auto parse_case=[](std::vector<std::wstring> args){
        std::vector<wchar_t*> argv;for(auto& arg:args)argv.push_back(arg.data());
        return parse(int(argv.size()),argv.data());
    };
    const auto prompt=parse_case({L"roots",L"run",L"--model",L"R:\\a path\\model.gguf",L"--elastic-kv",L"--prompt",L"say \"hello\"",L"--context",L"8192",L"--check-args"});
    if(prompt.interactive||!prompt.elastic||!prompt.has_prompt||!prompt.check_args||prompt.context!=8192||prompt.prompt!=L"say \"hello\"")
        throw std::runtime_error("native prompt option regression");
    const auto interactive=parse_case({L"roots",L"run",L"--model=x.gguf",L"--interactive",L"--context",L"4096"});
    const auto meow=parse_case({L"roots",L"run",L"--model=x.gguf",L"--meow"});
    if(!meow.interactive||!meow.meow)throw std::runtime_error("native MEOW option regression");
    const auto room_web=parse_case({L"roots",L"run",L"--model=x.gguf",L"--meow",
        L"--room-dir",L"room",L"--elastic-kv",L"--context",L"8192",L"--attention",L"mesh",
        L"--web-spool",L"web-requests",L"--web-auto",L"--check-args"});
    if(!room_web.meow||!room_web.interactive||!room_web.web_auto||!room_web.check_args||
       room_web.room_dir!=fs::path(L"room")||room_web.web_spool!=fs::path(L"web-requests")||
       room_web.context!=8192||room_web.attention!=L"mesh")
        throw std::runtime_error("native room auto-web option regression");
    // An omitted PowerShell variable must never swallow the next flag.
    for(const auto& test:std::vector<std::pair<std::vector<std::wstring>,std::string>>{
        {{L"roots",L"run",L"--model",L"--meow",L"--web-spool",L"web",L"--web-auto"},"missing value for --model"},
        {{L"roots",L"run",L"--model=x.gguf",L"--meow",L"--room-dir",L"--elastic-kv"},"missing value for --room-dir"},
        {{L"roots",L"run",L"--model=x.gguf",L"--meow",L"--web-spool",L"--web-auto"},"missing value for --web-spool"},
        {{L"roots",L"run",L"--model=",L"--meow"},"empty value for --model"},
        {{L"roots",L"run",L"--model=x.gguf",L"--meow",L"--room-dir="},"empty value for --room-dir"}}){
        bool correct=false;
        try{(void)parse_case(test.first);}
        catch(const std::runtime_error& e){correct=std::string(e.what()).rfind(test.second,0)==0;}
        if(!correct)throw std::runtime_error("native missing argument diagnostic regression");
    }
    const auto explicit_room_web=parse_case({L"roots",L"run",L"--model=x.gguf",L"--meow",
        L"--room-dir=room",L"--web-spool=web-requests",L"--web-auto",L"--prompt-mode=chat"});
    if(!explicit_room_web.web_auto||explicit_room_web.room_dir!=fs::path(L"room")||
       explicit_room_web.web_spool!=fs::path(L"web-requests"))
        throw std::runtime_error("native inline room web argument regression");
    const auto room_manual=parse_case({L"roots",L"run",L"--model=x.gguf",L"--meow",
        L"--room-dir",L"room",L"--web-spool",L"web-requests"});
    if(room_manual.web_auto||room_manual.web_spool.empty())throw std::runtime_error("native room web opt-in regression");
    for(const auto& args:std::vector<std::vector<std::wstring>>{
        {L"roots",L"run",L"--model=x.gguf",L"--meow",L"--room-dir",L"room",L"--web-auto"},
        {L"roots",L"run",L"--model=x.gguf",L"--room-dir",L"room",L"--web-spool",L"web-requests",L"--web-auto"},
        {L"roots",L"run",L"--model=x.gguf",L"--meow",L"--room-dir",L"room",L"--prompt-mode",L"raw",L"--web-spool",L"web-requests",L"--web-auto"}}){
        bool rejected=false;
        try{(void)parse_case(args);}catch(const std::runtime_error&){rejected=true;}
        if(!rejected)throw std::runtime_error("native room web scope regression");
    }
    const auto fabric_case=parse_case({L"roots",L"run",L"--model=x.gguf",L"--meow",L"--fabric-observe",L"observations.jsonl",L"--fabric-interval-ms",L"3000"});
    if(fabric_case.fabric_observe!=fs::path(L"observations.jsonl")||fabric_case.fabric_interval_ms!=3000||!fabric_case.meow)
        throw std::runtime_error("native Fabric observation option regression");
    bool rejected_fabric=false;
    try{(void)parse_case({L"roots",L"run",L"--model=x.gguf",L"--fabric-observe",L"observations.jsonl"});}
    catch(const std::runtime_error&){rejected_fabric=true;}
    if(!rejected_fabric)throw std::runtime_error("native Fabric MEOW requirement regression");
    if(!parse_case({L"roots",L"run",L"--model=x.gguf",L"--check-model"}).check_model)
        throw std::runtime_error("native model diagnostic option regression");
    if(!parse_case({L"roots",L"run",L"--model=x.gguf",L"--accept-cache-upgrade"}).accept_cache_upgrade)
        throw std::runtime_error("native pinned cache upgrade option regression");
    // No CUDA/model loading needed to qualify actual Windows file access.
    {
        wchar_t temp[MAX_PATH+1]{},name[MAX_PATH+1]{};
        const auto n=GetTempPathW(MAX_PATH,temp);
        if(!n||n>=MAX_PATH||!GetTempFileNameW(temp,L"rax",0,name))
            throw std::runtime_error("native model path fixture creation failed");
        struct Remove{fs::path original,model;~Remove(){
            std::error_code ignored;fs::remove(original,ignored);fs::remove(model,ignored);
        }} cleanup{fs::path(name),fs::path(std::wstring(name)+L" space.GGUF")};
        fs::rename(cleanup.original,cleanup.model);
        const auto expected=fs::absolute(cleanup.model);
        if(resolve_model_path(cleanup.model,false)!=expected||
           resolve_model_path(fs::path(L" \t\""+cleanup.model.wstring()+L"\"\r\n"),false)!=expected||
           resolve_model_path(fs::path(cleanup.model.wstring()+wchar_t(0x60)),false)!=expected)
            throw std::runtime_error("native model path normalization regression");
        const auto mapped=fs::path(std::wstring(name)+L" space.ROOTSMAP");
        fs::rename(cleanup.model,mapped);cleanup.model=mapped;
        if(resolve_model_path(mapped,false)!=fs::absolute(mapped)||
           parse_case({L"roots",L"run",L"--model",mapped.wstring(),L"--elastic-kv"}).model!=mapped)
            throw std::runtime_error("native RootsMap argument regression");
        auto missing=probe_model_path(cleanup.model.wstring()+L".missing.gguf");
        if(missing.ok||missing.error.find("Win32")==std::string::npos||
           probe_model_path(cleanup.original.wstring()).ok)
            throw std::runtime_error("native model path rejection regression");
    }
    // Qualify build-local host selection without loading a model or GPU.
    {
        wchar_t temp[MAX_PATH+1]{},name[MAX_PATH+1]{};
        const auto n=GetTempPathW(MAX_PATH,temp);
        if(!n||n>=MAX_PATH||!GetTempFileNameW(temp,L"rax",0,name))
            throw std::runtime_error("native host path fixture creation failed");
        const fs::path root(name);
        fs::remove(root);
        if(!fs::create_directory(root))throw std::runtime_error("native host fixture directory creation failed");
        struct RemoveTree{fs::path root;~RemoveTree(){std::error_code ec;fs::remove_all(root,ec);}} cleanup{root};
        const auto build=root/"build"/"rax-ordered";
        const auto bin=build/"Release",legacy=root/"build"/"rax-live"/"Release";
        fs::create_directories(bin);fs::create_directories(legacy);
        fs::copy_file(module_path(),bin/"roots-rax-host.exe");
        fs::copy_file(module_path(),legacy/"roots-rax-host.exe");
        fs::copy_file(module_path(),build/"CMakeCache.txt");
        Options f;
        if(locate_host(f,bin,root)!=fs::absolute(bin/"roots-rax-host.exe"))
            throw std::runtime_error("native sibling host precedence regression");
        f.host=legacy/"roots-rax-host.exe";
        if(locate_host(f,bin,root)!=fs::absolute(f.host))
            throw std::runtime_error("native explicit host precedence regression");
        f.host.clear();fs::remove(bin/"roots-rax-host.exe");
        bool rejected=false;
        try{(void)locate_host(f,bin,root);}catch(const std::runtime_error&){rejected=true;}
        if(!rejected)throw std::runtime_error("native stale host fallback regression");
        if(locate_host(f,root,root)!=fs::absolute(legacy/"roots-rax-host.exe"))
            throw std::runtime_error("native installed host fallback regression");
    }
    if(!interactive.interactive||interactive.context!=4096||interactive.elastic)throw std::runtime_error("native explicit context regression");
    if(!parse_case({L"roots",L"run",L"--model=x.gguf"}).interactive)throw std::runtime_error("native default interaction regression");
    const auto benchmark=parse_case({L"roots",L"run",L"--model=x.gguf",L"--benchmark",L"2"});
    if(benchmark.interactive||!benchmark.greedy)throw std::runtime_error("native benchmark option regression");
    const auto seeded=parse_case({L"roots",L"run",L"--model=x.gguf",L"--seed",L"42"});
    if(prompt.familiar!=L"50"||meow.familiar!=L"50"||seeded.familiar!=L"0"||benchmark.familiar!=L"0"||
        parse_case({L"roots",L"run",L"--model=x.gguf",L"--greedy"}).familiar!=L"0"||
        parse_case({L"roots",L"run",L"--model=x.gguf",L"--familiar",L"80"}).familiar!=L"80")
        throw std::runtime_error("native familiar option regression");
    if(prompt.greedy||prompt.full_sample||interactive.greedy||interactive.full_sample||meow.greedy||seeded.greedy||seeded.full_sample||seeded.seed!=L"42"||
        !parse_case({L"roots",L"run",L"--model=x.gguf",L"--sample"}).full_sample||
        !parse_case({L"roots",L"run",L"--model=x.gguf",L"--greedy"}).greedy)
        throw std::runtime_error("native sampling option regression");
    const auto tuned=parse_case({L"roots",L"run",L"--model=x.gguf",L"--temperature",L"0.7",L"--top-p",L"0.9",L"--top-k",L"0",L"--seed",L"123"});
    if(tuned.greedy||tuned.anchored||tuned.temperature!=L"0.7"||tuned.top_p!=L"0.9"||tuned.top_k!=L"0"||
        !parse_case({L"roots",L"run",L"--model=x.gguf",L"--anchored"}).anchored)throw std::runtime_error("native configurable sampling regression");
    for(const auto& args:std::vector<std::vector<std::wstring>>{
        {L"roots",L"run",L"--model=x.gguf",L"--temperature",L"nan"},
        {L"roots",L"run",L"--model=x.gguf",L"--top-p",L"0"},
        {L"roots",L"run",L"--model=x.gguf",L"--anchored",L"--temperature",L"0.7"},
        {L"roots",L"run",L"--model=x.gguf",L"--seed",L"4294967295"},
        {L"roots",L"run",L"--model=x.gguf",L"--seed",L"42",L"--greedy"},
        {L"roots",L"run",L"--model=x.gguf",L"--sample",L"--greedy"}}){
        bool rejected_sampling=false;
        try{(void)parse_case(args);}catch(const std::runtime_error&){rejected_sampling=true;}
        if(!rejected_sampling)throw std::runtime_error("native invalid sampling option accepted");
    }
    bool rejected=false;
    try{(void)parse_case({L"roots",L"run",L"--model=x.gguf",L"--interactive",L"--prompt",L"test"});}catch(const std::runtime_error&){rejected=true;}
    if(!rejected)throw std::runtime_error("native conflicting mode regression");
    const std::string s="a\"\\\n\xe6\x97\xa5";
    if(unhex(hex(s))!=s||history_json({"a","b","c"})!="[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"},{\"role\":\"user\",\"content\":\"c\"}]"||
        json_string(s)!="\"a\\\"\\\\\\u000a\xe6\x97\xa5\""||get(fields("rax_api_result generated=17 stopped=yes"),"generated")!="17")
        throw std::runtime_error("native protocol regression");
    fs::path log_path;
    {
        Environment e;e.set(L"ROOTS_NATIVE_FIXTURE",L"cpp-only");
        Options f;f.model=L"--native-run-fixture";f.context=8192;
        Child child(module_path(),f,false);log_path=child.log_path;
        if(u64(child.status("rax_api_ready"),"context_capacity")!=8192)throw std::runtime_error("native pipe startup regression");
        child.send("stream_chat 0 "+hex("say \"hello\""));
        std::string got;
        const auto reply=child.receive("rax_api_result",[&](const std::string& chunk){got+=chunk;});
        if(got!="\xe6\x97\xa5"||unhex(get(reply,"content_hex"))!=got||u64(reply,"generated")!=1)
            throw std::runtime_error("native streaming pipe regression");
        const std::string id(32,'1');
        child.send("live_steer "+id+" 512 stream_chat 0 "+hex("first"));
        std::string changed;unsigned applied=0;
        const auto steered=child.receive_events("rax_api_result",[&](const std::string& chunk){
            changed+=chunk;
            if(changed=="before ")child.send("steer "+id+" 1 "+hex("change"));
        },[&](const std::string& event){
            if(prefix(event,"rax_meow_applied "))applied=unsigned(u64(fields(event),"sequence"));
        });
        if(changed!="before after"||applied!=1||get(steered,"knowledge_receipts")!="1:4:4:1:fixture")
            throw std::runtime_error("native MEOW wire regression");
        child.send("status");
        if(u64(child.status("rax_api_status"),"requests")!=1)throw std::runtime_error("native status pipe regression");
        if(child.close()!=0)throw std::runtime_error("native graceful shutdown regression");
    }
    std::error_code ignored;fs::remove(log_path,ignored);
    std::cout<<"roots_native_run_self_test=yes cpp_only=yes argument_parity=yes history_wire=yes native_pipe=yes meow_wire=yes graceful_shutdown=yes\n";return 0;
}
} // namespace native_run

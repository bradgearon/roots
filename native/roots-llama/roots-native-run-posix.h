// Linux implementation of the retained native pipe transport.
// Included in native_run after the shared wire helpers.
struct Fd {
    int fd=-1;
    Fd()=default;
    explicit Fd(int n):fd(n){}
    ~Fd(){close();}
    void close()noexcept{if(fd>=0){::close(fd);fd=-1;}}
    Fd(const Fd&)=delete;Fd& operator=(const Fd&)=delete;
};
static void write_all(int fd,std::string_view data){
    while(!data.empty()){
        const auto n=::write(fd,data.data(),std::min<std::size_t>(data.size(),65536));
        if(n<0&&errno==EINTR)continue;
        if(n<=0)throw std::runtime_error("native pipe write failed: "+std::string(std::strerror(errno)));
        data.remove_prefix(std::size_t(n));
    }
}
static int exit_code(int status){
    return WIFEXITED(status)?WEXITSTATUS(status):WIFSIGNALED(status)?128+WTERMSIG(status):1;
}
struct RequestRejected:std::runtime_error{using std::runtime_error::runtime_error;};
struct Child{
    Fd input,output,log;
    pid_t pid=-1;
    int exit_status=-1;
    fs::path log_path;
    std::string pending;
    bool verbose=false,closed=false;
    Child(const fs::path& host,const Options& o,bool show):verbose(show){
        log_path=temporary_file();
        log.fd=::open(log_path.c_str(),O_WRONLY|O_APPEND|O_CLOEXEC);
        if(log.fd<0)throw std::runtime_error("cannot open native diagnostic log");
        Fd child_in,child_out;
        int a[2],b[2];
        if(::pipe2(a,O_CLOEXEC)!=0)throw std::runtime_error("cannot create native input pipe");
        child_in.fd=a[0];input.fd=a[1];
        if(::pipe2(b,O_CLOEXEC)!=0)throw std::runtime_error("cannot create native output pipe");
        output.fd=b[0];child_out.fd=b[1];
        std::vector<std::string> args{host.string(),o.model.string(),std::to_string(o.layers),
            std::to_string(o.context),std::to_string(o.threads),std::to_string(o.batch),utf8(o.selection)};
        if(o.has_memo)args.insert(args.end(),{"--operation-memo-mib",utf8(o.memo)});
        if(o.has_partial)args.insert(args.end(),{"--partial-memo-mib",utf8(o.partial)});
        if(o.elastic)args.push_back("--elastic-kv");
        if(!o.attention.empty())args.insert(args.end(),{"--attention",utf8(o.attention)});
        if(o.mode!=L"chat")args.push_back("--skip-chat-probe");
        for(const auto& a:o.runtime_args)args.push_back(utf8(a));
        std::vector<char*> argv;for(auto& a:args)argv.push_back(a.data());argv.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        auto rc=posix_spawn_file_actions_init(&actions);
        if(rc)throw std::system_error(rc,std::generic_category(),"spawn actions");
        struct Cleanup{posix_spawn_file_actions_t* a;~Cleanup(){posix_spawn_file_actions_destroy(a);}} cleanup{&actions};
        auto check=[](int rc){if(rc)throw std::system_error(rc,std::generic_category(),"spawn native RAX host");};
        check(posix_spawn_file_actions_adddup2(&actions,child_in.fd,STDIN_FILENO));
        check(posix_spawn_file_actions_adddup2(&actions,child_out.fd,STDOUT_FILENO));
        check(posix_spawn_file_actions_adddup2(&actions,log.fd,STDERR_FILENO));
        check(posix_spawn(&pid,host.c_str(),&actions,nullptr,argv.data(),::environ));
    }
    bool reap(bool block)noexcept{
        if(pid<0)return true;
        int st=0;pid_t n;
        do{n=::waitpid(pid,&st,block?0:WNOHANG);}while(n<0&&errno==EINTR);
        if(n==pid){exit_status=exit_code(st);pid=-1;return true;}
        if(n<0){exit_status=1;pid=-1;return true;}
        return false;
    }
    ~Child(){
        input.close();output.close();
        for(unsigned i=0;i<100&&!reap(false);++i)std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if(pid>0){::kill(pid,SIGKILL);reap(true);}
    }
    bool line(std::string& out){
        for(;;){
            auto end=pending.find('\n');
            if(end!=std::string::npos){out=pending.substr(0,end);pending.erase(0,end+1);if(!out.empty()&&out.back()=='\r')out.pop_back();return true;}
            char b[16384];auto n=::read(output.fd,b,sizeof(b));
            if(n<0&&errno==EINTR)continue;
            if(n<0)throw std::runtime_error("native pipe read failed");
            if(!n){if(pending.empty())return false;out.swap(pending);pending.clear();return true;}
            pending.append(b,std::size_t(n));
        }
    }
    void diagnostic(const std::string& s){
        write_all(log.fd,s+"\n");
        if(verbose)std::cerr<<s<<'\n';
        else if(prefix(s,"rax_startup_phase="))std::cout<<" ROOTS / "<<s.substr(18)<<'\n'<<std::flush;
    }
    void send(const std::string& s){write_all(input.fd,s+"\n");}
    template<class Sink> Fields receive(const char* expected,Sink&& sink){
        std::string s;
        while(line(s)){
            if(prefix(s,"rax_api_delta ")){sink(unhex(get(fields(s),"content_hex")));continue;}
            if(prefix(s,"rax_api_error ")){diagnostic(s);throw RequestRejected(get(fields(s),"code","unknown native request error"));}
            if(prefix(s,expected)&&(s.size()==std::strlen(expected)||s[std::strlen(expected)]==' ')){
                diagnostic(s);return fields(s);
            }
            diagnostic(s);
        }
        reap(false);
        throw std::runtime_error("native RAX host closed output ("+std::to_string(exit_status)+"); diagnostics: "+log_path.string());
    }
    Fields status_line(const char* expected){return receive(expected,[](const std::string&){});}
    Fields status(const char* expected){return status_line(expected);}
    int close(){send("quit");input.close();std::string s;while(line(s))diagnostic(s);reap(true);closed=true;return exit_status;}
};

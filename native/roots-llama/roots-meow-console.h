// Included inside native_run, after the pipe and prompt helpers.
// Main thread owns console + pipe writes. Worker owns pipe reads only.
// A trusted local user update is never an external-knowledge payload.
struct MeowDock {
    HANDLE in=GetStdHandle(STD_INPUT_HANDLE),out=GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD im=0,om=0;bool active=false;
    void write(std::wstring_view s){
        if(s.empty())return;
        DWORD n=0;WriteConsoleW(out,s.data(),DWORD(s.size()),&n,nullptr);
    }
    MeowDock(){
        if(!GetConsoleMode(in,&im)||!GetConsoleMode(out,&om))
            throw std::runtime_error("--meow requires an interactive Windows console");
        if(!SetConsoleMode(out,om|ENABLE_VIRTUAL_TERMINAL_PROCESSING))
            throw std::runtime_error("--meow requires virtual terminal support");
        if(!SetConsoleMode(in,ENABLE_EXTENDED_FLAGS|ENABLE_WINDOW_INPUT)){
            SetConsoleMode(out,om);throw std::runtime_error("cannot enable dock keyboard input");
        }
        active=true;write(L"\x1b[?1049h\x1b[2J\x1b[?25l");
    }
    ~MeowDock(){
        if(active){write(L"\x1b[0m\x1b[?25h\x1b[?1049l");SetConsoleMode(in,im);SetConsoleMode(out,om);}
    }
    static std::wstring wide(std::string_view s){
        if(s.empty())return {};
        const int n=MultiByteToWideChar(CP_UTF8,0,s.data(),int(s.size()),nullptr,0);
        if(!n)return {};
        std::wstring w(n,L'\0');MultiByteToWideChar(CP_UTF8,0,s.data(),int(s.size()),w.data(),n);
        for(auto& c:w)if(c!=L'\n'&&(c<32||(c>=127&&c<=159)))c=L' ';
        return w;
    }
    void draw(const std::string& transcript,const std::wstring& edit,bool busy,unsigned submitted,unsigned applied,unsigned scroll){
        CONSOLE_SCREEN_BUFFER_INFO info{};
        if(!GetConsoleScreenBufferInfo(out,&info))return;
        const int cols=int(info.srWindow.Right-info.srWindow.Left+1);
        const int rows=int(info.srWindow.Bottom-info.srWindow.Top+1);
        if(cols<12||rows<5)return;
        const auto width=std::size_t(cols-1);
        std::vector<std::wstring> lines(1);
        for(wchar_t c:wide(transcript)){
            if(c==L'\n'){lines.emplace_back();continue;}
            if(lines.back().size()>=width)lines.emplace_back();
            lines.back()+=c;
        }
        const auto room=std::size_t(rows-4);
        const auto end=lines.size()-std::min<std::size_t>(scroll,lines.size()>room?lines.size()-room:0);
        const auto first=end>room?end-room:0;
        std::wstring frame=L"\x1b[?25l\x1b[H";
        auto row=[&](int y,std::wstring_view s,bool gray=false){
            frame+=L"\x1b["+std::to_wstring(y)+L";1H\x1b[0m";
            if(gray)frame+=L"\x1b[48;5;238m\x1b[38;5;255m";
            frame.append(s.substr(0,width));
            if(gray&&s.size()<width)frame.append(width-s.size(),L' ');
            frame+=L"\x1b[K\x1b[0m";
        };
        row(1,busy?L" ROOTS / MEOW  |  generating - send updates below":L" ROOTS / MEOW  |  ready");
        for(std::size_t i=0;i<room;++i)row(int(i)+2,first+i<end?std::wstring_view(lines[first+i]):std::wstring_view{});
        // Transcript rows are always anchored above the bottom dock.
        std::wstring status=L" Enter: send  |  PgUp/PgDn: scroll  |  /clear  /quit";
        if(busy)status+=L"  |  "+std::to_wstring(applied)+L"/"+std::to_wstring(submitted)+L" updates applied";
        row(rows-2,status);
        const auto visible=width>5?width-5:1;
        const auto tail=edit.size()>visible?edit.size()-visible:0;
        auto input=L" > "+edit.substr(tail);
        for(auto& c:input)if(c<32||(c>=127&&c<=159))c=L' ';
        row(rows-1,input,true);row(rows,L" ",true);
        frame+=L"\x1b["+std::to_wstring(rows-1)+L";"+std::to_wstring(std::min<std::size_t>(width,input.size()+1))+L"H\x1b[?25h";
        write(frame);
    }
};
static void meow_console(Child& child,Options& o,unsigned cap){
    MeowDock dock;child.docked=true;
    struct Restore{Child& c;~Restore(){c.docked=false;}} restore{child};
    const unsigned user_reserve=std::min(512u,cap/4);
    const unsigned reserve=user_reserve+(o.meow_think?user_reserve/4:0);
    std::vector<std::string> history,next;
    std::vector<std::pair<std::uint64_t,std::string>> updates;
    std::vector<std::uint64_t> applied_ids;
    std::string transcript="Send a request, then enter another instruction while it streams.\n";
    if(o.meow_think)transcript+="Autonomous MEOW enabled: bounded internal checks; user updates take priority.\n";
    std::wstring edit;std::string request_id;
    std::uint64_t request=0,sequence=0;
    unsigned scroll=0,applied=0;
    bool busy=false,exit=false,exit_after=false;
    struct Inbox{
        std::mutex mutex;
        std::string chunks,error;
        Fields result;
        std::vector<std::uint64_t> acks;
        bool done=false,fatal=false;
    } inbox;
    std::thread worker;
    struct WorkerGuard{
        Child& child;std::thread& thread;
        ~WorkerGuard(){if(thread.joinable()){
            // Exceptional console/pipe failure: terminate only this child
            // before joining the blocking reader. Normal shutdown is clean.
            TerminateProcess(child.process.h,1);thread.join();
        }}
    } worker_guard{child,worker};
    auto append=[&](std::string_view s){
        transcript.append(s);
        if(transcript.size()>256*1024){
            auto at=transcript.find('\n',transcript.size()-192*1024);
            transcript.erase(0,at==std::string::npos?transcript.size()-192*1024:at+1);
        }
    };
    auto start=[&](const std::string& prompt){
        next=history;
        std::string payload=prompt,op=o.mode==L"raw"?"complete":utf8(o.mode);
        if(o.mode==L"chat"){
            next.push_back(prompt);payload=history_json(next);
            while(payload.size()>65536&&next.size()>1){next.erase(next.begin(),next.begin()+2);payload=history_json(next);}
            op="history";
        }
        if(payload.empty()||payload.size()>65536||payload.find('\0')!=std::string::npos){
            append("\n[Request exceeds wire limit.]\n");return;
        }
        std::ostringstream id;id<<std::hex<<std::setfill('0')<<std::setw(32)<<++request;
        request_id=id.str();sequence=0;updates.clear();applied_ids.clear();applied=0;
        {std::lock_guard lock(inbox.mutex);inbox.chunks.clear();inbox.error.clear();inbox.result.clear();inbox.acks.clear();inbox.done=false;inbox.fatal=false;}
        child.send("live_steer "+request_id+" "+std::to_string(reserve)+" stream_"+op+" "+std::to_string(o.tokens)+" "+hex(payload));
        append("\nYou > ");append(prompt);append("\n\nAssistant > ");busy=true;scroll=0;
        worker=std::thread([&]{
            Fields result;std::string error;bool fatal=false;
            try{
                result=child.receive_events("rax_api_result",[&](const std::string& s){
                    std::lock_guard lock(inbox.mutex);inbox.chunks+=s;
                },[&](const std::string& s){
                    if(prefix(s,"rax_meow_applied ")){
                        const auto id=u64(fields(s),"sequence");
                        std::lock_guard lock(inbox.mutex);inbox.acks.push_back(id);
                    }
                });
            }catch(const RequestRejected& e){error=e.what();}
            catch(const std::exception& e){error=e.what();fatal=true;}
            std::lock_guard lock(inbox.mutex);inbox.result=std::move(result);
            inbox.error=std::move(error);inbox.fatal=fatal;inbox.done=true;
        });
    };
    auto submit=[&]{
        if(edit.empty())return;
        std::string line;
        try{line=utf8(edit);}catch(const std::exception&){append("\n[Invalid Unicode input.]\n");return;}
        edit.clear();scroll=0;
        if(line=="/quit"||line=="/exit"){
            if(busy){exit_after=true;append("\n[Exit after current response.]\n");}else exit=true;
            return;
        }
        if(line=="/clear"){
            if(busy){append("\n[/clear is available when idle.]\n");return;}
            history.clear();transcript="Conversation cleared; resident model and memo retained.\n";return;
        }
        if(line=="/help"){append("\nEnter sends a prompt or live correction. /clear clears idle history; /quit exits after the response. PgUp/PgDn scroll.\n");return;}
        if(busy){
            if(line.size()>16384||updates.size()>=64){
                append("\n[Update too large or per-request update limit reached; edit and retry when idle.]\n");
                edit=MeowDock::wide(line);return;
            }
            const auto seq=++sequence;
            child.send("steer "+request_id+" "+std::to_string(seq)+" "+hex(line));
            updates.emplace_back(seq,line);
            append("\n\nYou (update ");append(std::to_string(seq));append(") > ");append(line);append("\n\nAssistant > ");
        }else start(line);
    };
    auto redraw=Clock::now();bool dirty=true;
    while(!exit){
        std::string chunks,error;Fields result;std::vector<std::uint64_t> acks;
        bool done=false,fatal=false;
        if(busy){
            {std::lock_guard lock(inbox.mutex);chunks.swap(inbox.chunks);acks.swap(inbox.acks);
             if(inbox.done){done=true;fatal=inbox.fatal;error=std::move(inbox.error);result=std::move(inbox.result);}}
            if(!chunks.empty()||!acks.empty()||done)dirty=true;
            append(chunks);
            for(auto id:acks)if(std::find(applied_ids.begin(),applied_ids.end(),id)==applied_ids.end()){
                applied_ids.push_back(id);++applied;
            }
            if(done){
                worker.join();busy=false;
                if(fatal)throw std::runtime_error(error);
                if(!error.empty()){append("\n[Request rejected: ");append(error);append("]\n");}
                else{
                    // The wire receipt, not enqueue success, establishes
                    // which corrections actually entered the causal KV.
                    const auto receipts=get(result,"knowledge_receipts","-");
                    std::istringstream stream(receipts);std::string receipt;
                    applied_ids.clear();
                    while(std::getline(stream,receipt,',')){
                        auto colon=receipt.find(':');if(colon==std::string::npos)continue;
                        applied_ids.push_back(std::stoull(receipt.substr(0,colon)));
                    }
                    applied=unsigned(applied_ids.size());
                    if(o.mode==L"chat"){
                        // Next turn is rendered canonically. Inline steering
                        // changes the token prefix, so exact reuse may decline.
                        for(const auto& u:updates)if(std::find(applied_ids.begin(),applied_ids.end(),u.first)!=applied_ids.end())
                            next.back()+="\n[User correction] "+u.second;
                        next.push_back(unhex(get(result,"content_hex","-")));history=std::move(next);
                    }
                    append("\n\n[");append(get(result,"tokens_per_second","0"));append(" tok/s | ");
                    append(std::to_string(applied));append(" live updates applied | ");
                    append(get(result,"knowledge_tokens","0"));append(" update KV tokens | memo hits ");
                    append(get(result,result.count("operation_memo_hits")?"operation_memo_hits":"dense_memo_hits","0"));
                    if(o.meow_think){
                        append(" | thoughts ");append(get(result,"meow_thoughts","0"));
                        append(" | internal KV ");append(get(result,"meow_thought_kv","0"));
                        append("/");append(get(result,"meow_budget","0"));
                        append(" | observed ");append(get(result,"meow_observed","0"));
                        append(" | associations ");append(get(result,"meow_associations","0"));
                    }
                    append("]\n");
                }
                for(const auto& u:updates)if(std::find(applied_ids.begin(),applied_ids.end(),u.first)==applied_ids.end()){
                    append("\n[Update ");append(std::to_string(u.first));append(" not applied; restored to input.]\n");
                    if(!edit.empty())edit+=L'\n';edit+=MeowDock::wide(u.second);
                }
                if(exit_after)exit=true;
            }
        }
        DWORD count=0;
        if(!GetNumberOfConsoleInputEvents(dock.in,&count))throw std::runtime_error("console input unavailable");
        for(DWORD i=0;i<std::min<DWORD>(count,128)&&!exit;++i){
            INPUT_RECORD record{};DWORD got=0;
            if(!ReadConsoleInputW(dock.in,&record,1,&got)||!got)break;
            if(record.EventType==WINDOW_BUFFER_SIZE_EVENT){dirty=true;continue;}
            if(record.EventType!=KEY_EVENT||!record.Event.KeyEvent.bKeyDown)continue;
            dirty=true;
            const auto& k=record.Event.KeyEvent;
            if(k.wVirtualKeyCode==VK_RETURN){submit();continue;}
            if(k.wVirtualKeyCode==VK_PRIOR){scroll+=10;continue;}
            if(k.wVirtualKeyCode==VK_NEXT){scroll=scroll>10?scroll-10:0;continue;}
            if(k.wVirtualKeyCode==VK_ESCAPE){edit.clear();continue;}
            if(k.wVirtualKeyCode==VK_BACK){
                if(!edit.empty()){const auto c=edit.back();edit.pop_back();
                    if(c>=0xdc00&&c<=0xdfff&&!edit.empty()&&edit.back()>=0xd800&&edit.back()<=0xdbff)edit.pop_back();}
                continue;
            }
            if(k.uChar.UnicodeChar==3){if(busy)exit_after=true;else exit=true;continue;}
            if(k.uChar.UnicodeChar>=32&&edit.size()<16384)edit+=k.uChar.UnicodeChar;
        }
        const auto now=Clock::now();
        if(dirty&&now>=redraw){dock.draw(transcript,edit,busy,unsigned(updates.size()),applied,scroll);redraw=now+std::chrono::milliseconds(40);dirty=false;}
        if(!exit)WaitForSingleObject(dock.in,15);
    }
    // Return to normal screen; transcript is available there after exit.
    dock.write(L"\x1b[0m\x1b[?25h\x1b[?1049l");dock.active=false;
    SetConsoleMode(dock.in,dock.im);SetConsoleMode(dock.out,dock.om);
    // Sanitize output via the same console stream filter as ordinary runs.
    Stream final;final.push(transcript,true);
    if(!edit.empty()){std::cout<<"\n Unsent input: ";try{final.push(utf8(edit),true);}catch(const std::exception&){} }
    std::cout<<"\n"<<std::flush;
}

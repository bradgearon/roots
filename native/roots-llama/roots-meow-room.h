// Owner-local mailbox adapter for the Roots Mesh Lotus room registry.
// Included in native_run, after pipe helpers; no second inference owner.
struct MeowRoom {
    fs::path dir;
    bool failed=false;
    explicit MeowRoom(const fs::path& path):dir(path){
        if(dir.empty())return;
        if(!fs::is_regular_file(dir/"room.json")||!fs::is_directory(dir/"pending")||!fs::is_directory(dir/"claimed"))
            throw std::runtime_error("register the room with the desktop host first");
        HANDLE h=CreateFileW((dir/"owner").c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(h==INVALID_HANDLE_VALUE)throw std::runtime_error("room already used; register a fresh room");
        CloseHandle(h);
    }
    bool enabled()const{return !dir.empty()&&!failed;}
    void publish(const std::string& transcript,bool busy,const char* state=nullptr){
        if(!enabled())return;
        try{
            // Publish a bounded UTF-8 tail atomically; readers may see the
            // previous complete snapshot while a new one is being written.
            size_t at=transcript.size()>65536?transcript.size()-65536:0;
            while(at<transcript.size()&&(static_cast<unsigned char>(transcript[at])&0xc0)==0x80)++at;
            auto temp=dir/"snapshot.tmp",dst=dir/"snapshot";
            {std::ofstream out(temp,std::ios::binary|std::ios::trunc);
             out<<(state?state:busy?"Generating":"Ready")<<"\n";
             out.write(transcript.data()+at,std::streamsize(transcript.size()-at));out.close();
             if(!out)throw std::runtime_error("room snapshot write");}
            // A transient sharing violation is retried on the next tick.
            MoveFileExW(temp.c_str(),dst.c_str(),MOVEFILE_REPLACE_EXISTING);
        }catch(const std::exception&){failed=true;}
    }
    std::string take(){
        if(!enabled())return {};
        try{
            if(!fs::is_regular_file(dir/"room.json")){failed=true;return {};}
            std::vector<fs::path> files;
            for(const auto& e:fs::directory_iterator(dir/"pending"))
                if(e.is_regular_file()&&e.path().extension()==".msg")files.push_back(e.path());
            if(files.empty())return {};
            std::sort(files.begin(),files.end(),[](const auto& a,const auto& b){return a.filename()<b.filename();});
            auto src=files.front(),dst=dir/"claimed"/src.filename();
            // Claim before dispatch: no replay after uncertain native failure.
            if(!MoveFileExW(src.c_str(),dst.c_str(),0))return {};
            if(fs::file_size(dst)>16384)return {};
            std::ifstream in(dst,std::ios::binary);
            std::string text((std::istreambuf_iterator<char>(in)),std::istreambuf_iterator<char>());
            if(text.empty()||text.find('\0')!=std::string::npos)return {};
            return text;
        }catch(const std::exception&){return {};}
    }
    void finish(const std::string& transcript){publish(transcript,false,"Closed");}
};

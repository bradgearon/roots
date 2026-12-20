#include "web_api.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace fs=std::filesystem;
using namespace fabric::web;
static bool id_ok(const std::string& s){
    return s.size()==32&&std::all_of(s.begin(),s.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
static void process(Reader& reader,const fs::path& req){
    auto id=req.stem().string();if(!id_ok(id))return;
    auto work=req;work.replace_extension(".work");
    std::error_code ec;fs::rename(req,work,ec);if(ec)return;
    std::string result;
    try{
        std::ifstream f(work,std::ios::binary);std::string data(4097,'\0');f.read(data.data(),data.size());data.resize(std::size_t(f.gcount()));
        auto pos=data.find('\n');
        if(data.size()>4096||pos==std::string::npos)throw std::runtime_error("invalid request");
        auto op=data.substr(0,pos),value=data.substr(pos+1);
        if(value.empty()||value.size()>2048||value.find_first_of("\r\n")!=std::string::npos||value.find('\0')!=std::string::npos)throw std::runtime_error("invalid request value");
        if(op=="search")result="OK\n"+reader.rank(reader.search(value),value);
        else if(op=="fetch")result="OK\n"+reader.rank({reader.fetch(value)},"");
        else throw std::runtime_error("native web service supports HTML search and fetch only");
    }catch(const std::exception& e){result="ERROR\n"+std::string(e.what()).substr(0,200);}
    auto temp=req;temp.replace_extension(".tmp-result");auto res=req;res.replace_extension(".res");
    {std::ofstream f(temp,std::ios::binary|std::ios::trunc);f<<result;if(!f)throw std::runtime_error("cannot write web result");}
    fs::rename(temp,res);fs::remove(work,ec);
    std::cout<<"web_request="<<id<<" "<<result.substr(0,result.find('\n'))<<std::endl;
}
int main(int argc,char** argv){
    try{
        Options opt;fs::path spool;std::string query,url;bool once=false;
        for(int i=1;i<argc;++i){
            std::string a=argv[i];auto value=[&]{if(++i>=argc)throw std::runtime_error("missing argument");return std::string(argv[i]);};
            if(a=="--self-test"){self_test();return 0;}
            else if(a=="--spool")spool=fs::u8path(value());
            else if(a=="--search")query=value();
            else if(a=="--fetch")url=value();
            else if(a=="--gpu")opt.gpu=true;
            else if(a=="--once")once=true;
            else if(a=="--user-agent")opt.user_agent=value();
            else if(a=="--engine"){auto v=value();if(v=="duckduckgo")opt.engine=Engine::duckduckgo;else if(v=="bing")opt.engine=Engine::bing;else throw std::runtime_error("engine must be duckduckgo or bing");}
            else throw std::runtime_error("roots-web --spool DIR [--gpu] [--engine duckduckgo|bing] [--once] | --search QUERY | --fetch URL | --self-test");
        }
#ifndef FABRIC_CUDA
        if(opt.gpu)throw std::runtime_error("CUDA web scoring not built");
#endif
        if(opt.user_agent.find_first_of("\r\n")!=std::string::npos)throw std::runtime_error("invalid User-Agent");
        Reader reader(opt);
        if(!query.empty()){std::cout<<reader.rank(reader.search(query),query);return 0;}
        if(!url.empty()){std::cout<<reader.rank({reader.fetch(url)},"");return 0;}
        if(spool.empty())throw std::runtime_error("--spool DIR required");
        fs::create_directories(spool);
        std::cout<<"web_native_ready="<<fs::absolute(spool).u8string()<<std::endl;
        for(;;){
            std::vector<fs::path> requests;
            for(auto& e:fs::directory_iterator(spool))if(e.is_regular_file()&&e.path().extension()==".req")requests.push_back(e.path());
            std::sort(requests.begin(),requests.end());
            for(auto& req:requests)process(reader,req);
            if(once)break;std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<"roots-web: "<<e.what()<<"\n";return 2;}
}

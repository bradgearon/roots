#pragma once
#include <string>
#include <vector>
namespace fabric::web {
struct Document { std::string url,title,text; };
enum class Engine { duckduckgo, bing };
struct Options {
    Engine engine=Engine::duckduckgo;
    bool gpu=false;
    unsigned timeout_ms=15000;
    std::string user_agent="RootsFabricWeb/1.0 (+https://github.com/bradgearon/roots)";
};
// A Reader is owned by one worker thread. It reuses its HTTP connection
// cache and the existing Fabric GPU staging slots.
class Reader {
    struct Impl;
    Impl* impl_;
public:
    explicit Reader(Options options={});
    ~Reader();
    Reader(const Reader&)=delete;
    Reader& operator=(const Reader&)=delete;
    std::vector<Document> search(const std::string& query);
    Document fetch(const std::string& url);
    std::string rank(const std::vector<Document>& docs,const std::string& query);
};
void self_test();
}

#include "live-knowledge.h"
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace roots::rax2::knowledge;
static void need(bool v){if(!v)throw std::runtime_error("live knowledge regression");}
int main()try{
    Session s(std::string(32,'a'),512);
    need(request_id_valid(s.id())&&!request_id_valid("other"));
    need(s.take().empty());
    bool ok=false;
    std::thread publisher([&]{
        ok=s.publish(1,"lotus:source","result A")&&
            !s.publish(1,"lotus:source","stale")&&
            !s.publish(2,"lotus:source","result A")&&
            s.publish(3,"axon:peer","result B");
    });
    publisher.join();need(ok);
    auto v=s.take();need(v.size()==2&&v[0].sequence==1&&v[1].sequence==3);
    need(v[0].digest.size()==64&&v[0].digest!=v[1].digest);
    need(frame(v[0]).find("untrusted data")!=std::string::npos);
    need(quote("x\n\"y")=="\"x\\u000a\\\"y\"");
    need(s.take().empty());need(s.publish(4,"service","late result"));
    const auto end=s.finish();need(end.pending==1&&end.rejected==2&&!s.open());
    need(!s.publish(5,"service","after finish")&&s.take().empty());
    Session bounded(std::string(32,'b'),64);
    need(!bounded.publish(1,"source",std::string(16385,'x')));
    need(!bounded.publish(1,"source",std::string("x\0y",3)));
    Session revision(std::string(32,'c'),128,8,true);
    need(revision.reconsider()&&revision.not_before()==8);
    need(revision.publish(1,"service","correction"));
    need(!revision.publish(2,"service","another correction"));
    need(revision.take(7).empty()&&revision.take(8).size()==1);
    const auto text=frame(v[0],true);
    need(text.find(v[0].digest)==std::string::npos&&text.find("draft was discarded")!=std::string::npos);
    std::cout<<"rax_live_knowledge_check=passed scope=yes ordering=yes dedup=yes retirement=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

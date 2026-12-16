#include "execution-rpc.h"
#include <iostream>
using namespace roots::memory;
namespace ex=execution_rpc;
void require(bool b){if(!b)throw std::runtime_error("execution RPC contract failure");}
int main(){
    fabric f;f.add_device("ram",std::make_shared<ram_provider>(),1024);
    auto a=f.allocate("ram",16);
    const unsigned char data[]={1,0,0,0,2,0,0,0,3,0,0,0,4,0,0,0};
    f.upload(a,data,sizeof(data));
    unsigned invoked=0;
    ex::service s(f,[&](fabric& owner,const address& src,bytes n){++invoked;return ex::ram_sum(owner,src,n);});
    auto id=s.grant("peer-A",fabric::offset(a,4),8,2,std::chrono::seconds(60));
    auto send=[&](const rpc::packet& p){return s.handle("peer-A",p);};
    auto ok=[](const rpc::packet& p){return p.size()==16&&p[3]==0;};
    require(!ok(s.handle("peer-B",ex::request(id,0,8))));
    require(!ok(send(ex::request(id,4,8))));
    require(!ok(send(ex::request(id,1,4))));
    require(!ok(send(rpc::request(rpc::op::read,id,0,4))));
    require(invoked==0);
    require(ex::sum(send,id,0,8)==5);
    require(ex::sum(send,id,4,4)==3);
    require(!ok(send(ex::request(id,0,4)))&&invoked==2);
    auto revoked=s.grant("peer-A",a,16,1,std::chrono::seconds(60));s.revoke_peer("peer-A");
    require(!ok(send(ex::request(revoked,0,4))));
    auto stale=s.grant("peer-A",a,16,1,std::chrono::seconds(60));f.release(a);
    auto b=f.allocate("ram",16);
    require(!ok(send(ex::request(stale,0,4))));
    f.release(b);
    std::cout<<"execution RPC authorization, range, scalar and lifetime checks passed\n";
}

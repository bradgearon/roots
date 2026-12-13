#include "resident-version.h"
#include <iostream>
using namespace roots::memory;
namespace rv=resident_version;
void require(bool ok){if(!ok)throw std::runtime_error("resident version contract");}
int main(){
    fabric f;f.add_device("ram",std::make_shared<ram_provider>(),80);
    auto base=rv::allocate(f,"ram",64,16);
    rv::visit(base,0,64,true,[&](const address& a,bytes n){
        std::vector<unsigned char> b(host_size(n),7);f.upload(a,b.data(),b.size());
    });
    const auto first=base.parts[0].base.registration_id,second=base.parts[1].base.registration_id;
    rv::copy_stats stats{};
    auto copy=rv::working(f,"ram",base,4,8,stats);
    require(stats.copied==16&&stats.segments==1&&stats.staged==0&&f.stats("ram").allocated==80);
    require(copy.parts[0].base.registration_id!=first&&copy.parts[1].base.registration_id==second);
    bool rejected=false;unsigned calls=0;
    try{rv::visit(copy,12,8,true,[&](const address&,bytes){++calls;});}
    catch(const std::invalid_argument&){rejected=true;}
    require(rejected&&calls==0);
    rv::visit(copy,4,8,true,[&](const address& a,bytes n){
        std::vector<unsigned char> b(host_size(n),12);f.upload(a,b.data(),b.size());
    });
    rv::release(f,copy);require(f.stats("ram").allocated==64);
    std::vector<unsigned char> before(16);f.download(base.parts[0].base,before.data(),before.size());require(before==std::vector<unsigned char>(16,7));
    stats={};copy=rv::working(f,"ram",base,4,8,stats);
    rv::visit(copy,4,8,true,[&](const address& a,bytes n){
        std::vector<unsigned char> b(host_size(n),12);f.upload(a,b.data(),b.size());
    });
    rv::replace(base,copy);rv::release(f,copy);
    require(f.stats("ram").allocated==64&&base.parts[0].base.registration_id!=first&&base.parts[1].base.registration_id==second);
    std::vector<unsigned char> after;
    rv::visit(base,0,64,false,[&](const address& a,bytes n){
        auto at=after.size();after.resize(at+host_size(n));f.download(a,after.data()+at,host_size(n));
    });
    for(size_t i=0;i<after.size();++i)require(after[i]==(i>=4&&i<12?12:7));
    stats={};rejected=false;
    try{auto too_large=rv::working(f,"ram",base,12,8,stats);rv::release(f,too_large);}
    catch(const std::exception&){rejected=true;}
    require(rejected&&f.stats("ram").allocated==64);
    rv::release(f,base);require(f.stats("ram").allocated==0);
    std::cout<<"resident segment identity, copy budget, rollback and commit validated\n";
}

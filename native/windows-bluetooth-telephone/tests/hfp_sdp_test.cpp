// Portable structural check for the actual published HFP SDP record.
#include "../hfp_sdp.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct Element {
    unsigned type;
    std::size_t begin,end;
};
static Element read(const std::vector<std::uint8_t>& r,std::size_t& at,std::size_t limit){
    assert(at<limit);
    auto header=r[at++];unsigned sizeCode=header&7;
    std::size_t length=0;
    if(sizeCode<5)length=std::size_t(1)<<sizeCode;
    else {assert(sizeCode==5&&at<limit);length=r[at++];}
    assert(length<=limit-at);
    Element e{static_cast<unsigned>(header>>3),at,at+length};at+=length;return e;
}
static unsigned scalar(const std::vector<std::uint8_t>& r,Element e,unsigned type,std::size_t bytes){
    assert(e.type==type&&e.end-e.begin==bytes);
    unsigned value=0;for(auto p=e.begin;p<e.end;++p)value=(value<<8)|r[p];return value;
}
static void check(unsigned channel,unsigned version,unsigned features){
    auto r=roots::hfp::serviceRecord(static_cast<std::uint8_t>(channel),static_cast<std::uint16_t>(version),static_cast<std::uint16_t>(features));
    std::size_t p=0;auto root=read(r,p,r.size());assert(root.type==6&&p==r.size());
    std::map<unsigned,Element> attrs; p=root.begin;
    while(p<root.end){
        auto key=scalar(r,read(r,p,root.end),1,2);
        auto val=read(r,p,root.end);assert(attrs.emplace(key,val).second);
    }
    assert(attrs.size()==7);
    auto classes=attrs.at(1);assert(classes.type==6);
    p=classes.begin;assert(scalar(r,read(r,p,classes.end),3,2)==0x111e);
    assert(scalar(r,read(r,p,classes.end),3,2)==0x1203&&p==classes.end);
    auto protocols=attrs.at(4);assert(protocols.type==6);
    p=protocols.begin;auto l2=read(r,p,protocols.end);auto rf=read(r,p,protocols.end);assert(p==protocols.end&&l2.type==6&&rf.type==6);
    auto q=l2.begin;assert(scalar(r,read(r,q,l2.end),3,2)==0x0100&&q==l2.end);
    q=rf.begin;assert(scalar(r,read(r,q,rf.end),3,2)==3);
    assert(scalar(r,read(r,q,rf.end),1,1)==channel&&q==rf.end);
    auto profile=attrs.at(9);assert(profile.type==6);
    p=profile.begin;auto item=read(r,p,profile.end);assert(item.type==6&&p==profile.end);
    q=item.begin;assert(scalar(r,read(r,q,item.end),3,2)==0x111e);
    assert(scalar(r,read(r,q,item.end),1,2)==version&&q==item.end);
    auto name=attrs.at(0x0100);assert(name.type==4);
    assert(std::string(r.begin()+name.begin,r.begin()+name.end)=="Roots Hands-Free");
    assert(scalar(r,attrs.at(0x0311),1,2)==features);
}
int main(){
    for(unsigned i=1;i<=30;++i){check(i,0x0105,0);check(i,0x0105,0x10);check(i,0x0106,0x10);}
    for(auto i:{0,31}){
        bool rejected=false;try{(void)roots::hfp::serviceRecord(static_cast<std::uint8_t>(i));}catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
    }
}

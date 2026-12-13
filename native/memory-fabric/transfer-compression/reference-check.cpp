#include "fixture.h"
#include <iostream>
using namespace roots::memory::compression;
int main()try{
    for(word n:{1u,3u,255u,256u,257u,1029u,8193u}) {
        for(bool random:{false,true}){
            auto v=fixture(n,random);auto x=execute(pack_u32{n},v);
            require(execute(unpack_u32{0,page_count(n)},x)==v,"full parity");
            for(word p=0;p<page_count(n);++p) {
                auto part=execute(unpack_u32{p,1},x);
                require(part==std::vector<word>(v.begin()+p*page_words,v.begin()+p*page_words+page_length(n,p)),"page parity");
            }
        }
    }
    auto v=fixture(4096);auto x=execute(pack_u32{4096},v);
    require(x.bytes()<v.size()*4,"mixed input savings");
    require(x.desc[0].width==0&&x.desc[1].width==1&&x.desc[2].width==2&&x.desc[3].width==4,"four codec modes");
    auto raw=execute(pack_u32{4096},fixture(4096,true));require(raw.bytes()>=16384,"raw fallback signal");
    bool rejected=false;try{(void)execute(unpack_u32{page_count(x.words),1},x);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"invalid range");
    x.offset[2]=0;rejected=false;try{(void)execute(unpack_u32{0,4},x);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"invalid directory");
    std::cout<<"RCP1 CPU reference validated\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

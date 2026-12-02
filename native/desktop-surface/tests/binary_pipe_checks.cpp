#include "../launcher/binary_pipe.h"
#include <sstream>
#include <iostream>
#include <fstream>
#include <filesystem>
using namespace roots::surface::pipe;
int main(int argc,char** argv){
    try{
        const auto obs=observed(2,7,23,100,200,300,300,400,400,-4,10,80,30,"game.exe","\xe6\x97\xa5\xe6\x9c\xac");
        if(argc!=2)throw std::runtime_error("Missing fixtures");
        auto compare=[&](std::string const& bytes,const char* name){
            std::ifstream file(std::filesystem::path(argv[1])/name);std::string expected;file>>expected;
            std::string actual;constexpr char digits[]="0123456789abcdef";
            for(unsigned char c:bytes){actual+=digits[c>>4];actual+=digits[c&15];}
            if(actual!=expected)throw std::runtime_error("Cross-language fixture mismatch");
        };
        compare(obs,"native-observation.hex");compare(item(42,-4,10,80,20,320,0xff123456,0xff765432,"hello"),"native-scene-item.hex");
        std::stringstream in;in<<begin(23,100,200)<<item(42,-4,10,80,20,320,0xff123456,0xff765432,"hello")<<frame(sceneEnd,{})<<obs<<frame(epoch,epochCore("00112233445566778899aabbccddeeff"));
        uint16_t type;std::string c;
        auto check=[](bool ok){if(!ok)throw std::runtime_error("fixture mismatch");};
        check(read(in,type,c)&&type==sceneBegin&&c.size()==20&&get(c,0,4)==23);
        check(read(in,type,c)&&type==sceneItem&&c.size()==41&&get(c,0,8)==42&&get(c,24,2)==5&&get(c,26,2)==320&&c.substr(36)=="hello");
        check(read(in,type,c)&&type==sceneEnd&&c.empty());
        check(read(in,type,c)&&type==observation&&c.size()==98&&get(c,80,2)==8&&get(c,82,2)==6&&c.substr(84,8)=="game.exe");
        check(read(in,type,c)&&type==epoch&&epochValue(c)=="00112233445566778899aabbccddeeff");
        check(!read(in,type,c));
        std::string batch;put(batch,2,2);put(batch,0,2);put(batch,3,2);put(batch,0,2);batch+="abc";put(batch,1,2);put(batch,2,2);batch+="xyz";
        auto p=pairs(batch);check(p.size()==2&&p[0].first=="abc"&&p[0].second.empty()&&p[1].second=="yz");
        batch.pop_back();bool denied=false;try{pairs(batch);}catch(const std::exception&){denied=true;}check(denied);
        std::cout<<"Native binary pipe observation/scene/content checks passed.\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

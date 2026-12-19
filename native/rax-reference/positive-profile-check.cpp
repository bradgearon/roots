#include "positive-profile-registry.h"
#include <iostream>
namespace a=roots::rax2::fixed_admission;
namespace r=roots::rax2::profile_registry;
int main(int argc,char** argv){
    if(argc!=2)return 1;
    const auto dir=std::filesystem::u8path(argv[1]);
    std::filesystem::remove_all(dir);
    const std::string key("model\0device",12);
    if(r::load(dir,key))return 2;
    if(!r::save(dir,key,{a::Profile::ffn,100,90}))return 3;
    const auto e=r::load(dir,key);
    if(!e||e->profile!=a::Profile::ffn||e->stock_ms!=100||e->native_ms!=90)return 4;
    const auto order=a::ordered_profiles(e->profile);
    if(order.front()!=a::Profile::ffn)return 5;
    for(auto p:a::profiles){unsigned count=0;for(auto candidate:order)count+=candidate==p;if(count!=1)return 6;}
    if(a::ordered_profiles()!=a::profiles||a::parse("unknown"))return 7;
    if(r::load(dir,"different")||r::save(dir,key,{a::Profile::all,0,1}))return 8;
    {std::ofstream out(r::entry(dir,key),std::ios::binary|std::ios::trunc);out<<"ffn 100 90\nwrong";}
    if(r::load(dir,key))return 9;
    std::filesystem::remove_all(dir);
    std::cout<<"profile_registry=validated\n";
}

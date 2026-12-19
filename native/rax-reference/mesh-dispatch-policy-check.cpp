#include "mesh-dispatch-policy.h"
#include <iostream>
using namespace roots::rax2::mesh_dispatch;
int main(){
    if(mode(nullptr,"stock")!=Mode::scalar||mode(nullptr,nullptr)!=Mode::scalar||
        mode(nullptr,"recursive")!=Mode::scalar||mode(nullptr,"mesh")!=Mode::automatic)return 1;
    if(mode("0","mesh")!=Mode::scalar||mode("1","mesh")!=Mode::forced_tma||
        mode("auto","mesh")!=Mode::automatic)return 2;
    if(!prefer_stock(Mode::automatic,1024,1)||prefer_stock(Mode::automatic,2048,1)||
        !prefer_stock(Mode::automatic,8192,8)||prefer_stock(Mode::scalar,256,1)||
        prefer_stock(Mode::forced_tma,256,1))return 3;
    if(!auto_mma(nullptr,Mode::automatic)||auto_mma(nullptr,Mode::forced_tma)||
        auto_mma("0",Mode::automatic)||!auto_mma("auto",Mode::forced_tma))return 4;
    if(!mma_geometry(128,8,2)||!mma_geometry(256,8,4)||mma_geometry(512,8,2)||
        mma_geometry(128,8,8)||mma_geometry(128,8,0))return 5;
    std::cout<<"rax_mesh_dispatch_policy=validated short_stock=yes prefill_stock=yes explicit_controls=yes\n";
    return 0;
}

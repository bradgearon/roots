// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "texture_change_map.h"
#include <wrl/client.h>
#include <cstdlib>
#include <iostream>
using Microsoft::WRL::ComPtr;
using namespace roots::surface;
static void check(bool value,const char* label){
    if(!value){std::cerr<<"GPU change map check failed: "<<label<<"\n";std::exit(1);}
}
int main(){
    ComPtr<ID3D11Device> device;ComPtr<ID3D11DeviceContext> context;
    const D3D_FEATURE_LEVEL levels[]={D3D_FEATURE_LEVEL_11_0};
    check(SUCCEEDED(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT,levels,1,D3D11_SDK_VERSION,&device,nullptr,&context)),"WARP test device");
    constexpr int w=321,h=181;
    std::vector<uint32_t> pixels(size_t(w)*h,0xff224466u);
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width=w;desc.Height=h;desc.MipLevels=desc.ArraySize=1;desc.Format=DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.SampleDesc.Count=1;desc.Usage=D3D11_USAGE_DEFAULT;
    // Exercise the capture surface case with no shader-resource bind flag.
    D3D11_SUBRESOURCE_DATA data{pixels.data(),w*4,0};
    ComPtr<ID3D11Texture2D> texture;
    check(SUCCEEDED(device->CreateTexture2D(&desc,&data,&texture)),"source texture");
    TextureChangeMap gate;FrameChangeMap map;
    check(!gate.compare(texture.Get(),map),"no baseline");
    check(gate.commit(texture.Get()),"commit");
    check(gate.compare(texture.Get(),map)&&map.empty()&&map.opaque,"unchanged frame");
    auto write=[&](int x,int y,uint32_t value){
        D3D11_BOX box{UINT(x),UINT(y),0,UINT(x+1),UINT(y+1),1};
        context->UpdateSubresource(texture.Get(),0,&box,&value,4,0);
    };
    write(71,42,0xffcc4466u);
    check(gate.compare(texture.Get(),map)&&!map.empty()&&map.opaque&&map.changed(7,4),"single changed pixel");
    auto rectangles=map.partial(w,h);
    check(rectangles&&rectangles->size()==1,"partial bounds");
    auto r=rectangles->front();
    check(r.left<=71&&r.right>71&&r.top<=42&&r.bottom>42,"changed pixel covered");
    std::vector<ColorPatch> patches;
    check(gate.readPatches(texture.Get(),*rectangles,patches)&&patches.size()==1,"partial staging read");
    const size_t at=(size_t(42-r.top)*(r.right-r.left)+71-r.left)*4;
    check(patches[0].bgra[at]==0x66&&patches[0].bgra[at+1]==0x44&&
          patches[0].bgra[at+2]==0xcc&&patches[0].bgra[at+3]==0xff,"updated BGRA pixel");
    // A native dirty report that omits a second change cannot poison the
    // reference: only reported rectangles are committed. The exact shader
    // can recover the omitted change on the next verification.
    write(250,120,0xffabcdefu);
    check(gate.commitPatches(texture.Get(),*rectangles),"native partial commit");
    check(gate.compare(texture.Get(),map)&&!map.empty()&&!map.changed(7,4)&&map.changed(25,12),"unreported change remains detectable");
    check(gate.commit(texture.Get())&&gate.compare(texture.Get(),map)&&map.empty(),"updated baseline");
    write(71,42,0x00224466u);
    check(gate.compare(texture.Get(),map)&&!map.empty()&&!map.opaque&&!map.partial(w,h),"nonopaque full fallback");
    gate.resetReference();
    check(!gate.compare(texture.Get(),map),"source invalidation");
    std::cout<<"GPU change map shader and partial readback checks passed\n";
}

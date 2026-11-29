// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "texture_activity.h"
#include <d3dcompiler.h>
#include <d3d11_4.h>
#include <wrl/client.h>
#include <cstring>
#include <iostream>
using Microsoft::WRL::ComPtr;
namespace roots::surface {
namespace {
constexpr char shader[]=R"(
Texture2D<float4> source : register(t0);
RWStructuredBuffer<uint4> summary : register(u0);
cbuffer Geometry : register(b0) {
    uint width; uint height; uint maskCount; uint spare;
    int4 masks[256];
};
uint luminance(int2 p) {
    [loop] for(uint i=0;i<maskCount;++i) {
        int4 m=masks[i];
        if(p.x>=m.x && p.y>=m.y && p.x<m.z && p.y<m.w) return 255;
    }
    float3 rgb=source.Load(int3(p,0)).rgb;
    return (uint)round(saturate(dot(rgb,float3(0.299,0.587,0.114)))*255);
}
[numthreads(8,6,1)]
void main(uint3 id:SV_DispatchThreadID) {
    if(id.x>=32||id.y>=18)return;
    int2 lo=int2(width*id.x/32,height*id.y/18);
    int2 hi=int2(width*(id.x+1)/32,height*(id.y+1)/18);
    uint4 total=0;
    [loop] for(int y=0;y<8;++y) [loop] for(int x=0;x<8;++x) {
        int2 p=min(int2(width-1,height-1),lo+max(int2(0,0),hi-lo-1)*int2(x,y)/7);
        int v=luminance(p);
        uint dx=abs(v-(int)luminance(int2(min((int)width-1,p.x+2),p.y)));
        uint dy=abs(v-(int)luminance(int2(p.x,min((int)height-1,p.y+2))));
        total+=uint4(v,dx,dy,dx+dy>=48?1:0);
    }
    summary[id.y*32+id.x]=uint4(total.xyz/64,total.w*255/64);
}
)";
struct Constants {uint32_t width,height,count,spare;RECT masks[256];};
static_assert(sizeof(RECT)==16);
struct TileResult {uint32_t l,x,y,d;};
}
struct TextureActivity::Impl {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11Multithread> multithread;
    ComPtr<ID3D11ComputeShader> compute;
    ComPtr<ID3D11Buffer> constants,summary,readback;
    ComPtr<ID3D11UnorderedAccessView> uav;
    ComPtr<ID3D11Texture2D> copy;
    ComPtr<ID3D11ShaderResourceView> view;
    bool failed=false,announced=false;
    bool init(ID3D11Device* d){
        device=d;device->GetImmediateContext(&context);
        if(!context||FAILED(context.As(&multithread)))return false;
        multithread->SetMultithreadProtected(TRUE);
        ComPtr<ID3DBlob> code,errors;
        if(FAILED(D3DCompile(shader,sizeof(shader)-1,nullptr,nullptr,nullptr,"main","cs_5_0",
            D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&errors)))return false;
        if(FAILED(device->CreateComputeShader(code->GetBufferPointer(),code->GetBufferSize(),nullptr,&compute)))return false;
        D3D11_BUFFER_DESC b{};b.ByteWidth=sizeof(Constants);b.Usage=D3D11_USAGE_DEFAULT;b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(FAILED(device->CreateBuffer(&b,nullptr,&constants)))return false;
        b={};b.ByteWidth=sizeof(TileResult)*ScreenStructure::cells;b.Usage=D3D11_USAGE_DEFAULT;
        b.BindFlags=D3D11_BIND_UNORDERED_ACCESS;b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;b.StructureByteStride=sizeof(TileResult);
        if(FAILED(device->CreateBuffer(&b,nullptr,&summary)))return false;
        D3D11_UNORDERED_ACCESS_VIEW_DESC u{};u.Format=DXGI_FORMAT_UNKNOWN;u.ViewDimension=D3D11_UAV_DIMENSION_BUFFER;
        u.Buffer.NumElements=ScreenStructure::cells;
        if(FAILED(device->CreateUnorderedAccessView(summary.Get(),&u,&uav)))return false;
        b.Usage=D3D11_USAGE_STAGING;b.BindFlags=0;b.CPUAccessFlags=D3D11_CPU_ACCESS_READ;b.MiscFlags=0;b.StructureByteStride=0;
        return SUCCEEDED(device->CreateBuffer(&b,nullptr,&readback));
    }
    bool read(ID3D11Texture2D* texture,int w,int h,std::vector<RECT> const& masks,ScreenStructure& out){
        if(failed||!texture||w<2||h<2||masks.size()>256)return false;
        ComPtr<ID3D11Device> current;texture->GetDevice(&current);
        if(!device){if(!init(current.Get())){failed=true;return false;}}
        if(current.Get()!=device.Get())return false;
        D3D11_TEXTURE2D_DESC source{};texture->GetDesc(&source);
        if(source.Format!=DXGI_FORMAT_B8G8R8A8_UNORM||source.ArraySize!=1||source.MipLevels!=1||
           source.SampleDesc.Count!=1||source.Width!=UINT(w)||source.Height!=UINT(h))return false;
        struct ContextGuard {ID3D11Multithread* lock; explicit ContextGuard(ID3D11Multithread* p):lock(p){lock->Enter();} ~ContextGuard(){lock->Leave();}} guard(multithread.Get());
        // Capture textures may lack the SRV bind flag. Copy on the GPU only
        // when needed; never stage the full source for this reduction.
        ComPtr<ID3D11ShaderResourceView> input;
        if((source.BindFlags&D3D11_BIND_SHADER_RESOURCE)&&SUCCEEDED(device->CreateShaderResourceView(texture,nullptr,&input))){
        }else{
            D3D11_TEXTURE2D_DESC old{};if(copy)copy->GetDesc(&old);
            if(!copy||!view||old.Width!=source.Width||old.Height!=source.Height){
                copy.Reset();view.Reset();
                source.Usage=D3D11_USAGE_DEFAULT;source.BindFlags=D3D11_BIND_SHADER_RESOURCE;
                source.CPUAccessFlags=0;source.MiscFlags=0;
                if(FAILED(device->CreateTexture2D(&source,nullptr,&copy))||
                   FAILED(device->CreateShaderResourceView(copy.Get(),nullptr,&view)))return false;
            }
            context->CopyResource(copy.Get(),texture);input=view;
        }
        Constants c{};c.width=w;c.height=h;c.count=static_cast<uint32_t>(masks.size());
        std::copy(masks.begin(),masks.end(),c.masks);
        context->UpdateSubresource(constants.Get(),0,nullptr,&c,0,0);
        ID3D11ShaderResourceView* srv=input.Get();ID3D11UnorderedAccessView* u=uav.Get();ID3D11Buffer* cb=constants.Get();
        context->CSSetShader(compute.Get(),nullptr,0);context->CSSetShaderResources(0,1,&srv);
        context->CSSetUnorderedAccessViews(0,1,&u,nullptr);context->CSSetConstantBuffers(0,1,&cb);
        context->Dispatch(4,3,1);
        srv=nullptr;u=nullptr;cb=nullptr;context->CSSetShaderResources(0,1,&srv);
        context->CSSetUnorderedAccessViews(0,1,&u,nullptr);context->CSSetConstantBuffers(0,1,&cb);context->CSSetShader(nullptr,nullptr,0);
        context->CopyResource(readback.Get(),summary.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if(FAILED(context->Map(readback.Get(),0,D3D11_MAP_READ,0,&mapped)))return false;
        const auto* data=static_cast<TileResult const*>(mapped.pData);
        out.width=w;out.height=h;
        for(size_t i=0;i<out.tiles.size();++i)out.tiles[i]={uint8_t(data[i].l),uint8_t(data[i].x),uint8_t(data[i].y),uint8_t(data[i].d)};
        context->Unmap(readback.Get(),0);
        if(!announced){announced=true;std::cerr<<"Surface: activity GPU texture reduction 32x18\n";}
        return true;
    }
};
TextureActivity::TextureActivity():impl(std::make_unique<Impl>()){}
TextureActivity::~TextureActivity()=default;
bool TextureActivity::read(ID3D11Texture2D* texture,int w,int h,std::vector<RECT> const& masks,ScreenStructure& out){
    return impl->read(texture,w,h,masks,out);
}
}

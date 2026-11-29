// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "texture_change_map.h"
#include <d3dcompiler.h>
#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <wrl/client.h>
#include <cstring>
#include <iostream>
using Microsoft::WRL::ComPtr;
namespace roots::surface {
namespace {
constexpr char changeShader[]=R"(
Texture2D<float4> currentFrame : register(t0);
Texture2D<float4> referenceFrame : register(t1);
RWStructuredBuffer<uint> result : register(u0);
cbuffer Extent : register(b0) { uint width; uint height; uint2 spare; };
groupshared uint flags;
[numthreads(8,8,1)]
void main(uint3 group:SV_GroupID,uint3 tid:SV_GroupThreadID,uint lane:SV_GroupIndex) {
    if(lane==0)flags=0;
    GroupMemoryBarrierWithGroupSync();
    uint2 lo=uint2(width*group.x/32,height*group.y/18);
    uint2 hi=uint2(width*(group.x+1)/32,height*(group.y+1)/18);
    uint local=0;
    // Compare all pixels on the GPU, not just a sparse luminance sample.
    // This catches small glyph changes and equal-luminance color changes.
    for(uint y=lo.y+tid.y;y<hi.y;y+=8) {
        for(uint x=lo.x+tid.x;x<hi.x;x+=8) {
            float4 a=currentFrame.Load(int3(x,y,0));
            float4 b=referenceFrame.Load(int3(x,y,0));
            if(any(a!=b))local|=1;
            if(a.a<0.9999)local|=2;
            if(local==3)break;
        }
        if(local==3)break;
    }
    if(local!=0)InterlockedOr(flags,local);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        uint tile=group.y*32+group.x;
        if(flags&1)InterlockedOr(result[tile/32],1u<<(tile%32));
        if(flags&2)InterlockedOr(result[18],1u);
    }
}
)";
struct Extent {uint32_t width,height,spare[2];};
constexpr UINT resultBytes=UINT((FrameChangeMap::words+1)*sizeof(uint32_t));
struct ContextLock{
    ID3D11Multithread* lock;
    explicit ContextLock(ID3D11Multithread* p):lock(p){lock->Enter();}
    ~ContextLock(){lock->Leave();}
};
}
struct TextureChangeMap::Impl {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11Multithread> multithread;
    ComPtr<ID3D11ComputeShader> shader;
    ComPtr<ID3D11Buffer> constants,mask,readback;
    ComPtr<ID3D11UnorderedAccessView> maskView;
    ComPtr<ID3D11Texture2D> reference,inputCopy,staging;
    ComPtr<ID3D11ShaderResourceView> referenceView,copyView;
    UINT width=0,height=0;
    bool failed=false,valid=false,announced=false;
    void resetReference()noexcept{valid=false;referenceView.Reset();reference.Reset();inputCopy.Reset();copyView.Reset();staging.Reset();width=height=0;}
    bool init(ID3D11Device* d){
        // WARP or an older feature level may be slower than the CPU path.
        if(d->GetFeatureLevel()<D3D_FEATURE_LEVEL_11_0)return false;
        ComPtr<IDXGIDevice> dxgi;ComPtr<IDXGIAdapter> adapter;ComPtr<IDXGIAdapter1> adapter1;
        DXGI_ADAPTER_DESC1 info{};
        if(FAILED(d->QueryInterface(IID_PPV_ARGS(&dxgi)))||
           FAILED(dxgi->GetAdapter(&adapter))||FAILED(adapter.As(&adapter1))||
           FAILED(adapter1->GetDesc1(&info)))return false;
#ifndef ROOTS_TEST_GPU_CHANGE_MAP_WARP
        if(info.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)return false;
#endif
        device=d;device->GetImmediateContext(&context);
        if(!context||FAILED(context.As(&multithread)))return false;
        multithread->SetMultithreadProtected(TRUE);
        ComPtr<ID3DBlob> code,errors;
        if(FAILED(D3DCompile(changeShader,sizeof(changeShader)-1,nullptr,nullptr,nullptr,
            "main","cs_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&errors))||
           FAILED(device->CreateComputeShader(code->GetBufferPointer(),code->GetBufferSize(),nullptr,&shader)))return false;
        D3D11_BUFFER_DESC desc{};desc.ByteWidth=sizeof(Extent);desc.Usage=D3D11_USAGE_DEFAULT;desc.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        if(FAILED(device->CreateBuffer(&desc,nullptr,&constants)))return false;
        desc={};desc.ByteWidth=resultBytes;desc.Usage=D3D11_USAGE_DEFAULT;
        desc.BindFlags=D3D11_BIND_UNORDERED_ACCESS;desc.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;desc.StructureByteStride=4;
        if(FAILED(device->CreateBuffer(&desc,nullptr,&mask)))return false;
        D3D11_UNORDERED_ACCESS_VIEW_DESC view{};view.Format=DXGI_FORMAT_UNKNOWN;view.ViewDimension=D3D11_UAV_DIMENSION_BUFFER;
        view.Buffer.NumElements=FrameChangeMap::words+1;
        if(FAILED(device->CreateUnorderedAccessView(mask.Get(),&view,&maskView)))return false;
        desc.Usage=D3D11_USAGE_STAGING;desc.BindFlags=0;desc.MiscFlags=0;desc.StructureByteStride=0;desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        return SUCCEEDED(device->CreateBuffer(&desc,nullptr,&readback));
    }
    bool prepare(ID3D11Texture2D* texture,D3D11_TEXTURE2D_DESC& d){
        if(failed||!texture)return false;
        ComPtr<ID3D11Device> owner;texture->GetDevice(&owner);
        if(!device){if(!init(owner.Get())){failed=true;return false;}}
        if(owner.Get()!=device.Get()||FAILED(device->GetDeviceRemovedReason()))return false;
        texture->GetDesc(&d);
        if(d.Format!=DXGI_FORMAT_B8G8R8A8_UNORM||d.MipLevels!=1||d.ArraySize!=1||
           d.SampleDesc.Count!=1||d.Width<32||d.Height<18)return false;
        if(width!=d.Width||height!=d.Height){
            resetReference();width=d.Width;height=d.Height;
        }
        return true;
    }
    static D3D11_TEXTURE2D_DESC shaderDesc(D3D11_TEXTURE2D_DESC d){
        d.Usage=D3D11_USAGE_DEFAULT;d.BindFlags=D3D11_BIND_SHADER_RESOURCE;d.CPUAccessFlags=0;d.MiscFlags=0;return d;
    }
    bool commit(ID3D11Texture2D* texture){
        D3D11_TEXTURE2D_DESC d{};
        if(!prepare(texture,d)){resetReference();return false;}
        ContextLock guard(multithread.Get());
        if(!reference){
            auto desc=shaderDesc(d);
            if(FAILED(device->CreateTexture2D(&desc,nullptr,&reference))||
               FAILED(device->CreateShaderResourceView(reference.Get(),nullptr,&referenceView))){
                resetReference();failed=true;return false;
            }
        }
        context->CopyResource(reference.Get(),texture);
        valid=SUCCEEDED(device->GetDeviceRemovedReason());
        return valid;
    }
    // Native dirty regions can omit frames when capture consumption falls
    // behind. Keep the GPU reference identical to the retained CPU snapshot:
    // never advance the entire reference after a partial metadata update.
    bool commitPatches(ID3D11Texture2D* texture,std::vector<PixelRect> const& regions){
        D3D11_TEXTURE2D_DESC d{};
        if(!prepare(texture,d)||!valid||!reference||regions.empty()||regions.size()>12)return false;
        for(auto const& r:regions)if(r.left<0||r.top<0||r.right<=r.left||r.bottom<=r.top||
            r.right>int(width)||r.bottom>int(height))return false;
        ContextLock guard(multithread.Get());
        for(auto const& r:regions){
            D3D11_BOX box{UINT(r.left),UINT(r.top),0,UINT(r.right),UINT(r.bottom),1};
            context->CopySubresourceRegion(reference.Get(),0,box.left,box.top,0,texture,0,&box);
        }
        valid=SUCCEEDED(device->GetDeviceRemovedReason());
        return valid;
    }
    bool compare(ID3D11Texture2D* texture,FrameChangeMap& out){
        D3D11_TEXTURE2D_DESC d{};
        if(!prepare(texture,d)||!valid||!referenceView)return false;
        ContextLock guard(multithread.Get());
        ComPtr<ID3D11ShaderResourceView> input;
        if(!(d.BindFlags&D3D11_BIND_SHADER_RESOURCE)||FAILED(device->CreateShaderResourceView(texture,nullptr,&input))){
            if(!inputCopy){
                auto desc=shaderDesc(d);
                if(FAILED(device->CreateTexture2D(&desc,nullptr,&inputCopy))||
                   FAILED(device->CreateShaderResourceView(inputCopy.Get(),nullptr,&copyView))){
                    resetReference();failed=true;return false;
                }
            }
            context->CopyResource(inputCopy.Get(),texture);input=copyView;
        }
        const Extent size{width,height,{}};
        context->UpdateSubresource(constants.Get(),0,nullptr,&size,0,0);
        const UINT zero[4]={};context->ClearUnorderedAccessViewUint(maskView.Get(),zero);
        ID3D11ShaderResourceView* inputs[]={input.Get(),referenceView.Get()};
        ID3D11UnorderedAccessView* uav=maskView.Get();ID3D11Buffer* cb=constants.Get();
        context->CSSetShader(shader.Get(),nullptr,0);context->CSSetShaderResources(0,2,inputs);
        context->CSSetUnorderedAccessViews(0,1,&uav,nullptr);context->CSSetConstantBuffers(0,1,&cb);
        context->Dispatch(FrameChangeMap::columns,FrameChangeMap::rows,1);
        inputs[0]=inputs[1]=nullptr;uav=nullptr;cb=nullptr;
        context->CSSetShaderResources(0,2,inputs);context->CSSetUnorderedAccessViews(0,1,&uav,nullptr);
        context->CSSetConstantBuffers(0,1,&cb);context->CSSetShader(nullptr,nullptr,0);
        context->CopyResource(readback.Get(),mask.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if(FAILED(context->Map(readback.Get(),0,D3D11_MAP_READ,0,&mapped))){resetReference();failed=true;return false;}
        std::memcpy(out.bits.data(),mapped.pData,sizeof(out.bits));
        uint32_t transparent=0;std::memcpy(&transparent,static_cast<uint8_t const*>(mapped.pData)+sizeof(out.bits),4);
        out.opaque=transparent==0;context->Unmap(readback.Get(),0);
        if(!announced){announced=true;std::cerr<<"Surface: GPU frame-change map 32x18; 76-byte readback; partial updates enabled\n";}
        return true;
    }
    bool readPatches(ID3D11Texture2D* texture,std::vector<PixelRect> const& regions,std::vector<ColorPatch>& out){
        D3D11_TEXTURE2D_DESC d{};
        if(!prepare(texture,d)||!valid||regions.empty()||regions.size()>12)return false;
        for(auto const& r:regions)if(r.left<0||r.top<0||r.right<=r.left||r.bottom<=r.top||
           r.right>int(width)||r.bottom>int(height))return false;
        // Allocate and validate before mapping; only the selected rectangles
        // are copied from GPU memory into the staging resource.
        std::vector<ColorPatch> patches;patches.reserve(regions.size());
        for(auto const& r:regions)patches.push_back({r,std::vector<uint8_t>(size_t(r.right-r.left)*(r.bottom-r.top)*4)});
        ContextLock guard(multithread.Get());
        if(!staging){
            d.Usage=D3D11_USAGE_STAGING;d.BindFlags=0;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;d.MiscFlags=0;
            if(FAILED(device->CreateTexture2D(&d,nullptr,&staging)))return false;
        }
        for(auto const& r:regions){
            D3D11_BOX box{UINT(r.left),UINT(r.top),0,UINT(r.right),UINT(r.bottom),1};
            context->CopySubresourceRegion(staging.Get(),0,box.left,box.top,0,texture,0,&box);
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if(FAILED(context->Map(staging.Get(),0,D3D11_MAP_READ,0,&mapped)))return false;
        for(auto& p:patches){
            auto const& r=p.bounds;const size_t row=size_t(r.right-r.left)*4;
            for(int y=r.top;y<r.bottom;++y)
                std::memcpy(p.bgra.data()+size_t(y-r.top)*row,
                    static_cast<uint8_t const*>(mapped.pData)+size_t(y)*mapped.RowPitch+size_t(r.left)*4,row);
        }
        context->Unmap(staging.Get(),0);out=std::move(patches);return true;
    }
};
TextureChangeMap::TextureChangeMap():impl(std::make_unique<Impl>()){}
TextureChangeMap::~TextureChangeMap()=default;
bool TextureChangeMap::compare(ID3D11Texture2D* t,FrameChangeMap& out){return impl->compare(t,out);}
bool TextureChangeMap::commit(ID3D11Texture2D* t){return impl->commit(t);}
bool TextureChangeMap::commitPatches(ID3D11Texture2D* t,std::vector<PixelRect> const& r){return impl->commitPatches(t,r);}
bool TextureChangeMap::readPatches(ID3D11Texture2D* t,std::vector<PixelRect> const& r,std::vector<ColorPatch>& out){return impl->readPatches(t,r,out);}
void TextureChangeMap::resetReference()noexcept{impl->resetReference();}
}

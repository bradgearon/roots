// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <windows.h>
#include <d3d11.h>
#include <memory>
#include <vector>
#include "screen_activity.h"
namespace roots::surface {
class TextureActivity {
public:
    TextureActivity();
    ~TextureActivity();
    bool read(ID3D11Texture2D* texture,int width,int height,std::vector<RECT> const& masks,ScreenStructure& output);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}

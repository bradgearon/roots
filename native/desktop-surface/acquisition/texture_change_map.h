// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "frame_change_map.h"
#include <windows.h>
#include <d3d11.h>
#include <memory>
namespace roots::surface {
struct ColorPatch {PixelRect bounds;std::vector<uint8_t> bgra;};
// Optional hardware-only comparison lane. References and pixel copies
// are owned by the capture thread, never by WGC's callback or OCR workers.
class TextureChangeMap {
public:
    TextureChangeMap();
    ~TextureChangeMap();
    bool compare(ID3D11Texture2D* texture,FrameChangeMap& result);
    bool commit(ID3D11Texture2D* texture);
    bool commitPatches(ID3D11Texture2D* texture,std::vector<PixelRect> const& regions);
    bool readPatches(ID3D11Texture2D* texture,std::vector<PixelRect> const& regions,
                     std::vector<ColorPatch>& patches);
    void resetReference()noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}

// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <windows.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include "surface_debug.h"

struct OverlayElement {
    uint64_t id{};
    RECT bounds{}; // physical desktop pixels
    uint16_t font16{}; // em size in sixteenths of a pixel
    uint32_t foreground{}, background{}; // AARRGGBB
    std::wstring original;
    LONG layoutRight{}; // verified text extension; mask remains bounds
    bool same(const OverlayElement& other) const {
        return EqualRect(&bounds,&other.bounds)&&font16==other.font16&&
            foreground==other.foreground&&background==other.background&&original==other.original&&layoutRight==other.layoutRight;
    }
};

struct OverlayScene {
    HWND source{};
    DWORD pid{};
    RECT sourceBounds{};
    std::vector<OverlayElement> elements;
    bool debug=false;
    uint64_t debugEpoch{};
    RECT captureBounds{};
    std::shared_ptr<roots::surface::DebugFeed> feed;
    std::vector<roots::surface::DebugBox> tracks; // desktop bounds; all visible recognized tracks
    std::wstring captureStatus;
};

// A mailbox, not a queue of paint commands. Capture owns source identity;
// the render thread owns every graphics/window resource. Translation may only
// fill a still-live element ID; no incoming packet can move the element.
class RetainedOverlay {
public:
    explicit RetainedOverlay(bool software,bool probe=false);
    ~RetainedOverlay();
    RetainedOverlay(const RetainedOverlay&)=delete;
    RetainedOverlay& operator=(const RetainedOverlay&)=delete;
    void publish(OverlayScene scene);
    void translate(uint64_t id,std::wstring text);
    void original(uint64_t id);
    // Content-addressed result: safe even when no element is currently visible.
    void remember(std::wstring source,std::wstring replacement);
    void rememberMany(std::vector<std::pair<std::wstring,std::wstring>> results);
    void clear();
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

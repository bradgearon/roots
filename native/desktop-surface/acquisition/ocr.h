#pragma once
#include <windows.h>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>
#include "surface_style.h"
#include "../compositor/surface_debug.h"

struct SurfaceText {
    std::wstring text;
    RECT bounds{};
    roots::surface::TextStyle style{};
    float confidence=-1.f; // unavailable for UIA/Windows OCR; Tesseract reports 0..100
    bool retained=false; // fresh pixels matched a previously recognized label
    bool optical=false; // distinguish OCR from trusted UI Automation labels
    uint64_t trackingId{};
    float detectorScore{}; // neural text-region evidence // process-unique optical identity; never persisted
    bool operator==(const SurfaceText& r) const {
        return text == r.text && EqualRect(&bounds, &r.bounds);
    }
};
class OcrLane {
public:
    explicit OcrLane(bool dynamic=false,bool debug=false,void(*wakeOwner)()=nullptr,void(*wakeResults)()=nullptr);
    ~OcrLane();
    OcrLane(const OcrLane&) = delete;
    OcrLane& operator=(const OcrLane&) = delete;
    void reset() noexcept;
    // Returns false when there was no new readable frame. Never writes a bitmap.
    // desktopBounds is nonempty only when the capture-to-screen transform
    // was verified. OCR output itself retains capture-frame coordinates.
    bool read(HWND window, std::vector<SurfaceText>& output, RECT& desktopBounds,
              const std::vector<RECT>& masks, std::vector<SurfaceText>* semantic=nullptr);
    // Stable diagnostics; contains no captured pixels or text.
    const char* status() const noexcept;
    std::shared_ptr<roots::surface::DebugFeed> debugFeed() const noexcept;
    uint64_t debugEpoch() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

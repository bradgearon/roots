// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "detector_postprocess.h"
#include <memory>
#include <vector>
namespace roots::surface {
struct DetectorImage {
    int width{},height{},sourceWidth{},sourceHeight{};
    std::vector<uint8_t> bgr;
};
class TextDetector {
public:
    TextDetector();
    ~TextDetector();
    bool available() const noexcept;
    // false is runtime failure, not an empty detection result.
    bool detect(DetectorImage const&,std::vector<DetectedRegion>&);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}

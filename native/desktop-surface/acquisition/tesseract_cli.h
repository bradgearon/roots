// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "ocr.h"
#include <filesystem>
#include <string>

// Compatibility fallback for the already-installed Tesseract executable.
// PGM input and TSV output travel exclusively through inherited private pipes.
// Use only when neither the native C API nor a matching Windows OCR engine works.
bool tesseractCli(const std::filesystem::path& executable,const std::filesystem::path& data,
    const std::wstring& language,const uint8_t* gray,int width,int height,int stride,
    std::vector<SurfaceText>& rows);

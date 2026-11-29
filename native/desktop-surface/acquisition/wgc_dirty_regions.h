// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "frame_change_map.h"
#include <winrt/Windows.Foundation.Metadata.h>
#include <winrt/Windows.Graphics.Capture.h>

namespace roots::surface {
// Compile-time projection guard AND runtime guard. A build using a pre-26100
// SDK must not name an enum/interface absent from its WinRT projection.
template<class Session,class Frame>
bool enableNativeDirtyRegions(Session const& session)noexcept{
    if constexpr(requires(Session const& s,Frame const& f){
        s.DirtyRegionMode();s.DirtyRegionMode(s.DirtyRegionMode());
        f.DirtyRegionMode();f.DirtyRegions();
    }){
        try{
            using winrt::Windows::Foundation::Metadata::ApiInformation;
            if(!ApiInformation::IsPropertyPresent(L"Windows.Graphics.Capture.GraphicsCaptureSession",L"DirtyRegionMode")||
               !ApiInformation::IsPropertyPresent(L"Windows.Graphics.Capture.Direct3D11CaptureFrame",L"DirtyRegions")||
               !ApiInformation::IsPropertyPresent(L"Windows.Graphics.Capture.Direct3D11CaptureFrame",L"DirtyRegionMode"))return false;
            using Mode=decltype(session.DirtyRegionMode());
            session.DirtyRegionMode(Mode::ReportOnly);
            return session.DirtyRegionMode()==Mode::ReportOnly;
        }catch(...){return false;}
    }else return false;
}
// Merge reports from *every* dequeued frame, even the ones the owner discards
// in favor of a newer frame. A missing/malformed report is not an empty frame.
template<class Frame>
bool accumulateNativeDirtyRegions(Frame const& frame,int w,int h,FrameChangeMap& map,
                                  unsigned& count)noexcept{
    if constexpr(requires(Frame const& f){f.DirtyRegionMode();f.DirtyRegions();}){
        try{
            using Mode=decltype(frame.DirtyRegionMode());
            if(frame.DirtyRegionMode()!=Mode::ReportOnly)return false;
            const auto size=frame.ContentSize();
            if(size.Width!=w||size.Height!=h)return false;
            auto dirty=frame.DirtyRegions();
            if(!dirty||dirty.Size()>256-count)return false;
            for(auto const& r:dirty){
                const int64_t right=int64_t(r.X)+r.Width,bottom=int64_t(r.Y)+r.Height;
                if(r.X<0||r.Y<0||r.Width<=0||r.Height<=0||right>w||bottom>h||
                   !map.includeRect({r.X,r.Y,int(right),int(bottom)},w,h))return false;
                ++count;
            }
            return true;
        }catch(...){return false;}
    }else return false;
}
}

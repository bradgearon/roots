// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "text_detector.h"
#include "regional_discovery.h"
#include <iostream>
int main(){
    using namespace roots::surface;
    TextDetector detector;
    if(!detector.available()){std::cerr<<"Pinned text detector unavailable\n";return 1;}
    // Exercise changing input shapes within a single resident session, as
    // regional discovery does, including a reduced large scene and a small ROI.
    for(auto scope:std::vector<PixelRect>{{0,0,640,640},{500,100,756,228},{50,800,178,864},{0,0,640,640}}){
        DetectorImage image;
        image.sourceWidth=scope.right-scope.left;image.sourceHeight=scope.bottom-scope.top;
        image.width=scope.left==0?320:image.sourceWidth;
        image.height=scope.left==0?320:image.sourceHeight;
        image.bgr.assign(size_t(image.width)*image.height*3,240);
        const int y0=image.height/3,y1=std::min(image.height,y0+28);
        for(int x=8;x<image.width-8;++x)for(int y=y0;y<y1;++y){
            if(x%25<4||y<y0+4||y>y1-5||y==y0+14){
                auto at=(size_t(y)*image.width+x)*3;image.bgr[at]=image.bgr[at+1]=image.bgr[at+2]=20;
            }
        }
        std::vector<DetectedRegion> regions;
        if(!detector.detect(image,regions)){std::cerr<<"Detector inference failed for "<<image.width<<"x"<<image.height<<'\n';return 1;}
        for(auto const& r:regions){
            auto mapped=mapDetectionToSource(scope,r.bounds);
            if(!mapped||!containsRegion(scope,*mapped))return 1;
        }
    }
    std::cout<<"Pinned detector inference and variable regional shapes passed\n";return 0;
}

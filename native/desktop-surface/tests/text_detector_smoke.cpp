// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "text_detector.h"
#include <iostream>
int main(){
    roots::surface::TextDetector detector;
    if(!detector.available()){std::cerr<<"Pinned text detector unavailable\n";return 1;}
    roots::surface::DetectorImage image;image.width=image.height=image.sourceWidth=image.sourceHeight=320;
    image.bgr.assign(320*320*3,240);
    for(int i=0;i<7;++i)for(int y=80;y<108;++y)for(int x=20+i*25;x<38+i*25;++x){
        if(x%25<4||y<84||y>103||y==94){
            auto at=(size_t(y)*320+x)*3;image.bgr[at]=image.bgr[at+1]=image.bgr[at+2]=20;
        }
    }
    std::vector<roots::surface::DetectedRegion> regions;
    if(!detector.detect(image,regions)){std::cerr<<"Detector inference failed\n";return 1;}
    for(auto const& r:regions)if(r.bounds.left<0||r.bounds.top<0||r.bounds.right>320||r.bounds.bottom>320)return 1;
    std::cout<<"Pinned detector inference passed\n";return 0;
}

#include "kv-row-directory.h"
#include <iostream>
#include <stdexcept>
using namespace roots::rax2::kv;
static void need(bool ok){if(!ok)throw std::runtime_error("KV row directory regression");}
int main()try{
    RowDirectory d;d.stage(17,3);need(!d.resolve(17)&&d.pending());
    d.retire();auto first=d.resolve(17)->generation;
    need(d.resolve(17,first)->position==3&&d.ready()==1);
    d.stage(17,99);need(!d.resolve(17,first));d.retire();
    auto second=d.resolve(17)->generation;
    need(second>first&&!d.resolve(17,first)&&d.resolve(17,second)->position==99);
    d.stage(18,100);d.invalidate();d.retire();
    need(!d.resolve(17)&&!d.resolve(18)&&d.invalidated()==2);
    d.stage(17,0);d.retire();need(d.resolve(17)->generation>second);
    d.stage(18,1);unsigned seen=0;
    d.visit_ready([&](unsigned cell,const NativeRow& row){need(cell==17&&row.ready&&row.position==0);++seen;});
    need(seen==1);d.retire();seen=0;
    d.visit_ready([&](unsigned,const NativeRow&){++seen;});need(seen==2);
    std::cout<<"rax_kv_row_directory=passed staged=yes retired=yes stale_rejected=yes reset=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

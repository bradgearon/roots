#pragma once
#include "fabric-paged.h"
namespace roots::rct::assembly {
// One exclusive batch owns its file-backed pinned sources, two reusable
// native Fabric slots, a shared projection, and captured graph instances.
// No native handles escape. Routing is a known ordered dependency list.
struct ExpertPipelineTrial {
    bool retain=false,overlap=false;
    unsigned rounds=0;
    std::uint64_t copied_bytes=0,copies=0,hits=0,replays=0;
    double wall_ms=0,device_wall_ms=0,copy_ms=0,compute_ms=0,overlap_ms=0;
    std::vector<float> output;
};
struct ExpertPipelineResult {
    std::uint64_t source_bytes=0,slot_bytes=0,scratch_bytes=0,shared_upload_bytes=0;
    unsigned graph_instances=0;
    std::vector<ExpertPipelineTrial> trials;
};
ExpertPipelineResult run_expert_pipeline(const std::vector<ImageSource>& experts,const ImageSource& shared,
    const std::vector<unsigned>& trace,const std::vector<float>& input,
    std::size_t ram_budget,std::size_t device_budget,std::size_t scratch_budget);
}

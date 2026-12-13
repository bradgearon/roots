#pragma once
#include "rcp-rvq-assembly.h"
#include <memory>
#include <algorithm>
namespace roots::rct::assembly {
// Sequential SSA-like stages: each consumes the preceding activation.
// The owner retains immutable objects until graph construction returns.
struct Stage {unsigned object;bool relu=false;};
struct GraphPlan {
    unsigned input_cols=0,output_rows=0;
    std::vector<Stage> stages;
    std::size_t weight_bytes=0,scratch_bytes=0;
};
inline GraphPlan compile_graph(const std::vector<Object>& objects,
                              const std::vector<Stage>& stages,std::size_t budget){
    if(objects.empty()||objects.size()>32||stages.empty()||stages.size()>32)
        throw std::invalid_argument("RCT graph extent");
    GraphPlan g;g.stages=stages;
    std::vector<bool> seen(objects.size());
    unsigned dim=0,max_lut=0,max_rlut=0,max_cols=0;
    std::size_t activations=0;
    for(auto stage:stages){
        if(stage.object>=objects.size())throw std::invalid_argument("RCT graph object index");
        const auto& o=objects[stage.object];auto s=o.shape;
        (void)compile({s,{Op::matvec_rvq}});
        if(!dim){g.input_cols=s.cols;activations=s.cols;}
        else if(dim!=s.cols)throw std::invalid_argument("RCT graph activation shape mismatch");
        dim=s.rows;activations+=s.rows;
        max_cols=std::max(max_cols,s.cols);
        max_lut=std::max(max_lut,s.groups()*s.entries());
        if(s.corrections)max_rlut=std::max(max_rlut,s.groups()*16);
        if(!seen[stage.object]){
            if(o.bytes()>budget-g.weight_bytes)throw std::length_error("RCT graph weight budget");
            g.weight_bytes+=o.bytes();seen[stage.object]=true;
        }
    }
    g.output_rows=dim;
    // Separate stable device buffer per stage; shared sequential LUT scratch.
    g.scratch_bytes=4*(activations+max_lut+max_rlut);
    if(g.scratch_bytes>budget-g.weight_bytes)throw std::length_error("RCT graph total budget");
    return g;
}
inline std::vector<double> project_float(const Object& o,const std::vector<double>& x,bool relu){
    auto s=o.shape;
    if(x.size()!=s.cols)throw std::invalid_argument("RCT graph CPU input shape");
    auto c=o.codes.view(),e=o.extra.view(),sc=o.scales.stream.view();
    std::vector<double> lut(s.groups()*s.entries()),rlut(s.corrections?s.groups()*16:0),y(s.rows);
    for(unsigned g=0;g<s.groups();++g){
        for(unsigned j=0;j<s.entries();++j)for(unsigned z=0;z<4;++z)
            lut[g*s.entries()+j]+=double(o.dict[j*4+z])*x[g*4+z];
        if(s.corrections)for(unsigned j=0;j<16;++j)for(unsigned z=0;z<4;++z)
            rlut[g*16+j]+=double(o.residual[j*4+z])*x[g*4+z];
    }
    for(unsigned r=0;r<s.rows;++r){
        for(unsigned t=0;t<s.tiles();++t){
            unsigned b=r*s.tiles()+t;double v=0;
            for(unsigned g=0;g<64;++g)v+=lut[(t*64+g)*s.entries()+c.bits(b*s.base_bytes(),g,s.bits)];
            for(unsigned j=0;j<s.corrections;++j){
                unsigned id=e.bits(b*s.extra_bytes(),j,s.corrections==64?4:10);
                unsigned g=s.corrections==64?j:id>>4;
                v+=rlut[(t*64+g)*16+(id&15)];
            }
            unsigned scale=scale_at(sc,b,o.scales.wide);
            y[r]+=std::ldexp(v*double(64+(scale&127)),int(scale>>7)-262);
        }
        if(relu)y[r]=std::max(0.0,y[r]);
    }
    return y;
}
inline std::vector<double> execute_graph(const GraphPlan& g,const std::vector<Object>& objects,
                                         const std::vector<float>& input){
    if(input.size()!=g.input_cols)throw std::invalid_argument("RCT graph CPU input extent");
    std::vector<double> x(input.begin(),input.end());
    for(auto s:g.stages)x=project_float(objects.at(s.object),x,s.relu);
    return x;
}
struct GraphRun {
    double mean_device_ms=0;
    std::vector<float> output;
};
struct GraphMetrics {
    std::uint64_t weight_upload_bytes=0,activation_upload_bytes=0,output_download_bytes=0;
    std::uint64_t submissions=0,graph_launches=0,ordinary_launches=0;
    std::size_t weight_resident_bytes=0,scratch_bytes=0;
    double bind_ms=0,capture_ms=0;
};
// Synchronous owner: no device pointers escape; weights and all intermediate
// activations remain resident until destruction. No concurrent run calls.
class ResidentGraph {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    ResidentGraph(const std::vector<Object>& objects,const std::vector<Stage>& stages,std::size_t budget);
    ~ResidentGraph();
    ResidentGraph(const ResidentGraph&)=delete;
    ResidentGraph& operator=(const ResidentGraph&)=delete;
    GraphRun run(const std::vector<float>& input,unsigned repeat,bool replay);
    GraphMetrics metrics()const;
};
}

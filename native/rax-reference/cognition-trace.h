#pragma once
// Opt-in observational RAX trace, not an execution or admission format.
// No raw prompts, device pointers, or weights. Activation samples are opt-in.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <string>
#include <string_view>
#include <stdexcept>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace roots::rax2::cognition {
inline constexpr unsigned sample_count=16;
using Sample=std::array<float,sample_count>;
struct Event {
    std::size_t position{};
    std::uint64_t submit_us{};
    unsigned type{},rows{},cols{},route{},input_slot{},output_slot{};
    bool memo{},sampled{};
    std::string binding,input,output,executable;
    Sample x{},y{};
    // Routed outputs preserve the order of expert slots, including duplicates.
    unsigned experts{},route_slots{};
    std::array<std::uint32_t,8> expert_ids{};
    std::array<Sample,8> expert_y{};
    bool expert_samples{},routing_ready{},memo_hit{};
};
inline void json_string(std::ostream& out,std::string_view s){
    static constexpr char digits[]="0123456789abcdef";
    out<<'"';
    for(unsigned char c:s){
        if(c=='"'||c=='\\')out<<'\\'<<char(c);
        else if(c<32||c>=127)out<<"\\u00"<<digits[c>>4]<<digits[c&15];
        else out<<char(c);
    }
    out<<'"';
}
// Explicit local-only research plan. No HTTP-supplied file paths, weights,
// or executable code. Read once per request and never alter model weights.
struct Intervention {
    std::string binding;
    unsigned expert{};
    bool zero=false,scan=false,input_swap=false,bridges=false;
    std::vector<float> replacement;
    bool enabled()const noexcept{return scan||!binding.empty();}
    const char* mode()const noexcept{return bridges?"bridge":scan?"scan":input_swap?"input":zero?"zero":"observe";}
    static Intervention parse(std::istream& in){
        Intervention p;std::string mode,extra;
        in.imbue(std::locale::classic());
        if(!(in>>mode))throw std::runtime_error("empty cognition intervention plan");
        if(mode=="scan"||mode=="bridge"){
            if(in>>extra)throw std::runtime_error("invalid scan plan");
            p.scan=true;p.bridges=mode=="bridge";return p;
        }
        if(!(in>>p.binding)||p.binding.size()>255)
            throw std::runtime_error("invalid cognition binding");
        long long count=-1;
        if(!(in>>count))throw std::runtime_error("missing intervention extent");
        if(mode=="input"){
            if(count<1||count>65536)throw std::runtime_error("invalid input-swap extent");
            p.input_swap=true;p.replacement.resize(std::size_t(count));
            for(float& x:p.replacement)
                if(!(in>>x)||!std::isfinite(x))throw std::runtime_error("invalid input-swap value");
        }else{
            if((mode!="observe"&&mode!="zero")||count<0||count>1023)
                throw std::runtime_error("invalid cognition intervention plan");
            p.expert=unsigned(count);p.zero=mode=="zero";
        }
        if(in>>extra)throw std::runtime_error("trailing intervention data");
        return p;
    }
    static Intervention local(){
        const auto* path=std::getenv("ROOTS_RAX_COGNITION_INTERVENTION");
        if(!path||!*path)return {};
        std::ifstream in(std::filesystem::u8path(path),std::ios::binary);
        if(!in)throw std::runtime_error("cannot open cognition intervention plan");
        // Bound the local file before parsing.
        constexpr std::size_t cap=2*1024*1024;
        std::vector<char> bytes(cap+1);
        in.read(bytes.data(),std::streamsize(bytes.size()));
        if(in.gcount()>std::streamsize(cap)||in.bad())throw std::runtime_error("cognition intervention extent");
        std::istringstream text(std::string(bytes.data(),std::size_t(in.gcount())));
        return parse(text);
    }
};
struct LogitSample {unsigned token{};float logit{};std::string text;};
struct Trace {
    using Clock=std::chrono::steady_clock;
    std::vector<Event> events;
    // Only per-step ordinal identities are written, never memory addresses.
    std::unordered_map<const void*,unsigned> tensors;
    std::size_t position{},prompt_tokens{},steps{},dropped{},sample_failures{};
    bool values{};
    std::size_t routing_failures{};
    Intervention intervention;
    unsigned intervention_visits{},intervention_zeroed{},input_applied{};
    std::vector<unsigned> intervention_slots;
    std::vector<float> full_input,full_output;
    std::vector<LogitSample> first_logits;
    struct LayerInput{std::string binding;std::vector<float> values;};
    std::vector<LayerInput> layer_inputs;
    // Distinct from admitted native Events: stock operations are evidence
    // only, not RAX submissions. Full FP32 slot-order boundary snapshots.
    struct RoutedBoundary {
        std::string binding,origin;
        unsigned type{},rows{},cols{},experts{},slots{},input_vectors{},route{};
        unsigned input_slot{},output_slot{},weight_slot{},ids_slot{};
        std::size_t observation_order{};
        std::vector<std::int32_t> ids;
        std::vector<float> input,output;
    };
    std::vector<RoutedBoundary> routed_boundaries;
    std::size_t routed_capture_bytes=0,routed_capture_skips=0,observation_count=0;
    struct BridgeObservation{unsigned slot;std::size_t order;};
    std::vector<BridgeObservation> bridge_observations;
    // Topology metadata at the scanned boundary only. No tensor bytes,
    // op-parameter pointers or weight contents are serialized here.
    struct GraphNode{
        unsigned slot{},op{},type{};
        std::string name,operation;
        std::array<std::int64_t,4> shape{};
        std::vector<unsigned> parents,source_slots;
        unsigned view_source{};
        std::uint64_t view_offset{};
        std::array<std::uint64_t,4> strides{};
    };
    std::vector<GraphNode> graph_nodes;
    std::unordered_set<unsigned> graph_seen;
    bool graph_truncated=false;
    std::string bridge_file;
    std::size_t bridge_records=0,bridge_bytes=0,bridge_budget_skips=0;
    bool intervention_target(std::string_view binding)const noexcept{
        return intervention.enabled()&&prompt_tokens&&position==prompt_tokens-1&&
            binding==intervention.binding;
    }
    Clock::time_point started=Clock::now();
    static const char* path() noexcept {
        const auto* p=std::getenv("ROOTS_RAX_COGNITION_TRACE");
        return p&&*p?p:nullptr;
    }
    explicit Trace(std::size_t n):prompt_tokens(n){
        const auto* p=std::getenv("ROOTS_RAX_COGNITION_VALUES");
        values=p&&std::string_view(p)=="1";
    }
    void step(std::size_t pos) noexcept {position=pos;++steps;tensors.clear();}
    unsigned tensor(const void* identity) noexcept {
        if(!identity)return 0;
        try{
            const auto next=unsigned(tensors.size()+1);
            return tensors.try_emplace(identity,next).first->second;
        }catch(...){return 0;}
    }
    bool want_samples()const noexcept {
        // Compare the same semantic boundary across variable length prompts.
        // First two generated-input steps are also available for discovery.
        return values&&prompt_tokens&&position>=prompt_tokens-1&&position-(prompt_tokens-1)<=2;
    }
    void add(unsigned type,unsigned rows,unsigned cols,unsigned route,
             const char* binding,const char* input,const char* output,
             const char* executable,bool memo,bool sampled,const Sample& x,const Sample& y,
             unsigned input_slot=0,unsigned output_slot=0) noexcept {
        if(want_samples()&&!sampled)++sample_failures;
        if(events.size()>=65536){++dropped;return;}
        try{
            auto us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-started).count();
            events.push_back({position,std::uint64_t(us),type,rows,cols,route,input_slot,output_slot,memo,sampled,
                binding?binding:"",input?input:"",output?output:"",executable?executable:"",x,y});
        }catch(...){++dropped;}
    }
    // Called after the mapped executor retires and validates its existing
    // per-token audit packet. No extra device transfer of expert IDs.
    void finish_routed(std::size_t index,const std::uint32_t* ids,unsigned slots,bool hit)noexcept{
        if(index>=events.size()||!ids||!slots||slots>8){++routing_failures;return;}
        auto& e=events[index];
        if(e.routing_ready||slots!=e.route_slots||!e.experts){++routing_failures;return;}
        for(unsigned i=0;i<slots;++i){
            if(ids[i]>=e.experts){++routing_failures;return;}
            e.expert_ids[i]=ids[i];
        }
        e.routing_ready=true;e.memo_hit=hit;
        // A memo hit can have launched a predicated native kernel, but
        // the output was supplied by the memo, not the executable.
        if(hit)e.executable.clear();
    }
    void write(std::string_view model,std::uint64_t submissions,bool admitted,std::string_view reason="unspecified")const noexcept {
        try{
            const auto* raw=path();if(!raw)return;
            const std::string_view filename(raw);
            // u8path accepts UTF-8 char iterators in both C++17 and C++20.
            const auto p=std::filesystem::u8path(filename.begin(),filename.end());
            if(p.has_parent_path())std::filesystem::create_directories(p.parent_path());
            std::ofstream out(p,std::ios::binary|std::ios::app);
            if(!out)throw std::runtime_error("trace open");
            out.imbue(std::locale::classic());out<<std::setprecision(9);
            auto str=[&](std::string_view s){json_string(out,s);};
            auto sample=[&](const Sample& a){
                out<<'[';
                for(unsigned i=0;i<a.size();++i){if(i)out<<',';out<<a[i];}
                out<<']';
            };
            out<<"{\"schema\":\"roots.rax.cognition.v1\",\"model\":";
            str(model);
            out<<",\"request_epoch_ns\":"<<std::chrono::duration_cast<std::chrono::nanoseconds>(started.time_since_epoch()).count()
               <<",\"prompt_tokens\":"<<prompt_tokens<<",\"steps\":"<<steps
               <<",\"submissions\":"<<submissions<<",\"admitted\":"<<(admitted?"true":"false")
               <<",\"admission_reason\":";
            str(reason);
            out<<",\"dropped\":"<<dropped<<",\"sample_failures\":"<<sample_failures
               <<",\"routing_failures\":"<<routing_failures
               <<",\"values_enabled\":"<<(values?"true":"false");
            if(intervention.enabled()){
                out<<",\"intervention\":{\"binding\":";
                str(intervention.binding);
                out<<",\"expert\":"<<intervention.expert<<",\"mode\":";
                str(intervention.mode());
                out<<",\"visits\":"<<intervention_visits<<",\"zeroed_slots\":"<<intervention_zeroed
                   <<",\"input_applied\":"<<input_applied<<",\"slots\":[";
                for(std::size_t i=0;i<intervention_slots.size();++i){if(i)out<<',';out<<intervention_slots[i];}
                out<<"],\"full_input\":[";
                for(std::size_t i=0;i<full_input.size();++i){if(i)out<<',';out<<full_input[i];}
                out<<"],\"full_output_before_intervention\":[";
                for(std::size_t i=0;i<full_output.size();++i){if(i)out<<',';out<<full_output[i];}
                out<<"],\"replacement\":[";
                for(std::size_t i=0;i<intervention.replacement.size();++i){if(i)out<<',';out<<intervention.replacement[i];}
                out<<"],\"layer_inputs\":[";
                for(std::size_t i=0;i<layer_inputs.size();++i){
                    if(i)out<<',';out<<"{\"binding\":";str(layer_inputs[i].binding);
                    out<<",\"values\":[";
                    const auto& v=layer_inputs[i].values;
                    for(std::size_t j=0;j<v.size();++j){if(j)out<<',';out<<v[j];}
                    out<<"]}";
                }
                out<<"],\"routed_capture_bytes\":"<<routed_capture_bytes
                   <<",\"routed_capture_skips\":"<<routed_capture_skips
                   <<",\"routed_boundaries\":[";
                for(std::size_t i=0;i<routed_boundaries.size();++i){
                    if(i)out<<',';const auto& r=routed_boundaries[i];
                    out<<"{\"binding\":";str(r.binding);out<<",\"origin\":";str(r.origin);
                    out<<",\"type\":"<<r.type<<",\"rows\":"<<r.rows<<",\"cols\":"<<r.cols
                       <<",\"experts\":"<<r.experts<<",\"slots\":"<<r.slots<<",\"input_vectors\":"<<r.input_vectors
                       <<",\"route\":"<<r.route<<",\"input_slot\":"<<r.input_slot<<",\"output_slot\":"<<r.output_slot
                       <<",\"weight_slot\":"<<r.weight_slot<<",\"ids_slot\":"<<r.ids_slot
                       <<",\"observation_order\":"<<r.observation_order<<",\"expert_ids\":[";
                    for(std::size_t j=0;j<r.ids.size();++j){if(j)out<<',';out<<r.ids[j];}
                    out<<"],\"input\":[";
                    for(std::size_t j=0;j<r.input.size();++j){if(j)out<<',';out<<r.input[j];}
                    out<<"],\"output\":[";
                    for(std::size_t j=0;j<r.output.size();++j){if(j)out<<',';out<<r.output[j];}
                    out<<"]}";
                }
                out<<"],\"bridge_observations\":[";
                for(std::size_t i=0;i<bridge_observations.size();++i){
                    if(i)out<<',';const auto& o=bridge_observations[i];
                    out<<"{\"slot\":"<<o.slot<<",\"order\":"<<o.order<<"}";
                }
                out<<"],\"bridge_file\":";str(bridge_file);
                out<<",\"bridge_records\":"<<bridge_records<<",\"bridge_bytes\":"<<bridge_bytes
                   <<",\"bridge_budget_skips\":"<<bridge_budget_skips;
                out<<",\"graph_truncated\":"<<(graph_truncated?"true":"false")
                   <<",\"graph_nodes\":[";
                for(std::size_t i=0;i<graph_nodes.size();++i){
                    if(i)out<<',';const auto& n=graph_nodes[i];
                    out<<"{\"slot\":"<<n.slot<<",\"op\":"<<n.op<<",\"type\":"<<n.type
                       <<",\"name\":";str(n.name);out<<",\"operation\":";str(n.operation);
                    out<<",\"shape\":[";
                    for(unsigned j=0;j<4;++j){if(j)out<<',';out<<n.shape[j];}
                    out<<"],\"view_source\":"<<n.view_source<<",\"view_offset\":"<<n.view_offset
                       <<",\"strides\":[";
                    for(unsigned j=0;j<4;++j){if(j)out<<',';out<<n.strides[j];}
                    out<<"],\"source_slots\":[";
                    for(std::size_t j=0;j<n.source_slots.size();++j){if(j)out<<',';out<<n.source_slots[j];}
                    out<<"],\"parents\":[";
                    for(std::size_t j=0;j<n.parents.size();++j){if(j)out<<',';out<<n.parents[j];}
                    out<<"]}";
                }
                out<<"],\"first_logits\":[";
                for(std::size_t i=0;i<first_logits.size();++i){
                    if(i)out<<',';const auto& v=first_logits[i];
                    out<<"{\"token\":"<<v.token<<",\"logit\":"<<v.logit<<",\"text\":";
                    str(v.text);out<<'}';
                }
                out<<"]}";
            }
            out<<",\"events\":[";
            for(std::size_t i=0;i<events.size();++i){
                const auto& e=events[i];if(i)out<<',';
                out<<"{\"order\":"<<i<<",\"position\":"<<e.position<<",\"submit_us\":"<<e.submit_us
                   <<",\"type\":"<<e.type<<",\"rows\":"<<e.rows<<",\"cols\":"<<e.cols<<",\"route\":"<<e.route
                   <<",\"input_slot\":"<<e.input_slot<<",\"output_slot\":"<<e.output_slot
                   <<",\"memo_enabled\":"<<(e.memo?"true":"false")<<",\"binding\":";
                str(e.binding);out<<",\"input\":";str(e.input);out<<",\"output\":";str(e.output);
                out<<",\"executable\":";str(e.executable);
                if(e.route_slots){
                    out<<",\"experts\":"<<e.experts<<",\"route_slots\":"<<e.route_slots
                       <<",\"routing_ready\":"<<(e.routing_ready?"true":"false")
                       <<",\"memo_hit\":"<<(e.memo_hit?"true":"false")<<",\"expert_ids\":[";
                    if(e.routing_ready)for(unsigned j=0;j<e.route_slots;++j){if(j)out<<',';out<<e.expert_ids[j];}
                    out<<']';
                    if(e.expert_samples){
                        out<<",\"expert_y\":[";
                        for(unsigned j=0;j<e.route_slots;++j){if(j)out<<',';sample(e.expert_y[j]);}
                        out<<']';
                    }
                }
                if(e.sampled){out<<",\"x\":";sample(e.x);out<<",\"y\":";sample(e.y);}
                out<<'}';
            }
            out<<"]}\n";out.flush();
            if(!out)throw std::runtime_error("trace write");
        }catch(...){std::fprintf(stderr,"rax_cognition_trace_error=yes\n");}
    }
};
inline thread_local Trace* active=nullptr;
struct Scope {
    Trace* previous;
    explicit Scope(Trace& trace)noexcept:previous(active){active=&trace;}
    ~Scope(){active=previous;}
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;
};
}

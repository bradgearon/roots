#pragma once
#include "transfer-compression/compression-assembly.h"
#include "rct.hpp"
#include <optional>
#include <string>
#include <cmath>
#include <limits>
#include <bit>
namespace roots::runtime {
namespace rcp = roots::memory::compression;
namespace rct = roots::rct;
enum class Objective { speed, capacity };
struct CompressionPolicy {
    Objective objective=Objective::speed;
    // All timings use microseconds; bandwidth uses bytes per microsecond.
    // No timing evidence means speed mode retains the original.
    double transfer_bytes_per_us=0;
    double decode_us=0;
    double minimum_savings_fraction=0.05;
};
inline void validate_policy(const CompressionPolicy& p) {
    if((p.objective!=Objective::speed&&p.objective!=Objective::capacity)||
       !std::isfinite(p.transfer_bytes_per_us)||p.transfer_bytes_per_us<0||
       !std::isfinite(p.decode_us)||p.decode_us<0||
       !std::isfinite(p.minimum_savings_fraction)||p.minimum_savings_fraction<0||
       p.minimum_savings_fraction>=1) throw std::invalid_argument("compression policy");
}
struct RcpDecision {
    uint64_t source_bytes=0, packed_bytes=0;
    std::string reason;
    std::optional<rcp::image> image;
};
// Bounded complete-page measurement, not a model-scale copy. Source remains
// authoritative unless the caller explicitly publishes the selected image.
inline RcpDecision auto_rcp(const std::vector<rcp::word>& input, CompressionPolicy policy={}) {
    validate_policy(policy);
    constexpr size_t probe_limit=1u<<20;
    if(input.empty()||input.size()>probe_limit) throw std::length_error("RCP probe must be 1..1048576 words");
    RcpDecision d; d.source_bytes=uint64_t(input.size())*sizeof(rcp::word);
    auto image=rcp::execute(rcp::pack_u32{static_cast<rcp::word>(input.size())},input);
    d.packed_bytes=image.bytes();
    if(d.packed_bytes>=d.source_bytes ||
       double(d.source_bytes-d.packed_bytes)/double(d.source_bytes)<policy.minimum_savings_fraction) {
        d.reason="insufficient net storage savings"; return d;
    }
    if(policy.objective==Objective::speed) {
        if(policy.transfer_bytes_per_us<=0) {d.reason="missing measured transfer/decode costs";return d;}
        const double saved=double(d.source_bytes-d.packed_bytes)/policy.transfer_bytes_per_us;
        if(!std::isfinite(saved)||saved<=policy.decode_us) {d.reason="decode cost exceeds transfer savings";return d;}
    }
    if(rcp::execute(rcp::unpack_u32{0,rcp::page_count(image.words)},image)!=input)
        throw std::runtime_error("RCP byte parity");
    d.image=std::move(image);d.reason="qualified lossless savings";return d;
}
struct RctPolicy {
    // Exact FP32 reconstruction by default. An approximate block is only
    // a candidate for offline qualification, never a model execution permit.
    bool allow_approximate=false;
    double max_absolute_error=0;
    bool packed_dot_supported=false;
};
struct RctDecision {
    uint64_t source_bytes=0,packed_bytes=0;
    double max_absolute_error=0;
    bool exact=false;
    std::string reason;
    std::optional<rct::Block> block;
};
// Uses the existing signed bitplane format and CPU oracle. No new dtype
// in tensor assembly and no claim that arbitrary FP32 activations can dot it.
inline RctDecision auto_rct(std::span<const float> values,RctPolicy policy={}) {
    if(values.empty()||values.size()>rct::block_size) throw std::length_error("RCT block extent");
    if(!std::isfinite(policy.max_absolute_error)||policy.max_absolute_error<0)
        throw std::invalid_argument("RCT error policy");
    for(float v:values) if(!std::isfinite(v)) throw std::invalid_argument("nonfinite RCT source");
    RctDecision out;out.source_bytes=values.size()*sizeof(float);
    if(!policy.packed_dot_supported){out.reason="no qualified packed-dot consumer";return out;}
    for(unsigned bits=2;bits<=8;++bits) {
        auto block=rct::quantize(values,bits);
        auto view=block.get();
        // Conservative in-process descriptor accounting, not a wire size.
        uint64_t bytes=sizeof(rct::Desc)+block.data.size()*sizeof(rct::U);
        if(bytes>=out.source_bytes) continue;
        bool exact=true;double error=0;
        for(unsigned i=0;i<values.size();++i) {
            double reconstructed=std::ldexp(double(rct::at(view,i)),int(view.d.exponent));
            double delta=std::abs(reconstructed-double(values[i]));
            error=std::max(error,delta);
            exact=exact && reconstructed==double(values[i]) &&
                std::bit_cast<uint32_t>(static_cast<float>(reconstructed))==std::bit_cast<uint32_t>(values[i]);
        }
        if(!exact && (!policy.allow_approximate || error>policy.max_absolute_error)) continue;
        if(out.block && (bytes>out.packed_bytes ||
           (bytes==out.packed_bytes && error>=out.max_absolute_error))) continue;
        out.packed_bytes=bytes;out.max_absolute_error=error;out.exact=exact;out.block=std::move(block);
    }
    out.reason=out.block?(out.exact?"exact block candidate; qualify consumer":"approximate block candidate; model qualification required"):
        "no smaller representation meets error policy";
    return out;
}
class Compression {
public:
    RcpDecision rcp_auto(const std::vector<rcp::word>& words,CompressionPolicy p={}) const {
        return auto_rcp(words,p);
    }
    RctDecision rct_auto(std::span<const float> values,RctPolicy p={}) const {
        return auto_rct(values,p);
    }
};
}

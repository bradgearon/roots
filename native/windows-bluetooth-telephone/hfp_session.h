// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Transport-independent HF protocol. Independent implementation informed by
// BlueALSA ba-rfcomm.c and PipeWire backend-native.c; no upstream code copied.
// One AT transaction in flight; unsolicited indicators are applied in wire order.
// No automatic call control, caller-ID subscription, or unsupported codec claims.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace roots::hfp {
constexpr unsigned HfRemoteVolume=1u<<4;
constexpr unsigned HfCodecNegotiation=1u<<7;
constexpr unsigned AgExtendedErrors=1u<<8;
constexpr unsigned AgCodecNegotiation=1u<<9;
constexpr unsigned Cvsd=1;
constexpr unsigned MaxGain=15;
struct Config {
    bool minimal=false;
    bool negotiateCvsd=false; // qualification only; not a wideband claim
    unsigned micGain=15,speakerGain=8;
    unsigned features() const {
        return minimal?0u:HfRemoteVolume|(negotiateCvsd?HfCodecNegotiation:0u);
    }
    std::uint16_t profileVersion() const {return negotiateCvsd?0x0106:0x0105;}
    // The SDP bit layout differs from BRSF above bit 4. No WBS bit.
    std::uint16_t sdpFeatures() const {return minimal?0:0x0010;}
};
inline bool starts(std::string_view s,std::string_view p){return s.substr(0,p.size())==p;}
inline std::string_view trim(std::string_view v){
    auto first=v.find_first_not_of(" \t"),last=v.find_last_not_of(" \t");
    return first==std::string_view::npos?std::string_view{}:v.substr(first,last-first+1);
}
inline std::optional<unsigned> number(std::string_view v){
    v=trim(v);if(v.empty())return {};
    unsigned n=0;auto r=std::from_chars(v.data(),v.data()+v.size(),n);
    if(r.ec!=std::errc{}||r.ptr!=v.data()+v.size())return {};
    return n;
}
inline std::int16_t applyGain(std::int16_t sample,unsigned gain){
    // No amplification beyond unity and no OS endpoint volume modifications.
    return static_cast<std::int16_t>(static_cast<std::int32_t>(sample)*
        static_cast<std::int32_t>(std::min(gain,MaxGain))/static_cast<std::int32_t>(MaxGain));
}

class Session {
    enum class Step { None,Features,CodecList,Map,Snapshot,Reporting,ReportingLegacy,
        ExtendedErrors,MicGain,SpeakerGain,Ready,ConfirmCodec,ReadvertiseCodec };
    struct Indicator {
        std::string name;
        std::optional<unsigned> value;
    };
    Config config_;
    Step next_=Step::Features,pending_=Step::None;
    std::string command_;
    bool seen_=false,slc_=false,codecNegotiated_=false;
    bool rejectedCodec_=false;
    unsigned ag_=0,mic_,speaker_;
    std::optional<unsigned> selectedCodec_,offeredCodec_;
    std::vector<Indicator> indicators_;
    static std::optional<unsigned> limit(std::string_view name){
        if(name=="call"||name=="service"||name=="roam")return 1;
        if(name=="callsetup")return 3;
        if(name=="callheld")return 2;
        if(name=="signal"||name=="battchg")return 5;
        return {};
    }
    static bool valid(std::string_view name,unsigned n){
        auto max=limit(name);return !max||n<=*max;
    }
    void map(std::string_view text){
        std::vector<Indicator> result;
        std::size_t pos=0;
        while((pos=text.find('"',pos))!=std::string_view::npos){
            auto end=text.find('"',pos+1);
            if(end==std::string_view::npos)throw std::runtime_error("Unterminated HFP indicator name.");
            auto name=text.substr(pos+1,end-pos-1);
            if(name.empty()||name.size()>32||result.size()>=32||
                !std::all_of(name.begin(),name.end(),[](char c){return (c>='a'&&c<='z')||(c>='0'&&c<='9')||c=='_';})||
                std::any_of(result.begin(),result.end(),[&](const Indicator& i){return i.name==name;}))
                throw std::runtime_error("Invalid or duplicate HFP indicator.");
            result.push_back({std::string(name),{}});pos=end+1;
        }
        if(!std::any_of(result.begin(),result.end(),[](const Indicator& i){return i.name=="call";}))
            throw std::runtime_error("HFP indicator map has no call indicator.");
        indicators_=std::move(result);
    }
    void snapshot(std::string_view text){
        std::size_t pos=0;
        for(std::size_t i=0;i<indicators_.size();++i){
            auto end=text.find(',',pos);
            auto value=number(text.substr(pos,end==std::string_view::npos?end:end-pos));
            if(!value||!valid(indicators_[i].name,*value))
                throw std::runtime_error("Invalid HFP indicator snapshot.");
            if((i+1==indicators_.size())!=(end==std::string_view::npos))
                throw std::runtime_error("HFP indicator snapshot count does not match map.");
            indicators_[i].value=*value;
            if(end!=std::string_view::npos)pos=end+1;
        }
    }
    void afterReporting(){
        slc_=true;
        next_=config_.minimal?Step::Ready:(ag_&AgExtendedErrors?Step::ExtendedErrors:Step::MicGain);
    }
    void advance(bool success){
        auto step=pending_;
        pending_=Step::None;
        switch(step){
        case Step::Features:
            codecNegotiated_=(config_.features()&HfCodecNegotiation)&&(ag_&AgCodecNegotiation);
            if(!codecNegotiated_)selectedCodec_=Cvsd;
            next_=codecNegotiated_?Step::CodecList:Step::Map;break;
        case Step::CodecList: next_=Step::Map;break;
        case Step::Map: next_=Step::Snapshot;break;
        case Step::Snapshot: next_=config_.minimal?Step::ReportingLegacy:Step::Reporting;break;
        case Step::Reporting:
            if(!success)next_=Step::ReportingLegacy;else afterReporting();break;
        case Step::ReportingLegacy: afterReporting();break;
        case Step::ExtendedErrors: next_=Step::MicGain;break;
        case Step::MicGain: next_=Step::SpeakerGain;break;
        case Step::SpeakerGain: next_=Step::Ready;break;
        case Step::ConfirmCodec: selectedCodec_=Cvsd;next_=Step::Ready;break;
        case Step::ReadvertiseCodec: next_=Step::Ready;break;
        default: throw std::logic_error("Invalid HFP state transition.");
        }
    }
    static bool optional(Step step){
        // A negative final result for the five-field CMER form allows an
        // explicit four-field retry. Missing responses are still fatal.
        return step==Step::Reporting||step==Step::ExtendedErrors||
            step==Step::MicGain||step==Step::SpeakerGain;
    }
public:
    explicit Session(Config config={}):config_(config),mic_(config.micGain),speaker_(config.speakerGain){
        if(mic_>MaxGain||speaker_>MaxGain||(config_.minimal&&config_.negotiateCvsd))
            throw std::invalid_argument("Invalid HFP configuration.");
    }
    const Config& config() const{return config_;}
    bool ready() const{return next_==Step::Ready&&pending_==Step::None;}
    bool slcComplete() const{return slc_;}
    bool waiting() const{return pending_!=Step::None;}
    unsigned agFeatures() const{return ag_;}
    unsigned micGain() const{return mic_;}
    unsigned speakerGain() const{return speaker_;}
    bool codecNegotiated() const{return codecNegotiated_;}
    std::optional<unsigned> codec() const{return selectedCodec_;}
    std::optional<unsigned> indicator(std::string_view name) const{
        for(const auto& i:indicators_)if(i.name==name)return i.value;
        return {};
    }
    bool activeCall() const{return indicator("call")==1u;}
    std::string summary() const{
        std::string out;
        for(const auto& i:indicators_){
            if(!out.empty())out+=" ";
            out+=i.name+"="+(i.value?std::to_string(*i.value):"?");
        }
        return out;
    }
    std::optional<std::string> nextCommand(){
        if(waiting())throw std::logic_error("Overlapping HFP commands.");
        auto step=next_;
        if(step==Step::Ready){
            if(!offeredCodec_)return {};
            unsigned codec=*offeredCodec_;offeredCodec_.reset();
            if(codec==Cvsd)step=Step::ConfirmCodec;
            else {
                if(rejectedCodec_)throw std::runtime_error("AG repeatedly offered an unsupported audio codec.");
                rejectedCodec_=true;step=Step::ReadvertiseCodec;
            }
        }
        switch(step){
        case Step::Features: command_="AT+BRSF="+std::to_string(config_.features());break;
        case Step::CodecList:
        case Step::ReadvertiseCodec: command_="AT+BAC=1";break;
        case Step::Map: command_="AT+CIND=?";break;
        case Step::Snapshot: command_="AT+CIND?";break;
        case Step::Reporting: command_="AT+CMER=3,0,0,1,0";break;
        case Step::ReportingLegacy: command_="AT+CMER=3,0,0,1";break;
        case Step::ExtendedErrors: command_="AT+CMEE=1";break;
        case Step::MicGain: command_="AT+VGM="+std::to_string(mic_);break;
        case Step::SpeakerGain: command_="AT+VGS="+std::to_string(speaker_);break;
        case Step::ConfirmCodec: command_="AT+BCS=1";break;
        default: throw std::logic_error("Invalid HFP command state.");
        }
        pending_=step;seen_=false;return command_;
    }
    // Process in exact wire order, including unsolicited messages between
    // a response payload and its final OK. Return only sanitized diagnostics.
    std::string consume(std::string_view line){
        line=trim(line);
        if(line.empty())return {};
        if(line=="OK"||line=="ERROR"||starts(line,"+CME ERROR")){
            if(!waiting())return "Unsolicited final result ignored";
            bool success=line=="OK";
            if(!success&&!optional(pending_))throw std::runtime_error("Required HFP command refused: "+command_);
            if(success&&(pending_==Step::Features||pending_==Step::Map||pending_==Step::Snapshot)&&!seen_)
                throw std::runtime_error("HFP final OK without required payload: "+command_);
            std::string message=success?"Completed "+command_:"Optional command refused: "+command_;
            advance(success);
            return message;
        }
        if(starts(line,"+BRSF:")&&pending_==Step::Features){
            auto n=number(line.substr(6));
            if(!n||seen_)throw std::runtime_error("Invalid HFP AG feature response.");
            ag_=*n;seen_=true;return "AG features="+std::to_string(ag_);
        }
        if(starts(line,"+CIND:")&&(pending_==Step::Map||pending_==Step::Snapshot)){
            if(seen_)throw std::runtime_error("Duplicate HFP indicator response.");
            if(pending_==Step::Map)map(line.substr(6));else snapshot(line.substr(6));
            seen_=true;return summary();
        }
        if(starts(line,"+CIEV:")){
            auto v=trim(line.substr(6));auto comma=v.find(',');
            if(comma==std::string_view::npos)return "Malformed CIEV ignored";
            auto index=number(v.substr(0,comma)),value=number(v.substr(comma+1));
            if(!index||!value||*index==0||*index>indicators_.size()||
                !valid(indicators_[*index-1].name,*value))return "Invalid/unknown CIEV ignored";
            auto& i=indicators_[*index-1];i.value=*value;
            return i.name+"="+std::to_string(*value);
        }
        if(starts(line,"+VGM:")||starts(line,"+VGS:")){
            auto n=number(line.substr(5));
            if(!n||*n>MaxGain)return "Invalid remote gain ignored";
            if(config_.minimal)return "Remote gain ignored in minimal mode";
            if(starts(line,"+VGM:")){mic_=*n;return "mic gain="+std::to_string(mic_);}
            speaker_=*n;return "speaker gain="+std::to_string(speaker_);
        }
        if(starts(line,"+BCS:")){
            auto n=number(line.substr(5));
            if(!codecNegotiated_||!n||*n==0)throw std::runtime_error("Unexpected/invalid HFP codec offer.");
            if(pending_==Step::ConfirmCodec&&*n==Cvsd)return "Duplicate CVSD offer ignored";
            if(offeredCodec_&&*offeredCodec_!=*n)throw std::runtime_error("Overlapping HFP codec offers.");
            offeredCodec_=*n;selectedCodec_.reset();
            return "AG offered codec "+std::to_string(*n);
        }
        // Caller identity, operator, subscriber and other unsolicited data
        // are not requested, stored or included in diagnostics.
        return {};
    }
};
} // namespace roots::hfp

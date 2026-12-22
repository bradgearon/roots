#pragma once
#include <cstdint>
#include <cstddef>
namespace roots::rax2::operation_memo {
#if defined(__CUDACC__)
#define ROOTS_MEMO_HD __host__ __device__
#else
#define ROOTS_MEMO_HD
#endif
inline constexpr std::uint32_t valid_word=0x4d454d31u;
inline constexpr unsigned max_records=UINT32_MAX; // representable device index, not a cache policy
inline constexpr unsigned max_ways=4;
// Mode 2 is the non-destructive resident operation table policy.
// The original primary bucket stays first for on-disk compatibility.
inline constexpr unsigned preserve_admission=2;
// Normal production: retain the same overflow neighborhood, but allow
// cold records to make room for new activity when the table fills.
inline constexpr unsigned adaptive_admission=3;
// Novel sampled decode should not rewrite a saturated archive on every
// token. Keep identical lookup geometry and hit handling.
inline constexpr unsigned scan_resistant_admission=4;
// Lookup-only decode retains the full exact comparison and all hits.
// Only miss admission is suspended; no result record is discarded.
inline constexpr unsigned lookup_only_admission=5;
inline constexpr unsigned prefill_admission=6;
inline constexpr unsigned preserve_ways=32;
// Every executed projection still performs exact lookup. Empty slots
// admit normally. On a full neighborhood, prompt and decode candidates
// compete using stable key priority rather than arrival order.
inline constexpr unsigned live_admission_mode(bool request_active)noexcept{
    return request_active?adaptive_admission:0u;
}
// The whole table is pinned RAM and is allocated before Ready, so every
// extra GiB is startup time. Automatic owners stop here; an explicit
// --operation-memo-mib budget is still honored exactly.
inline constexpr std::uint64_t automatic_table_bytes=4ull<<30;
// Double, so a table that has just grown is still over a third full.
// Bound the mapped allocation by measured RAM headroom and the limit above.
inline constexpr unsigned growth_slots(unsigned current,unsigned maximum,
        std::uint64_t indexed,std::uint64_t capacity)noexcept{
    if(!current||maximum<=current||!capacity||
        indexed<capacity-capacity/4)return current;
    const auto desired=std::uint64_t(current)*2;
    const auto capped=unsigned(desired<maximum?desired:maximum);
    // Exact multiples of a complete four-way table permit collision-free
    // relocation of its old neighborhoods. Prefer them where RAM permits.
    if(current%max_ways==0&&capped/current>=2)return (capped/current)*current;
    return capped;
}
// A record is [nonzero fingerprint][exact input bits][ordered IDs][output bits].
// A hash is only a bounded lookup hint; every key word must match.
ROOTS_MEMO_HD inline std::uint32_t mix(std::uint32_t value,unsigned index){
    value^=(index+1u)*0x9e3779b9u;
    value^=value>>16;value*=0x7feb352du;value^=value>>15;value*=0x846ca68bu;
    return value^(value>>16);
}
ROOTS_MEMO_HD inline std::uint32_t key_word(const std::uint32_t* x,unsigned nx,
        const std::uint32_t* ids,unsigned i){return i<nx?x[i]:ids[i-nx];}
ROOTS_MEMO_HD inline bool equal_word(const std::uint32_t* record,const std::uint32_t* x,
        unsigned nx,const std::uint32_t* ids,unsigned i){return record[1+i]==key_word(x,nx,ids,i);}
// Four-way buckets, including a partial final bucket for arbitrary budgets.
struct Bucket{unsigned first,width;};
ROOTS_MEMO_HD inline Bucket bucket(std::uint32_t hash,unsigned count){
    if(!count)return {0,0};
    const unsigned sets=1+(count-1)/max_ways;
    const unsigned first=(hash%sets)*max_ways;
    return {first,count-first<max_ways?count-first:max_ways};
}
// Probe the original bucket first, then a bounded contiguous overflow
// neighborhood. Existing four-way records remain reachable in place.
// No modulo overflow at UINT32_MAX, and each slot is visited once.
ROOTS_MEMO_HD inline unsigned probe_width(Bucket b,unsigned count,unsigned mode){
    return (mode==preserve_admission||mode==adaptive_admission||mode==scan_resistant_admission||
        mode==lookup_only_admission||mode==prefill_admission)?(count<preserve_ways?count:preserve_ways):b.width;
}
ROOTS_MEMO_HD inline unsigned probe_slot(Bucket b,unsigned way,unsigned count){
    const auto tail=count-b.first;
    return way<tail?b.first+way:way-tail;
}
ROOTS_MEMO_HD inline unsigned miss_admission(unsigned mode,unsigned empty,unsigned count){
    return mode==preserve_admission?empty:count;
}
// For a whole-bucket integer expansion, old and new home slots are
// congruent modulo the old table size. Carry the old probe displacement
// into the new home neighborhood: each destination is unique, even
// when all old slots were occupied or many keys share the same hash.
// A return of new_count requests the ordinary rehash fallback.
inline unsigned aligned_growth_slot(std::uint32_t hash,unsigned old_slot,
        unsigned old_count,unsigned new_count)noexcept{
    if(!old_count||old_slot>=old_count||new_count<=old_count||
        old_count%max_ways||new_count%old_count)return new_count;
    const auto old_home=bucket(hash,old_count);
    const auto new_home=bucket(hash,new_count);
    const auto delta=old_slot>=old_home.first?old_slot-old_home.first:
        old_count-old_home.first+old_slot;
    if(delta>=probe_width(old_home,old_count,preserve_admission))return new_count;
    return probe_slot(new_home,delta,new_count);
}
// A small independent fingerprint avoids full mapped-RAM comparisons
// on ordinary misses. It is NOT sufficient for a hit.
ROOTS_MEMO_HD inline std::uint32_t fingerprint(const std::uint32_t* x,unsigned nx,
        const std::uint32_t* ids,unsigned ni){
    std::uint32_t h=0;
    for(unsigned i=0;i<8&&i<nx;++i){
        const unsigned j=nx<8?i:i*(nx/8);
        h^=mix(x[j],j);
    }
    for(unsigned i=0;i<8&&i<ni;++i)h^=mix(ids[i],nx+i);
    return h?h:valid_word;
}
ROOTS_MEMO_HD inline unsigned victim(std::uint32_t hash,Bucket b){
    return b.first+mix(hash,0x85ebca6bu)%b.width;
}
// Optional device-local reuse scores, independent of persisted record
// geometry. On a full bucket, favor evicting the least reused record.
// Decay on contention so old popularity cannot pin a bucket forever.
ROOTS_MEMO_HD inline unsigned retained_victim(std::uint32_t hash,Bucket b,std::uint32_t* scores){
    unsigned choice=victim(hash,b);
    if(!scores)return choice;
    for(unsigned i=b.first;i<b.first+b.width;++i)
        if(scores[i]<scores[choice])choice=i;
    for(unsigned i=b.first;i<b.first+b.width;++i)if(scores[i])--scores[i];
    return choice;
}
ROOTS_MEMO_HD inline void reward(std::uint32_t* scores,unsigned i){
    if(scores&&scores[i]<15)++scores[i];
}
// Scan-resistant, key-based admission. Stable sampling of first-seen
// keys prevents a long sequential scan from evicting every candidate
// before its next use. Actual hits are preferred over first-seen
// candidates. Request position and prefill/decode do not affect rank.
// The fingerprint is a policy hint only; it never authorizes a hit.
inline constexpr std::uint32_t repeat_bit=0x80000000u;
inline constexpr std::uint32_t observed_bit=0x40000000u;
inline constexpr std::uint32_t age_mask=0x30000000u;
inline constexpr std::uint32_t age_step=0x10000000u;
inline constexpr std::uint32_t priority_mask=0x0fffffffu;
// Top priority bit: computing this result fetched an expert from system
// RAM, so replaying it saves the most. New keys never carry the bit, so
// in a full table such a record outlives every cheap one: always through
// the next request, and in the stable slots until it ages out unused.
inline constexpr std::uint32_t costly_bit=0x08000000u;
inline std::uint32_t mark_costly(std::uint32_t score)noexcept{
    return score&priority_mask?score|costly_bit:score;
}
ROOTS_MEMO_HD inline std::uint32_t key_priority(std::uint32_t fp){
    const auto p=mix(fp,0x85ebca6bu)&(priority_mask^costly_bit);
    return p?p:1;
}
ROOTS_MEMO_HD inline std::uint32_t retention_value(std::uint32_t score){
    return score&(repeat_bit|priority_mask);
}
ROOTS_MEMO_HD inline std::uint32_t admitted_priority(std::uint32_t priority){
    return observed_bit|priority;
}
// Age at request boundaries, not during a scan. A newly stored or
// reused entry remains a candidate across intervening requests; an
// inactive entry eventually loses its admission protection, without
// invalidating its exact record or changing the persistent record ABI.
inline std::uint32_t retire_priority(std::uint32_t score)noexcept{
    if(score&observed_bit)return retention_value(score);
    if(!(score&priority_mask)||(score&age_mask)==age_mask)return 0;
    const auto age=(score&age_mask)+age_step;
    // Protect a demonstrated hit through three unrelated turns, then
    // let it expire. No global reset or build-specific score identity.
    return (score&priority_mask)|age|(score&repeat_bit);
}
ROOTS_MEMO_HD inline unsigned admission_slot(std::uint32_t hash,Bucket b,
        const std::uint32_t* scores,std::uint32_t priority,unsigned count){
    unsigned choice=victim(hash,b);
    for(unsigned j=0;j<b.width;++j){
        const auto at=b.first+j;
        if(retention_value(scores[at])<retention_value(scores[choice]))choice=at;
    }
    return priority>retention_value(scores[choice])?choice:count;
}
// All candidates remain in their original lookup neighborhood.
// Protect demonstrated hits. For ordinary adaptive admission, newly
// inserted one-off keys may compete on stable priority even within a
// request, otherwise a long scan retains only its first candidates.
// Legacy explicit prompt-priority mode keeps its old protection.
ROOTS_MEMO_HD inline unsigned adaptive_slot(Bucket b,unsigned width,unsigned count,
        unsigned empty,const std::uint32_t* scores,std::uint32_t priority,bool prefer_prompt=false){
    if(empty<count)return empty;
    if(!scores)return count;
    unsigned choice=count;std::uint32_t best_age=0,best_priority=0;
    for(unsigned way=0;way<width;++way){
        const auto at=probe_slot(b,way,count),score=scores[at];
        if((score&repeat_bit)||(prefer_prompt&&(score&observed_bit)))continue;
        const auto age=score&age_mask,rank=score&priority_mask;
        if(choice==count||(prefer_prompt?(age>best_age||(age==best_age&&rank<best_priority)):
                (rank<best_priority||(rank==best_priority&&age>best_age)))){
            choice=at;best_age=age;best_priority=rank;
        }
    }
    // Aging ranks candidates, but is not a blanket eviction permit.
    // Require a stable admission advantage until a record expires.
    // This avoids streaming one-off misses rewriting an entire archive.
    // Prompt records are reusable across independently sampled
    // continuations. Prefer them over unobserved cold decode records,
    // without evicting an observed/repeated key.
    return choice<count&&(prefer_prompt||priority>best_priority)?choice:count;
}
// Production admission for a full neighborhood. One slot in three follows
// recency, so a new prompt can still be learned after the table has
// saturated. The rest keep the stable key sample, so one long scan
// cannot erase every earlier candidate. Demonstrated hits stay protected
// in both halves. Lookup geometry and the record format are unchanged.
ROOTS_MEMO_HD inline unsigned split_slot(Bucket b,unsigned width,unsigned count,
        unsigned empty,const std::uint32_t* scores,std::uint32_t priority){
    if(empty<count)return empty;
    if(!scores)return count;
    unsigned recent=count,stable=count;std::uint32_t best_age=0,best_rank=0,low=0;
    for(unsigned way=0;way<width;++way){
        const auto at=probe_slot(b,way,count),score=scores[at];
        if(score&repeat_bit)continue;
        const auto rank=score&priority_mask;
        if(at%3u){
            if(stable==count||rank<low){stable=at;low=rank;}
        }else if(!(score&observed_bit)&&!((score&costly_bit)&&!(score&age_mask))){
            const auto age=score&age_mask;
            if(recent==count||age>best_age||(age==best_age&&rank<best_rank)){
                recent=at;best_age=age;best_rank=rank;
            }
        }
    }
    if(recent<count)return recent;
    return stable<count&&priority>low?stable:count;
}
ROOTS_MEMO_HD inline unsigned sampled_decode_slot(Bucket b,unsigned width,unsigned count,
        unsigned empty,const std::uint32_t* scores,std::uint32_t priority,std::uint32_t hash){
    if(empty<count)return empty;
    // Independent full-key hash gate: approximately one in eight novel
    // full-table decode misses may compete. Every hit is still exact and
    // rewarded, and prefill retains ordinary adaptive admission.
    if((mix(hash,0x51ed270bu)&7u)!=0)return count;
    return adaptive_slot(b,width,count,empty,scores,priority);
}
ROOTS_MEMO_HD inline void priority_reward(std::uint32_t* scores,unsigned index,std::uint32_t priority){
    if(scores)scores[index]=repeat_bit|observed_bit|priority;
}
inline std::size_t record_words(std::size_t input_words,std::size_t id_words,std::size_t output_words){
    // Canonical plans are much smaller. Bound the calculation even
    // for an untrusted standalone caller; zero means invalid.
    // Kernel lengths are unsigned and every key/output index must
    // remain representable. Also check host byte extent.
    if(!input_words||!id_words||!output_words||input_words>=UINT32_MAX||
        id_words>UINT32_MAX-input_words-1||
        output_words>UINT32_MAX-input_words-id_words-1)return 0;
    const auto words=1+input_words+id_words+output_words;
    return words<=SIZE_MAX/4?words:0;
}
inline unsigned slots_for(std::uint64_t budget,std::size_t layers,std::size_t words){
    // A projection count is not a cache policy. Divide first to
    // avoid overflow and let the owner's byte budget bound capacity.
    if(!layers||!words||words>UINT64_MAX/4)return 0;
    const auto n=budget/(std::uint64_t(words)*4)/layers;
    return unsigned(n>max_records?max_records:n);
}
// Rebuild both GPU directory halves from the persisted record ABI.
inline std::size_t restore_metadata(const std::uint8_t* records,std::size_t count,
        std::size_t stride,std::uint32_t* metadata)noexcept{
    std::size_t populated=0;
    for(std::size_t i=0;i<count;++i){
        std::uint32_t fp=0;
        const auto* p=records+i*stride;
        for(unsigned j=0;j<4;++j)fp|=std::uint32_t(p[j])<<(8*j);
        metadata[count+i]=fp;
        metadata[i]=fp?key_priority(fp):0;
        populated+=fp!=0;
    }
    return populated;
}
// Budget planning is independent of lookup admission. The table always
// participates in every routed operation, including long responses.
// Prefer enough entries for an entire context and a second context of
// collision/previous-request slack if physical memory permits. Capacity
// classes grow by powers of two to avoid tiny free-memory variations
// selecting a different persistent archive on every launch.
struct CapacityPlan {
    unsigned slots=0,target_slots=0;
    bool pressure_limited=false;
};
inline CapacityPlan context_capacity(std::uint64_t requested,std::uint64_t available,
        std::size_t projections,std::size_t words,unsigned context,bool fixed=false)noexcept{
    const auto minimum=slots_for(requested,projections,words);
    const auto maximum=slots_for(available,projections,words);
    if(!minimum)return {};
    if(fixed)return {minimum,minimum,false};
    const auto target=std::uint64_t(context)*2;
    const auto desired=unsigned(target>max_records?max_records:target);
    CapacityPlan result{minimum,minimum>desired?minimum:desired,false};
    if(maximum<minimum){result.pressure_limited=true;return result;}
    while(result.slots<result.target_slots){
        const auto next=std::uint64_t(result.slots)*2;
        const auto step=unsigned(next>result.target_slots?result.target_slots:next);
        if(step>maximum)break;
        result.slots=step;
    }
    result.pressure_limited=result.slots<result.target_slots;
    return result;
}
// Rehash a checksum-verified operation when an otherwise identical
// model/ABI changes capacity. Never overwrite a record already in the
// destination table; the old archive is retained for other capacities.
inline bool import_record(std::uint32_t* table,unsigned count,std::size_t stride,
        const std::uint32_t* record,unsigned nx,unsigned ni,unsigned& inserted,unsigned mode=0)noexcept{
    if(!table||!record||!count||!nx||!ni||stride<=std::size_t(nx)+ni||!record[0])return false;
    const auto* x=record+1;const auto* ids=x+nx;
    if(record[0]!=fingerprint(x,nx,ids,ni))return false;
    std::uint32_t hash=0;
    for(unsigned j=0;j<nx+ni;++j)hash^=mix(key_word(x,nx,ids,j),j);
    const auto b=bucket(hash,count);
    unsigned free=count;
    for(unsigned j=0;j<probe_width(b,count,mode);++j){
        const auto at=probe_slot(b,j,count);auto* dst=table+std::size_t(at)*stride;
        if(!dst[0]){if(free==count)free=at;continue;}
        if(dst[0]!=record[0])continue;
        bool equal=true;
        for(unsigned k=0;k<nx+ni;++k)if(!equal_word(dst,x,nx,ids,k)){equal=false;break;}
        if(equal)return false;
    }
    if(free==count)return false;
    auto* dst=table+std::size_t(free)*stride;
    for(std::size_t j=0;j<stride;++j)dst[j]=record[j];
    inserted=free;return true;
}
inline bool use_exact_memo(bool allocated,bool request_active,bool qualification_enabled)noexcept{
    return allocated&&(request_active||qualification_enabled);
}
#undef ROOTS_MEMO_HD
} // namespace roots::rax2::operation_memo

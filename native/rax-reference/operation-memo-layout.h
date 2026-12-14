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
inline constexpr unsigned max_records=512;
// A record is [valid word][exact input bits][ordered IDs][output bits].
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
inline std::size_t record_words(std::size_t input_words,std::size_t id_words,std::size_t output_words){
    // Canonical plans are much smaller. Bound the calculation even
    // for an untrusted standalone caller; zero means invalid.
    if(!input_words||!id_words||!output_words||input_words>(1u<<24)||id_words>1024||
        output_words>(1u<<24))return 0;
    return 1+input_words+id_words+output_words;
}
inline unsigned slots_for(std::uint64_t budget,std::size_t layers,std::size_t words){
    if(!layers||layers>32||!words||words>(1u<<26))return 0;
    const auto n=budget/(std::uint64_t(layers)*words*4);
    return unsigned(n>max_records?max_records:n);
}
#undef ROOTS_MEMO_HD
} // namespace roots::rax2::operation_memo

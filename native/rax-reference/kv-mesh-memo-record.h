#pragma once
#include <cstdint>
namespace roots::rax2::kv_mesh::memo {
inline constexpr unsigned max_width=512,max_group=4,max_rows=128;
struct Digest {std::uint32_t words[8];};
struct Record {
    unsigned lock,valid,dirty,group,width;
    Digest key,content;
    float state[max_group][max_width+2];
};
struct Stats {unsigned long long lookups,hits,stores,contended,hashed_rows;};
struct Table {Record* records=nullptr;unsigned slots=0;Stats* stats=nullptr;};
}

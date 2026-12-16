#pragma once
#include <cstddef>
#include <cstdint>

namespace roots::rax2::kv {
// Owner-scoped identity. The owner must issue a fresh generation whenever
// the bytes/positions change; relocation alone does not change identity.
// Persistent identities additionally require model/content digests.
struct PageId {
    std::uint64_t owner=0, page=0, generation=0;
    std::uint32_t layer=0, key_head=0, value_head=0;
    bool valid() const noexcept {return owner!=0&&generation!=0;}
    bool operator==(const PageId& b) const noexcept {
        return owner==b.owner&&page==b.page&&generation==b.generation&&
            layer==b.layer&&key_head==b.key_head&&value_head==b.value_head;
    }
    bool operator!=(const PageId& b) const noexcept {return !(*this==b);}
};
enum class Encoding : std::uint8_t { f16, q8_reference, q8_0, q4, integral };
enum class Tier : std::uint8_t { local_gpu, peer_gpu, host, archive };
struct Region {
    std::uint64_t address=0, bytes=0;
    Tier tier=Tier::host;
    std::uint32_t device=0;
    bool valid() const noexcept {return address&&bytes&&bytes<=UINT64_MAX-address;}
};
struct PageDescriptor {
    PageId id{};
    std::uint32_t tokens=0,key_dims=0,value_dims=0;
    Encoding key_encoding=Encoding::f16,value_encoding=Encoding::f16;
    bool sealed=false;
    Region keys{},values{};
};
namespace retrieval {
// Resolution is not acquisition: the residency owner must hold the page
// and prove device access through the consuming stream's retirement.
inline bool resolve(const PageDescriptor& p,const PageId& expected,
                    PageDescriptor& out) noexcept {
    if(!expected.valid()||p.id!=expected||!p.sealed||!p.tokens||
       !p.key_dims||!p.value_dims||!p.keys.valid()||!p.values.valid())return false;
    out=p;return true;
}
}
} // namespace roots::rax2::kv

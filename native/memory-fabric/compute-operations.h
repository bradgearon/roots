#pragma once
// Backend-independent execution contract. RFA1 wire encoding remains unchanged.
// Only affine_u32 and gemm_f16_f32 are executable here; shader catalog is an audit.
#include "fabric-assembly.h"
#include <array>
#include <variant>
#include <initializer_list>
#include <limits>
namespace roots::memory::compute {
enum class acceleration { scalar, matrix };
enum class preference { automatic, scalar, matrix };
enum class access { read, write, read_write };
struct range {
    uint64_t object=0, offset=0, bytes=0;
    void validate(uint64_t alignment) const {
        if (!object || !bytes || offset%alignment || bytes%alignment ||
            bytes > std::numeric_limits<uint64_t>::max()-offset)
            throw std::invalid_argument("invalid compute range");
    }
};
struct operand { range address; access mode; };
struct affine_u32 { range target; assembly::affine transform; };
struct gemm_f16_f32 { range a,b,c; assembly::matrix_shape shape; };
using operation=std::variant<affine_u32,gemm_f16_f32>;
struct request { operation work; preference route=preference::automatic; };
inline request lower(range target, const std::vector<assembly::instruction>& program) {
    return {affine_u32{target,assembly::compile(program)},preference::scalar};
}
inline request lower(range a,range b,range c,assembly::matrix_shape shape,assembly::matrix_route route) {
    preference p;
    switch(route) {
    case assembly::matrix_route::automatic:p=preference::automatic;break;
    case assembly::matrix_route::scalar:p=preference::scalar;break;
    case assembly::matrix_route::tensor:p=preference::matrix;break;
    default:throw std::invalid_argument("invalid matrix route");
    }
    return {gemm_f16_f32{a,b,c,shape},p};
}
inline bool overlaps(range a,range b) noexcept {
    return a.object==b.object && (a.offset<=b.offset?b.offset-a.offset<a.bytes:a.offset-b.offset<b.bytes);
}
inline std::vector<operand> validate(const request& r) {
    if(r.route!=preference::automatic && r.route!=preference::scalar && r.route!=preference::matrix)
        throw std::invalid_argument("invalid compute preference");
    if(const auto* a=std::get_if<affine_u32>(&r.work)) {
        a->target.validate(4);
        if(r.route==preference::matrix)throw std::invalid_argument("affine has no matrix route");
        return {{a->target,access::read_write}};
    }
    const auto& m=std::get<gemm_f16_f32>(r.work);
    m.shape.validate();m.a.validate(2);m.b.validate(2);m.c.validate(4);
    if(m.a.bytes!=m.shape.a_bytes()||m.b.bytes!=m.shape.b_bytes()||m.c.bytes!=m.shape.c_bytes())
        throw std::invalid_argument("matrix range must match logical shape");
    if(overlaps(m.a,m.c)||overlaps(m.b,m.c))
        throw std::invalid_argument("matrix output aliases input");
    if(r.route==preference::matrix&&!m.shape.tensor_aligned())
        throw std::invalid_argument("matrix tile alignment");
    return {{m.a,access::read},{m.b,access::read},{m.c,access::write}};
}
// The trusted owner resolves object IDs, checks authorization, extent, residency,
// dtype/layout, and lifetime. supports must not mutate data or submit work.
// execute returns only after completion (or throws); errors must never trigger
// implicit replay on a second backend because the first might have written data.
class backend {
public:
    virtual ~backend()=default;
    virtual std::string_view name() const noexcept=0;
    virtual bool supports(const request&,acceleration) const=0;
    virtual void execute(const request&,acceleration)=0;
};
struct selection {backend* provider;acceleration route;};
inline selection select(const request& r,const std::vector<backend*>& providers) {
    (void)validate(r);
    const auto* matrix=std::get_if<gemm_f16_f32>(&r.work);
    if(matrix && matrix->shape.tensor_aligned() && r.route!=preference::scalar)
        for(auto* p:providers)if(p&&p->supports(r,acceleration::matrix))return {p,acceleration::matrix};
    if(r.route!=preference::matrix)
        for(auto* p:providers)if(p&&p->supports(r,acceleration::scalar))return {p,acceleration::scalar};
    throw std::runtime_error("no eligible compute backend");
}
inline selection execute(const request& r,const std::vector<backend*>& providers) {
    auto chosen=select(r,providers);
    chosen.provider->execute(r,chosen.route);
    return chosen;
}
}

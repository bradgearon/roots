#pragma once
// Reuse existing hazard analysis, residency and device route selection.
#include "roots/compiler.hpp"
#include "tensor-subgraph.h"
#include "adaptive-device-plan.h"
namespace roots::runtime {
namespace adaptive=roots::memory::adaptive;
class Planner {
public:
    isa::subgraph dependencies(const CompiledProgram& program) const {
        return isa::plan_subgraph(program.assembly(),program.options().fuse);
    }
    isa::program schedule(const CompiledProgram& program) const {
        return isa::schedule_subgraph(program.assembly(),program.options().fuse);
    }
    // Must be called within the existing owner's exclusive job.
    adaptive::device_decision choose_device(roots::memory::fabric& owner,
            const std::vector<adaptive::device_input>& inputs,
            const std::vector<adaptive::device_route>& routes,
            const std::vector<adaptive::device_link>& links) const {
        return adaptive::choose_device(owner,inputs,routes,links);
    }
    adaptive::device_decision execute_device(roots::memory::fabric& owner,
            const std::vector<adaptive::device_input>& inputs,
            const std::vector<adaptive::device_route>& routes,
            const std::vector<adaptive::device_link>& links) const {
        return adaptive::execute_device(owner,inputs,routes,links);
    }
    auto execute_resident(roots::memory::tiered_residency& owner,
            std::vector<std::string> keys,std::vector<adaptive::route> routes,
            adaptive::costs costs,
            std::function<void(const adaptive::route&,const adaptive::decision&)> report={}) const {
        return adaptive::execute(owner,std::move(keys),std::move(routes),costs,std::move(report));
    }
};
}

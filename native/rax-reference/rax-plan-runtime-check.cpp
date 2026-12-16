#include "rax-plan.h"
#include "rax-runtime.h"
#include <type_traits>
static_assert(std::is_same_v<decltype(roots::rax2::runtime::Plan{}.route),roots::rax2::runtime::Route>);

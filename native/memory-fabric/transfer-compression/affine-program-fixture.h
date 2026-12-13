#pragma once
#include "affine-program.h"
#include "affine-bounded-fixture.h"
#include <sstream>
namespace roots::memory::affine::program::fixture {
inline plan compiled(){
    std::istringstream in("256 2\n256 256 -9 -6 1 -6 1 1 2 0.025\n1 256 -8 -5 0 -5 0 1 2 0.05\n");
    return deserialize(serialize(compile_text(in)));
}
}

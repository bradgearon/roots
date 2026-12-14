#pragma once
#include "whole-matrix.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
namespace roots::rct::compile_audit {
// Opt in only for the compiler's short validation/benchmark subprocesses.
// Normal inference and standalone native diagnostic tests retain full audit.
inline bool quick(){
    const char* p=std::getenv("ROOTS_RCT_QUALIFICATION");
    return p&&std::string_view(p)=="quick";
}
inline double sampled_matvec(const assembly::MatrixProgram& p,const float* x,const float* y){
    if(!x||!y||!p.rows||!p.cols)throw std::runtime_error("sampled audit geometry");
    for(unsigned r=0;r<p.rows;++r)
        if(!std::isfinite(y[r]))throw std::runtime_error("sampled audit nonfinite output");
    const unsigned count=std::min(16u,p.rows);
    double err=0,norm=0;
    for(unsigned i=0;i<count;++i){
        const unsigned row=count==1?0:unsigned(std::uint64_t(i)*(p.rows-1)/(count-1));
        const auto weights=assembly::matrix_row(p,row);
        double ref=0;
        for(unsigned c=0;c<p.cols;++c)ref+=weights[c]*double(x[c]);
        if(!std::isfinite(ref))throw std::runtime_error("sampled audit nonfinite reference");
        const double d=y[row]-ref;err+=d*d;norm+=ref*ref;
    }
    const double rel=std::sqrt(err/std::max(norm,1e-30));
    if(!std::isfinite(rel)||rel>=2e-4)throw std::runtime_error("sampled audit parity");
    return rel;
}
}

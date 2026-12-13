#pragma once
// Included after refine-bench.cpp reference definitions. Encoder-only pass;
// no new wire format, activation transform or runtime operation.
namespace feedback {
using D4=std::array<double,4>;
struct Group {
    Metric h{};
    std::vector<double> base_norm,res_norm;
};
struct Features {
    unsigned cols=0,n=0;
    double ridge=0,normalization=0;
    std::vector<double> x; // [input dimension][sample]
    std::vector<Group> groups;
    Features(const Packed& p,const std::vector<std::vector<float>>& samples,double lambda):
        cols(p.s.cols),n(unsigned(samples.size())),ridge(lambda),x(std::size_t(cols)*n),groups(cols/4){
        require(n>=8&&n<=64&&ridge>0,"feedback sample extent");
        double energy=0;
        for(const auto& sample:samples){
            require(sample.size()==cols,"feedback sample shape");
            for(float v:sample){require(std::isfinite(v),"feedback activation finite");energy+=double(v)*v;}
        }
        const double mean=energy/(double(cols)*n);
        require(mean>0&&std::isfinite(mean),"feedback degenerate calibration");
        const double inv=normalization=1/std::sqrt(mean*n);
        for(unsigned c=0;c<cols;++c)for(unsigned j=0;j<n;++j)x[std::size_t(c)*n+j]=samples[j][c]*inv;
        auto norms=[&](const Metric& h,const std::vector<I8>& dict){
            std::vector<double> out(dict.size()/4);
            for(unsigned j=0;j<out.size();++j)for(unsigned i=0;i<4;++i)for(unsigned k=0;k<4;++k)
                out[j]+=double(dict[j*4+i])*h[i*4+k]*dict[j*4+k];
            return out;
        };
        for(unsigned g=0;g<groups.size();++g){
            auto& z=groups[g];
            for(unsigned i=0;i<4;++i)for(unsigned k=0;k<4;++k){
                double v=i==k?ridge:0;
                for(unsigned j=0;j<n;++j)v+=at(g*4+i,j)*at(g*4+k,j);
                z.h[i*4+k]=v;
            }
            z.base_norm=norms(z.h,p.dict);z.res_norm=norms(z.h,p.residual);
        }
    }
    double at(unsigned c,unsigned j)const{return x[std::size_t(c)*n+j];}
};
struct Result {Packed p;double before=0,after=0;std::uint64_t changed=0,scale_changed=0;};
inline double objective(const Features& f,const std::vector<double>& err,const std::vector<double>& res){
    double value=0;
    for(double e:err)value+=f.ridge*e*e;
    for(double e:res)value+=e*e;
    return value;
}
// Exact local quadratic for changing an existing codeword. Cross-group
// interactions are represented by the current sample-space row residual.
// Integer code values + existing scale stay directly executable.
inline unsigned choose(const Features& f,unsigned g,double scale,unsigned old,
    const std::vector<I8>& dict,const std::vector<double>& norms,
    std::vector<double>& err,std::vector<double>& res){
    const auto& h=f.groups[g].h;
    D4 gradient{};
    for(unsigned i=0;i<4;++i){
        const unsigned c=g*4+i;double v=f.ridge*err[c];
        for(unsigned j=0;j<f.n;++j)v+=f.at(c,j)*res[j];
        for(unsigned k=0;k<4;++k)v-=scale*h[i*4+k]*dict[old*4+k];
        gradient[i]=v;
    }
    auto score=[&](unsigned code){
        double v=scale*norms[code];
        for(unsigned i=0;i<4;++i)v+=2*gradient[i]*dict[code*4+i];
        return v;
    };
    unsigned best=old;double least=score(old);
    for(unsigned id=0;id<norms.size();++id){
        double value=score(id);
        if(value<least-1e-12*std::max(1.0,std::abs(least))){best=id;least=value;}
    }
    if(best!=old)for(unsigned i=0;i<4;++i){
        unsigned c=g*4+i;double delta=scale*(int(dict[best*4+i])-int(dict[old*4+i]));
        err[c]+=delta;
        for(unsigned j=0;j<f.n;++j)res[j]+=f.at(c,j)*delta;
    }
    return best;
}
inline Result refine(const Packed& initial,const std::vector<float>& w,
                     const std::vector<std::vector<float>>& samples,double lambda,unsigned sweeps,
                     const std::vector<double>* fixed_output_error=nullptr){
    validate(initial);require(sweeps>=1&&sweeps<=4,"feedback sweeps");
    Result result{initial};auto& p=result.p;const auto s=p.s;
    require(w.size()==std::size_t(s.rows)*s.cols,"feedback weight extent");
    Features f(p,samples,lambda);
    if(fixed_output_error){
        require(fixed_output_error->size()==std::size_t(s.rows)*f.n,"feedback fixed error geometry");
        for(double v:*fixed_output_error)require(std::isfinite(v),"feedback fixed error finite");
    }
    std::vector<U8> base(s.groups()),rid(s.groups()),active(s.groups());
    std::vector<double> err(s.cols),res(f.n);
    auto integer_value=[&](unsigned g,unsigned z){
        return int(p.dict[4*base[g]+z])+(active[g]?int(p.residual[4*rid[g]+z]):0);
    };
    auto reset_residual=[&](unsigned r){
        for(unsigned j=0;j<f.n;++j)res[j]=fixed_output_error?(*fixed_output_error)[std::size_t(r)*f.n+j]*f.normalization:0;
    };
    for(unsigned r=0;r<s.rows;++r){
        reset_residual(r);std::fill(active.begin(),active.end(),0);std::fill(rid.begin(),rid.end(),0);
        const auto* src=w.data()+std::size_t(r)*s.cols;
        for(unsigned t=0;t<s.tiles();++t){
            const auto b=std::size_t(r)*s.tiles()+t;
            auto* c=p.codes.data()+b*s.base_bytes();
            for(unsigned g=0;g<64;++g)base[t*64+g]=U8(readbits(c,g,s.bits));
            if(s.corrections){
                auto* e=p.extra.data()+b*s.extra_bytes();
                for(unsigned j=0;j<s.corrections;++j){
                    unsigned id=readbits(e,j,s.corrections==64?4:10),g=t*64+(s.corrections==64?j:id>>4);
                    active[g]=1;rid[g]=U8(id&15);
                }
            }
            double scale=decode(p.scales[b]);
            for(unsigned g=t*64;g<(t+1)*64;++g)for(unsigned z=0;z<4;++z){
                unsigned k=g*4+z;
                err[k]=scale*integer_value(g,z)-src[k];
                for(unsigned j=0;j<f.n;++j)res[j]+=f.at(k,j)*err[k];
            }
        }
        const double before=objective(f,err,res);
        for(unsigned sweep=0;sweep<sweeps;++sweep){
            // Alternate the order to reduce directional bias. The row-wide
            // residual already includes all 256-weight blocks in this tile.
            for(unsigned i=0;i<s.groups();++i){
                unsigned g=sweep%2?s.groups()-1-i:i;
                auto b=std::size_t(r)*s.tiles()+g/64;
                const double scale=decode(p.scales[b]);
                auto old=base[g];
                base[g]=U8(choose(f,g,scale,old,p.dict,f.groups[g].base_norm,err,res));
                result.changed+=base[g]!=old;
                if(active[g]){
                    old=rid[g];
                    rid[g]=U8(choose(f,g,scale,old,p.residual,f.groups[g].res_norm,err,res));
                    result.changed+=rid[g]!=old;
                }
            }
            // Joint scale adjustment of each existing 256-value block.
            // Reuse the full row residual, not independent block errors.
            for(unsigned t=0;t<s.tiles();++t){
                const auto b=std::size_t(r)*s.tiles()+t;const double old=decode(p.scales[b]);
                std::vector<double> z(f.n);
                double grad=0,norm=0;
                for(unsigned g=t*64;g<(t+1)*64;++g)for(unsigned i=0;i<4;++i){
                    unsigned k=g*4+i;const double q=integer_value(g,i);
                    grad+=f.ridge*q*err[k];norm+=f.ridge*q*q;
                    for(unsigned j=0;j<f.n;++j)z[j]+=f.at(k,j)*q;
                }
                for(unsigned j=0;j<f.n;++j){grad+=z[j]*res[j];norm+=z[j]*z[j];}
                if(!(norm>0))continue;
                const double target=old-grad/norm;
                if(!(target>0)||!std::isfinite(target))continue;
                int exp=std::ilogb(target);if(exp< -126||exp>=100)continue;
                const U16 code=encode(target);const double d=decode(code)-old;
                if(d==0||d*(2*grad+d*norm)>=0)continue;
                p.scales[b]=code;++result.scale_changed;
                for(unsigned g=t*64;g<(t+1)*64;++g)for(unsigned i=0;i<4;++i)
                    err[g*4+i]+=d*integer_value(g,i);
                for(unsigned j=0;j<f.n;++j)res[j]+=d*z[j];
            }
        }
        for(unsigned t=0;t<s.tiles();++t){
            const auto b=std::size_t(r)*s.tiles()+t;
            auto* c=p.codes.data()+b*s.base_bytes();std::fill(c,c+s.base_bytes(),U8(0));
            for(unsigned g=0;g<64;++g)putbits(c,g,s.bits,base[t*64+g]);
            if(s.corrections){
                auto* e=p.extra.data()+b*s.extra_bytes();std::fill(e,e+s.extra_bytes(),U8(0));
                unsigned j=0;
                for(unsigned g=0;g<64;++g)if(active[t*64+g]){
                    unsigned id=rid[t*64+g];
                    putbits(e,j++,s.corrections==64?4:10,s.corrections==64?id:(g<<4)|id);
                }
                require(j==s.corrections,"feedback correction quota");
            }
        }
        // Independently reconstruct the encoded row and verify incremental
        // residual bookkeeping, rather than trusting the update arithmetic.
        reset_residual(r);
        for(unsigned t=0;t<s.tiles();++t){
            const auto b=std::size_t(r)*s.tiles()+t;double scale=decode(p.scales[b]);
            for(unsigned g=t*64;g<(t+1)*64;++g)for(unsigned z=0;z<4;++z){
                unsigned k=g*4+z;const double actual=scale*integer_value(g,z)-src[k];
                require(std::abs(actual-err[k])<=1e-9*std::max(1.0,std::abs(actual)),"feedback row reconstruction");
                err[k]=actual;
                for(unsigned j=0;j<f.n;++j)res[j]+=f.at(k,j)*actual;
            }
        }
        const double after=objective(f,err,res);
        require(std::isfinite(after)&&after<=before+1e-8*std::max(1.0,before),"feedback objective regression");
        result.before+=before;result.after+=after;
    }
    validate(p);require(p.bytes()==initial.bytes(),"feedback changed format budget");return result;
}
}

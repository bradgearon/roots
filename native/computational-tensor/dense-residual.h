#pragma once
// Included after quality-probe's shared encoder and screening definitions.
// Dense residual upgrade uses the same RWM1/RCP streams and CUDA kernels;
// only the sparse correction plane is replaced by one 4-bit ID per group.
namespace dense {
static Packed base_packed(const ra::Object& o){
    auto s=o.shape;require(s.bits==5&&s.corrections==2,"dense requires cached sparse profile");
    Packed p{s,o.dict,o.residual};
    auto n=p.blocks();p.scales.resize(n);p.codes.resize(n*s.base_bytes());p.extra.resize(n*s.extra_bytes());
    auto sc=o.scales.stream.view(),c=o.codes.view(),e=o.extra.view();
    for(std::size_t i=0;i<n;++i)p.scales[i]=U16(ra::scale_at(sc,unsigned(i),o.scales.wide));
    for(unsigned i=0;i<p.codes.size();++i)p.codes[i]=U8(c.byte(i));
    for(unsigned i=0;i<p.extra.size();++i)p.extra[i]=U8(e.byte(i));
    validate(p);return p;
}
static Packed upgrade(const Packed& base,const std::vector<float>& w){
    auto s=base.s;s.corrections=64;
    require(w.size()==base.blocks()*256,"dense source geometry");
    Packed out{s,base.dict,{},base.scales,base.codes,std::vector<U8>(base.blocks()*s.extra_bytes())};
    // Fit the dense second codebook to errors of the actual retained base
    // dictionary and scales. Old sparse residual IDs are not carried over.
    double mean=0;for(float v:w)mean+=double(v)*v;
    mean/=w.size();require(mean>0&&std::isfinite(mean),"dense source energy");
    std::mt19937 rng(12064);
    std::vector<Sample> samples;samples.reserve(32768);
    for(unsigned j=0;j<32768;++j){
        auto g=((std::uint64_t(rng())<<32)|rng())%(w.size()/4);
        auto b=g/64;double scale=decode(base.scales[b]);
        unsigned id=readbits(base.codes.data()+b*s.base_bytes(),unsigned(g%64),s.bits);
        auto v=normalized(w.data()+g*4,scale);
        for(unsigned z=0;z<4;++z)v[z]-=base.dict[id*4+z];
        samples.push_back({v,float(std::clamp(scale*scale*1024/mean*energy(unsigned(g)),.01,100.0))});
    }
    out.residual=train(samples,16,12065);
    for(std::size_t b=0;b<base.blocks();++b){
        auto* x=w.data()+b*256;
        auto* c=out.codes.data()+b*s.base_bytes();
        auto* e=out.extra.data()+b*s.extra_bytes();
        std::array<U8,64> ids{},rid{};
        for(unsigned g=0;g<64;++g)ids[g]=U8(readbits(c,g,s.bits));
        auto sc=out.scales[b];
        // Initialize with the closest residual, then jointly refine the
        // existing base IDs, residual IDs and block scale.
        for(unsigned sweep=0;sweep<3;++sweep){
            const double scale=decode(sc);
            for(unsigned g=0;g<64;++g){
                auto v=normalized(x+g*4,scale);auto* h=metric(unsigned(b*64+g));
                V d=v;for(unsigned z=0;z<4;++z)d[z]-=out.dict[ids[g]*4+z];
                rid[g]=U8(nearest(d,out.residual,nullptr,h));
                if(sweep){
                    d=v;for(unsigned z=0;z<4;++z)d[z]-=out.residual[rid[g]*4+z];
                    ids[g]=U8(nearest(d,out.dict,nullptr,h));
                }
            }
            sc=fit_scale(x,out.dict,out.residual,ids.data(),rid.data(),sc,b);
        }
        out.scales[b]=sc;
        std::fill(c,c+s.base_bytes(),U8(0));
        for(unsigned g=0;g<64;++g){putbits(c,g,s.bits,ids[g]);putbits(e,g,4,rid[g]);}
    }
    validate(out);return out;
}
static void encode(const char* model,const Spec& s,const fs::path& acts,
                   const fs::path& cached,const fs::path& output){
    require(s.ops==1&&s.offset<=fs::file_size(model)&&s.bytes<=fs::file_size(model)-s.offset,"dense source bounds");
    auto old=ra::load_matrix(cached);
    require(old.rows==s.rows&&old.cols==s.cols&&old.ops==s.ops,"dense cached geometry");
    ggml_init_params ip{};ip.mem_size=1024*1024;ip.no_alloc=true;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> init(ggml_init(ip),ggml_free);
    require(bool(init),"dense codec init");
    auto full=read_activations(act_path(acts,s.id).string().c_str(),s.cols);
    require(full.size()>=32,"dense calibration extent");
    std::ifstream f(model,std::ios::binary);require(bool(f),"dense source file");
    ra::MatrixProgram result{s.rows,s.cols,s.ops,{}};
    double before=0,after=0,weight=0;unsigned accepted_tiles=0;
    for(auto& tile:old.tiles){
        auto sh=tile.object.shape;
        auto w=read_tile(f,s,tile.row,tile.col,sh.rows,sh.cols);
        std::vector<std::vector<float>> samples,train_rows,val;
        for(auto& x:full)samples.emplace_back(x.begin()+tile.col,x.begin()+tile.col+sh.cols);
        const std::size_t split=samples.size()*3/4,n=std::min<std::size_t>(32,split);
        for(std::size_t j=0;j<n;++j)train_rows.push_back(samples[j*split/n]);
        val.assign(samples.begin()+split,samples.end());
        require(val.size()>=8,"dense validation rows");
        hessian.clear();calibrate(train_rows,sh.cols);
        auto base=base_packed(tile.object);auto q=upgrade(base,w);
        double base_err=calibrated_error(base,w,val),dense_err=calibrated_error(q,w,val);
        auto trial=feedback::refine(q,w,train_rows,2.0,2);
        double feedback_err=calibrated_error(trial.p,w,val);
        if(feedback_err<dense_err){q=std::move(trial.p);dense_err=feedback_err;++accepted_tiles;}
        require(std::isfinite(base_err)&&std::isfinite(dense_err),"dense validation finite");
        before+=base_err*double(w.size());after+=dense_err*double(w.size());weight+=w.size();
        auto o=ra::bind(q.s,q.dict,q.residual,q.scales,q.codes,q.extra);
        auto y=execute_float(q,val.front().data());
        std::vector<double> x(val.front().begin(),val.front().end());
        auto z=ra::project_float(o,x,false);
        double e=0,norm=0;for(unsigned j=0;j<y.size();++j){double d=y[j]-z[j];e+=d*d;norm+=y[j]*y[j];}
        require(std::sqrt(e/std::max(norm,1e-30))<1e-10,"dense packed reference parity");
        result.tiles.push_back({tile.row,tile.col,std::move(o)});
    }
    auto bytes=ra::save_matrix(result,output);auto check=ra::load_matrix(output);
    require(check.tiles.size()==result.tiles.size()&&check.rows==result.rows&&check.cols==result.cols,"dense archive roundtrip");
    std::cout<<std::setprecision(9)<<"rct_dense_encoded=yes id="<<s.id<<" tensor="<<s.name
        <<" weights="<<std::uint64_t(weight)<<" old_bytes="<<fs::file_size(cached)<<" dense_bytes="<<bytes
        <<" dense_bpw="<<8.0*bytes/weight<<" sparse_validation_l2="<<before/weight
        <<" dense_validation_l2="<<after/weight<<" feedback_tiles="<<accepted_tiles
        <<" improved="<<(after<before?"yes":"no")<<" base_dictionary_reused=yes"<<std::endl;
}
static bool close(const quality::Score& s,const quality::Score& b){
    return s.passes()&&s.agreement()+.10>=b.agreement()&&s.mean_kl()<=b.mean_kl()+.12&&s.delta()<=b.delta()+.15;
}
static void test(const char* original,const char* q4,const std::vector<Spec>& all,
                 const fs::path& dir,const fs::path& output){
    require(all.size()>=5&&all.size()<=12,"dense hybrid candidate extent");
    constexpr unsigned fixed=4;
    auto candidates=quality::adapt(all,q4);
    const char* screen_prompts[]={"Explain why a bicycle wheel needs spokes.",
        "Give a brief example of a database unique constraint.",
        "Translate to Italian: The clouds moved slowly across the sky."};
    // Same 96-token reference as prior qualification, not a new independent
    // population; paired baseline is measured again on identical prompts.
    const char* heldout[]={"Explain why metal expands when heated.","Give a short example of how a hash table handles collisions.",
        "Describe how a violin produces sound.","Translate to French: The train arrived earlier than expected.",
        "Explain what a transaction rollback does.","How does a refrigerator remove heat?",
        "Give three ways a gardener can conserve water.","Write a short description of a mountain at sunrise."};
    const char* warm="Describe the parts of a small sailboat.";
    std::vector<Trial> dev,validation;
    {
        auto m=open_model(original);(void)trial(m.get(),warm,nullptr,nullptr);
        for(auto p:screen_prompts)dev.push_back(trial(m.get(),p,nullptr,nullptr));
        for(auto p:heldout)validation.push_back(trial(m.get(),p,nullptr,nullptr));
    }
    unsigned chosen=fixed,tests=0;std::uint64_t q4_bytes=0;
    quality::Score baseline,hold_baseline;
    {
        auto m=open_model(q4);q4_bytes=llama_model_size(m.get());
        (void)trial(m.get(),warm,nullptr,nullptr);
        quality::Screen screen(candidates,dir);
        auto evaluate=[&](unsigned n,bool held){
            screen.active=n;for(auto& e:screen.resident.entries)e.seen=0;
            quality::Score s;
            if(held)for(unsigned i=0;i<8;++i)s.add(validation[i],screen.run(m.get(),heldout[i],validation[i]));
            else for(unsigned i=0;i<3;++i)s.add(dev[i],screen.run(m.get(),screen_prompts[i],dev[i]));
            for(unsigned i=0;i<n;++i)require(screen.resident.entries[i].seen==(held?96:36),"dense screen coverage");
            return s;
        };
        baseline=evaluate(fixed,false);
        hold_baseline=evaluate(fixed,true);
        auto logical=[&](unsigned n){return q4_bytes-quality::savings(quality::prefix(candidates,n),dir);};
        quality::report("rct_dense_baseline_screen=yes",fixed,baseline,logical(fixed),baseline.passes());
        quality::report("rct_dense_baseline_heldout=yes",fixed,hold_baseline,logical(fixed),hold_baseline.passes());
        auto attempt=[&](unsigned n){
            ++tests;auto s=evaluate(n,false);
            bool pass=close(s,baseline);
            quality::report("rct_dense_hybrid_screen=yes",n,s,logical(n),pass);
            if(pass)chosen=std::max(chosen,n);return pass;
        };
        const unsigned available=unsigned(candidates.size())-fixed;
        // Try all eight upgrades first; at most two smaller subsets.
        if(!attempt(fixed+available)&&available>1){
            unsigned half=available/2;
            if(!attempt(fixed+half)&&half>1)attempt(fixed+half/2);
        }
    }
    if(chosen==fixed){
        std::cout<<"rct_dense_completed=yes new_profile=no reason=no_screened_upgrade screening_trials="<<tests<<std::endl;
        return;
    }
    auto list=quality::prefix(candidates,chosen);
    roots_rct_omit_state state;std::uint64_t omitted=0,archive=0,covered=0,dense_weights=0,dense_bytes=0;
    for(unsigned i=0;i<list.size();++i){
        auto& s=list[i];auto bytes=fs::file_size(image_path(dir,s.id));
        state.weights.emplace(s.name,roots_rct_weight_spec{s.rows,s.cols,s.bytes,int(s.type),s.ops});
        omitted+=s.bytes;archive+=bytes;covered+=std::uint64_t(s.rows)*s.cols;
        if(i>=fixed){dense_weights+=std::uint64_t(s.rows)*s.cols;dense_bytes+=bytes;}
    }
    auto free_before=free_gpu();
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m(nullptr,llama_model_free);
    {auto prev=roots_rct_omit_set(&state);
        struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
        m=open_model(q4);}
    require(state.allocations==chosen&&state.skipped==chosen&&state.omitted_bytes==omitted&&state.skipped_bytes==omitted,
        "dense original payload omission");
    Whole native(list,dir);auto free_after=free_gpu();
    (void)trial(m.get(),warm,&native,nullptr);
    for(auto& e:native.entries)require(e.seen==e.s.ops,"dense native audit coverage");
    native.audit=false;
    quality::Score final;
    for(unsigned i=0;i<8;++i)final.add(validation[i],trial(m.get(),heldout[i],&native,&validation[i]));
    bool pass=close(final,hold_baseline);
    auto logical=q4_bytes-omitted+archive;
    quality::report("rct_dense_final=yes",chosen,final,logical,pass);
    std::cout<<"rct_dense_memory=yes fixed_sparse_matrices="<<fixed<<" dense_matrices="<<chosen-fixed
        <<" native_parameters="<<covered<<" dense_parameters="<<dense_weights<<" dense_archive_bytes="<<dense_bytes
        <<" dense_bpw="<<8.0*dense_bytes/dense_weights<<" combined_logical_weight_bytes="<<logical
        <<" model_vram_delta="<<std::int64_t(free_before)-std::int64_t(free_after)
        <<" original_q4_bytes_omitted="<<omitted<<" audit_max_relative_error="<<native.max_rel
        <<" measured_native_host_activation_bytes=0\n";
    if(pass){
        auto smoke=trial(m.get(),"Explain what a tree needs to grow.",&native,nullptr);
        require(smoke.steps.size()==12,"dense free running smoke");
        std::ofstream f(output,std::ios::trunc);f<<"RQD1 "<<chosen<<' '<<fixed<<'\n';
        for(unsigned i=0;i<list.size();++i)f<<list[i].id<<' '<<list[i].name<<' '<<(i<fixed?2:64)<<'\n';
        f.close();require(bool(f),"dense manifest");
    }
    std::cout<<"rct_dense_completed=yes screening_trials="<<tests<<" new_profile="<<(pass?"yes":"no")
        <<" quality_qualified="<<(pass?"yes":"no")<<" original_profile_preserved=yes"<<std::endl;
}
}

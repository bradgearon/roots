// Qualification-only calibrated placement. No global model rewrite.
#define ROOTS_MOE_LIVE_NO_MAIN
#include "moe-live-probe.cpp"
#include "../compressed-interleave/packed-float-gpu.h"
#include "moe-q8-cpu-order.h"

namespace selective {
using namespace moe_live;
using key_type=int;
static double nrmse(const float* a,const float* b,size_t n){
    double e=0,norm=0;
    for(size_t i=0;i<n;++i){
        require(std::isfinite(a[i])&&std::isfinite(b[i]),"selective finite projection");
        const double d=double(a[i])-b[i];e+=d*d;norm+=double(b[i])*b[i];
    }
    return std::sqrt(e/std::max(norm,1e-30));
}
static void float_self_test(){
    namespace a=roots::memory::affine;
    for(unsigned bits=0;bits<=8;++bits)for(unsigned n:{1u,17u,31u,32u,33u,255u,256u,259u,512u}){
        std::vector<std::int32_t> v(n);
        std::vector<float> x(n);
        for(unsigned j=0;j<n;++j){
            v[j]=int((j*29u+j/7)% (1u<<bits))*3-17;
            x[j]=std::sin(float(j)*.17f)*0.187f;
        }
        auto w=a::image::pack(v,-9,0,true);w.mul_grid(-2);w.add_grid(3);
        double ref=0,scale=0;
        for(unsigned j=0;j<n;++j){const double p=w.at(j).real()*double(x[j]);ref+=p;scale+=std::fabs(p);}
        for(auto b:{a::cpu::backend::scalar,a::cpu::backend::automatic}){
            const auto got=a::cpu::matvec_float(w,1,n,x,b);
            require(std::fabs(got[0]-ref)<=1e-12*(1+scale),"float packed projection parity");
        }
    }
    std::cout<<"rac_float_activation_check=yes all_widths=yes tails=yes affine_transform=yes activation_quantization=no validated=yes\n";
}
// Exercise RAX2 direct field reads even if real GGUF codes are too
// diverse to compress. Odd row count exercises partial CUDA CTA tails.
static void rax_q8_self_test(){
    using ordered=roots::q8_cpu_order::session;
    constexpr unsigned rows=37,k=736,nb=k/32;
    const auto* traits=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    require(traits&&traits->from_float&&traits->vec_dot&&traits->vec_dot_type==GGML_TYPE_Q8_0,"RAX Q8 CPU traits");
    for(unsigned kind=0;kind<2;++kind){
        std::vector<unsigned char> w(size_t(rows)*nb*34);
        for(unsigned r=0;r<rows;++r)for(unsigned b=0;b<nb;++b){
            auto* dst=w.data()+(size_t(r)*nb+b)*34;
            const unsigned v=kind?(r+b)%5:0;
            const std::uint16_t scale=std::uint16_t(0x3800+v*32);
            std::memcpy(dst,&scale,2);
            for(unsigned j=0;j<32;++j)
                dst[2+j]=static_cast<unsigned char>(int((v*7+j%4*3)%31)-15);
        }
        ordered raw(rows,k,w.data(),w.size(),8u*1024u*1024u);
        ordered ref(rows,k,w.data(),w.size(),8u*1024u*1024u,true);
        require(ref.packed_field_count()==2&&ref.weight_upload_bytes()<raw.weight_upload_bytes(),"RAX synthetic two packed fields");
        std::vector<float> x(k),a(rows),b(rows),cpu(rows);
        std::vector<u64> q((nb*34+7)/8);
        for(unsigned trial=0;trial<3;++trial){
            for(unsigned j=0;j<k;++j)x[j]=trial?std::sin(float(j+trial*17)*.121f)*.7f:0.0f;
            traits->from_float(x.data(),q.data(),k);
            raw.compute(reinterpret_cast<const unsigned char*>(q.data()),nb*34,a.data());
            ref.compute(reinterpret_cast<const unsigned char*>(q.data()),nb*34,b.data());
            for(unsigned r=0;r<rows;++r)traits->vec_dot(k,&cpu[r],0,w.data()+size_t(r)*nb*34,0,q.data(),0,1);
            require(std::memcmp(a.data(),b.data(),rows*4)==0&&std::memcmp(a.data(),cpu.data(),rows*4)==0,
                "RAX exact Q8 synthetic parity");
        }
        std::cout<<"rax_q8_field_check=yes kind="<<(kind?"five_values":"constant")
            <<" rows="<<rows<<" cols="<<k<<" packed_fields="<<ref.packed_field_count()
            <<" native_bytes="<<raw.weight_upload_bytes()<<" reference_bytes="<<ref.weight_upload_bytes()
            <<" archive_bytes="<<ref.reference_archive_bytes()<<" exact_cpu_gpu=yes validated=yes\n";
    }
}
class dispatch {
    backend_owner gpu_{gpu5080()};
    backend_owner cpu_{ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)};
    std::unique_ptr<projection> private_cpu_;
    bool mask_ok_=true,private_ok_=true;
    u64 mask_checks_=0,private_checks_=0,private_copy_bytes_=0;
    using ordered=roots::q8_cpu_order::session;
    struct entry{std::unique_ptr<ordered> p;size_t bytes;u64 last;};
    int control_=0; // 1 passthrough, 2 exact stock republish, 3 guarded worker
    u64 guarded_nodes_=0,guarded_gpu_=0,guarded_differences_=0,control_nodes_=0;
    u64 exact_calibrations_=0,rejected_calibrations_=0;
    static void ordered_compute(ordered& g,const ggml_tensor* w,const float* input,float* output){
        require(ggml_blck_size(GGML_TYPE_Q8_0)==32&&ggml_type_size(GGML_TYPE_Q8_0)==34,"pinned Q8 geometry");
        const auto* traits=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        require(traits&&traits->from_float&&traits->vec_dot_type==GGML_TYPE_Q8_0,"pinned CPU quantizer");
        const size_t n=ggml_row_size(GGML_TYPE_Q8_0,w->ne[0]);
        // 8-byte-aligned host staging for the engine's exact quantizer.
        std::vector<u64> bytes((n+7)/8);
        for(int64_t i=0;i<w->ne[0];++i)require(std::isfinite(input[i]),"ordered activation finite");
        traits->from_float(input,bytes.data(),w->ne[0]);
        g.compute(reinterpret_cast<const unsigned char*>(bytes.data()),n,output);
    }
    std::map<int,entry> cache_;
    std::map<int,unsigned> audited_;
    std::set<int> banned_;
    std::unique_ptr<roots::live_rix::expert> rix_;
    std::unique_ptr<roots::packed_float_gpu::session> rix_gpu_;
    std::unique_ptr<ordered> rax_q8_;
    int rax_id_=-1;
    u64 rax_audits_=0,rax_preparation_bytes_=0,rax_selected_=0,rax_live_calls_=0;
    double rax_build_ms_=0;
    std::vector<double> rax_native_ms_,rax_reference_ms_;
    static constexpr u64 rax_limit=8u*1024u*1024u;
    bool mask_audited_=false;
    u64 rix_gpu_calls_=0;
    static constexpr u64 rix_gpu_limit=8u*1024u*1024u;
    const void* source_=nullptr;
    size_t budget_=64u*1024u*1024u,used_=0,peak_=0;
    u64 tick_=0;
    bool calibrate_=true,prepared_=false;
    static bool match(const ggml_tensor* t)noexcept{
        return t&&t->op==GGML_OP_MUL_MAT_ID&&t->src[0]&&t->src[1]&&t->src[2]&&t->ne[2]==1&&
            std::string_view(ggml_get_name(t->src[0]))=="blk.0.ffn_down_exps.weight";
    }
    bool eligible(ggml_backend_t b,const ggml_tensor* t){
        const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
        auto d=ggml_backend_get_device(b);
        return d&&ggml_backend_dev_type(d)==GGML_BACKEND_DEVICE_TYPE_CPU&&w->buffer&&w->data&&
            ggml_backend_buffer_is_host(w->buffer)&&!w->view_src&&ggml_is_contiguous(w)&&
            w->type==GGML_TYPE_Q8_0&&w->ne[0]>0&&w->ne[0]<=8192&&w->ne[1]>0&&w->ne[1]<=8192&&
            w->ne[2]==128&&w->ne[3]==1&&w->nb[2]==size_t(w->ne[1])*ggml_row_size(w->type,w->ne[0])&&
            ggml_nbytes(w)==128*w->nb[2]&&x->type==GGML_TYPE_F32&&x->nb[0]==4&&x->ne[0]==w->ne[0]&&
            x->ne[1]>0&&x->ne[2]==1&&x->ne[3]==1&&ids->type==GGML_TYPE_I32&&ids->nb[0]==4&&
            ids->ne[0]==8&&ids->ne[0]%x->ne[1]==0&&ids->ne[1]==1&&ids->ne[2]==1&&ids->ne[3]==1&&
            t->type==GGML_TYPE_F32&&t->ne[0]==w->ne[1]&&t->ne[1]==8&&t->ne[3]==1&&ggml_is_contiguous(t);
    }
    ordered* resident(int id,const ggml_tensor* w){
        auto found=cache_.find(id);
        if(found!=cache_.end()){found->second.last=++tick_;++hits;return found->second.p.get();}
        const auto need=ordered::required(unsigned(w->ne[1]),unsigned(w->ne[0]));
        if(!need||need>budget_)return nullptr;
        while(need>budget_-used_){
            auto v=std::min_element(cache_.begin(),cache_.end(),[](const auto& x,const auto& y){return x.second.last<y.second.last;});
            require(v!=cache_.end(),"selective eviction");
            used_-=v->second.bytes;cache_.erase(v);++evictions;
        }
        const auto start=clock_type::now();
        auto p=std::make_unique<ordered>(unsigned(w->ne[1]),unsigned(w->ne[0]),
            static_cast<const unsigned char*>(w->data)+size_t(id)*w->nb[2],w->nb[2],budget_-used_);
        fill_ms+=elapsed(start);weight_bytes+=p->weight_upload_bytes();++fills;
        const size_t charge=size_t(p->reserved_bytes());used_+=charge;peak_=std::max(peak_,used_);
        return cache_.emplace(id,entry{std::move(p),charge,++tick_}).first->second.p.get();
    }
    // Execute the exact scheduler node when no mask is needed. For a
    // masked run, keep its tensor metadata, strides, extra fields and
    // original destination allocation. Only the stack-local node's ID
    // source changes. The scheduler node and router IDs remain untouched.
    static void stock(ggml_backend_t backend,ggml_tensor* t,const std::vector<std::int32_t>* mask,std::vector<float>& out){
        ggml_init_params p{};p.no_alloc=true;
        p.mem_size=2*ggml_tensor_overhead()+ggml_graph_overhead_custom(8,false)+4096;
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init(p),ggml_free);
        require(bool(ctx),"masked CPU graph context");
        using buffer_ptr=std::unique_ptr<std::remove_pointer_t<ggml_backend_buffer_t>,decltype(&ggml_backend_buffer_free)>;
        buffer_ptr buffer(nullptr,ggml_backend_buffer_free);
        ggml_tensor shadow=*t;
        if(mask){
            require(mask->size()==size_t(t->src[2]->ne[0]),"masked expert ID extent");
            auto* ids=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,int64_t(mask->size()),1);
            buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend));
            require(bool(buffer)&&ggml_backend_buffer_get_size(buffer.get())<=64u*1024u,"masked CPU ID allocation");
            ggml_backend_tensor_set(ids,mask->data(),0,mask->size()*sizeof(std::int32_t));
            shadow.src[2]=ids;
        }
        auto* graph=ggml_new_graph_custom(ctx.get(),8,false);
        ggml_graph_add_node(graph,mask?&shadow:t);
        require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"masked CPU stock graph");
        ggml_backend_synchronize(backend);
        require(out.size()*sizeof(float)==ggml_nbytes(t),"masked output geometry");
        ggml_backend_tensor_get(t,out.data(),0,out.size()*sizeof(float));
    }
    static bool compare_mask(const std::vector<float>& reference,const std::vector<float>& candidate,
                             const std::vector<std::int32_t>& mask,size_t rows,const char* phase){
        size_t differences=0,first=reference.size();
        double worst=0,err=0,norm=0;
        for(size_t j=0;j<mask.size();++j)for(size_t i=0;i<rows;++i){
            const size_t k=j*rows+i;
            const float expected=mask[j]<0?0.0f:reference[k];
            const double d=double(candidate[k])-expected;
            if(!std::isfinite(candidate[k])||candidate[k]!=expected){
                ++differences;first=std::min(first,k);
            }
            worst=std::max(worst,std::fabs(d));err+=d*d;norm+=double(expected)*expected;
        }
        if(differences){
            std::cout<<std::setprecision(9)<<"selective_mask_mismatch=yes phase="<<phase
                <<" differences="<<differences<<" max_abs="<<worst
                <<" nrmse="<<std::sqrt(err/std::max(norm,1e-30))
                <<" first_slot="<<first/rows<<" first_row="<<first%rows
                <<" expected="<<(mask[first/rows]<0?0.0f:reference[first])
                <<" actual="<<candidate[first]<<"\n"<<std::flush;
        }
        return differences==0;
    }
    bool ensure_private_cpu(const ggml_tensor* w){
        if(private_cpu_)return private_cpu_->compatible(w->type,w->ne[0],w->ne[1]);
        auto p=std::make_unique<projection>(cpu_.value,w->type,w->ne[0],w->ne[1]);
        if(!p->supported()||!p->allocate(8u*1024u*1024u))return false;
        private_cpu_=std::move(p);return true;
    }
    void compute_private(const ggml_tensor* w,int id,const float* input,float* output){
        require(private_cpu_!=nullptr,"private CPU projection unavailable");
        const auto* source=static_cast<const unsigned char*>(w->data)+size_t(id)*w->nb[2];
        private_cpu_->upload(source,w->nb[2]);
        private_cpu_->compute(input,output);
    }
    bool evaluate(ggml_backend_t b,ggml_tensor* t){
        if(control_==1){++control_nodes_;return false;}
        if(!eligible(b,t)){++fallback;return false;}
        if(control_==2){
            std::vector<float> exact(ggml_nbytes(t)/sizeof(float));
            stock(b,t,nullptr,exact);
            ggml_backend_tensor_set(t,exact.data(),0,exact.size()*4);
            ++control_nodes_;return true;
        }
        auto* w=t->src[0];auto* x=t->src[1];auto* ids=t->src[2];
        if(source_)require(source_==w->data,"selective immutable source");
        else source_=w->data;
        const size_t k=size_t(w->ne[0]),rows=size_t(w->ne[1]),n=8;
        std::vector<std::int32_t> selected(n);
        ggml_backend_tensor_get(ids,selected.data(),0,n*4);
        std::set<int> unique;
        for(int id:selected)require(id>=0&&id<128&&unique.insert(id).second,"selective expert ID");
        std::vector<float> inputs(k*n),out(rows*n),reference(rows*n);
        for(size_t j=0;j<n;++j){
            const auto off=(j%size_t(x->ne[1]))*x->nb[1];
            require(off<=ggml_nbytes(x)&&k*4<=ggml_nbytes(x)-off,"selective activation range");
            ggml_backend_tensor_get(x,inputs.data()+j*k,off,k*4);
        }
        // Full reference only during separate warm/calibration prompts.
        if(calibrate_){
            // Reference the original node FIRST. Masking writes to its
            // normal output allocation, so preserve the complete reference
            // until calibration is over and restore it before publication.
            stock(b,t,nullptr,reference);
            for(float v:reference)require(std::isfinite(v),"selective original output finite");
            if(mask_ok_){
                std::vector<float> masked(rows*n);
                if(mask_checks_==0){
                    stock(b,t,&selected,masked);
                    mask_ok_=compare_mask(reference,masked,selected,rows,"full");
                }
                if(mask_ok_){
                    auto mask=selected;
                    for(size_t j=mask_checks_%2;j<n;j+=2)mask[j]=-1;
                    stock(b,t,&mask,masked);
                    mask_ok_=compare_mask(reference,masked,mask,rows,"partial");
                }
                ++mask_checks_;
                if(!mask_ok_)std::cout<<"selective_mask_disabled=yes exact_parity_required=yes\n"<<std::flush;
            }
            // Independently calibrate the previously qualified per-expert
            // CPU graph as a fallback. It copies native packed weights
            // only, not dense weights. Never loosen the exact CPU gate.
            if(!mask_ok_&&private_ok_){
                private_ok_=ensure_private_cpu(w);
                std::vector<float> check(rows);
                for(size_t j=0;private_ok_&&j<n;++j){
                    compute_private(w,selected[j],inputs.data()+j*k,check.data());
                    ++private_checks_;
                    const auto* ref=reference.data()+j*rows;
                    if(!std::equal(check.begin(),check.end(),ref)){
                        private_ok_=false;
                        std::cout<<"selective_private_cpu_mismatch=yes expert="<<selected[j]
                            <<" nrmse="<<nrmse(check.data(),ref,rows)<<"\n"<<std::flush;
                    }
                }
            }
            if(!prepared_){
                prepared_=true;
                // The real expert is selected by the model, not by a
                // synthetic dictionary-friendly fixture. Prepare one
                // additional exact RAX candidate within its own budget.
                rax_id_=selected.front();
                const auto rax_start=clock_type::now();
                rax_q8_=std::make_unique<ordered>(unsigned(rows),unsigned(k),
                    static_cast<const unsigned char*>(w->data)+size_t(rax_id_)*w->nb[2],w->nb[2],rax_limit,true);
                rax_build_ms_=elapsed(rax_start);rax_preparation_bytes_=rax_q8_->weight_upload_bytes();
                std::cout<<"rax_q8_real_prepared=yes expert="<<rax_id_<<" native_bytes="<<w->nb[2]
                    <<" resident_weight_bytes="<<rax_q8_->weight_upload_bytes()
                    <<" archive_bytes="<<rax_q8_->reference_archive_bytes()
                    <<" packed_fields="<<rax_q8_->packed_field_count()
                    <<" reserved_bytes="<<rax_q8_->reserved_bytes()<<" build_ms="<<rax_build_ms_<<"\n"<<std::flush;
                const auto start=clock_type::now();
                try{
                    rix_=std::make_unique<roots::live_rix::expert>(w,selected.front(),
                        static_cast<const unsigned char*>(w->data)+size_t(selected.front())*w->nb[2]);
                    std::vector<roots::packed_float_gpu::tile_view> tiles;
                    rix_->visit_tiles([&](auto first,auto rows,const auto& w){tiles.push_back({first,rows,&w});});
                    rix_gpu_=std::make_unique<roots::packed_float_gpu::session>(tiles,rix_->rows(),rix_->padded_cols(),rix_gpu_limit);
                    std::cout<<"selective_rix_gpu_resident=yes reserved_bytes="<<rix_gpu_->reserved_bytes()
                        <<" weight_upload_bytes="<<rix_gpu_->weight_upload_bytes()<<" native_cache_budget_bytes="<<budget_
                        <<" separate_rix_budget_bytes="<<rix_gpu_limit<<"\n";
                    std::cout<<"selective_rix_prepared=yes expert="<<rix_->id()<<" native_bytes="<<rix_->native_bytes
                        <<" archive_bytes="<<rix_->wire_bytes<<" resident_packed_bytes="<<rix_->inner_bytes
                        <<" build_ms="<<elapsed(start)<<" savings="<<(rix_->savings()?"yes":"no")<<'\n';
                }catch(const std::invalid_argument& e){std::cout<<"selective_rix_prepared=no reason="<<e.what()<<'\n';}
            }
            for(size_t j=0;j<n;++j){
                const int id=selected[j];
                if(rix_&&id==rix_->id()){
                    const std::vector<float> activation(inputs.begin()+j*k,inputs.begin()+(j+1)*k);
                    const auto start=clock_type::now();
                    const auto result=rix_->compute(activation);
                    const double cpu_ms=elapsed(start);
                    if(rix_gpu_){
                        std::vector<float> padded(rix_->padded_cols(),0);
                        std::copy(activation.begin(),activation.end(),padded.begin());
                        const auto uploaded=rix_gpu_->weight_upload_bytes();
                        std::vector<double> times;double gpu_err=0,stock_err=0;
                        const unsigned repeats=rix_gpu_calls_?1:6;
                        for(unsigned i=0;i<repeats;++i){
                            const auto begin=clock_type::now();
                            const auto got=rix_gpu_->compute(padded);
                            const double ms=elapsed(begin);
                            gpu_err=std::max(gpu_err,nrmse(got.data(),result.data(),rows));
                            stock_err=std::max(stock_err,nrmse(got.data(),reference.data()+j*rows,rows));
                            if(repeats==1||i>0)times.push_back(ms);
                        }
                        std::sort(times.begin(),times.end());
                        require(gpu_err<=2e-5&&rix_gpu_->weight_upload_bytes()==uploaded,"RIX1 FP32 GPU/CPU encoded parity");
                        ++rix_gpu_calls_;
                        std::cout<<"selective_rix_gpu_real_activation=yes expert="<<id
                            <<" nrmse_vs_packed_cpu="<<gpu_err<<" nrmse_vs_stock="<<stock_err
                            <<" packed_cpu_ms="<<cpu_ms<<" resident_gpu_median_ms="<<times[times.size()/2]
                            <<" repeat_weight_upload_bytes=0 activation_h2d_total="<<rix_gpu_->activation_upload_bytes()
                            <<" output_d2h_total="<<rix_gpu_->output_download_bytes()<<" publication=no validated=yes\n";
                    }
                    const double err=nrmse(result.data(),reference.data()+j*rows,rows);
                    ++rix_calls;
                    std::cout<<"selective_rix_real_activation=yes expert="<<id<<" nrmse_vs_stock="<<err
                        <<" packed_cpu_ms="<<cpu_ms<<" request_bytes_total="<<rix_->request_bytes
                        <<" response_bytes_total="<<rix_->response_bytes<<" publication=no\n";
                }
                if(banned_.count(id))continue;
                auto* g=resident(id,w);if(!g)continue;
                ordered_compute(*g,w,inputs.data()+j*k,out.data()+j*rows);
                const double err=nrmse(out.data()+j*rows,reference.data()+j*rows,rows);
                double worst=0,peak=0;
                for(size_t i=0;i<rows;++i){
                    worst=std::max(worst,std::fabs(double(out[j*rows+i])-reference[j*rows+i]));
                    peak=std::max(peak,std::fabs(double(reference[j*rows+i])));
                }
                max_calibration_error=std::max(max_calibration_error,err);
                const bool exact=std::memcmp(out.data()+j*rows,reference.data()+j*rows,rows*4)==0;
                if(rax_q8_&&id==rax_id_){
                    std::vector<float> reference_bank(rows),native_order(rows);
                    // Alternate submission order; compare end-to-end
                    // per-expert latency including the CPU quantizer,
                    // H2D/D2H and synchronous retirement. Warmup is
                    // excluded from the medians, as are preparation
                    // and model inference.
                    auto run_native=[&]{const auto begin=clock_type::now();
                        ordered_compute(*g,w,inputs.data()+j*k,native_order.data());return elapsed(begin);};
                    auto run_reference=[&]{const auto begin=clock_type::now();
                        ordered_compute(*rax_q8_,w,inputs.data()+j*k,reference_bank.data());return elapsed(begin);};
                    for(unsigned trial=0;trial<7;++trial){
                        double a=0,b=0;
                        if(trial%2){b=run_reference();a=run_native();}
                        else{a=run_native();b=run_reference();}
                        require(std::memcmp(reference_bank.data(),native_order.data(),rows*4)==0&&
                                std::memcmp(native_order.data(),reference.data()+j*rows,rows*4)==0,
                                "RAX2 live Q8 exact stock parity");
                        if(trial){rax_native_ms_.push_back(a);rax_reference_ms_.push_back(b);}
                    }
                    ++rax_audits_;
                    std::cout<<"rax_q8_real_activation=yes expert="<<id<<" exact_stock=yes audited="<<rax_audits_
                        <<" packed_fields="<<rax_q8_->packed_field_count()<<" repeat_weight_upload_bytes=0\n"<<std::flush;
                }
                if(exact){++audited_[id];++exact_calibrations_;}
                else{
                    ++rejected_calibrations_;banned_.insert(id);
                    std::cout<<"selective_q8_order_reject=yes expert="<<id<<" nrmse="<<err<<" max_abs="<<worst
                        <<" stock_peak="<<peak<<" exact_required=yes\n";
                }
            }
            ggml_backend_tensor_set(t,reference.data(),0,reference.size()*4);
            return true;
        }
        if(control_!=3)++nodes;
        // Only pre-calibrated, currently resident experts are eligible.
        // No allocation or upload of weights during the measured decode.
        // Unseen experts and evicted experts stay with stock CPU.
        auto mask=selected;
        std::vector<size_t> hot;
        for(size_t j=0;j<n;++j)
            if(!banned_.count(selected[j])&&audited_[selected[j]]>=2&&cache_.count(selected[j])){
                mask[j]=-1;hot.push_back(j);
            }
        if(hot.empty()||(!mask_ok_&&(!private_ok_||!private_cpu_)&&hot.size()!=n)){
            if(control_==3)++guarded_nodes_;else{cpu_calls+=n;++stock_nodes;}return false;
        }
        std::vector<float> cold_out(n*rows),gpu_out(n*rows);
        const auto start=clock_type::now();
        // Audit the actual worker-thread GPU path on a separate
        // teacher-forced control, not during measured inference.
        if(control_==3)stock(b,t,nullptr,reference);
        // The backend is owned by the decoder thread; run the CUDA
        // private graphs on the worker, stock CPU on the decoder thread.
        // Both paths complete before publishing. No shared output writes.
        auto future=std::async(std::launch::async,[&]{
            for(size_t j:hot){
                auto* g=cache_.at(selected[j]).p.get();
                ordered_compute(*g,w,inputs.data()+j*k,gpu_out.data()+j*rows);
            }
        });
        if(hot.size()!=n){
            if(mask_ok_)stock(b,t,&mask,cold_out);
            else for(size_t j=0;j<n;++j)if(mask[j]>=0){
                compute_private(w,selected[j],inputs.data()+j*k,cold_out.data()+j*rows);
                if(control_!=3)private_copy_bytes_+=w->nb[2];
            }
        }
        future.get();
        for(size_t j=0;j<n;++j){
            const auto* src=(mask[j]==-1?gpu_out:cold_out).data()+j*rows;
            std::copy_n(src,rows,out.data()+j*rows);
        }
        if(control_==3){
            ++guarded_nodes_;guarded_gpu_+=hot.size();
            size_t different=0;
            for(size_t j=0;j<out.size();++j)if(std::memcmp(&out[j],&reference[j],4))++different;
            guarded_differences_+=different;
            if(different){
                std::cout<<"selective_worker_parity_mismatch=yes differences="<<different
                    <<" nrmse="<<nrmse(out.data(),reference.data(),out.size())<<"\n"<<std::flush;
            }
            ggml_backend_tensor_set(t,reference.data(),0,reference.size()*4);
            return true;
        }
        ++substituted_nodes;gpu_calls+=hot.size();cpu_calls+=n-hot.size();
        if(rax_selected_)for(size_t j:hot)if(selected[j]==rax_id_)++rax_live_calls_;
        activation_bytes+=hot.size()*ggml_row_size(GGML_TYPE_Q8_0,w->ne[0]);output_bytes+=hot.size()*rows*4;
        if(hot.size()!=n)++mixed_nodes;
        dispatch_ms+=elapsed(start);
        ggml_backend_tensor_set(t,out.data(),0,out.size()*4);return true;
    }
public:
    roots_live_graph_hook hook;
    std::exception_ptr failure;
    u64 hits=0,fills=0,evictions=0,weight_bytes=0,rix_calls=0;
    u64 nodes=0,substituted_nodes=0,stock_nodes=0,cpu_calls=0,gpu_calls=0,mixed_nodes=0,fallback=0,activation_bytes=0,output_bytes=0;
    double fill_ms=0,dispatch_ms=0,max_calibration_error=0;
    explicit dispatch():hook{this,check,window,prepare,run,false}{
        size_t free=0,total=0;ggml_backend_dev_memory(ggml_backend_get_device(gpu_.value),&free,&total);
        require(free>budget_+rix_gpu_limit+rax_limit+512u*1024u*1024u,"selective GPU headroom");
        ggml_backend_cpu_set_n_threads(cpu_.value,8);
        require(ggml_cpu_has_avx2()&&ggml_cpu_has_fma(),"ordered Q8 route requires qualified AVX2/FMA CPU kernel");
    }
    void freeze(){
        calibrate_=false;
        size_t allowed=0;
        for(const auto& e:cache_)if(!banned_.count(e.first)&&audited_[e.first]>=2)++allowed;
        std::cout<<"selective_calibration=yes resident="<<cache_.size()<<" allowed="<<allowed<<" banned="<<banned_.size()
            <<" peak_cache_bytes="<<peak_<<" weight_upload_bytes="<<weight_bytes<<" fills="<<fills
            <<" fill_ms="<<fill_ms<<" max_calibration_nrmse="<<max_calibration_error<<" rix_real_calls="<<rix_calls<<"\n"<<std::flush;
        mask_audited_=mask_ok_&&mask_checks_>0;
        const bool private_audited=private_ok_&&private_checks_>=8&&bool(private_cpu_);
        std::cout<<"selective_mask_audit=yes full_and_partial_parity="<<(mask_audited_?"yes":"no")
            <<" mask_checks="<<mask_checks_<<" private_cpu_parity="<<(private_audited?"yes":"no")
            <<" private_checks="<<private_checks_<<" cold_route="<<cold_route()<<"\n"<<std::flush;
        require(rix_calls>0&&rix_gpu_calls_>0,"no qualified real RIX1 FP32 GPU activation");
        std::cout<<"selective_q8_order_calibration=yes exact_slots="<<exact_calibrations_
            <<" rejected_slots="<<rejected_calibrations_<<" allowed_resident="<<allowed
            <<" engine_quantizer=yes avx2_order=yes\n"<<std::flush;
        require(allowed>0&&exact_calibrations_>0,"no exactly calibrated resident Q8 expert");
        require(rax_q8_&&rax_audits_>=2&&rax_native_ms_.size()==rax_reference_ms_.size()&&!rax_native_ms_.empty(),
            "RAX2 real activation qualification missing");
        std::sort(rax_native_ms_.begin(),rax_native_ms_.end());
        std::sort(rax_reference_ms_.begin(),rax_reference_ms_.end());
        const auto native_ms=rax_native_ms_[rax_native_ms_.size()/2],ref_ms=rax_reference_ms_[rax_reference_ms_.size()/2];
        const auto found=cache_.find(rax_id_);
        // Speed mode: require a measured >=3% win and no memory
        // regression. If the original raw representation wins,
        // retain it. A distinct capacity policy may later trade speed
        // for storage; this test does not do that silently.
        const bool admit=rax_q8_->reference_fields()&&ref_ms<=native_ms*.97&&
            found!=cache_.end()&&!banned_.count(rax_id_)&&audited_[rax_id_]>=2&&
            rax_q8_->reserved_bytes()<=found->second.bytes;
        std::cout<<std::setprecision(9)<<"rax_q8_route_decision=yes expert="<<rax_id_
            <<" real_audits="<<rax_audits_<<" timing_samples="<<rax_native_ms_.size()
            <<" native_median_ms="<<native_ms<<" reference_median_ms="<<ref_ms
            <<" speed_ratio="<<native_ms/ref_ms<<" reference_weight_bytes="<<rax_q8_->weight_upload_bytes()
            <<" archive_bytes="<<rax_q8_->reference_archive_bytes()
            <<" reference_preparation_h2d_bytes="<<rax_preparation_bytes_
            <<" packed_fields="<<rax_q8_->packed_field_count()
            <<" decision="<<(admit?"rax_reference":"retain_native")
            <<" mode=speed exact_stock=yes validated=yes\n"<<std::flush;
        if(admit){
            used_-=found->second.bytes;
            found->second.bytes=size_t(rax_q8_->reserved_bytes());
            used_+=found->second.bytes;found->second.p=std::move(rax_q8_);
            ++rax_selected_;
        }else rax_q8_.reset();
        require(mask_audited_||private_audited,"no exact CPU cold route qualified");
    }
    void control(int mode){require(mode>=0&&mode<=3&&!calibrate_,"selective control state");control_=mode;}
    u64 control_nodes()const{return control_nodes_;}
    void verify_worker_control()const{
        std::cout<<"selective_worker_control=yes nodes="<<guarded_nodes_<<" gpu_slots="<<guarded_gpu_
            <<" differing_values="<<guarded_differences_<<"\n"<<std::flush;
        require(guarded_nodes_==11&&guarded_gpu_>0&&guarded_differences_==0,"worker-thread exact projection parity");
    }
    const char* cold_route()const{return mask_ok_&&mask_checks_?"original_mask":private_ok_&&private_cpu_?"private_native":"stock";}
    u64 private_copy_bytes()const{return private_copy_bytes_;}
    u64 rax_selected()const{return rax_selected_;}
    u64 rax_live_calls()const{return rax_live_calls_;}
    static bool check(void* u,ggml_backend_t,ggml_tensor* const*,int,ggml_tensor* const*,int)noexcept{return !static_cast<dispatch*>(u)->failure;}
    static int window(void*,ggml_backend_t,ggml_tensor* const* n,int count)noexcept{
        if(count<=0)return 0;
        if(match(n[0]))return 1;
        for(int i=1;i<count;++i)if(match(n[i]))return i;
        return count;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    static int run(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<dispatch*>(u);
        try{return count==1&&match(n[0])&&s.evaluate(b,n[0])?1:0;}
        catch(...){s.failure=std::current_exception();return -1;}
    }
    void decode(llama_context* ctx,std::vector<Token>& input){
        struct scope{roots_live_graph_hook* previous;~scope(){roots_live_graph_set(previous);}} guard{roots_live_graph_set(&hook)};
        int status=llama_decode(ctx,llama_batch_get_one(input.data(),int(input.size())));
        llama_synchronize(ctx);if(failure)std::rethrow_exception(failure);require(status==0,"selective decode");
    }
};
static moe_live::result trial(llama_model* model,const char* prompt,dispatch* live,const moe_live::result* teacher){
    auto ctx=context(model,nullptr);auto* vocab=llama_model_get_vocab(model);auto input=tokens(vocab,prompt);
    require(!input.empty()&&input.size()<=128,"selective prompt geometry");
    decode_checked(ctx.get(),input,nullptr);
    moe_live::result out;const auto nv=llama_vocab_n_tokens(vocab);
    for(unsigned i=0;i<12;++i){
        const auto* logits=llama_get_logits_ith(ctx.get(),-1);require(logits&&nv>0&&nv<1000000,"selective logits");
        std::vector<float> values(logits,logits+nv);
        Token next=teacher?teacher->steps.at(i).next:Token(top(values));
        out.steps.push_back({std::move(values),next});
        if(i<11){
            std::vector<Token> one{next};auto start=clock_type::now();
            if(live)live->decode(ctx.get(),one);else decode_checked(ctx.get(),one,nullptr);
            out.decode_ms+=elapsed(start);
        }
    }
    return out;
}
static void control_compare(const char* label,const moe_live::result& a,const moe_live::result& b){
    require(a.steps.size()==b.steps.size()&&a.steps.size()==12,"control token count");
    unsigned agree=0;double kl=0,nll=0,max_kl=0,max_abs=0;size_t different=0;int first=-1;
    for(size_t i=0;i<a.steps.size();++i){
        const auto& x=a.steps[i].logits;const auto& y=b.steps[i].logits;
        require(x.size()==y.size()&&a.steps[i].next==b.steps[i].next,"control teacher geometry");
        const double zx=lse(x),zy=lse(y);const auto token=unsigned(a.steps[i].next);
        double step_kl=0;
        for(size_t j=0;j<x.size();++j){
            step_kl+=std::exp(double(x[j])-zx)*(double(x[j])-zx-double(y[j])+zy);
            max_abs=std::max(max_abs,std::fabs(double(x[j])-y[j]));
            if(std::memcmp(&x[j],&y[j],4)){++different;if(first<0)first=int(i);}
        }
        max_kl=std::max(max_kl,step_kl);kl+=step_kl;
        nll+=(zy-y[token])-(zx-x[token]);agree+=top(x)==top(y);
    }
    std::cout<<std::setprecision(9)<<"selective_decoder_control=yes mode="<<label
        <<" compared_steps="<<a.steps.size()<<" top1_agreement="<<double(agree)/a.steps.size()
        <<" mean_kl="<<kl/a.steps.size()<<" max_step_kl="<<max_kl<<" mean_nll_delta="<<nll/a.steps.size()
        <<" differing_logits="<<different<<" first_differing_step="<<first<<" max_abs_logit="<<max_abs<<"\n"<<std::flush;
    // No relaxation of decoder quality. This control is diagnostic:
    // tiny deterministic rounding is allowed but a real divergence
    // blocks the fast route. Include initial prefill logits as well.
    if(agree!=a.steps.size()||max_kl>1e-5||std::fabs(nll/a.steps.size())>1e-4)
        throw std::runtime_error(std::string("decoder control divergence: ")+label);
}

}
int main(int argc,char** argv)try{
    require(argc==2,"usage: rct-moe-selective-probe gemma.gguf");
    std::cout<<"moe_selective_entrypoint=yes\n"<<std::flush;
    selective::float_self_test();roots::expert_wire::self_test();
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct guard{~guard(){llama_backend_free();}} lifetime;
    selective::rax_q8_self_test();
    auto mp=llama_model_default_params();ggml_backend_dev_t devices[1]={nullptr};
    mp.devices=devices;mp.n_gpu_layers=0;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    require(bool(model),"selective model load");
    selective::dispatch live;
    // Calibration is outside measured decode. Disjoint held-out prompts.
    for(const char* prompt:{"Explain why database indexes improve searches.","Write a short explanation of how tides change."})
        (void)selective::trial(model.get(),prompt,&live,nullptr);
    live.freeze();
    const auto fills=live.fills,bytes=live.weight_bytes;
    // One bounded diagnostic prompt shared by all controls; no repeated
    // model loads. Exclude this work from performance measurement.
    const char* control_prompt="Describe how a violin produces sound.";
    {
        const auto teacher=selective::trial(model.get(),control_prompt,nullptr,nullptr);
        const auto repeat=selective::trial(model.get(),control_prompt,nullptr,&teacher);
        selective::control_compare("stock_repeat",teacher,repeat);
        live.control(1);
        const auto pass=selective::trial(model.get(),control_prompt,&live,&teacher);
        selective::control_compare("segmented_passthrough",teacher,pass);
        require(live.control_nodes()==11,"passthrough coverage");
        live.control(2);
        const auto exact=selective::trial(model.get(),control_prompt,&live,&teacher);
        selective::control_compare("original_republish",teacher,exact);
        require(live.control_nodes()==22,"original republish coverage");
        live.control(3);
        const auto guarded=selective::trial(model.get(),control_prompt,&live,&teacher);
        selective::control_compare("guarded_worker",teacher,guarded);
        live.verify_worker_control();
        live.control(0);
    }
    double stock_ms=0,fast_ms=0,kl=0,nll=0;unsigned count=0,correct=0;
    for(const char* prompt:{"Describe how a violin produces sound.","Give a short explanation of an operating system scheduler.",
                            "Explain how plants use sunlight.","Translate to French: The train arrived early."}){
        const auto a=selective::trial(model.get(),prompt,nullptr,nullptr),b=selective::trial(model.get(),prompt,&live,&a);
        stock_ms+=a.decode_ms;fast_ms+=b.decode_ms;
        for(unsigned i=1;i<a.steps.size();++i){
            const auto& x=a.steps[i].logits;const auto& y=b.steps[i].logits;
            require(x.size()==y.size(),"selective held-out logits");
            const double zx=lse(x),zy=lse(y);unsigned token=unsigned(a.steps[i].next);
            correct+=top(x)==top(y);++count;nll+=(zy-y[token])-(zx-x[token]);
            for(size_t j=0;j<x.size();++j)kl+=std::exp(double(x[j])-zx)*(double(x[j])-zx-double(y[j])+zy);
        }
    }
    const double agreement=double(correct)/count,mean_kl=kl/count,delta=nll/count;
    std::cout<<std::setprecision(9)<<"moe_selective_observed=yes teacher_tokens="<<count
        <<" top1_agreement="<<agreement<<" mean_kl="<<mean_kl<<" teacher_nll_delta="<<delta
        <<" stock_decode_tps="<<count*1000/stock_ms<<" selective_decode_tps="<<count*1000/fast_ms
        <<" routed_nodes="<<live.nodes<<" substituted_nodes="<<live.substituted_nodes<<" stock_nodes="<<live.stock_nodes
        <<" cpu_experts="<<live.cpu_calls<<" gpu_experts="<<live.gpu_calls<<" mixed_nodes="<<live.mixed_nodes
        <<" gpu_activation_bytes="<<live.activation_bytes<<" gpu_output_bytes="<<live.output_bytes
        <<" repeat_weight_upload_bytes="<<live.weight_bytes-bytes<<" dispatch_ms="<<live.dispatch_ms
        <<" cold_route="<<live.cold_route()<<" cold_private_packed_copy_bytes="<<live.private_copy_bytes()
        <<" rax_reference_selected="<<live.rax_selected()<<" rax_reference_live_calls="<<live.rax_live_calls()
        <<" native_gpu_cpu_order=yes rix_published=no gate_up_stock=yes full_stock_audit_measured=no original_weights_retained=yes\n"<<std::flush;
    require(count==44&&live.nodes==count&&live.cpu_calls+live.gpu_calls==8*count&&live.gpu_calls&&
        live.substituted_nodes&&live.fallback==0&&live.fills==fills&&live.weight_bytes==bytes,"selective route coverage");
    require(std::isfinite(mean_kl)&&std::isfinite(delta)&&agreement>=.90&&mean_kl<=.05&&std::fabs(delta)<=.10,
        "selective held-out decoder quality gate");
    std::cout<<"moe_selective_validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"rct-moe-selective-probe: "<<e.what()<<'\n';return 1;}

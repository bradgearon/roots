#pragma once
class StockKernelExecutor final:public Executor{
    const Catalog& catalog_;
    std::vector<const void*> slabs_;
    struct SourceRegion{const void* data;std::size_t bytes;};
    std::vector<SourceRegion> encoded_;
    std::vector<std::uint32_t> expanded_;
    ggml_backend_t backend_=nullptr;
    ggml_backend_buffer_t weights_=nullptr;
    ggml_context* graph_ctx_=nullptr;
    ggml_cgraph* graph_=nullptr;
    ggml_tensor weight_{},out_{};
    std::uint64_t nodes_=0,uploaded_=0;
    bool full_upload_=false;
    void cleanup()noexcept{
        if(backend_){ggml_backend_synchronize(backend_);ggml_backend_free(backend_);backend_=nullptr;}
        if(weights_){ggml_backend_buffer_free(weights_);weights_=nullptr;}
        if(graph_ctx_){ggml_free(graph_ctx_);graph_ctx_=nullptr;}
    }
    void bind(ggml_backend_t b,const ggml_tensor* original){
        need(!weights_&&original&&!original->view_src,"oracle weight binding");
        auto dev=ggml_backend_get_device(b);
        backend_=ggml_backend_dev_init(dev,nullptr);need(backend_!=nullptr,"oracle CUDA backend");
        auto bt=ggml_backend_dev_buffer_type(dev);
        weight_=*original;weight_.flags&=~ROOTS_RCT_OMITTED;weight_.buffer=nullptr;weight_.data=nullptr;weight_.extra=nullptr;
        auto n=ggml_backend_buft_get_alloc_size(bt,&weight_);
        need(n>=ggml_nbytes(&weight_),"oracle allocation extent");
        weights_=ggml_backend_buft_alloc_buffer(bt,n);need(weights_!=nullptr,"oracle weight allocation");
        ggml_backend_buffer_set_usage(weights_,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        need(ggml_backend_tensor_alloc(weights_,&weight_,ggml_backend_buffer_get_base(weights_))==GGML_STATUS_SUCCESS,
            "oracle tensor allocation");
        graph_ctx_=ggml_init({ggml_graph_overhead_custom(1,false)+4096,nullptr,true});
        need(graph_ctx_!=nullptr,"oracle graph metadata");
        graph_=ggml_new_graph_custom(graph_ctx_,1,false);
        need(graph_!=nullptr,"oracle graph");
        ggml_graph_add_node(graph_,&out_);
    }
public:
    StockKernelExecutor(const Catalog& catalog,mem::native_cuda_context& context,
        const std::vector<mem::fabric::native_span>& spans):catalog_(catalog){
        const auto* full=std::getenv("ROOTS_RAX_FULL_STOCK_ORACLE");
        full_upload_=catalog.compact||(full&&std::string_view(full)=="1");
        need(spans.size()>=catalog.specs.size()*catalog.experts(),"oracle source coverage");
        for(std::size_t i=0;i<catalog.specs.size();++i){
            const auto& spec=catalog.specs[i];
            if(catalog_.compact){
                const auto& first=spans[i*spec.experts];
                auto* ram=dynamic_cast<mem::native_cuda_ram*>(first.data);
                need(ram&&ram->context()==&context,"oracle compact slab owner");
                bool contiguous=true;
                for(unsigned e=0;e<spec.experts;++e){
                    const auto& r=spans[i*spec.experts+e];
                    need(r.data==first.data&&r.length&&r.length<=spec.expert_bytes&&r.length%4==0,"oracle compact region");
                    encoded_.push_back({ram->mapped_write(r.offset,r.length),mem::host_size(r.length)});
                    contiguous=contiguous&&r.length==spec.expert_bytes&&r.offset==first.offset+e*spec.expert_bytes;
                }
                slabs_.push_back(contiguous?ram->mapped_write(first.offset,spec.weight_bytes):nullptr);
                continue;
            }
            const auto& first=spans[i*spec.experts];
            auto* ram=dynamic_cast<mem::native_cuda_ram*>(first.data);
            need(ram&&ram->context()==&context&&!first.offset&&first.length==spec.expert_bytes,
                "oracle contiguous pinned slab");
            for(unsigned e=0;e<spec.experts;++e){
                const auto& r=spans[i*spec.experts+e];
                need(r.data==first.data&&r.offset==e*spec.expert_bytes&&r.length==spec.expert_bytes,
                    "oracle slab coverage");
            }
            slabs_.push_back(ram->mapped_write(0,spec.weight_bytes));
        }
    }
    ~StockKernelExecutor()override{cleanup();}
    StockKernelExecutor(const StockKernelExecutor&)=delete;StockKernelExecutor& operator=(const StockKernelExecutor&)=delete;
    void execute(const Spec& spec,ggml_backend_t b,ggml_tensor* t,const rt::RoutedPlan& plan)override{
        need(cuda0(b)&&t&&t->src[0]&&roots_rct_omitted(t->src[0]),"oracle source");
        std::size_t i=0;while(i<catalog_.specs.size() && &catalog_.specs[i]!=&spec)++i;
        need(i<slabs_.size(),"oracle tensor identity");
        // Retire the actual graph producers before the independent
        // backend reads their activations and routing IDs.
        ggml_backend_synchronize(b);
        if(weights_&&(weight_.type!=t->src[0]->type||
            !ggml_are_same_shape(&weight_,t->src[0])||!ggml_are_same_stride(&weight_,t->src[0])))cleanup();
        if(!weights_)bind(b,t->src[0]);
        // b11960 exposes shape and stride comparisons separately.
        // Preserve the exact original type, dimensions, strides and extent.
        const auto* original=t->src[0];
        need(weight_.type==original->type&&ggml_are_same_shape(&weight_,original)&&
            ggml_are_same_stride(&weight_,original)&&ggml_nbytes(&weight_)==spec.weight_bytes&&
            ggml_nbytes(original)==spec.weight_bytes,"oracle original weight layout");
        // Retain original tensor dimensions and original router IDs. Only
        // the expert slices selected by MUL_MAT_ID need to be initialized.
        // Full upload remains available as a separate diagnostic control.
        const void* raw=slabs_[i];
        if(!raw){
            need(catalog_.compact&&encoded_.size()==catalog_.specs.size()*catalog_.experts(),"oracle compact source coverage");
            expanded_.resize(mem::host_size(spec.weight_bytes)/4);
            for(unsigned e=0;e<spec.experts;++e){
                const auto& r=encoded_[i*spec.experts+e];
                roots::rax2::rcp_ready::decode(r.data,r.bytes,
                    expanded_.data()+e*mem::host_size(spec.expert_bytes)/4,mem::host_size(spec.expert_bytes));
            }
            raw=expanded_.data();
        }
        if(full_upload_){
            ggml_backend_tensor_set(&weight_,raw,0,mem::host_size(spec.weight_bytes));
            uploaded_+=spec.weight_bytes;
        }else{
            std::vector<std::int32_t> ids(plan.slots);
            ggml_backend_tensor_get(t->src[2],ids.data(),0,plan.id_bytes);
            std::sort(ids.begin(),ids.end());
            ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
            for(auto id:ids){
                need(id>=0&&unsigned(id)<spec.experts,"oracle selected expert ID");
                const auto offset=std::uint64_t(id)*spec.expert_bytes;
                ggml_backend_tensor_set(&weight_,static_cast<const std::uint8_t*>(raw)+offset,
                    mem::host_size(offset),mem::host_size(spec.expert_bytes));
                uploaded_+=spec.expert_bytes;
            }
        }
        out_=*t;out_.src[0]=&weight_;
        need(!roots_rct_omitted(out_.src[0])&&ggml_backend_supports_op(backend_,&out_),"oracle stock operation");
        need(ggml_backend_graph_compute(backend_,graph_)==GGML_STATUS_SUCCESS,"oracle stock projection failed");
        ++nodes_;
    }
    void report()const{
        need(nodes_>0,"oracle projection coverage");
        std::cout<<"rax_moe_stock_oracle=yes native_stock_nodes="<<nodes_
            <<" uploaded_reference_bytes="<<uploaded_<<" ordinary_ggml_kernel=yes"
            <<" upload_mode="<<(full_upload_?"full_tensor":"selected_expert_slices")
            <<" full_stock_model_at_candidate_placement=no"<<std::endl;
    }
};

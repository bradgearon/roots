// Included in runnable namespace after VerifiedAhead. Startup-only consumer
// gate for the actual llama scheduler; no alternative transformer equations.
class StreamingIngress {
    using Gate=roots::memory::publication_gate;
    struct item {roots_rct_deferred_tensor r;std::uint64_t rank;bool host;};
    std::vector<item> items_;
    std::map<const ggml_tensor*,std::size_t> ids_;
    std::map<std::pair<ggml_backend_buffer_t,const void*>,std::size_t> aliases_;
    std::unique_ptr<Gate> gate_;
    VerifiedAhead& ahead_;
    std::future<void> worker_;
    Clock::time_point started_{};
    std::uint64_t uploaded_=0,host_bytes_=0,early_windows_=0,early_nodes_=0,waits_=0;
    double first_early_ms_=0,wait_ms_=0,finished_ms_=0;
    std::exception_ptr graph_failure_;
    static std::uint64_t rank(const ggml_tensor* t){
        std::string_view name(t->name);
        if(name.substr(0,4)=="blk."){
            std::uint64_t n=0;std::size_t i=4;
            for(;i<name.size()&&name[i]>='0'&&name[i]<='9';++i){
                n=n*10+unsigned(name[i]-'0');require(n<100000,"stream layer number");
            }
            require(i>4&&i<name.size()&&name[i]=='.',"stream layer name");
            return n+1;
        }
        return name.substr(0,6)=="output"?100001:0;
    }
    void dependencies(const ggml_tensor* t,std::vector<std::size_t>& out)const{
        if(!t||roots_rct_omitted(t))return; // native archives were fully prepared before decode
        while(t->view_src)t=t->view_src;
        auto it=ids_.find(t);
        if(it!=ids_.end()){out.push_back(it->second);return;}
        if(t->buffer&&t->data){
            auto alias=aliases_.find({t->buffer,t->data});
            if(alias!=aliases_.end()){
                require(ggml_nbytes(t)<=items_[alias->second].r.bytes,"stream alias extent");
                out.push_back(alias->second);return;
            }
            require(ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                "stream unregistered weight consumer");
        }
    }
    std::vector<std::size_t> dependencies(const ggml_tensor* node)const{
        std::vector<std::size_t> out;
        dependencies(node,out);for(auto* s:node->src)dependencies(s,out);
        return out;
    }
    void wait(const std::vector<std::size_t>& d){
        if(gate_->ready(d))return;
        auto start=Clock::now();++waits_;
        require(gate_->wait_for(d,std::chrono::seconds(120)),"stream dependency failed or timed out");
        wait_ms_+=ms(start);
    }
    static bool input(void* u,const ggml_tensor* t)noexcept{
        auto& s=*static_cast<StreamingIngress*>(u);
        try{std::vector<std::size_t> d;s.dependencies(t,d);s.wait(d);return true;}
        catch(...){s.graph_failure_=std::current_exception();return false;}
    }
    static int limit(void* u,ggml_tensor* const* nodes,int n)noexcept{
        auto& s=*static_cast<StreamingIngress*>(u);
        try{
            if(s.graph_failure_||n<=0)return 0;
            s.wait(s.dependencies(nodes[0]));
            int i=1;for(;i<n;++i)if(!s.gate_->ready(s.dependencies(nodes[i])))break;
            return i;
        }catch(...){s.graph_failure_=std::current_exception();return 0;}
    }
    static bool completed(void* u,ggml_backend_t backend,ggml_tensor* const* nodes,int n)noexcept{
        auto& s=*static_cast<StreamingIngress*>(u);
        try{
            if(!s.gate_->snapshot().pending)return true;
            auto dev=ggml_backend_get_device(backend);
            if(!dev||std::string_view(ggml_backend_dev_name(dev))!="CUDA0")return true;
            unsigned actual=0;
            for(int i=0;i<n;++i){
                auto op=nodes[i]->op;
                if(op!=GGML_OP_NONE&&op!=GGML_OP_VIEW&&op!=GGML_OP_RESHAPE&&op!=GGML_OP_PERMUTE&&op!=GGML_OP_TRANSPOSE)++actual;
            }
            if(actual){
                // Count only retired compute, not submission. The producer
                // may still finish during the wait, in which case this is
                // not evidence of completed computation before later weights.
                ggml_backend_synchronize(backend);
                if(s.gate_->snapshot().pending){
                    if(!s.early_windows_)s.first_early_ms_=ms(s.started_);
                    ++s.early_windows_;s.early_nodes_+=actual;
                }
            }
            return true;
        }catch(...){s.graph_failure_=std::current_exception();return false;}
    }
    void produce(){
        try{
            require(cudaSetDevice(0)==cudaSuccess,"stream CUDA device");
            auto dev=ggml_backend_dev_by_name("CUDA0");require(dev,"stream CUDA0");
            auto deleter=[](ggml_backend_t b){if(b){ggml_backend_synchronize(b);ggml_backend_free(b);}};
            std::unique_ptr<ggml_backend,decltype(deleter)> backend(ggml_backend_dev_init(dev,nullptr),deleter);
            require(bool(backend),"stream CUDA transfer backend");
            std::vector<roots_rct_load_range> ranges;ranges.reserve(items_.size());
            for(auto& x:items_)ranges.push_back({x.r.offset,x.r.bytes});
            ahead_.prepare(ranges.data(),ranges.size());
            for(std::size_t i=0;i<items_.size();){
                std::size_t end=i+1;while(end<items_.size()&&items_[end].rank==items_[i].rank)++end;
                bool gpu=false;
                for(std::size_t j=i;j<end;++j){
                    const auto& x=items_[j];
                    if(x.host){ahead_.read(x.r.tensor->data,x.r.offset,static_cast<std::size_t>(x.r.bytes));host_bytes_+=x.r.bytes;}
                    else{
                        require(ggml_backend_buffer_get_type(x.r.tensor->buffer)==ggml_backend_dev_buffer_type(dev),"stream unsupported GPU destination");
                        ahead_.upload(backend.get(),x.r.tensor,x.r.offset,static_cast<std::size_t>(x.r.bytes));uploaded_+=x.r.bytes;gpu=true;
                    }
                }
                // Conservative cross-stream publication: all transfer writes
                // in this layer are complete before the consumer is admitted.
                if(gpu)ggml_backend_synchronize(backend.get());
                for(std::size_t j=i;j<end;++j)gate_->publish_acquired(j,items_[j].host);
                i=end;
            }
            ahead_.finish();finished_ms_=ms(started_);
        }catch(...){gate_->fail();throw;}
    }
public:
    roots_stream_graph_hook hook{this,input,limit,completed};
    StreamingIngress(VerifiedAhead& ahead,const std::vector<roots_rct_deferred_tensor>& tensors):ahead_(ahead){
        require(!tensors.empty()&&tensors.size()<=100000,"stream tensor count");
        for(auto r:tensors){
            require(r.tensor&&r.tensor->data&&r.tensor->buffer&&r.bytes==ggml_nbytes(r.tensor),"stream destination geometry");
            items_.push_back({r,rank(r.tensor),ggml_backend_buffer_is_host(r.tensor->buffer)});
        }
        std::stable_sort(items_.begin(),items_.end(),[](const item& a,const item& b){
            return a.rank!=b.rank?a.rank<b.rank:a.r.offset<b.r.offset;
        });
        std::vector<bool> hosts;hosts.reserve(items_.size());
        for(std::size_t i=0;i<items_.size();++i){
            auto* t=items_[i].r.tensor;
            require(ids_.emplace(t,i).second&&aliases_.emplace(std::make_pair(t->buffer,static_cast<const void*>(t->data)),i).second,
                "stream duplicate destination");
            hosts.push_back(items_[i].host);
        }
        gate_=std::make_unique<Gate>(std::move(hosts));
    }
    ~StreamingIngress(){if(worker_.valid())worker_.wait();}
    void start(){
        require(!worker_.valid(),"stream already started");
        started_=Clock::now();worker_=std::async(std::launch::async,[this]{produce();});
    }
    void finish(){
        require(worker_.valid(),"stream not started");
        worker_.get();if(graph_failure_)std::rethrow_exception(graph_failure_);
        const auto count=gate_->snapshot();require(count.visible==items_.size()&&!count.pending&&!count.retired,"stream publication coverage");
        std::cerr<<"rct_cuda_streaming=yes actual_llama_graph=yes tensors="<<count.visible
            <<" gpu_upload_bytes="<<uploaded_<<" host_bytes="<<host_bytes_<<" early_compute_windows="<<early_windows_
            <<" early_compute_nodes="<<early_nodes_<<" first_early_compute_ms="<<first_early_ms_
            <<" graph_dependency_waits="<<waits_<<" graph_dependency_wait_ms="<<wait_ms_
            <<" ingress_complete_ms="<<finished_ms_<<" complete_integrity=yes"
            <<" compute_before_later_weights="<<(early_windows_?"yes":"no")<<"\n";
    }
    std::uint64_t uploaded()const{return uploaded_;}
    std::uint64_t host_bytes()const{return host_bytes_;}
    std::size_t tensor_count()const{return items_.size();}
};

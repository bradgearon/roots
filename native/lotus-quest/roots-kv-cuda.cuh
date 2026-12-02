// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Included only in the pinned ggml CUDA backend. All attention math and
// compact page-score calculation execute on the CUDA device.
#pragma once
#include "common.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace roots_cuda_kv {
namespace fs=std::filesystem;
constexpr int page_size=16, max_cells=4096, max_heads=256, threads=128;
constexpr size_t pool_limit=256ull*1024*1024;
constexpr uint32_t meta_magic=0x314d4b52;
inline void require(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
inline bool is_op(const ggml_tensor *op){return op->op==GGML_OP_CUSTOM&&
    std::strncmp(op->name,"roots_cuda_kv-",14)==0;}
inline int layer_id(const ggml_tensor *op){
    char *end=nullptr;long n=std::strtol(op->name+14,&end,10);
    require(end&&*end=='\0'&&n>=0&&n<256,"invalid CUDA layer");return int(n);
}
template<class T> struct device_buffer{
    T *ptr=nullptr;size_t capacity=0;
    void reserve(size_t n){
        if(n<=capacity)return;
        if(ptr)CUDA_CHECK(cudaFree(ptr));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&ptr),n*sizeof(T)));capacity=n;
    }
    void upload(const std::vector<T>&v,cudaStream_t stream){
        reserve(v.size());if(!v.empty())CUDA_CHECK(cudaMemcpyAsync(ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
    }
};
struct page_entry{half *ptr=nullptr;size_t bytes=0;uint64_t used=0;};
struct layer{
    int kw=0,vw=0,capacity=0,pages=0,step=0;
    std::vector<int> physical,lookup;
    std::vector<float> recent;
    std::set<int> predictions;
    device_buffer<int> cells_d,lookup_d;
    device_buffer<half> summary_d;
    std::vector<uint16_t> summary_bits;
    bool loaded=false;
};
struct state{
    std::mutex mutex;
    int device=-1;
    size_t allocated=0;
    uint64_t clock=0,launches=0,uploads=0,hits=0,evictions=0,predictions=0,prediction_hits=0,pruning=0;
    bool reported=false;
    std::map<int,layer> layers;
    std::map<std::pair<int,int>,page_entry> pool;
    device_buffer<float> scores,logits;
    device_buffer<int> candidates;
    device_buffer<const half *> pointers;
};
inline state &runtime(){static auto *s=new state();return *s;}
inline fs::path directory(){
    const char *root=std::getenv("ROOTS_KV_PAGE_DIR");
    require(root&&*root,"missing private CUDA page directory");
    return fs::path(root);
}
inline fs::path page_path(const fs::path&dir,int layer,int page){
    return dir/("p-"+std::to_string(layer)+"-"+std::to_string(page)+".bin");
}
inline void request(const fs::path&path,bool speculative){
    if(fs::exists(path))return;
    auto req=path;req.replace_extension(speculative?".pre":".req");
    if(fs::exists(req))return;
    auto tmp=req;tmp+=".tmp";
    std::ofstream f(tmp,std::ios::binary|std::ios::trunc);f.close();
    require(bool(f),"CUDA page request creation failed");
    fs::rename(tmp,req);
}
inline std::vector<uint8_t> wait_page(const fs::path&path,size_t bytes){
    request(path,false);
    auto until=std::chrono::steady_clock::now()+std::chrono::seconds(60);
    while(!fs::exists(path)){
        require(std::chrono::steady_clock::now()<until,"CUDA page fault timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(fs::file_size(path)==bytes,"CUDA page length mismatch");
    std::vector<uint8_t> data(bytes);
    std::ifstream f(path,std::ios::binary);
    require(bool(f.read(reinterpret_cast<char *>(data.data()),data.size())),"CUDA page read failed");
    return data;
}
inline bool load_layer(layer &l,const fs::path&dir,int id,cudaStream_t stream){
    if(l.loaded)return true;
    auto path=dir/("gpu-layer-"+std::to_string(id)+".meta");
    if(!fs::exists(path)){
        // Before a native restore the regular cache may be warmed up.
        auto core=dir;core.replace_extension(); // state-2.bin.pages -> state-2.bin
        require(!fs::exists(core),"missing restored CUDA layer metadata");
        return false;
    }
    std::ifstream f(path,std::ios::binary);uint32_t h[5];
    require(bool(f.read(reinterpret_cast<char *>(h),sizeof(h)))&&h[0]==meta_magic&&
        h[1]>0&&h[1]<=32768&&h[2]>0&&h[2]<=32768&&h[3]>0&&h[3]<=max_cells&&
        h[4]<=uint32_t(max_cells/page_size)&&h[4]*page_size<h[3],"invalid CUDA page metadata");
    l.kw=int(h[1]);l.vw=int(h[2]);l.capacity=int(h[3]);l.pages=int(h[4]);
    l.physical.resize(size_t(l.pages)*page_size);
    l.lookup.assign(l.capacity,-1);l.recent.assign(l.pages,0);
    l.summary_bits.resize(size_t(l.pages)*2*l.kw);
    require(bool(f.read(reinterpret_cast<char *>(l.physical.data()),l.physical.size()*4))&&
        bool(f.read(reinterpret_cast<char *>(l.summary_bits.data()),l.summary_bits.size()*2))&&
        f.peek()==std::char_traits<char>::eof(),"truncated CUDA page metadata");
    for(size_t i=0;i<l.physical.size();++i){
        int c=l.physical[i];require(c>=0&&c<l.capacity&&l.lookup[c]<0,"invalid CUDA cell map");
        l.lookup[c]=int(i);
    }
    l.cells_d.upload(l.physical,stream);l.lookup_d.upload(l.lookup,stream);
    l.summary_d.reserve(l.summary_bits.size());
    if(!l.summary_bits.empty())CUDA_CHECK(cudaMemcpyAsync(l.summary_d.ptr,l.summary_bits.data(),
        l.summary_bits.size()*2,cudaMemcpyHostToDevice,stream));
    l.loaded=true;return true;
}
inline const half *acquire(state&s,layer&l,const fs::path&dir,int id,int page,const std::set<int>&protected_pages,
    cudaStream_t stream){
    const auto key=std::make_pair(id,page);
    auto hit=s.pool.find(key);
    if(hit!=s.pool.end()){hit->second.used=++s.clock;++s.hits;return hit->second.ptr;}
    const size_t bytes=size_t(page_size)*(l.kw+l.vw)*2;
    require(bytes>0&&bytes<=1024*1024&&bytes<=pool_limit,"CUDA page pool size");
    // Evict only pages not required by this attention launch. Reuse a
    // same-sized allocation directly, otherwise release its capacity.
    half *ptr=nullptr;
    while(s.allocated+bytes>pool_limit){
        auto victim=s.pool.end();
        for(auto it=s.pool.begin();it!=s.pool.end();++it){
            if(it->first.first==id&&protected_pages.count(it->first.second))continue;
            if(victim==s.pool.end()||it->second.used<victim->second.used)victim=it;
        }
        require(victim!=s.pool.end(),"CUDA selected-page set exceeds bounded pool");
        auto e=victim->second;s.pool.erase(victim);++s.evictions;
        if(e.bytes==bytes&&!ptr){ptr=e.ptr;break;}
        CUDA_CHECK(cudaFree(e.ptr));s.allocated-=e.bytes;
    }
    const auto path=page_path(dir,id,page);
    if(l.predictions.erase(page)&&fs::exists(path))++s.prediction_hits;
    auto raw=wait_page(path,bytes);
    if(!ptr){CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&ptr),bytes));s.allocated+=bytes;}
    // Blocking copy of this small page protects the host buffer lifetime.
    CUDA_CHECK(cudaMemcpy(ptr,raw.data(),bytes,cudaMemcpyHostToDevice));
    s.pool.emplace(key,page_entry{ptr,bytes,++s.clock});++s.uploads;
    return ptr;
}

struct tensor_view{
    const char *data;
    size_t b0,b1,b2;
    int type;
};
inline tensor_view view(const ggml_tensor*t){return {static_cast<const char *>(t->data),t->nb[0],t->nb[1],t->nb[2],int(t->type)};}
static __device__ float scalar(tensor_view t,int i,int j,int h){
    const char *p=t.data+size_t(i)*t.b0+size_t(j)*t.b1+size_t(h)*t.b2;
    return t.type==GGML_TYPE_F32?*reinterpret_cast<const float *>(p):__half2float(*reinterpret_cast<const half *>(p));
}
static __global__ void score_pages(tensor_view q,tensor_view mask,const half *summary,const int *cells,
    int kw,int d,int group,int pages,int query,int n,float *scores){
    const int page=blockIdx.x,head=blockIdx.y,tid=threadIdx.x,kvh=head/group;
    __shared__ float sum[threads];__shared__ int visible;
    if(tid==0){
        visible=0;
        for(int j=0;j<page_size;++j){
            const int cell=cells[page*page_size+j];
            if(cell<n&&isfinite(scalar(mask,cell,query,0)))visible=1;
        }
    }
    __syncthreads();
    float value=0;
    if(visible){
        const half *lo=summary+size_t(page)*2*kw+kvh*d;
        const half *hi=lo+kw;
        for(int i=tid;i<d;i+=blockDim.x){
            float x=scalar(q,i,query,head);
            value+=fmaxf(x*__half2float(lo[i]),x*__half2float(hi[i]));
        }
    }
    sum[tid]=value;__syncthreads();
    for(int stride=threads/2;stride;stride/=2){if(tid<stride)sum[tid]+=sum[tid+stride];__syncthreads();}
    if(tid==0)scores[head*pages+page]=visible?sum[0]:-INFINITY;
}
static __global__ void dot_candidates(tensor_view q,tensor_view k,tensor_view mask,
    const half *const *pool,const int *lookup,const int *candidates,int stride,
    int kw,int d,int group,int query,float scale,float *logits){
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int head=blockIdx.y,kvh=head/group,index=blockIdx.x*(blockDim.x/32)+warp;
    if(index>=stride)return;
    const int cell=candidates[head*stride+index];
    const float bias=cell<0?-INFINITY:scalar(mask,cell,query,0);
    if(!isfinite(bias)){if(lane==0)logits[head*stride+index]=-INFINITY;return;}
    int address=lookup?lookup[cell]:-1;
    float sum=0;
    for(int i=lane;i<d;i+=32){
        float key;
        if(address>=0){
            const half *p=pool[address/page_size];
            key=__half2float(p[size_t(address%page_size)*kw+kvh*d+i]);
        }else key=scalar(k,i,cell,kvh);
        sum+=scalar(q,i,query,head)*key;
    }
    for(int offset=16;offset;offset/=2)sum+=__shfl_down_sync(0xffffffff,sum,offset);
    if(lane==0)logits[head*stride+index]=sum*scale+bias;
}
static __global__ void reduce_values(tensor_view v,const half *const *pool,const int *lookup,
    const int *candidates,int stride,int kw,int vw,int dv,int group,int query,
    int heads,float *logits,float *out){
    const int head=blockIdx.x,kvh=head/group,tid=threadIdx.x;
    __shared__ float work[threads];
    float *row=logits+head*stride;
    float maximum=-INFINITY;
    for(int i=tid;i<stride;i+=threads)maximum=fmaxf(maximum,row[i]);
    work[tid]=maximum;__syncthreads();
    for(int i=threads/2;i;i/=2){if(tid<i)work[tid]=fmaxf(work[tid],work[tid+i]);__syncthreads();}
    maximum=work[0];__syncthreads();
    float z=0;
    for(int i=tid;i<stride;i+=threads){
        const float a=isfinite(maximum)&&isfinite(row[i])?expf(row[i]-maximum):0;
        row[i]=a;z+=a;
    }
    work[tid]=z;__syncthreads();
    for(int i=threads/2;i;i/=2){if(tid<i)work[tid]+=work[tid+i];__syncthreads();}
    z=work[0];
    for(int dim=tid;dim<dv;dim+=threads){
        float sum=0;
        for(int i=0;i<stride;++i){
            float w=row[i];if(w==0)continue;
            const int cell=candidates[head*stride+i],address=lookup?lookup[cell]:-1;
            float value;
            if(address>=0){
                const half *p=pool[address/page_size]+size_t(page_size)*kw;
                value=__half2float(p[size_t(address%page_size)*vw+kvh*dv+dim]);
            }else value=scalar(v,dim,cell,kvh);
            sum+=w*value;
        }
        out[(size_t(query)*heads+head)*dv+dim]=z>0?sum/z:0;
    }
}
inline int budget(){
    const char *s=std::getenv("ROOTS_QUEST_PAGES");if(!s)return 0;
    long n=std::strtol(s,nullptr,10);return n>=2&&n<=256?int(n):0;
}
inline bool supports(const ggml_tensor *op){
    if(!is_op(op))return false;
    auto *q=op->src[0],*k=op->src[1],*v=op->src[2],*m=op->src[3];
    return q&&k&&v&&m&&op->type==GGML_TYPE_F32&&
        (q->type==GGML_TYPE_F32||q->type==GGML_TYPE_F16)&&
        k->type==GGML_TYPE_F16&&v->type==GGML_TYPE_F16&&m->type==GGML_TYPE_F16&&
        q->ne[3]==1&&k->ne[3]==1&&v->ne[3]==1&&m->ne[3]==1&&m->ne[2]==1&&
        q->ne[0]==k->ne[0]&&k->ne[1]==v->ne[1]&&k->ne[2]==v->ne[2]&&
        k->ne[2]>0&&q->ne[2]%k->ne[2]==0&&q->ne[2]<=max_heads&&
        k->ne[1]<=max_cells&&m->ne[0]==k->ne[1]&&m->ne[1]>=q->ne[1]&&
        q->ne[0]<=1024&&v->ne[0]<=1024&&op->ne[0]==v->ne[0]&&
        op->ne[1]==q->ne[2]&&op->ne[2]==q->ne[1];
}
inline void run(ggml_backend_cuda_context&ctx,ggml_tensor *dst){
    try{
        require(supports(dst),"unsupported GPU attention layout");
        auto &s=runtime();std::lock_guard<std::mutex> lock(s.mutex);
        require(s.device<0||s.device==ctx.device,"GPU paging requires a single CUDA device");
        s.device=ctx.device;
        auto stream=ctx.stream();const int id=layer_id(dst);auto &l=s.layers[id];
        auto dir=directory();const bool imported=load_layer(l,dir,id,stream);
        auto *q=dst->src[0],*k=dst->src[1],*v=dst->src[2],*mask=dst->src[3];
        int d=int(q->ne[0]),dv=int(v->ne[0]),n=int(k->ne[1]),heads=int(q->ne[2]);
        int kv_heads=int(k->ne[2]),group=heads/kv_heads,kw=d*kv_heads,vw=dv*kv_heads;
        require(!imported||(l.kw==kw&&l.vw==vw&&n<=l.capacity),"CUDA cache dimensions changed");
        int pages=imported?l.pages:0;
        // The scale comes from the graph's pinned native attention call.
        ggml_custom_op_params params;std::memcpy(&params,dst->op_params,sizeof(params));
        uint32_t bits=uint32_t(reinterpret_cast<uintptr_t>(params.userdata));
        float scale;std::memcpy(&scale,&bits,4);require(std::isfinite(scale)&&scale>0,"invalid CUDA attention scale");
        for(int query=0;query<q->ne[1];++query){
            std::vector<float> scores(size_t(heads)*pages);
            if(pages){
                s.scores.reserve(scores.size());
                score_pages<<<dim3(pages,heads),threads,0,stream>>>(view(q),view(mask),l.summary_d.ptr,
                    l.cells_d.ptr,kw,d,group,pages,query,n,s.scores.ptr);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpyAsync(scores.data(),s.scores.ptr,scores.size()*4,cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            std::set<int> needed;std::vector<std::vector<int>> chosen(heads);
            int eligible_total=0,selected_total=0;
            for(int head=0;head<heads;++head){
                std::vector<int> visible;
                for(int p=0;p<pages;++p)if(std::isfinite(scores[head*pages+p]))visible.push_back(p);
                eligible_total+=int(visible.size());
                auto &selection=chosen[head];int cap=budget();
                // Keep first visible imported page. The newest page and
                // all generated tokens live in the native local cache.
                if(cap&&visible.size()>size_t(cap-1)){
                    selection.push_back(visible.front());visible.erase(visible.begin());
                    std::stable_sort(visible.begin(),visible.end(),[&](int a,int b){
                        return scores[head*pages+a]>scores[head*pages+b];});
                    selection.insert(selection.end(),visible.begin(),visible.begin()+cap-2);
                }else selection=std::move(visible);
                selected_total+=int(selection.size());
                needed.insert(selection.begin(),selection.end());
            }
            if(eligible_total>selected_total){
                ++s.pruning;
                if(s.pruning==1||s.pruning%128==0){
                    std::fprintf(stderr,"roots-quest-v1 active pages=%d/%d event=%llu\n",
                        selected_total,eligible_total,static_cast<unsigned long long>(s.pruning));
                    std::fflush(stderr);
                }
            }
            // Fault all selected pages first so the broker can service them
            // while the CUDA pool prepares other resident pages.
            for(int p:needed)if(!s.pool.count({id,p}))request(page_path(dir,id,p),false);
            std::vector<const half *> ptrs(pages,nullptr);
            for(int p:needed)ptrs[p]=acquire(s,l,dir,id,p,needed,stream);
            std::vector<std::vector<int>> indices(heads);
            int stride=1;
            for(int head=0;head<heads;++head){
                std::vector<bool> use(pages,false);
                for(int p:chosen[head])use[p]=true;
                for(int cell=0;cell<n;++cell){
                    int address=imported?l.lookup[cell]:-1;
                    if(address<0||use[address/page_size])indices[head].push_back(cell);
                }
                stride=std::max(stride,int(indices[head].size()));
            }
            std::vector<int> flat(size_t(heads)*stride,-1);
            for(int h=0;h<heads;++h)std::copy(indices[h].begin(),indices[h].end(),flat.begin()+size_t(h)*stride);
            s.candidates.upload(flat,stream);s.pointers.upload(ptrs,stream);s.logits.reserve(flat.size());
            const int *lookup=imported?l.lookup_d.ptr:nullptr;
            dot_candidates<<<dim3((stride+3)/4,heads),threads,0,stream>>>(view(q),view(k),view(mask),
                s.pointers.ptr,lookup,s.candidates.ptr,stride,kw,d,group,query,scale,s.logits.ptr);
            CUDA_CHECK(cudaGetLastError());
            reduce_values<<<heads,threads,0,stream>>>(view(v),s.pointers.ptr,lookup,s.candidates.ptr,
                stride,kw,vw,dv,group,query,heads,s.logits.ptr,static_cast<float *>(dst->data));
            CUDA_CHECK(cudaGetLastError());
            // Bound scratch lifetime and make cross-layer LRU eviction safe.
            CUDA_CHECK(cudaStreamSynchronize(stream));
            // Conservative predictor: score persistence and recent attention
            // frequency, one speculative page per eight visits, capped per
            // layer. Never changes current attention or blocks on prediction.
            if(pages&&budget()){
                ++l.step;
                for(int p=0;p<pages;++p)l.recent[p]=0.85f*l.recent[p]+(needed.count(p)?1.0f:0.0f);
                // Honey feedback: throttle low-value guesses and permit a
                // shorter cadence when at least half arrive before demand.
                int interval=s.predictions<8?8:(s.prediction_hits*4<s.predictions?32:(s.prediction_hits*2>=s.predictions?4:8));
                if(l.step>=4&&l.step%interval==0&&l.predictions.size()<2){
                    int best=-1;float best_score=-INFINITY;
                    for(int p=0;p<pages;++p){
                        if(needed.count(p)||l.predictions.count(p)||fs::exists(page_path(dir,id,p)))continue;
                        float rank=0;
                        for(int h=0;h<heads;++h){
                            auto x=scores[h*pages+p];if(std::isfinite(x))rank+=x/heads;
                        }
                        rank+=l.recent[p];
                        if(rank>best_score){best=p;best_score=rank;}
                    }
                    if(best>=0){request(page_path(dir,id,best),true);l.predictions.insert(best);++s.predictions;}
                }
            }
            ++s.launches;
            if(s.uploads&&(!s.reported||s.launches%128==0)){
                s.reported=true;
                std::fprintf(stderr,"roots-kv-cuda-v1 uploads=%llu hits=%llu evictions=%llu pool=%zu predictions=%llu prediction_hits=%llu\n",
                    (unsigned long long)s.uploads,(unsigned long long)s.hits,(unsigned long long)s.evictions,
                    s.allocated,(unsigned long long)s.predictions,(unsigned long long)s.prediction_hits);
                std::fflush(stderr);
            }
        }
    }catch(const std::exception&e){
        std::fprintf(stderr,"roots-kv-cuda failure: %s\n",e.what());std::abort();
    }
}
}

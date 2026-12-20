#include "record.h"
#include "publication.h"
#include <cuda_runtime.h>
#include <cstring>
namespace fabric {
static PublicationShard* publication=nullptr;
static Event* event_ring=nullptr;
bool gpu_bus_init() {
    if(event_ring) return true;
    if(cudaMalloc(&event_ring,sizeof(Event)*event_capacity)!=cudaSuccess) return false;
    if(cudaMemset(event_ring,0,sizeof(Event)*event_capacity)!=cudaSuccess ||
       cudaDeviceSynchronize()!=cudaSuccess) {
        cudaFree(event_ring); event_ring=nullptr; return false;
    }
    return true;
}
bool gpu_bus_read(std::uint64_t first,unsigned n,Event* output) {
    if(!event_ring || !first || n>event_capacity) return false;
    if(!n) return true;
    unsigned index=unsigned((first-1)%event_capacity);
    unsigned a=n<event_capacity-index?n:event_capacity-index;
    // All scoring events have completed. Return worker and renderer do not access this ring.
    if(cudaMemcpy(output,event_ring+index,a*sizeof(Event),cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
    return a==n || cudaMemcpy(output+a,event_ring,(n-a)*sizeof(Event),cudaMemcpyDeviceToHost)==cudaSuccess;
}
void gpu_bus_release() {
    if(event_ring) {cudaFree(event_ring); event_ring=nullptr;}
}
bool gpu_publication_init() {
    if(publication) return true;
    if(cudaMalloc(&publication,sizeof(PublicationShard)*publication_shards)!=cudaSuccess) return false;
    if(cudaMemset(publication,0,sizeof(PublicationShard)*publication_shards)!=cudaSuccess ||
       cudaDeviceSynchronize()!=cudaSuccess) {
        cudaFree(publication); publication=nullptr; return false;
    }
    return true;
}
bool gpu_publication_read(PublicationTotals& totals) {
    if(!publication) return false;
    PublicationShard shards[publication_shards]{};
    if(cudaMemcpy(shards,publication,sizeof(shards),cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
    totals=PublicationTotals{};
    for(const auto& shard:shards) {
        totals.resumed+=shard.resumed;
        for(unsigned i=0;i<publication_bins;i++) totals.bins[i]+=shard.bins[i];
    }
    for(unsigned i=0;i<publication_bins;i++) totals.scored+=totals.bins[i];
    totals.matched=totals.scored-totals.bins[0];
    return true;
}
void gpu_publication_release() {
    if(publication) {cudaFree(publication); publication=nullptr;}
}

template<bool fold>
__device__ bool matches(const Record& r,unsigned i,const char* w,unsigned n) {
    if(i+n>r.length) return false;
    for(unsigned j=0;j<n;j++) {
        char c=r.text[i+j];
        if constexpr(fold) if(c>='A'&&c<='Z') c=char(c-'A'+'a');
        if(c!=w[j]) return false;
    }
    return true;
}
template<bool fold>
__global__ void score_kernel(const Record* records,Result* results,unsigned n,PublicationShard* state,Event* ring,Filter filter) {
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned lane=threadIdx.x%32;
    if(warp>=n) return;
    const Record& r=records[warp]; unsigned score=0;
    for(unsigned i=lane;i<r.length;i+=32) {
        if(!filter.count)
            score+=matches<fold>(r,i,"gpu",3)+matches<fold>(r,i,"cuda",4)+
                   matches<fold>(r,i,"vulkan",6)+matches<fold>(r,i,"model",5)+matches<fold>(r,i,"kernel",6);
        else for(unsigned k=0;k<filter.count;k++)
            score+=matches<fold>(r,i,filter.terms[k],filter.lengths[k]);
    }
    for(int d=16;d;d/=2) score+=__shfl_down_sync(0xffffffffu,score,d);
    if(lane==0) {
        results[warp].score=score; results[warp].revision=filter.revision; results[warp].sequence=r.sequence;
        if(state) atomicAdd(&state[r.sequence%publication_shards].bins[score<publication_bins?score:publication_bins-1],1ull);
    }
    if(ring) {
        // Sequence ranges of in-flight batches cannot overlap modulo capacity:
        // at most max_slots*batch_size records are outstanding.
        Event& event=ring[(r.sequence-1)%event_capacity];
        if(lane==0) {
            event.record.sequence=r.sequence; event.record.length=r.length;
            event.result.score=score; event.result.revision=filter.revision;
            event.result.sequence=r.sequence;
        }
        for(unsigned j=lane;j<capacity;j+=32) event.record.text[j]=r.text[j];
    }
}
__global__ void resume_kernel(const Continuation* in,Completion* out,unsigned n,PublicationShard* state) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        out[i].sequence=in[i].sequence; out[i].value=resume_value(in[i]);
        if(state) atomicAdd(&state[in[i].sequence%publication_shards].resumed,1ull);
    }
}
template<class In,class Out> struct Buffers {
    In *host_in=nullptr,*device_in=nullptr;
    Out *host_out=nullptr,*device_out=nullptr;
    cudaStream_t stream=nullptr;
    cudaEvent_t event=nullptr;
    bool initialized=false;
    bool pending=false;
    unsigned count=0;
    Buffers() {
        initialized=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess &&
            cudaEventCreateWithFlags(&event,cudaEventDisableTiming|cudaEventBlockingSync)==cudaSuccess &&
            cudaMallocHost(&host_in,sizeof(In)*batch_size)==cudaSuccess &&
            cudaMallocHost(&host_out,sizeof(Out)*batch_size)==cudaSuccess &&
            cudaMalloc(&device_in,sizeof(In)*batch_size)==cudaSuccess &&
            cudaMalloc(&device_out,sizeof(Out)*batch_size)==cudaSuccess;
    }
    ~Buffers() {
        if(stream) cudaStreamSynchronize(stream);
        if(device_in) cudaFree(device_in);
        if(device_out) cudaFree(device_out);
        if(host_in) cudaFreeHost(host_in);
        if(host_out) cudaFreeHost(host_out);
        if(event) cudaEventDestroy(event);
        if(stream) cudaStreamDestroy(stream);
    }
    bool fail() {
        if(stream) cudaStreamSynchronize(stream);
        pending=false; initialized=false; return false;
    }
    bool upload(const In* input,unsigned n) {
        if(!initialized || pending || n>batch_size || !n) return false;
        std::memcpy(host_in,input,n*sizeof(In));
        if(cudaMemcpyAsync(device_in,host_in,n*sizeof(In),cudaMemcpyHostToDevice,stream)!=cudaSuccess) return fail();
        count=n; return true;
    }
    bool publish() {
        if(cudaGetLastError()!=cudaSuccess ||
           cudaMemcpyAsync(host_out,device_out,count*sizeof(Out),cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
           cudaEventRecord(event,stream)!=cudaSuccess) return fail();
        pending=true; return true;
    }
    bool collect(Out* output,unsigned n) {
        if(!pending || n!=count) return false;
        if(cudaEventSynchronize(event)!=cudaSuccess) return fail();
        std::memcpy(output,host_out,n*sizeof(Out)); pending=false; return true;
    }
};
static Buffers<Record,Result>* score_slot(unsigned slot) {
    // One submitting/collecting host worker owns these slots.
    static Buffers<Record,Result> slots[max_slots];
    return slot<max_slots ? &slots[slot] : nullptr;
}
bool gpu_submit(unsigned slot,const Record* input,unsigned n,const Filter& filter,bool preserve_case) {
    auto* b=score_slot(slot);
    if(!b || !b->upload(input,n)) return false;
    if(preserve_case)
        score_kernel<true><<<(n+3)/4,128,0,b->stream>>>(b->device_in,b->device_out,n,publication,event_ring,filter);
    else
        score_kernel<false><<<(n+3)/4,128,0,b->stream>>>(b->device_in,b->device_out,n,publication,event_ring,filter);
    return b->publish();
}
bool gpu_collect(unsigned slot,Result* output,unsigned n) {
    auto* b=score_slot(slot);
    return b && b->collect(output,n);
}
bool gpu_resume(const Continuation* input,Completion* output,unsigned n) {
    // Independent CPU-return worker, with its own stream and staging buffers.
    static Buffers<Continuation,Completion> b;
    if(!b.upload(input,n)) return false;
    resume_kernel<<<(n+127)/128,128,0,b.stream>>>(b.device_in,b.device_out,n,publication);
    return b.publish() && b.collect(output,n);
}
#ifdef FABRIC_SURFACE
// A per-frame, eventually consistent snapshot. Every concurrent counter access is atomic.
__global__ void snapshot_kernel(PublicationShard* state,PublicationTotals* out) {
    if(threadIdx.x || blockIdx.x) return;
    unsigned long long bins[publication_bins]={};
    unsigned long long resumed=0,scored=0;
    for(unsigned s=0;s<publication_shards;s++) {
        resumed+=atomicAdd(&state[s].resumed,0ull);
        for(unsigned i=0;i<publication_bins;i++)
            bins[i]+=atomicAdd(&state[s].bins[i],0ull);
    }
    for(unsigned i=0;i<publication_bins;i++) {out->bins[i]=bins[i]; scored+=bins[i];}
    out->scored=scored; out->matched=scored-bins[0]; out->resumed=resumed;
}
__device__ bool digit_pixel(unsigned digit,unsigned x,unsigned y) {
    const unsigned masks[10]={0x3f,0x06,0x5b,0x4f,0x66,0x6d,0x7d,0x07,0x7f,0x6f};
    unsigned m=masks[digit];
    return ((m&1)&&y<2&&x>=2&&x<10) ||
           ((m&2)&&x>=10&&y>=2&&y<10) ||
           ((m&4)&&x>=10&&y>=12&&y<20) ||
           ((m&8)&&y>=20&&x>=2&&x<10) ||
           ((m&16)&&x<2&&y>=12&&y<20) ||
           ((m&32)&&x<2&&y>=2&&y<10) ||
           ((m&64)&&y>=10&&y<12&&x>=2&&x<10);
}
__global__ void draw_kernel(cudaSurfaceObject_t surface,const PublicationTotals* s,unsigned width,unsigned height) {
    unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=width||y>=height) return;
    uchar4 c=make_uchar4(15,22,34,255);
    // Fixed 1024x512 canvas: three count/ratio rows and eight score buckets.
    if(y>=28&&y<238) {
        unsigned row=(y-28)/70, local=(y-28)%70;
        unsigned long long value=row==0?s->scored:row==1?s->matched:s->resumed;
        uchar4 color=row==0?make_uchar4(91,169,255,255):row==1?make_uchar4(53,224,175,255):make_uchar4(244,173,73,255);
        if(x>=32&&x<992&&local>=32&&local<52) {
            c=make_uchar4(35,48,66,255);
            double ratio=s->scored?double(value)/double(s->scored):0;
            if(double(x-32)<960.0*ratio) c=color;
        }
        if(x>=32&&x<32+20*15&&local<22) {
            unsigned k=(x-32)/15, dx=(x-32)%15;
            unsigned long long tmp=value;
            unsigned digits=1; while(tmp>=10) {tmp/=10; ++digits;}
            if(k<digits && dx<12) {
                tmp=value; for(unsigned j=k+1;j<digits;j++) tmp/=10;
                if(digit_pixel(unsigned(tmp%10),dx,local)) c=color;
            }
        }
    }
    if(y>=275&&y<480&&x>=32&&x<992) {
        unsigned bin=(x-32)/120, dx=(x-32)%120;
        unsigned long long peak=1;
        for(unsigned i=0;i<publication_bins;i++) if(s->bins[i]>peak) peak=s->bins[i];
        double bar=195.0*double(s->bins[bin])/double(peak);
        if(dx>=8&&dx<112) {
            c=make_uchar4(28,39,55,255);
            if(double(479-y)<bar) c=bin?make_uchar4(53,224,175,255):make_uchar4(91,169,255,255);
        }
    }
    surf2Dwrite(c,surface,x*sizeof(uchar4),y);
}
bool gpu_draw_publication(cudaSurfaceObject_t surface,PublicationTotals* scratch,cudaStream_t stream,unsigned width,unsigned height) {
    if(!publication) return false;
    snapshot_kernel<<<1,1,0,stream>>>(publication,scratch);
    if(cudaGetLastError()!=cudaSuccess) return false;
    dim3 block(16,16),grid((width+15)/16,(height+15)/16);
    draw_kernel<<<grid,block,0,stream>>>(surface,scratch,width,height);
    return cudaGetLastError()==cudaSuccess;
}
#endif
}

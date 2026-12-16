// Experimental fixed-model Vulkan memo. Hash selects a slot, exact input
// equality proves a hit. All lookup and compute stay in the native graph.
#include "roots-rax-memo-sha256.h"
#include <chrono>
#include <filesystem>
#include <fstream>
static constexpr size_t roots_vk_memo_slots=8,roots_vk_memo_max_records=8;
static std::string roots_vk_memo_digest(const void* p,size_t n){
    roots::mobile::Sha256 sha;sha.add(p,n);return sha.finish();
}
static std::string roots_vk_memo_key(ggml_backend_vk_context* ctx,vk_subbuffer wb,size_t extent,uint32_t rows,uint32_t cols){
    // Cold-path content identity. Never trust a tensor pointer or filename
    // across processes. Only selected small resident weights are read.
    std::vector<uint8_t> bytes(extent);
    ggml_vk_buffer_read(wb.buffer,wb.offset,bytes.data(),bytes.size());
    roots::mobile::Sha256 sha;
    const char abi[]="RAX-VK-MEMO-1-b11960";
    sha.add(abi,sizeof abi);
    const uint32_t spec[]={rows,cols,14u,32u,8u,ctx->device->properties.vendorID,
        ctx->device->properties.deviceID,ctx->device->properties.driverVersion};
    sha.add(spec,sizeof spec);
    sha.add(ctx->device->properties.pipelineCacheUUID.data(),VK_UUID_SIZE);
    sha.add(roots_rax_memo_projection_data,roots_rax_memo_projection_len);
    sha.add(roots_rax_memo_check_data,roots_rax_memo_check_len);
    sha.add(bytes.data(),bytes.size());return sha.finish();
}
static bool roots_vk_memo_restore(const std::filesystem::path& path,std::vector<uint32_t>& words){
    const auto n=words.size()*sizeof(uint32_t);
    std::error_code ec;
    if(std::filesystem::file_size(path,ec)!=n+64||ec)return false;
    std::ifstream in(path,std::ios::binary);
    if(!in)return false;
    std::string expected(64,'\0');
    std::vector<uint32_t> candidate(words.size());
    in.read(expected.data(),64);in.read(reinterpret_cast<char*>(candidate.data()),std::streamsize(n));
    if(!in||roots_vk_memo_digest(candidate.data(),n)!=expected)return false;
    std::fill(candidate.begin(),candidate.begin()+4,0u);
    words.swap(candidate);return true;
}
static void roots_vk_memo_save(const std::filesystem::path& path,std::vector<uint32_t>& words){
    std::fill(words.begin(),words.begin()+4,0u);
    const auto n=words.size()*sizeof(uint32_t);
    const auto digest=roots_vk_memo_digest(words.data(),n);
    std::filesystem::create_directories(path.parent_path());
    auto tmp=path;tmp+=".tmp";
    std::ofstream out(tmp,std::ios::binary|std::ios::trunc);
    out.write(digest.data(),64);out.write(reinterpret_cast<const char*>(words.data()),std::streamsize(n));
    out.close();if(!out)throw std::runtime_error("memo write");
    // Single-writer diagnostic directory. Partial files fail extent/hash.
    std::error_code ec;std::filesystem::remove(path,ec);std::filesystem::rename(tmp,path);
}
static bool roots_vk_live_memo(ggml_backend_vk_context* ctx,vk_context& sub,ggml_tensor* dst,uint32_t rows,uint32_t cols){
    static const int mode=roots_vk_math_mode("ROOTS_VK_RAX_MEMO");
    if(!mode||!ctx->device->roots_rax_memo_check||!ctx->device->roots_rax_memo_projection)return false;
    auto wb=ggml_vk_tensor_subbuffer(ctx,dst->src[0],false);
    auto xb=ggml_vk_tensor_subbuffer(ctx,dst->src[1],false);
    auto yb=ggml_vk_tensor_subbuffer(ctx,dst,false);
    const size_t words=4+roots_vk_memo_slots*(size_t(1)+rows+cols);
    const size_t bytes=words*sizeof(uint32_t),extent=ggml_nbytes(dst->src[0]);
    if(bytes>1024*1024||extent>16*1024*1024)return false;
    auto& records=ctx->roots_rax_memo_records;
    auto it=std::find_if(records.begin(),records.end(),[&](const auto& a){
        return a.owner.lock()==wb.buffer&&a.offset==wb.offset&&a.rows==rows&&a.cols==cols;
    });
    if(it==records.end()){
        if(records.size()>=roots_vk_memo_max_records)return false;
        const auto start=std::chrono::steady_clock::now();
        try{
            std::string path;
            std::vector<uint32_t> init(words,0);
            bool restored=false;
            if(const char* dir=std::getenv("ROOTS_VK_RAX_MEMO_DIR");dir&&*dir){
                const auto key=roots_vk_memo_key(ctx,wb,extent,rows,cols);
                path=(std::filesystem::path(dir)/(key+".raxvk")).string();
                restored=roots_vk_memo_restore(path,init);
            }
            auto data=ggml_vk_create_buffer_device(ctx->device,bytes);
            if(!data)return false;
            ggml_vk_buffer_write(data,0,init.data(),bytes);
            records.push_back({wb.buffer,wb.offset,rows,cols,std::move(data),path});
            it=std::prev(records.end());
            ctx->roots_rax_memo_restored+=restored;
            GGML_LOG_INFO("rax_vk_memo_prepare rows=%u cols=%u bytes=%llu restored=%d ms=%.3f\n",
                rows,cols,(unsigned long long)bytes,int(restored),
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        }catch(const std::exception& e){
            GGML_LOG_WARN("rax_vk_memo_prepare fallback=%s\n",e.what());return false;
        }
    }
    ggml_vk_sync_buffers(ctx,sub);
    auto& check=ctx->device->roots_rax_memo_check;
    auto& projection=ctx->device->roots_rax_memo_projection;
    vk_subbuffer memo{it->data,0,bytes};
    struct Check{uint32_t cols,rows;};
    ggml_pipeline_request_descriptor_sets(ctx,check,1);
    ggml_vk_dispatch_pipeline(ctx,sub,check,{xb,memo},Check{cols,rows},{1,1,1});
    ggml_vk_sync_buffers(ctx,sub);
    struct Push{uint32_t type,rows,cols,row0,wb,xb,yb,tokens;};
    ggml_pipeline_request_descriptor_sets(ctx,projection,1);
    ggml_vk_dispatch_pipeline(ctx,sub,projection,{wb,xb,yb,memo},
        Push{14u,rows,cols,0,0,0,0,1},{rows,1,1});
    ++ctx->roots_rax_projection_nodes;
    return true;
}
static void roots_vk_memo_retire(ggml_backend_vk_context* ctx){
    // Only at the already-synchronized backend retirement boundary.
    uint64_t lookups=0,hits=0,bytes=0,saved=0;
    for(auto& r:ctx->roots_rax_memo_records){
        try{
            const auto count=4+roots_vk_memo_slots*(size_t(1)+r.rows+r.cols);
            std::vector<uint32_t> words(count);
            ggml_vk_buffer_read(r.data,0,words.data(),count*sizeof(uint32_t));
            lookups+=words[2];hits+=words[3];bytes+=count*sizeof(uint32_t);
            if(!r.path.empty()&&words[2]){roots_vk_memo_save(r.path,words);++saved;}
        }catch(const std::exception& e){GGML_LOG_WARN("rax_vk_memo_retire fallback=%s\n",e.what());}
        ggml_vk_destroy_buffer(r.data);
    }
    if(!ctx->roots_rax_memo_records.empty())GGML_LOG_INFO(
        "rax_vk_memo records=%llu bytes=%llu lookups=%llu hits=%llu restored=%llu saved=%llu\n",
        (unsigned long long)ctx->roots_rax_memo_records.size(),(unsigned long long)bytes,
        (unsigned long long)lookups,(unsigned long long)hits,
        (unsigned long long)ctx->roots_rax_memo_restored,(unsigned long long)saved);
    ctx->roots_rax_memo_records.clear();
}

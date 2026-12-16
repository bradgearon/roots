#include "rootsmap-reader.h"
#include <iostream>
using namespace roots::memory;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
int main(int argc,char** argv){
    if(argc!=2)return 1;
    auto dir=std::filesystem::absolute(argv[1]);
    try{
        std::filesystem::create_directories(dir);
        std::vector<unsigned char> input(3*4096+19);
        for(size_t i=0;i<input.size();++i)input[i]=static_cast<unsigned char>((i*13+i/4096)%251);
        auto m=striped::plan(input.size(),4096,{{dir,1},{dir,2}});
        m.files={dir/"lane0.bin",dir/"lane1.bin"};
        for(size_t lane=0;lane<m.files.size();++lane){
            std::ofstream out(m.files[lane],std::ios::binary|std::ios::trunc);
            for(const auto& r:m.regions)if(r.lane==lane)
                out.write(reinterpret_cast<const char*>(input.data()+r.logical),static_cast<std::streamsize>(r.length));
            out.close();CHECK(bool(out));
        }
        auto manifest=dir/"test.rootsmap";striped::write_map(manifest,m);
        {
            rootsmap_reader r(manifest);
            CHECK(r.size()==input.size());
            std::vector<unsigned char> actual(input.size());
            r.read_at(0,actual.data(),actual.size());CHECK(actual==input);
            r.read_at(4093,actual.data(),4101);CHECK(std::equal(actual.begin(),actual.begin()+4101,input.begin()+4093));
            r.read_at(input.size()-19,actual.data(),19);CHECK(std::equal(actual.begin(),actual.begin()+19,input.end()-19));
            r.read_at(input.size(),nullptr,0);
            CHECK(r.read_bytes()==input.size()+4101+19);
            bool rejected=false;try{r.read_at(input.size()-1,actual.data(),2);}catch(const std::out_of_range&){rejected=true;}
            CHECK(rejected);
        }
        {
            rootsmap_reader r(manifest,true);
            std::vector<unsigned char> actual(input.size());
            r.read_at(0,actual.data(),actual.size());CHECK(actual==input);
            r.read_at(4093,actual.data(),4101);CHECK(std::equal(actual.begin(),actual.begin()+4101,input.begin()+4093));
            CHECK(r.read_bytes()==input.size()+4101);CHECK(r.parallel_reads()>0);
        }
        for(bool persistent:{false,true}){
            rootsmap_reader r(manifest,true,persistent);
            rootsmap_pipeline pipe(4096,persistent);
            std::vector<unsigned char> actual(input.size());
            pipe.read(r,0,input.size(),[&](bytes at,const void* src,size_t n){
                std::memcpy(actual.data()+host_size(at),src,n);
            });
            CHECK(actual==input);
            CHECK(pipe.completed_bytes()==input.size());
            CHECK(pipe.read_ahead_bytes()==input.size()-4096);
            CHECK(pipe.staging_bytes()==8192);
            CHECK(pipe.worker_jobs()==(persistent?3:0));
            CHECK(r.worker_count()==(persistent?2:0));
            // Exercise unaligned cross-stripe ranges and reuse.
            pipe.read(r,4093,4101,[&](bytes at,const void* src,size_t n){
                std::memcpy(actual.data()+host_size(at),src,n);
            });
            CHECK(std::equal(actual.begin(),actual.begin()+4101,input.begin()+4093));
            bool rejected=false;
            try{pipe.read(r,0,8192,[](bytes,const void*,size_t){throw std::runtime_error("publish failure");});}
            catch(const std::runtime_error&){rejected=true;}
            CHECK(rejected); // pending read must have retired on unwind
            CHECK(r.read_bytes()==input.size()+4101+8192);
            rejected=false;try{pipe.read(r,0,1,[](bytes,const void*,size_t){});}catch(const std::logic_error&){rejected=true;}
            CHECK(rejected);
        }
        {
            rootsmap_reader r(manifest,true,true);
            std::vector<unsigned char> actual(input.size());
            for(int trial=0;trial<8;++trial){r.read_at(0,actual.data(),actual.size());CHECK(actual==input);}
            CHECK(r.worker_count()==2);CHECK(r.worker_jobs()==16);CHECK(r.parallel_reads()==8);
        }
#ifdef _WIN32
        for(size_t depth:{2u,4u,8u}){
            rootsmap_reader r(manifest,true,true,depth,4096);
            striped::scratch actual(input.size()+2);
            actual.data()[0]=37;actual.data()[input.size()+1]=91;
            r.read_at(0,actual.data()+1,input.size());
            CHECK(std::equal(input.begin(),input.end(),actual.data()+1));
            CHECK(actual.data()[0]==37&&actual.data()[input.size()+1]==91);
            r.read_at(0,actual.data(),input.size());
            CHECK(std::equal(input.begin(),input.end(),actual.data()));
            r.read_at(4093,actual.data(),4101);
            CHECK(std::equal(input.begin()+4093,input.begin()+8194,actual.data()));
            CHECK(r.read_bytes()==2*input.size()+4101);
            CHECK(r.queue_requests()>0&&r.worker_jobs()>0&&r.queue_pending()<=depth);
            std::cout<<"rootsmap_queue_fixture validated=yes depth="<<depth<<" requests="<<r.queue_requests()<<" peak_pending="<<r.queue_pending()<<" raw_bytes="<<r.raw_bytes()<<"\n";
        }
#endif
        std::filesystem::resize_file(m.files[0],0);
        bool rejected=false;try{rootsmap_reader r(manifest);}catch(const std::runtime_error&){rejected=true;}
        CHECK(rejected);
        std::filesystem::remove_all(dir);
        std::cout<<"RootsMap exact random access contract passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
}

#include "windows-ingress.h"
#include "arena-provider.h"
#include <iostream>
using namespace roots::memory;
int main(int argc,char** argv){
    if(argc!=2)return 1;
    auto path=std::filesystem::path(argv[1]);
    std::vector<unsigned char> expected(8*1024*1024+137),got(expected.size());
    for(size_t i=0;i<expected.size();++i)expected[i]=static_cast<unsigned char>((i*13+i/4096)%251);
    {std::ofstream file(path,std::ios::binary);file.write(reinterpret_cast<const char*>(expected.data()),expected.size());}
    try {
        fabric f;f.add_device("ram",std::make_shared<ram_provider>(),32*1024*1024);
        auto result=load_windows_file(f,"ram",path);
        f.download(result.location,got.data(),got.size());if(got!=expected||result.unbuffered+result.buffered!=expected.size())throw std::runtime_error("file bytes");
        f.release(result.location);
        std::cout<<"file bytes="<<expected.size()<<" unbuffered="<<result.unbuffered<<" buffered="<<result.buffered<<" requests="<<result.requests<<"\n";
        std::filesystem::remove(path);return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";std::filesystem::remove(path);return 2;}
}

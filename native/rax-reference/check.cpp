#include "rax-reference.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
using namespace roots::rax2;
using Clock=std::chrono::steady_clock;
template<class F> void reject(F f){bool ok=false;try{f();}catch(const std::exception&){ok=true;}need(ok,"expected rejection");}
template<class F> double time_ms(F f,unsigned n){
    auto start=Clock::now();for(unsigned i=0;i<n;++i)f(i);
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count()/n;
}
void word_tests(){
    std::mt19937_64 rng(17);
    for(unsigned bytes:{1u,2u,4u,8u})for(unsigned n:{1u,3u,5u,17u,257u,4097u}){
        std::vector<U> vocab(n);for(U& v:vocab)v=rng()&mask(bytes*8);
        std::vector<U> w(16387);for(U& v:w)v=vocab[rng()%n];
        auto z=encode(w,bytes);auto b=archive(z);auto q=parse(b);
        for(std::size_t i=0;i<w.size();++i)need(q.at(i)==w[i],"exact word parity");
        b.back()^=1;reject([&]{parse(b);});
        b.pop_back();reject([&]{parse(b);});
    }
    std::vector<U> constant(999,~U(0));auto c=encode(constant,8);
    need(c.packed()&&c.bits==0&&c.at(998)==~U(0),"constant zero-width");
    std::vector<U> random(1024);for(U& v:random)v=rng();
    auto raw=encode(random,8,32);need(!raw.packed()&&raw.payload_bytes()==8192,"literal fallback");
    std::vector<U> f;for(unsigned i=0;i<65536;++i)f.push_back(i);
    auto halfbits=encode(f,2);for(unsigned i=0;i<65536;++i)need(halfbits.at(i)==i,"all 16-bit patterns");
    for(std::uint32_t b:{0u,0x80000000u,1u,0x007fffffu,0x00800000u,0x3f800000u,0xbf800000u,0x7f7fffffu}){
        auto p=finite_f32(b);need(std::ldexp(double(p.mantissa),p.exponent)==double(std::bit_cast<float>(b)),"FP32 dyadic");
    }
    for(std::uint32_t b:{0x7f800000u,0xff800000u,0x7fc00001u})reject([&]{finite_f32(b);});
    std::vector<U> specials(12000);U special[]={0,0x80000000u,0x7f800000u,0x7fc00001u,0x7fc00002u,1};
    for(std::size_t i=0;i<specials.size();++i)specials[i]=special[i%6];
    auto z=parse(archive(encode(specials,4)));for(std::size_t i=0;i<specials.size();++i)need(z.at(i)==specials[i],"FP32 special bits");
    auto malformed=encode(specials,4);malformed.data[0]=255;reject([&]{malformed.validate();});
    auto dup=encode(specials,4);dup.dict[1]=dup.dict[0];reject([&]{dup.validate();});
    std::cout<<"word_archive_parity=yes raw_fallback=yes float_bit_patterns=yes corruption_rejected=yes\n";
}
void method_tests(){
    MethodBank b;Id a=b.intern(1ll<<20),c=b.intern((1ll<<20)-1),one=b.intern(1),n=b.intern(20);
    Id sum=b.prepare(Op::add,a,c),sq=b.prepare(Op::mul,a,a),dif=b.prepare(Op::sub,a,c);
    need(b.value(sum)==(1ll<<21)-1&&b.value(sq)==1ll<<40&&dif==one,"method semantics");
    need(b.prepare(Op::shift,one,n)==a&&b.execute(Op::add,c,a)==sum,"canonical method");
    reject([&]{b.execute(Op::mul,c,a);});reject([&]{b.execute(Op::add,999999,one);});
    Id hi=b.intern(std::numeric_limits<I>::max()),lo=b.intern(std::numeric_limits<I>::min()),neg=b.intern(-1);
    reject([&]{b.prepare(Op::add,hi,one);});reject([&]{b.prepare(Op::sub,lo,one);});
    reject([&]{b.prepare(Op::mul,lo,neg);});reject([&]{b.prepare(Op::shift,one,b.intern(63));});
    need(b.value(b.prepare(Op::shift,neg,b.intern(63)))==std::numeric_limits<I>::min(),"signed shift");
    I sum_ids=0;double ms=time_ms([&](unsigned i){sum_ids+=b.execute(Op::add,i%2?a:c,i%2?c:a);},100000);
    need(sum_ids==I(sum)*100000,"method loop");
    Id handle=b.compile_method(Op::mul,a,a);
    need(b.execute_method(handle)==sq,"direct method handle");
    reject([&]{b.execute_method(handle+1);});
    // Use alternating handles to verify that the dispatch stream is not
    // dependent on the represented integer magnitude.
    Id h2=b.compile_method(Op::add,a,c);I check=0;
    double direct_ms=time_ms([&](unsigned i){check+=b.execute_method(i%2?h2:handle);},100000);
    need(check==50000*(I(sq)+I(sum)),"direct dispatch parity");
    // Randomized precompiled dispatch (many values, runtime-dependent handles)
    // avoids interpreting a two-handle, compiler-friendly loop as real latency.
    MethodBank dynamic;
    std::vector<Id> handles,expected_ids;
    for(unsigned i=0;i<4096;++i){
        Id a0=dynamic.intern(I(i)*131071),a1=dynamic.intern(I(i)+17);
        handles.push_back(dynamic.compile_method(Op::add,a0,a1));
        expected_ids.push_back(dynamic.intern(I(i)*131072+17));
    }
    std::mt19937 dispatch_rng(551);std::vector<unsigned> sequence(262144);
    I expected_checksum=0;for(auto& i:sequence){i=dispatch_rng()%unsigned(handles.size());expected_checksum+=expected_ids[i];}
    I actual_checksum=0;
    double dynamic_ms=time_ms([&](unsigned i){actual_checksum+=dynamic.execute_method(handles[sequence[i]]);},unsigned(sequence.size()));
    need(actual_checksum==expected_checksum,"random method dispatch parity");
    std::cout<<"reference_methods=yes cached_methods="<<b.method_count()<<" mean_lookup_ns="<<ms*1e6
      <<" compiled_handle_ns="<<direct_ms*1e6<<" randomized_handle_ns="<<dynamic_ms*1e6<<"\n";
}
std::vector<std::int8_t> fixture(unsigned rows,unsigned cols,unsigned lanes,unsigned d,unsigned seed){
    std::mt19937 rng(seed);std::vector<std::int8_t> dict(d*lanes),w(std::size_t(rows)*cols);
    for(auto& v:dict)v=std::int8_t(int(rng()%256)-128);
    for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;c+=lanes){
        auto k=rng()%d;for(unsigned j=0;j<lanes&&c+j<cols;++j)w[std::size_t(r)*cols+c+j]=dict[k*lanes+j];
    }
    return w;
}
void matrix_test(unsigned rows,unsigned cols,unsigned l,unsigned d,bool bench){
    auto w=fixture(rows,cols,l,d,123);auto m=compile(w,rows,cols,l);
    m.words=parse(archive(m.words));m.validate();
    std::mt19937 rng(44);std::vector<std::int8_t> x(cols);
    for(unsigned trial=0;trial<4;++trial){
        for(auto& v:x)v=std::int8_t(int(rng()%256)-128);
        need(execute(m,x)==dense(w,rows,cols,x),"matrix integer parity");
    }
    if(bench){
        std::vector<I> a,b;
        const double tm=time_ms([&](unsigned i){x[0]=std::int8_t(i);a=execute(m,x);},12);
        const double td=time_ms([&](unsigned i){x[0]=std::int8_t(i);b=dense(w,rows,cols,x);},12);
        need(a==b,"bench parity");
        std::cout<<"matrix rows="<<rows<<" cols="<<cols<<" lanes="<<l<<" dictionary="<<m.words.dict.size()
        <<" index_bits="<<m.words.bits<<" packed_file_bytes="<<archive(m.words).size()
        <<" original_bytes="<<w.size()<<" reference_ms="<<tm<<" scalar_dense_ms="<<td
        <<" ratio="<<td/tm<<" parity=yes\n";
    }
}
void q4_test(std::span<const std::uint8_t> raw,unsigned rows,unsigned blocks){
    std::mt19937 rng(391);std::vector<std::int8_t>x(std::size_t(blocks)*256);
    double err=0;
    for(unsigned t=0;t<4;++t){
        for(auto& v:x)v=std::int8_t(int(rng()%256)-128);
        auto a=q4_execute(raw,rows,blocks,x,true),b=q4_execute(raw,rows,blocks,x,false);
        for(unsigned i=0;i<rows;++i){err=std::max(err,std::abs(a[i]-b[i]));need(std::abs(a[i]-b[i])<=1e-8*(1+std::abs(b[i])),"Q4_K parity");}
    }
    std::vector<double>a,b;
    double tr=time_ms([&](unsigned i){x[0]=std::int8_t(i);a=q4_execute(raw,rows,blocks,x,true);},6);
    double td=time_ms([&](unsigned i){x[0]=std::int8_t(i);b=q4_execute(raw,rows,blocks,x,false);},6);
    for(unsigned i=0;i<rows;++i)need(std::abs(a[i]-b[i])<=1e-8*(1+std::abs(b[i])),"Q4_K timing parity");
    std::cout<<"q4k_reference=yes rows="<<rows<<" blocks_per_row="<<blocks<<" input_bytes="<<raw.size()
    <<" max_abs_error="<<err<<" reference_ms="<<tr<<" scalar_ms="<<td<<"\n";
}
void synthetic_q4(){
    std::mt19937 rng(7);std::vector<std::uint8_t> b(19*5*144);
    for(auto& v:b)v=std::uint8_t(rng());
    for(std::size_t i=0;i<b.size();i+=144){b[i]=0;b[i+1]=0x34;b[i+2]=0;b[i+3]=0x30;}
    // Independent known scale-layout fixture: each of the eight groups
    // has a distinct scale/min and nibble. Expected sum is hand-constructed.
    std::vector<std::uint8_t> z(144);z[1]=0x3c;z[3]=0x3c;
    for(unsigned j=0;j<4;++j){z[4+j]=std::uint8_t((j+1)|0x40);z[8+j]=std::uint8_t((j+5)|0x80);
      z[12+j]=std::uint8_t((j+1)|((j+5)<<4));
      for(unsigned k=0;k<32;++k)z[16+j*32+k]=std::uint8_t((2*j+1)|((2*j+2)<<4));}
    double expected=0;for(unsigned g=0;g<8;++g){
        unsigned j=g%4,s=j+1+(g>=4?16:0),m=j+5+(g>=4?32:0);
        expected+=32.0*(int(s*(g+1))-int(m));}
    std::vector<std::int8_t> ones(256,1);
    need(q4_execute(z,1,1,ones,true)[0]==expected,"Q4_K known layout");
    q4_test(b,19,5);
}
void real_sample(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);need(bool(f),"open sample");
    auto n=f.tellg();need(n>=12&&n<=64*1024*1024,"sample size");f.seekg(0);
    std::vector<std::uint8_t>b(static_cast<std::size_t>(n));f.read(reinterpret_cast<char*>(b.data()),std::streamsize(n));need(bool(f),"sample read");
    need(get_le(b,0,4)==0x314b3451,"sample magic");unsigned rows=unsigned(get_le(b,4,4)),blocks=unsigned(get_le(b,8,4));
    need(rows&&rows<=256&&blocks&&blocks<=16&&U(rows)*blocks*144==b.size()-12,"sample geometry");
    auto raw=std::span<const std::uint8_t>(b).subspan(12);
    q4_test(raw,rows,blocks);
    // Measure exact dictionary packing of actual scale/minimum fields and
    // 8-weight nibble patterns. Preserve every raw bit; choose raw if larger.
    std::vector<U> scale,minimum,patterns;
    for(std::size_t i=0;i<raw.size();i+=144){
        scale.push_back(get_le(raw,i,2));minimum.push_back(get_le(raw,i+2,2));
        for(unsigned j=16;j<144;j+=4)patterns.push_back(get_le(raw,i+j,4));
    }
    auto report=[&](const char* label,const std::vector<U>& v,unsigned width){
        auto z=encode(v,width);auto file=archive(z);auto back=parse(file);
        for(std::size_t i=0;i<v.size();++i)need(back.at(i)==v[i],"actual field bit parity");
        std::cout<<"actual_field="<<label<<" raw_bytes="<<v.size()*width
         <<" archive_bytes="<<file.size()<<" bank_entries="<<z.dict.size()
         <<" packed="<<(z.packed()?"yes":"no")<<" exact=yes\n";
    };
    report("q4k_scale",scale,2);report("q4k_minimum",minimum,2);report("q4k_vec8",patterns,4);
    std::cout<<"actual_gguf_q4k_sample_parity=yes\n";
}
int main(int argc,char**argv){
    try{
        if(argc==3&&std::string(argv[1])=="--q4k-sample"){real_sample(argv[2]);return 0;}
        need(argc==1,"usage: rax-reference-check [--q4k-sample file]");
        word_tests();method_tests();
        matrix_test(17,29,4,5,false);matrix_test(127,509,8,17,false);
        matrix_test(2,29,4,32,false);matrix_test(128,513,4,500,false);
        matrix_test(2048,4096,4,32,true);matrix_test(2048,4096,8,32,true);
        synthetic_q4();std::cout<<"rax_reference_cpu_validated=yes\n";return 0;
    }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}

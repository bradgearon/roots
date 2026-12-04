#include <jni.h>
#include <roots/expression_runtime.h>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

namespace {
bool copy(JNIEnv* env,jbyteArray a,std::size_t max,std::string& out){
    if(!a)return false;
    auto n=env->GetArrayLength(a);
    if(n<=0||static_cast<std::size_t>(n)>max)return false;
    out.resize(static_cast<std::size_t>(n));
    env->GetByteArrayRegion(a,0,n,reinterpret_cast<jbyte*>(out.data()));
    return !env->ExceptionCheck();
}
jbyteArray result(JNIEnv* env,int status,const char* data=nullptr,std::size_t size=0){
    if(size>65538)return nullptr;
    jbyteArray a=env->NewByteArray(static_cast<jsize>(size+1));
    if(!a)return nullptr;
    auto code=static_cast<jbyte>(status);env->SetByteArrayRegion(a,0,1,&code);
    if(size&&!env->ExceptionCheck())env->SetByteArrayRegion(a,1,static_cast<jsize>(size),reinterpret_cast<const jbyte*>(data));
    return env->ExceptionCheck()?nullptr:a;
}
}
extern "C" JNIEXPORT jint JNICALL
Java_com_wds_sixstars_contextoverlay_expression_NativeExpression_nAbi(JNIEnv*,jclass){return 3;}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_wds_sixstars_contextoverlay_expression_NativeExpression_nCompose(JNIEnv* env,jclass,jbyteArray recipe,jbyteArray frame,jbyteArray version){
    try{
        std::string r,f,v;
        if(!copy(env,recipe,32768,r)||!copy(env,frame,4096,f)||!copy(env,version,512,v))
            return env->ExceptionCheck()?nullptr:result(env,1);
        char* output=nullptr;std::size_t size=0;
        int status=rx_run_v1(r.data(),r.size(),f.data(),f.size(),v.data(),v.size(),&output,&size);
        std::unique_ptr<char,decltype(&rx_free_v1)> owned(output,&rx_free_v1);
        if(status!=0)return result(env,status);
        if(!output||!size)return result(env,3);
        return result(env,0,output,size);
    }catch(...){return env->ExceptionCheck()?nullptr:result(env,3);}
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_wds_sixstars_contextoverlay_expression_NativeExpression_nOpenPack(JNIEnv* env,jclass,jbyteArray lexicon,jbyteArray pronunciation){
    try{
        std::string lex,phones;
        if(!copy(env,lexicon,32*1024*1024,lex)||(pronunciation&&!copy(env,pronunciation,8*1024*1024,phones)))
            return 0;
        rx_pack* pack=nullptr;
        if(rx_pack_open_v1(lex.data(),lex.size(),phones.empty()?nullptr:phones.data(),phones.size(),&pack)!=0)
            return 0;
        return static_cast<jlong>(reinterpret_cast<std::intptr_t>(pack));
    }catch(...){return 0;}
}
extern "C" JNIEXPORT void JNICALL
Java_com_wds_sixstars_contextoverlay_expression_NativeExpression_nClosePack(JNIEnv*,jclass,jlong handle){
    rx_pack_close_v1(reinterpret_cast<rx_pack*>(static_cast<std::intptr_t>(handle)));
}
extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_wds_sixstars_contextoverlay_expression_NativeExpression_nComposePack(JNIEnv* env,jclass,jlong handle,
    jbyteArray recipe,jbyteArray frame,jbyteArray version){
    try{
        std::string r,f,v;
        if(!handle||!copy(env,recipe,32768,r)||!copy(env,frame,4096,f)||!copy(env,version,512,v))
            return env->ExceptionCheck()?nullptr:result(env,1);
        char* output=nullptr;std::size_t size=0;
        auto* pack=reinterpret_cast<rx_pack*>(static_cast<std::intptr_t>(handle));
        int status=rx_pack_run_v1(pack,r.data(),r.size(),f.data(),f.size(),v.data(),v.size(),&output,&size);
        std::unique_ptr<char,decltype(&rx_free_v1)> owned(output,&rx_free_v1);
        if(status!=0)return result(env,status);
        if(!output||!size)return result(env,3);
        return result(env,0,output,size);
    }catch(...){return env->ExceptionCheck()?nullptr:result(env,3);}
}

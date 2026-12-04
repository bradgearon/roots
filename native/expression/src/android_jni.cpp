#include <jni.h>
#include <roots/expression_runtime.h>
#include <memory>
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
Java_com_wds_sixstars_contextoverlay_expression_NativeExpression_nAbi(JNIEnv*,jclass){return 1;}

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

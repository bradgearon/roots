#pragma once
// Roots-owned read-only Prism numerical adapter for the pinned GGML engine.
// Disk blocks: PQ2_0 (34 bytes), PTQ1_0 (28 bytes), both 128 values.
// Keep the original packed weight bytes; no tensor or file conversion.
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline int roots_prism_code(const uint8_t *p, unsigned type, unsigned j) {
    static const unsigned powers[5] = {1,3,9,27,81};
    if (type == 142) return (int)((p[2+j/4] >> (2*(j%4))) & 3)-1;
    unsigned b, digit;
    if (j < 80) { b = j%16; digit = j/16; }
    else if (j < 120) { b = 16+(j-80)%8; digit = (j-80)/8; }
    else { b = 24+(j-120)%2; digit = (j-120)/2; }
    return (int)(((unsigned)(uint8_t)(p[b]*powers[digit])*3)>>8)-1;
}
static inline float roots_prism_scale(const uint8_t *p, unsigned type) {
    ggml_fp16_t h;
    memcpy(&h, p+(type==143?26:0), sizeof(h));
    return ggml_fp16_to_fp32(h);
}
static inline void roots_prism_to_float(const void *src, float *dst, int64_t n, unsigned type) {
    const unsigned bytes=type==143?28:34;
    const uint8_t *p=(const uint8_t *)src;
    GGML_ASSERT(n%128==0);
    for(int64_t k=0;k<n;k+=128,p+=bytes) {
        const float d=roots_prism_scale(p,type);
        for(unsigned j=0;j<128;++j) dst[k+j]=d*roots_prism_code(p,type,j);
    }
}
static inline void roots_pq2_to_float(const void *src,float *dst,int64_t n) {
    roots_prism_to_float(src,dst,n,142);
}
static inline void roots_ptq1_to_float(const void *src,float *dst,int64_t n) {
    roots_prism_to_float(src,dst,n,143);
}
// CPU fallback is deliberately simple, with an FP32 activation operand.
// The CUDA path quantizes activations once and uses packed integer dots.
static inline void roots_prism_dot(int n,float *s,size_t bs,const void *vx,size_t bx,
                                  const void *vy,size_t by,int nrc,unsigned type) {
    (void)bs;(void)bx;(void)by;
    GGML_ASSERT(nrc==1 && n%128==0);
    const uint8_t *p=(const uint8_t *)vx;
    const float *y=(const float *)vy;
    const unsigned bytes=type==143?28:34;
    double result=0;
    for(int k=0;k<n;k+=128,p+=bytes) {
        double block=0;
        for(unsigned j=0;j<128;++j) block+=roots_prism_code(p,type,j)*y[k+j];
        result+=roots_prism_scale(p,type)*block;
    }
    *s=(float)result;
}
static inline void roots_pq2_dot(int n,float *s,size_t bs,const void *x,size_t bx,const void *y,size_t by,int nrc) {
    roots_prism_dot(n,s,bs,x,bx,y,by,nrc,142);
}
static inline void roots_ptq1_dot(int n,float *s,size_t bs,const void *x,size_t bx,const void *y,size_t by,int nrc) {
    roots_prism_dot(n,s,bs,x,bx,y,by,nrc,143);
}

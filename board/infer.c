#include "infer.h"
#include <math.h>
#include "weights.inc"
static void layer(const float* x,int n,const float* w,const float* b,float* y,int m,int elu){
    for(int i=0;i<m;i++){
        float s=b[i];
        for(int j=0;j<n;j++) s+=w[i*n+j]*x[j];
        y[i]=(elu && s<0.f)? expf(s)-1.f:s;
    }
}
static void net(const float* x,float* y){
    float a[64],b[64];
    layer(x,12,w1,b1,a,64,1);
    layer(a,64,w2,b2,b,64,1);
    layer(b,64,w3,b3,y,4,0);
}
static float bound(float x,float limit){return x>limit?limit:x<-limit?-limit:x;}
int wl1_infer(const float* x,float* out){
    if(!out) return 0;
    for(int i=0;i<4;i++)out[i]=0;
    if(!x)return 0;
    for(int i=0;i<12;i++)if(!isfinite(x[i])||fabsf(x[i])>100.f)return 0;
    float h=x[5],q=x[6],t=x[9];
    float e[12]={x[0]+.75f*h+.26f*q,x[1],x[2]-x[7],x[3]-x[8],x[4],h-t,q-.5f*t*t,
                 x[2]-x[7],x[3]-x[8],h-t,x[10],x[11]};
    float a[4],b[4],y[4];
    net(e,a);
    e[3]=-e[3];e[4]=-e[4];e[8]=-e[8];e[10]=-e[10];
    net(e,b);
    layer(x,12,ws,bs,y,4,0);
    for(int i=0;i<4;i++){
        float sign=i%2?-1.f:1.f;
        y[i]+=.09f*(a[i]+sign*b[i]-(1.f+sign)*bias0[i]);
        if(!isfinite(y[i]))return 0;
    }
    out[0]=bound(.04f*y[0]-.01f*y[1],.04f);
    out[1]=bound(6.5f*y[2]+3.f*y[3],6.5f);
    out[2]=bound(.04f*y[0]+.01f*y[1],.04f);
    out[3]=bound(6.5f*y[2]-3.f*y[3],6.5f);
    return 1;
}

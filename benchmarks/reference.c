#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1e9 + t.tv_nsec;
}
static void moments(size_t n, const double *x, const double *w, double *out) {
    double a[4][4]={0};
    size_t i=0;
    for(;i+4<=n;i+=4){
        for(size_t j=0;j<4;j++){
            double *s=a[j], v=x[i+j], b=w[i+j];
            s[0]+=b; s[1]+=b*b; s[2]+=b*v; s[3]+=b*v*v;
        }
    }
    for(;i<n;i++){
        double *s=a[i%4], v=x[i], b=w[i];
        s[0]+=b; s[1]+=b*b; s[2]+=b*v; s[3]+=b*v*v;
    }
    for(int j=0;j<4;j++) out[j]=a[0][j]+a[1][j]+a[2][j]+a[3][j];
}
int main(int argc,char **argv){
    if(argc!=2) return 1;
    size_t n=strtoul(argv[1],NULL,10);
    double *x=malloc(2*n*sizeof(double)),s[4];
    if(!x || fread(x,sizeof(double),2*n,stdin)!=2*n)return 2;
    for(int i=0;i<12;i++){
        double start=now();
        for(int r=0;r<300;r++){
            moments(n,x,x+n,s);
            __asm__ volatile(""::"g"(s):"memory");
        }
        double ns=(now()-start)/300;
        if(i>=3)printf("%.6f\n",ns);
    }
    printf("[%.17g,%.17g,%.17g,%.17g]\n",s[0],s[1],s[2],s[3]);
    free(x);
}

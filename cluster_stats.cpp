// Exact frequency-weighted Pearson, Spearman midranks and Kendall tau-b.
// An integer frequency repeats a whole encounter, including all its ratings.
#include <vector>
#include <cmath>
#include <algorithm>
using std::vector;
struct Moments{
    double n=0,s=0,t=0,u=0,v=0,q=0;
    void add(double x,double y,double w) {
        n+=w; s+=w*x; t+=w*y; u+=w*x*x; v+=w*y*y; q+=w*x*y;
    }
    double corr() {return (n*q-s*t)/sqrt((n*u-s*s)*(n*v-t*t));}
};
void mid(vector<double>& a) {
    double total=0;
    for(auto &v:a){ double m=v; v=total+m/2; total+=m; }
}
extern "C" void calc(int draws,int n,int width,const double *x,const double *y,
                   const int *i,const int *j,const double *w,double *out) {
    const int N=n*width;
    vector<double> xx(*std::max_element(i,i+N)+1), yy(*std::max_element(j,j+N)+1);
    // Per-case pair counts, including comparisons within the same case.
    vector<double> gx(n*n),gy(n*n),gxy(n*n);
    for(int a=0;a<N;++a)for(int b=0;b<a;++b){
        int sx=(i[a]>i[b])-(i[a]<i[b]),sy=(j[a]>j[b])-(j[a]<j[b]);
        int pos=(a/width)*n+b/width;
        gx[pos]+=sx*sx;gy[pos]+=sy*sy;gxy[pos]+=sx*sy;
    }
    for(int d=0;d<draws;++d,w+=n){
        std::fill(xx.begin(),xx.end(),0);std::fill(yy.begin(),yy.end(),0);
        Moments p,s;
        double u=0,v=0,t=0;
        for(int a=0;a<n;++a)if(w[a]){
            double va=0,vb=0,vc=0;
            for(int b=0;b<=a;++b){
                va+=w[b]*gx[a*n+b];vb+=w[b]*gy[a*n+b];vc+=w[b]*gxy[a*n+b];
            }
            u+=w[a]*va;v+=w[a]*vb;t+=w[a]*vc;
            for(int k=a*width;k<(a+1)*width;++k){
                xx[i[k]]+=w[a];yy[j[k]]+=w[a];p.add(x[k],y[k],w[a]);
            }
        }
        mid(xx);mid(yy);
        for(int a=0;a<n;++a)if(w[a])for(int k=a*width;k<(a+1)*width;++k)
            s.add(xx[i[k]],yy[j[k]],w[a]);
        out[d]=(p.corr()+s.corr()+t/sqrt(u*v))/3;
    }
}

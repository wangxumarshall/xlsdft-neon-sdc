#include "../src/include/stencil_neon.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

template<class T> bool check(int nx,int halo) {
    const int ny=9,nz=8,nb=3,sy=nx+2*halo+3,sz=sy*(ny+2*halo),sb=sz*(nz+2*halo);
    const int dy=nx+2,dz=dy*(ny+1),db=dz*(nz+1);
    std::vector<T> data(sb*nb),out(db*nb,T(-17)),v(dz*nz),ref(out);
    for(size_t n=0;n<data.size();++n) data[n]=std::sin(.031*n)+.37*std::cos(.015*n);
    for(size_t n=0;n<v.size();++n) v[n]=std::sin(.061*n);
    const T *u=data.data()+halo*(1+sy+sz); T cx[7]{},cy[7]{},cz[7]{};
    for(int r=1;r<=6;++r) {cx[r]=.17/r;cy[r]=-.22/r;cz[r]=.081/r;}
    #pragma omp parallel
    neon_stencil::band_stencil(u,sy,sz,sb,out.data(),dy,dz,db,nx,ny,nz,nb,-halo,-halo,-halo,
        nx+halo-1,ny+halo-1,nz+halo-1,cx,cy,cz,T(.31),v.data());
    for(int b=0;b<nb;++b) for(int k=0;k<nz;++k) for(int j=0;j<ny;++j) for(int i=0;i<nx;++i) {
        const T* q=u+i+j*sy+k*sz+b*sb; const int offset=i+j*dy+k*dz;
        double val=(.31+v[offset])*q[0];
        for(int r=1;r<=6;++r) {
            val+=cx[r]*((i-r>=-halo?q[-r]:0)+(i+r<nx+halo?q[r]:0));
            val+=cy[r]*((j-r>=-halo?q[-r*sy]:0)+(j+r<ny+halo?q[r*sy]:0));
            val+=cz[r]*((k-r>=-halo?q[-r*sz]:0)+(k+r<nz+halo?q[r*sz]:0));
        }
        ref[b*db+offset]=val;
    }
    double err=0.;
    for(size_t i=0;i<out.size();++i) {
        const double delta=std::abs(double(out[i])-ref[i]);
        if(!std::isfinite(delta)) return false;
        err=std::max(err,delta);
    }
    std::printf("FP%zu nx=%d halo=%d max_abs_error=%.3e\n",8*sizeof(T),nx,halo,err);
    return err<16*std::numeric_limits<T>::epsilon();
}
int main() {
    for(int n:{1,5,13,32}) for(int halo:{0,2,6})
        if(!check<float>(n,halo) || !check<double>(n,halo)) return 1;
}

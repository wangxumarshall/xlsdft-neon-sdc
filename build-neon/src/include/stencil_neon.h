#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <vector>

namespace neon_stencil {
inline float64x2_t load(const double *p) { return vld1q_f64(p); }
inline float32x4_t load(const float *p) { return vld1q_f32(p); }
inline void store(double *p,float64x2_t v) { vst1q_f64(p,v); }
inline void store(float *p,float32x4_t v) { vst1q_f32(p,v); }
inline float64x2_t madd(float64x2_t a,float64x2_t b,double c) { return vfmaq_n_f64(a,b,c); }
inline float32x4_t madd(float32x4_t a,float32x4_t b,float c) { return vfmaq_n_f32(a,b,c); }

template<class T> void band_stencil(const T *input, int64_t sy, int64_t sz, int64_t sb,
        T *output, int64_t dy, int64_t dz, int64_t db,
        int64_t nx, int64_t ny, int64_t nz, int64_t bands,
        int64_t xl, int64_t yl, int64_t zl, int64_t xr, int64_t yr, int64_t zr,
        const T *cx, const T *cy, const T *cz, T center, const T *potential) {
    if (!nx || !ny || !nz || !bands) return;
    constexpr int radius=6, width=16/sizeof(T);
    // x-neighbors share one padded row. Missing y/z neighbors point to a zero row.
    std::vector<T> padding(nx+2*radius,T(0)), zeros(nx,T(0));
    T *row=padding.data()+radius;
    const int64_t first=std::max<int64_t>(-radius,xl);
    const int64_t last=std::min<int64_t>(nx+radius-1,xr);
    #pragma omp for collapse(2) schedule(static) nowait
    for(int64_t b=0;b<bands;++b) for(int64_t z=0;z<nz;++z) {
        for(int64_t y=0;y<ny;++y) {
            const T *s=input+b*sb+z*sz+y*sy;
            T *dst=output+b*db+z*dz+y*dy;
            const T *v=potential+z*dz+y*dy;
            const T *xrow=s;
            if(first>-radius || last<nx+radius-1) {
                std::copy(s+first,s+last+1,row+first);
                xrow=row;
            }
            std::array<const T*,radius> ym,yp,zm,zp;
            for(int k=0;k<radius;++k) {
                int r=k+1;
                ym[k]=y-r>=yl?s-r*sy:zeros.data(); yp[k]=y+r<=yr?s+r*sy:zeros.data();
                zm[k]=z-r>=zl?s-r*sz:zeros.data(); zp[k]=z+r<=zr?s+r*sz:zeros.data();
            }
            int64_t i=0;
            for(;i+width<=nx;i+=width) {
                auto sx=(load(v+i)+center)*load(s+i);
                auto ay=(load(ym[0]+i)+load(yp[0]+i))*cy[1];
                auto az=(load(zm[0]+i)+load(zp[0]+i))*cz[1];
                sx=madd(sx,load(xrow+i-1)+load(xrow+i+1),cx[1]);
                #pragma GCC unroll 5
                for(int k=1;k<radius;++k) {
                    const int r=k+1;
                    sx=madd(sx,load(xrow+i-r)+load(xrow+i+r),cx[r]);
                    ay=madd(ay,load(ym[k]+i)+load(yp[k]+i),cy[r]);
                    az=madd(az,load(zm[k]+i)+load(zp[k]+i),cz[r]);
                }
                store(dst+i,(sx+ay)+az);
            }
            for(;i<nx;++i) {
                T a=(center+v[i])*s[i];
                for(int k=0;k<radius;++k) {
                    int r=k+1;
                    a+=(xrow[i-r]+xrow[i+r])*cx[r]+(ym[k][i]+yp[k][i])*cy[r]+(zm[k][i]+zp[k][i])*cz[r];
                }
                dst[i]=a;
            }
        }
    }
}
}

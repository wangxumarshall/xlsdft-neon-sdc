#pragma once
#include "stencil_neon.h"
#include <limits>
#include <utility>
#ifdef XLSDFT_SDC_BAND_RECHECK
#include <sched.h>
#endif

// Each band has its own two halo-padded recurrence vectors throughout all polynomial steps.
// The zero halo implements the element-local Dirichlet truncation in the original filter.
namespace neon_filter {
#ifdef XLSDFT_SDC_BAND_RECHECK
struct BandPlacement { int begin=-1,end=-1; };
#endif
struct Span { size_t first, padded, count; };

template<class T>
void apply(T* waves,const Vertices_4D& grid,const Stencil<T>& shifted,const T* potential,
           const Effective_potential_nloc<T>& nonlocal,T dv,
           const std::vector<std::pair<T,T>>& recurrence
#ifdef XLSDFT_SDC_BAND_RECHECK
           , BandPlacement* placement=nullptr
#endif
           ) {
    const size_t nx=grid.ni, ny=grid.nj, nz=grid.nk, bands=grid.nb;
    const size_t ngrid=nx*ny*nz;
    const size_t pitch=((nx+12+7)/8)*8, plane=pitch*(ny+12), volume=plane*(nz+12);
    const size_t origin=6*(plane+pitch+1);
    const T *cx=shifted.get_D2_coeffs_x(),*cy=shifted.get_D2_coeffs_y(),*cz=shifted.get_D2_coeffs_z();
    std::vector<T> diagonal(ngrid);
    #pragma omp parallel for simd schedule(static)
    for(size_t i=0;i<ngrid;++i) diagonal[i]=potential[i]+shifted.get_D2_coef0();
    const auto& projectors=nonlocal.nloc_projectors;
    std::vector<std::vector<Span>> spans(projectors.size());
    std::vector<size_t> first_image;
    size_t max_rows=0;
    for(size_t p=0;p<projectors.size();++p) {
        const auto& pr=projectors[p];
        if(!pr.nrow || !pr.ncol) continue;
        max_rows=std::max(max_rows,size_t(pr.nrow));
        if(first_image.empty() || projectors[first_image.back()].atom_index!=pr.atom_index)
            first_image.push_back(p);
        for(size_t i=0;i<pr.nrow;) {
            size_t start=i, idx=pr.index[i++], x=idx%nx, y=idx/nx%ny, z=idx/(nx*ny);
            size_t limit=std::min(size_t(pr.nrow),start+nx-x);
            while(i<limit && pr.index[i]==pr.index[i-1]+1) ++i;
            spans[p].push_back({start,origin+z*plane+y*pitch+x,i-start});
        }
    }
    const int workers=std::min<size_t>(omp_get_max_threads(),bands);
    if(!workers) return;
    #pragma omp parallel num_threads(workers)
    {
        std::vector<T> v0(volume,T(0)),v1(volume,T(0)),packed(max_rows);
        std::vector<T> coeff(nonlocal.offsets.empty()?0:nonlocal.offsets.back());
        #pragma omp for schedule(static)
        for(size_t band=0;band<bands;++band) {
#ifdef XLSDFT_SDC_BAND_RECHECK
            if (placement) placement[band].begin=sched_getcpu();
#endif
            T *cur=v0.data(),*out=v1.data(),*wave=waves+band*ngrid;
            for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y)
                std::copy_n(wave+(z*ny+y)*nx,nx,cur+origin+z*plane+y*pitch);
            for(size_t step=0;step<recurrence.size();++step) {
                const auto [scale,beta]=recurrence[step];
                for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y) {
                    const size_t off=origin+z*plane+y*pitch;
                    const T *s=cur+off,*diag=diagonal.data()+(z*ny+y)*nx;
                    T *d=out+off;
                    size_t x=0;
                    constexpr size_t lanes=16/sizeof(T);
                    for(;x+lanes<=nx;x+=lanes) {
                        const T *q=s+x;
                        auto ax=neon_stencil::load(q)*neon_stencil::load(diag+x);
                        auto ay=(neon_stencil::load(q-pitch)+neon_stencil::load(q+pitch))*cy[1];
                        auto az=(neon_stencil::load(q-plane)+neon_stencil::load(q+plane))*cz[1];
                        ax=neon_stencil::madd(ax,neon_stencil::load(q-1)+neon_stencil::load(q+1),cx[1]);
                        #pragma GCC unroll 5
                        for(size_t r=2;r<=6;++r) {
                            ax=neon_stencil::madd(ax,neon_stencil::load(q-r)+neon_stencil::load(q+r),cx[r]);
                            ay=neon_stencil::madd(ay,neon_stencil::load(q-r*pitch)+neon_stencil::load(q+r*pitch),cy[r]);
                            az=neon_stencil::madd(az,neon_stencil::load(q-r*plane)+neon_stencil::load(q+r*plane),cz[r]);
                        }
                        auto h=(ax+ay+az)*scale;
                        if(step) h=neon_stencil::madd(h,neon_stencil::load(d+x),beta);
                        neon_stencil::store(d+x,h);
                    }
                    for(;x<nx;++x) {
                        const T* q=s+x; T h=diag[x]*q[0];
                        for(size_t r=1;r<=6;++r) {
                            h+=(*(q-r)+q[r])*cx[r]+(*(q-r*pitch)+q[r*pitch])*cy[r]
                              +(*(q-r*plane)+q[r*plane])*cz[r];
                        }
                        d[x]=h*scale+(step?beta*d[x]:T(0));
                    }
                }
                std::fill(coeff.begin(),coeff.end(),T(0));
                for(size_t p=0;p<projectors.size();++p) {
                    const auto& pr=projectors[p];
                    if(!pr.nrow || !pr.ncol) continue;
                    for(auto span:spans[p])
                        std::copy_n(cur+span.padded,span.count,packed.data()+span.first);
                    T* c=coeff.data()+nonlocal.offsets[p];
                    for(size_t j=0;j<pr.ncol;++j) {
                        const T *chi=pr.chi.data+j*pr.nrow;
                        T dot=0;
                        #pragma omp simd reduction(+:dot)
                        for(size_t i=0;i<pr.nrow;++i) dot+=chi[i]*packed[i];
                        c[j]+=dv*dot;
                    }
                }
                for(size_t p:first_image) {
                    const auto& pr=projectors[p]; T* c=coeff.data()+nonlocal.offsets[p];
                    for(size_t j=0;j<pr.ncol;++j) c[j]*=pr.gamma.data[j]*scale;
                }
                for(size_t p=0;p<projectors.size();++p) {
                    const auto& pr=projectors[p];
                    if(!pr.nrow || !pr.ncol) continue;
                    const T *c=coeff.data()+nonlocal.offsets[p];
                    for(size_t i=0;i<pr.nrow;++i) packed[i]=c[0]*pr.chi.data[i];
                    for(size_t j=1;j<pr.ncol;++j) {
                        const T* chi=pr.chi.data+j*pr.nrow;
                        #pragma omp simd
                        for(size_t i=0;i<pr.nrow;++i) packed[i]+=c[j]*chi[i];
                    }
                    for(auto span:spans[p]) {
                        T* dest=out+span.padded;
                        const T* contribution=packed.data()+span.first;
                        #pragma omp simd
                        for(size_t i=0;i<span.count;++i) dest[i]+=contribution[i];
                    }
                }
                std::swap(cur,out);
            }
            for(size_t z=0;z<nz;++z) for(size_t y=0;y<ny;++y)
                std::copy_n(cur+origin+z*plane+y*pitch,nx,wave+(z*ny+y)*nx);
#ifdef XLSDFT_SDC_BAND_RECHECK
            if (placement) placement[band].end=sched_getcpu();
#endif
        }
    }
}
}

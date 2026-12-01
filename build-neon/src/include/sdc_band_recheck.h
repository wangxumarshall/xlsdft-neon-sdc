#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include "chefsi_neon_filter.h"

namespace neon_filter {
template<class T>
void apply_checked(T* waves, const Vertices_4D& grid, const Stencil<T>& shifted, const T* potential,
                   const Effective_potential_nloc<T>& nonlocal, T dv,
                   const std::vector<std::pair<T,T>>& recurrence) {
    const char* directory = std::getenv("XLSDFT_BAND_RECHECK_DIR");
    if (!directory || !*directory || grid.nb==0) {
        apply(waves,grid,shifted,potential,nonlocal,dv,recurrence);
        return;
    }
    static std::atomic<unsigned long long> sequence{0};
    const auto event = sequence.fetch_add(1);
    const size_t bands=grid.nb, n=size_t(grid.ni)*grid.nj*grid.nk;
    const size_t workers=std::min<size_t>(bands,omp_get_max_threads());
    std::vector<size_t> selected(workers);
    std::vector<T> input(workers*n);
    for (size_t slot=0;slot<workers;++slot) {
        // Rotate the original static chunks, retaining a different band on each successive call.
        const size_t chunk=(slot+1)%workers;
        const size_t base=chunk*(bands/workers)+std::min(chunk,bands%workers);
        const size_t count=bands/workers+(chunk<bands%workers);
        selected[slot]=base+event%count;
        std::copy_n(waves+selected[slot]*n,n,input.data()+slot*n);
    }
    std::vector<BandPlacement> original_cpu(bands), checker_cpu(workers);
    apply(waves,grid,shifted,potential,nonlocal,dv,recurrence,original_cpu.data());

    auto repeated=input;
    Vertices_4D sampled=grid;
    sampled.nb=workers;
    apply(repeated.data(),sampled,shifted,potential,nonlocal,dv,recurrence,checker_cpu.data());
    int rank=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    const auto prefix=std::filesystem::path(directory)/("rank"+std::to_string(rank));
    std::ofstream log(prefix.string()+"-bands.tsv",std::ios::app);
    if (!log) throw std::runtime_error("Cannot open XLSDFT band recheck output");
    for (size_t slot=0;slot<workers;++slot) {
        const size_t b=selected[slot];
        const T* first=waves+b*n;
        const T* second=repeated.data()+slot*n;
        const auto a=original_cpu[b],c=checker_cpu[slot];
        const bool stable=a.begin>=0 && c.begin>=0 && a.begin==a.end && c.begin==c.end;
        const bool equal=std::memcmp(first,second,n*sizeof(T))==0;
        const bool finite=std::all_of(second,second+n,[](T x){return std::isfinite(x);});
        const char* status=!equal?"DIFFERENCE":!finite?"NONFINITE":!stable?"UNSTABLE_PLACEMENT":
                           a.begin==c.begin?"SAME_CPU_MATCH":"CROSS_CPU_MATCH";
        log<<event<<'\t'<<b<<'\t'<<a.begin<<'\t'<<a.end<<'\t'<<c.begin<<'\t'<<c.end
           <<'\t'<<n<<'\t'<<sizeof(T)<<'\t'<<status;
        if (!equal) {
            size_t i=0;
            while(i<n && std::memcmp(first+i,second+i,sizeof(T))==0) ++i;
            std::uint64_t x=0,y=0;
            std::memcpy(&x,first+i,sizeof(T)); std::memcpy(&y,second+i,sizeof(T));
            log<<'\t'<<i<<'\t'<<std::hex<<x<<'\t'<<y<<std::dec;
            // Limit binary evidence to the first discrepant sampled band per rank.
            static std::atomic<bool> saved{false};
            if (!saved.exchange(true)) {
                const auto save=[&](const char* label,const T* v) {
                    const auto path=prefix.string()+"-event"+std::to_string(event)+"-band"+
                                    std::to_string(b)+"-"+label+".bin";
                    std::ofstream file(path,std::ios::binary);
                    file.write(reinterpret_cast<const char*>(v),n*sizeof(T));
                    if (!file) throw std::runtime_error("Cannot write XLSDFT discrepancy evidence");
                };
                save("input",input.data()+slot*n);
                save("primary",first);
                save("checker",second);
            }
        }
        log<<'\n';
    }
    log.flush();
    if (!log) throw std::runtime_error("Failed to flush XLSDFT band recheck output");
}
}


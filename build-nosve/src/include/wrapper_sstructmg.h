#pragma once
#ifdef USE_SSTRUCTMG
#include <mpi.h>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>

struct TEST_CONFIG {
    int max_iter = 300, print_level = 1, restart_len = 10;
    double atol = 0., rtol = 1.e-7;
    std::string its_name = "CG", config_mg_file;
    bool use_in_memory_mg_config = true;
};

class HypreStructuredGrid {
    struct Impl;
    std::shared_ptr<Impl> impl;
public:
    void init(MPI_Comm, const int*, const bool*, const int*, const int*,
              const double*, const double*, const TEST_CONFIG&, bool);
    int solve(const double*, double*);
    void report();
    void destroy() { impl.reset(); }
};

template<class Index, class Scalar, class PreData, class PreCalc>
class SStructMG_wrapper {
    HypreStructuredGrid grid;
    size_t points = 0;
public:
    void init(MPI_Comm comm, const Index* dims, const bool* periods,
              const Index*, const Index*, const Index* lo, const Index* hi,
              const Scalar* a, const Scalar* pre, const TEST_CONFIG config,
              bool pre_only, bool = false) {
        points = 1;
        for (int d=0; d<3; ++d) points *= size_t(std::max(0, hi[d]-lo[d]+1));
        std::vector<double> fine(a,a+37);
        std::vector<double> coarse;
        if (pre) coarse.assign(pre,pre+7);
        grid.init(comm,dims,periods,lo,hi,fine.data(),coarse.empty()?nullptr:coarse.data(),config,pre_only);
    }
    Index solve(const Scalar* rhs, Scalar* x) {
        if (points == 0) return 0;
        if constexpr (std::is_same_v<Scalar,double>) return grid.solve(rhs,x);
        else {
            std::vector<double> b(rhs,rhs+points), y(x,x+points);
            int its=grid.solve(b.data(),y.data());
            std::copy(y.begin(),y.end(),x);
            return its;
        }
    }
    void show_breakdown_and_reset() { grid.report(); }
    // hypre owns and reuses work vectors for the solver's lifetime.
    void release_work_vectors() {}
    void destroy() { grid.destroy(); points=0; }
};
#endif

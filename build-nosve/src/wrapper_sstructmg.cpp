#include "wrapper_sstructmg.h"
#include <HYPRE_struct_ls.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace {
void check(HYPRE_Int error) {
    if (!error) return;
    char detail[256]{};
    HYPRE_DescribeError(error,detail);
    std::fprintf(stderr,"XLSDFT hypre error %lld: %s\n",(long long)error,detail);
    MPI_Abort(MPI_COMM_WORLD,1);
}
using Offset = std::array<HYPRE_Int,3>;
}

struct HypreStructuredGrid::Impl {
    MPI_Comm comm = MPI_COMM_NULL;
    HYPRE_StructGrid grid{};
    HYPRE_StructMatrix fine{}, coarse{};
    HYPRE_StructVector rhs{}, solution{};
    HYPRE_StructSolver mg{}, krylov{};
    Offset lo{}, hi{}, origin{}, extent{}, period{};
    bool pre_only=false, gmres=false;
    int verbosity=0;
    HYPRE_Int iterations=0;
    double residual=0., seconds=0.;
    ~Impl() {
        if (comm == MPI_COMM_NULL) return;
        if (krylov) (gmres?HYPRE_StructGMRESDestroy:HYPRE_StructPCGDestroy)(krylov);
        if (mg) HYPRE_StructPFMGDestroy(mg);
        if (solution) HYPRE_StructVectorDestroy(solution);
        if (rhs) HYPRE_StructVectorDestroy(rhs);
        if (coarse) HYPRE_StructMatrixDestroy(coarse);
        if (fine) HYPRE_StructMatrixDestroy(fine);
        if (grid) HYPRE_StructGridDestroy(grid);
        MPI_Comm_free(&comm);
    }

    HYPRE_StructMatrix matrix(int radius,const double* weights) {
        std::vector<Offset> offsets;
        for(int z=-radius;z<=radius;++z)
            for(int y=-radius;y<=radius;++y)
                for(int x=-radius;x<=radius;++x)
                    if ((x!=0)+(y!=0)+(z!=0)<=1) offsets.push_back({x,y,z});
        HYPRE_StructStencil stencil{};
        check(HYPRE_StructStencilCreate(3,offsets.size(),&stencil));
        for(size_t i=0;i<offsets.size();++i)
            check(HYPRE_StructStencilSetElement(stencil,i,offsets[i].data()));
        HYPRE_StructMatrix a{};
        check(HYPRE_StructMatrixCreate(comm,grid,stencil,&a));
        check(HYPRE_StructMatrixInitialize(a));
        // Set each diagonal in x-fast order, dropping neighbors beyond Dirichlet boundaries.
        size_t points=size_t(hi[0]-lo[0]+1)*(hi[1]-lo[1]+1)*(hi[2]-lo[2]+1);
        std::vector<double> values(points);
        for(HYPRE_Int entry=0;entry<(HYPRE_Int)offsets.size();++entry) {
            size_t j=0;
            const auto& off=offsets[entry];
            for(auto z=lo[2];z<=hi[2];++z)
                for(auto y=lo[1];y<=hi[1];++y)
                    for(auto x=lo[0];x<=hi[0];++x) {
                        Offset neighbor{x+off[0],y+off[1],z+off[2]};
                        bool inside=true;
                        for(int d=0;d<3;++d)
                            if(!period[d] && (neighbor[d]<origin[d] || neighbor[d]>=origin[d]+extent[d])) inside=false;
                        values[j++]=inside?weights[entry]:0.;
                    }
            check(HYPRE_StructMatrixSetBoxValues(a,lo.data(),hi.data(),1,&entry,values.data()));
        }
        check(HYPRE_StructMatrixAssemble(a));
        check(HYPRE_StructStencilDestroy(stencil));
        return a;
    }

    static HYPRE_Int setupMG(HYPRE_StructSolver context,HYPRE_StructMatrix,HYPRE_StructVector b,HYPRE_StructVector x) {
        auto& s=*reinterpret_cast<Impl*>(context);
        return HYPRE_StructPFMGSetup(s.mg,s.coarse,b,x);
    }
    static HYPRE_Int applyMG(HYPRE_StructSolver context,HYPRE_StructMatrix,HYPRE_StructVector b,HYPRE_StructVector x) {
        auto& s=*reinterpret_cast<Impl*>(context);
        return HYPRE_StructPFMGSolve(s.mg,s.coarse,b,x);
    }
};

void HypreStructuredGrid::init(MPI_Comm communicator,const int* dims,const bool* periodic,
        const int* lower,const int* upper,const double* weights,const double* pre,
        const TEST_CONFIG& config,bool pre_only) {
    impl=std::make_shared<Impl>();
    auto& s=*impl;
    int rank;
    MPI_Comm_rank(communicator,&rank);
    bool active=true;
    for(int d=0;d<3;++d) active &= lower[d]<=upper[d];
    MPI_Comm_split(communicator,active?1:MPI_UNDEFINED,rank,&s.comm);
    if (!active) return;
    s.pre_only=pre_only; s.gmres=config.its_name=="GMRES"; s.verbosity=config.print_level;
    for(int d=0;d<3;++d) {
        s.lo[d]=lower[2-d]; s.hi[d]=upper[2-d];
        s.extent[d]=dims[2-d]; s.period[d]=periodic[2-d]?s.extent[d]:0;
    }
    MPI_Allreduce(s.lo.data(),s.origin.data(),3,HYPRE_MPI_INT,MPI_MIN,s.comm);
    check(HYPRE_StructGridCreate(s.comm,3,&s.grid));
    check(HYPRE_StructGridSetExtents(s.grid,s.lo.data(),s.hi.data()));
    check(HYPRE_StructGridSetPeriodic(s.grid,s.period.data()));
    HYPRE_Int ghosts[6]={6,6,6,6,6,6};
    check(HYPRE_StructGridSetNumGhost(s.grid,ghosts));
    check(HYPRE_StructGridAssemble(s.grid));
    if(!pre) throw std::invalid_argument("104 multigrid requires the 7-point preconditioner stencil");
    s.coarse=s.matrix(1,pre);
    if(!pre_only) s.fine=s.matrix(6,weights);
    for(auto v:{&s.rhs,&s.solution}) {
        check(HYPRE_StructVectorCreate(s.comm,s.grid,v));
        check(HYPRE_StructVectorInitialize(*v));
        check(HYPRE_StructVectorSetConstantValues(*v,0.));
        check(HYPRE_StructVectorAssemble(*v));
    }
    check(HYPRE_StructPFMGCreate(s.comm,&s.mg));
    check(HYPRE_StructPFMGSetTol(s.mg,0.));
    check(HYPRE_StructPFMGSetMaxIter(s.mg,1));
    check(HYPRE_StructPFMGSetRelaxType(s.mg,2));
    check(HYPRE_StructPFMGSetZeroGuess(s.mg));
    if(pre_only) { check(HYPRE_StructPFMGSetup(s.mg,s.coarse,s.rhs,s.solution)); return; }
    auto context=reinterpret_cast<HYPRE_StructSolver>(&s);
    if(s.gmres) {
        check(HYPRE_StructGMRESCreate(s.comm,&s.krylov));
        check(HYPRE_StructGMRESSetMaxIter(s.krylov,config.max_iter));
        check(HYPRE_StructGMRESSetKDim(s.krylov,config.restart_len));
        check(HYPRE_StructGMRESSetTol(s.krylov,config.rtol));
        check(HYPRE_StructGMRESSetAbsoluteTol(s.krylov,config.atol));
        check(HYPRE_StructGMRESSetPrecond(s.krylov,Impl::applyMG,Impl::setupMG,context));
        check(HYPRE_StructGMRESSetup(s.krylov,s.fine,s.rhs,s.solution));
    } else {
        check(HYPRE_StructPCGCreate(s.comm,&s.krylov));
        check(HYPRE_StructPCGSetMaxIter(s.krylov,config.max_iter));
        check(HYPRE_StructPCGSetTol(s.krylov,config.rtol));
        check(HYPRE_StructPCGSetAbsoluteTol(s.krylov,config.atol));
        check(HYPRE_StructPCGSetTwoNorm(s.krylov,1));
        check(HYPRE_StructPCGSetPrecond(s.krylov,Impl::applyMG,Impl::setupMG,context));
        check(HYPRE_StructPCGSetup(s.krylov,s.fine,s.rhs,s.solution));
    }
}

int HypreStructuredGrid::solve(const double* rhs,double* x) {
    auto& s=*impl;
    double t=MPI_Wtime();
    check(HYPRE_StructVectorSetBoxValues(s.rhs,s.lo.data(),s.hi.data(),const_cast<double*>(rhs)));
    check(HYPRE_StructVectorAssemble(s.rhs));
    if(s.pre_only) {
        check(HYPRE_StructPFMGSolve(s.mg,s.coarse,s.rhs,s.solution)); s.iterations=1;
    } else {
        check(HYPRE_StructVectorSetBoxValues(s.solution,s.lo.data(),s.hi.data(),x));
        check(HYPRE_StructVectorAssemble(s.solution));
        check((s.gmres?HYPRE_StructGMRESSolve:HYPRE_StructPCGSolve)(s.krylov,s.fine,s.rhs,s.solution));
        check((s.gmres?HYPRE_StructGMRESGetNumIterations:HYPRE_StructPCGGetNumIterations)(s.krylov,&s.iterations));
        check((s.gmres?HYPRE_StructGMRESGetFinalRelativeResidualNorm:HYPRE_StructPCGGetFinalRelativeResidualNorm)(s.krylov,&s.residual));
    }
    check(HYPRE_StructVectorGetBoxValues(s.solution,s.lo.data(),s.hi.data(),x));
    s.seconds=MPI_Wtime()-t;
    return s.iterations;
}
void HypreStructuredGrid::report() {
    auto& s=*impl;
    if(s.comm==MPI_COMM_NULL || !s.verbosity) return;
    int rank; MPI_Comm_rank(s.comm,&rank);
    if(!rank) std::printf("hypre %s/PFMG iterations=%lld relative_residual=%.8e seconds=%.4f\n",
        s.gmres?"GMRES":"PCG",(long long)s.iterations,s.residual,s.seconds);
}

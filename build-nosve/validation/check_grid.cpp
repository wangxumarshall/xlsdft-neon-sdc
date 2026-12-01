#include "wrapper_sstructmg.h"
#include <HYPRE_utilities.h>
#include <cmath>
#include <iostream>
#include <iomanip>

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv); HYPRE_Init();
    int rank,size; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    constexpr int n=24; const int dims[3]={n,n,n}, lo[3]={rank*n/size,0,0}, hi[3]={(rank+1)*n/size-1,n-1,n-1};
    const double w[7]={0.,-1.5,0.15,-0.02,0.004,-0.001,0.0001};
    std::vector<double> stencil; double offsum=0.;
    for(int r=1;r<=6;++r) offsum+=6.*w[r];
    for(int z=-6;z<=6;++z) for(int y=-6;y<=6;++y) for(int x=-6;x<=6;++x) {
        int nz=(x!=0)+(y!=0)+(z!=0); if(nz>1) continue;
        stencil.push_back(nz?w[std::abs(x)+std::abs(y)+std::abs(z)]:1.-offsum);
    }
    double pc[7]={-1,-1,-1,7,-1,-1,-1};
    int status=0;
    for(bool periodic:{false,true}) for(std::string method:{"CG","GMRES"}) {
        bool periods[3]={periodic,periodic,periodic};
        auto exact=[&](int z,int y,int x) {
            if(!periodic && (x<0||x>=n||y<0||y>=n||z<0||z>=n)) return 0.;
            x=(x+n)%n; y=(y+n)%n; z=(z+n)%n;
            return std::sin(.23*x+.31*y)+std::cos(.27*z-.15*y)+.013*z;
        };
        std::vector<double> rhs, expected;
        for(int z=lo[0];z<=hi[0];++z) for(int y=0;y<n;++y) for(int x=0;x<n;++x) {
            double u=exact(z,y,x),b=(1.-offsum)*u;
            for(int j=1;j<=6;++j)
                b+=w[j]*(exact(z+j,y,x)+exact(z-j,y,x)+exact(z,y+j,x)+exact(z,y-j,x)+exact(z,y,x+j)+exact(z,y,x-j));
            rhs.push_back(b); expected.push_back(u);
        }
        std::vector<double> solution(rhs.size(),0.);
        TEST_CONFIG cfg; cfg.its_name=method;cfg.rtol=1e-11;
        SStructMG_wrapper<int,double,double,double> grid;
        grid.init(MPI_COMM_WORLD,dims,periods,nullptr,nullptr,lo,hi,stencil.data(),pc,cfg,false);
        int it=grid.solve(rhs.data(),solution.data());double error=0.;
        for(size_t j=0;j<rhs.size();++j) error=std::max(error,std::abs(solution[j]-expected[j]));
        MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        if(!rank) std::cout<<method<<" periodic="<<periodic<<" ranks="<<size<<" iterations="<<it<<" max_error="<<std::scientific<<error<<'\n';
        if(!(error<1e-8)) status=1;
    }
    HYPRE_Finalize();MPI_Finalize();return status;
}

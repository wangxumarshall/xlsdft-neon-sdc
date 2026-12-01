#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sdc_eigen {
inline bool pin(int cpu) {
    cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(cpu,&mask);
    return sched_setaffinity(0,sizeof(mask),&mask)==0;
}
struct RestoreMask {
    cpu_set_t original{};
    RestoreMask() {
        if(sched_getaffinity(0,sizeof(original),&original)) throw std::runtime_error("Cannot read eigen-checker affinity");
    }
    ~RestoreMask() { sched_setaffinity(0,sizeof(original),&original); }
};
inline int positive(const char* name,int fallback) {
    auto s=std::getenv(name);
    if(!s)return fallback;
    std::size_t end=0; int v=std::stoi(s,&end);
    if(v<1||end!=std::strlen(s))throw std::invalid_argument(name);
    return v;
}
inline std::array<int,4> placement(const cpu_set_t& permitted) {
    const auto raw=std::getenv("XLSDFT_EIGEN_CPUS");
    if(!raw)throw std::invalid_argument("XLSDFT_EIGEN_CPUS needs two controls, a candidate and an observer");
    std::istringstream in(raw);std::array<int,4> cpus{};
    for(std::size_t i=0;i<cpus.size();++i) {
        std::string token;if(!std::getline(in,token,','))throw std::invalid_argument("Missing eigen-checker CPU");
        std::size_t end=0;int c=std::stoi(token,&end);
        if(end!=token.size() || c<0 || c>=CPU_SETSIZE || !CPU_ISSET(c,&permitted) ||
           std::find(cpus.begin(),cpus.begin()+i,c)!=cpus.begin()+i)throw std::invalid_argument("Invalid eigen-checker CPU");
        cpus[i]=c;
    }
    if(in.peek()!=std::char_traits<char>::eof())throw std::invalid_argument("Extra eigen-checker CPU");
    return cpus;
}
template<class T> struct Output {
    std::vector<T> h,s,w;
    int begin=-1,end=-1,info=-1;
    explicit Output(std::size_t n):h(n*n),s(n*n),w(n) {}
};
struct Difference { const char* name=nullptr;std::size_t index=0;std::uint64_t reference=0,observed=0; };
template<class T>
Difference diff(const char* name,const T* a,const T* b,std::size_t size,std::size_t offset=0) {
    if(!std::memcmp(a,b,size*sizeof(T)))return {};
    std::size_t i=0;
    while(i<size&&!std::memcmp(a+i,b+i,sizeof(T)))++i;
    Difference d{name,offset+i,0,0};
    std::memcpy(&d.reference,a+i,sizeof(T));std::memcpy(&d.observed,b+i,sizeof(T));
    return d;
}
template<class T>
Difference compare(const Output<T>& a,const Output<T>& b,std::size_t n) {
    auto d=diff("eigenvalues",a.w.data(),b.w.data(),n);
    if(d.name)return d;
    for(std::size_t j=0;j<n;++j) {
        auto k=j*n;d=diff("cholesky-upper",a.s.data()+k,b.s.data()+k,j+1,k);
        if(d.name)return d;
    }
    return diff("eigenvectors",a.h.data(),b.h.data(),n*n);
}
template<class T> void dump(const std::filesystem::path& f,const std::vector<T>& v) {
    std::ofstream out(f,std::ios::binary);
    out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
    if(!out)throw std::runtime_error("Cannot save eigen-checker numerical evidence");
}
template<class T,class Solve>
void check(std::size_t n,const T* hp,const T* mp,Solve solve) {
    const char* directory=std::getenv("XLSDFT_EIGEN_RECHECK_DIR");
    if(!directory||!*directory)return;
    static std::atomic<unsigned long> seq{0};
    const auto event=seq++;
    if(event>=static_cast<unsigned long>(positive("XLSDFT_EIGEN_EVENTS",1)))return;
    int ranks=0;MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    auto blas=std::getenv("OPENBLAS_NUM_THREADS");
    if(ranks!=1 || omp_get_max_threads()!=1 || !blas || std::string(blas)!="1")
        throw std::runtime_error("Eigen-checker requires one MPI rank and one OpenMP/BLAS thread per solve");
    RestoreMask guard;const auto cpus=placement(guard.original);
    if(!pin(cpus[3]))throw std::runtime_error("Cannot pin eigen-checker observer");
    const int repeats=positive("XLSDFT_EIGEN_REPEATS",1);
    const auto dir=std::filesystem::path(directory);
    // LAPACK's UPLO=U declares only these entries as inputs. Initialize the unused halves identically.
    std::vector<T> h(n*n,T(0)),s(n*n,T(0));
    for(std::size_t j=0;j<n;++j) {
        std::copy_n(hp+j*n,j+1,h.data()+j*n);
        std::copy_n(mp+j*n,j+1,s.data()+j*n);
    }
    const auto prefix="eigen-"+std::to_string(event);
    dump(dir/(prefix+"-input-h.bin"),h);dump(dir/(prefix+"-input-s.bin"),s);
    std::ofstream log(dir/(prefix+".tsv"));
    if(!log)throw std::runtime_error("Cannot create eigen-checker log");
    log<<"iteration\tnstate\tcontrol0\tcontrol1\tcandidate\tobserver\tcheck\tcomponent\tindex\texpected_bits\tactual_bits\tinfo0\tinfo1\tinfo2\n";
    std::array<Output<T>,3> result{Output<T>(n),Output<T>(n),Output<T>(n)};
    bool saved=false;
    const auto mode=std::getenv("XLSDFT_EIGEN_SERIAL");
    const bool serial=mode && std::string(mode)=="1";
    for(int round=0;round<repeats;++round) {
        auto run=[&](int i) {
            auto& r=result[i];r.begin=r.end=-1;r.info=-1;
            if(!pin(cpus[i]))return;
            r.begin=sched_getcpu();
            std::copy(h.begin(),h.end(),r.h.begin());std::copy(s.begin(),s.end(),r.s.begin());
            r.info=solve(r.h.data(),r.s.data(),r.w.data());r.end=sched_getcpu();
        };
        if(serial) {
            for(int i=0;i<3;++i)run(i);
            if(!pin(cpus[3]))throw std::runtime_error("Cannot restore eigen-checker observer");
        } else {
            std::thread first(run,0),second(run,1),candidate(run,2);
            first.join();second.join();candidate.join();
        }
        const int observer=sched_getcpu();
        bool bound=observer==cpus[3],ok=true,finite=true;
        for(std::size_t i=0;i<result.size();++i) {
            const auto& r=result[i];bound&=r.begin==cpus[i]&&r.end==cpus[i];ok&=r.info==0;
            const auto finite_value=[](T x){return std::isfinite(x);};
            finite &= std::all_of(r.w.begin(),r.w.end(),finite_value) && std::all_of(r.h.begin(),r.h.end(),finite_value);
            for(std::size_t j=0;j<n && finite;++j)
                finite &= std::all_of(r.s.begin()+j*n,r.s.begin()+j*n+j+1,finite_value);
        }
        Difference d{};
        const char* state="MATCH";
        if(!bound)state="INVALID_AFFINITY";
        else if(!ok)state="LAPACK_INFO";
        else if(!finite)state="NONFINITE";
        else if((d=compare(result[0],result[1],n)).name)state="CONTROL_DISAGREEMENT";
        else if((d=compare(result[0],result[2],n)).name)state="CANDIDATE_DIFFERENCE";
        log<<round<<'\t'<<n<<'\t'<<result[0].begin<<'\t'<<result[1].begin<<'\t'<<result[2].begin<<'\t'<<observer<<'\t'
           <<state<<'\t'<<(d.name?d.name:"-")<<'\t'<<d.index<<'\t'<<std::hex<<d.reference<<'\t'<<d.observed
           <<std::dec<<'\t'<<result[0].info<<'\t'<<result[1].info<<'\t'<<result[2].info<<'\n';
        if(round==0 || (!saved && std::string(state)!="MATCH")) {
            const bool anomaly=std::string(state)!="MATCH";
            for(std::size_t i=0;i<(anomaly?result.size():1);++i) {
                const auto base=prefix+"-round"+std::to_string(round)+"-cpu"+std::to_string(cpus[i]);
                dump(dir/(base+"-w.bin"),result[i].w);dump(dir/(base+"-v.bin"),result[i].h);dump(dir/(base+"-u.bin"),result[i].s);
            }
            saved|=anomaly;
        }
        log.flush();if(!log)throw std::runtime_error("Cannot flush eigen-checker evidence");
    }
}
}

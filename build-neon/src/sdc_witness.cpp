#include "sdc_witness.h"
#include <openssl/evp.h>
#include <mpi.h>
#include <sched.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

namespace sdc_witness {
namespace {
struct Trace {
    std::string prefix;
    size_t sequence=0;
    FILE* log=nullptr;
    Trace() {
        const char* dir=std::getenv("XLSDFT_SDC_TRACE");
        if (!dir || !*dir) return;
        int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        prefix=std::string(dir)+"/rank"+std::to_string(rank);
        log=std::fopen((prefix+".tsv").c_str(),"wx");
        if (!log) throw std::runtime_error("Cannot create new SDC trace at "+prefix);
    }
    ~Trace() { if(log) std::fclose(log); }
};
Trace& writer() { static Trace t;return t; }
template<class T> void capture(const char* label,const T* values,size_t n) {
    auto& t=writer();
    if(!t.log) return;
    unsigned char digest[EVP_MAX_MD_SIZE]; unsigned int bytes=0;
    if(EVP_Digest(values,n*sizeof(T),digest,&bytes,EVP_sha256(),nullptr)!=1 || bytes!=32)
        throw std::runtime_error("SHA-256 failed");
    char hex[65];
    for(unsigned i=0;i<bytes;++i) std::sprintf(hex+2*i,"%02x",digest[i]);
    size_t nonfinite=0;
    for(size_t i=0;i<n;++i) nonfinite+=!std::isfinite(values[i]);
    const size_t id=t.sequence++;
    if(std::fprintf(t.log,"%zu\t%s\t%zu\t%zu\t%d\t%zu\t%s\n",id,label,sizeof(T),n,sched_getcpu(),nonfinite,hex)<0
       || std::fflush(t.log)) throw std::runtime_error("SDC trace write failed");
    const char* raw=std::getenv("XLSDFT_SDC_DUMP");
    if(raw && std::to_string(id)==raw) {
        const auto name=t.prefix+"-"+std::to_string(id)+".bin";
        FILE* f=std::fopen(name.c_str(),"wb");
        if(!f) throw std::runtime_error("Cannot open "+name);
        const size_t wrote=std::fwrite(values,sizeof(T),n,f);
        if(std::fclose(f) || wrote!=n) throw std::runtime_error("Incomplete "+name);
    }
}
}
void record(const char* label,const double* p,std::size_t n) { capture(label,p,n); }
void record(const char* label,const float* p,std::size_t n) { capture(label,p,n); }
}

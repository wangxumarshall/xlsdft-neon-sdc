#include <arm_neon.h>
#include <arm_acle.h>
#include <omp.h>
#include <sched.h>
#include <time.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <set>
#include <algorithm>
#include <cstdlib>

template<class T> inline T opaque(T x) { asm volatile("" : "+w"(x)); return x; }
inline unsigned input(unsigned x) { asm volatile("" : "+r"(x)); return x; }
template<class V,class S> inline bool all(V v, S expected) {
    for (unsigned i=0; i<sizeof(V)/sizeof(v[0]); ++i) if(v[i]!=expected) return false;
    return true;
}
struct alignas(128) Slot { unsigned count=0; };
const char *names[]={"fp/asimd-fma","fphp/asimdhp/asimdfhm","asimddp/asimdrdm","fcma/jscvt","aes/pmull","sha1/sha2/crc32","atomics","cpuid/dcpop","evtstrm"};
template<int phase> inline bool check(Slot& slot, unsigned i) {
    if constexpr (phase==0) {
        auto a=opaque(vdupq_n_f64(2.0)); auto b=opaque(vdupq_n_f32(3.0f));
        return all(vfmaq_f64(a,a,a),6.) && all(vfmaq_f32(b,b,b),12.f);
    } else if constexpr (phase==1) {
        auto a=opaque(vdupq_n_f16(2)); auto b=opaque(vdupq_n_f16(3)); float16_t t;
        asm volatile("fmul %h0,%h1,%h2":"=w"(t):"w"(a),"w"(b));
        return t==6 && all(vfmaq_f16(a,b,a),8) && all(vfmlalq_low_f16(vdupq_n_f32(1),a,b),7);
    } else if constexpr (phase==2) {
        auto a=opaque(vdupq_n_s8(3));auto b=opaque(vdupq_n_s8(-2));
        return all(vdotq_s32(vdupq_n_s32(1),a,b),-23) &&
               all(vqrdmlahq_s16(vdupq_n_s16(2),opaque(vdupq_n_s16(256)),opaque(vdupq_n_s16(4096))),34);
    } else if constexpr (phase==3) {
        float32x4_t a=opaque(float32x4_t{1,2,1,2}), b=opaque(float32x4_t{3,4,3,4});
        auto z=vcmlaq_rot90_f32(vcmlaq_f32(vdupq_n_f32(0),a,b),a,b);
        double x=opaque(7.25); int j;
        asm volatile("fjcvtzs %w0,%d1":"=r"(j):"w"(x));
        return j==7 && z[0]==-5 && z[1]==10 && z[2]==-5 && z[3]==10;
    } else if constexpr (phase==4) {
        auto z=opaque(vdupq_n_u8(0)); auto h=vaesmcq_u8(vaeseq_u8(z,z));
        poly128_t v=vmull_p64(input(3),input(5));
        return all(h,0x63) && v==15;
    } else if constexpr (phase==5) {
        auto a=opaque(vdupq_n_u32(1)); unsigned x=input(i);
        unsigned soft=x^0x71;
        for(int bit=0;bit<8;++bit) soft=(soft>>1)^((0u-(soft&1))&0xedb88320u);
        return vsha1h_u32(a[0])==0x40000000 && all(vsha256su0q_u32(a,a),0x02004001u)
                && __crc32b(x,0x71)==soft;
    } else if constexpr (phase==6) {
        unsigned old; const unsigned before=slot.count;
        asm volatile("ldadd %w[in],%w[out],[%[ptr]]":[out]"=&r"(old):[in]"r"(1u),[ptr]"r"(&slot.count):"memory");
        return old==before && slot.count==before+1;
    } else if constexpr (phase==7) {
        unsigned long midr; slot.count=i;
        asm volatile("mrs %0,midr_el1":"=r"(midr));
        asm volatile("dc cvap,%0\n\tdsb ish"::"r"(&slot.count):"memory");
        return ((midr>>4)&0xfff)==0xd01 && slot.count==i;
    } else {
        // Consume the local event, then wait for an independent wakeup. Interrupts can also wake WFE.
        asm volatile("sevl\n\twfe\n\twfe" ::: "memory");
        return true;
    }
}
double thread_time(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+t.tv_nsec*1e-9;}
template<int phase> bool measure(double seconds) {
    int workers=omp_get_max_threads();
    std::vector<int> core(workers,-1); std::vector<Slot> slots(workers);
    unsigned long long checks=0,errors=0;double consumed=0,started=0,finished=0;int count=0;
    #pragma omp parallel reduction(+:checks,errors,consumed)
    {
        int id=omp_get_thread_num(),cpu=sched_getcpu();
        #pragma omp single
        { started=omp_get_wtime(); count=omp_get_num_threads(); }
        double begin=thread_time();unsigned long long local=0;
        do {
            constexpr int batch=phase==8?8:256;
            for(int j=0;j<batch;++j) if(!check<phase>(slots[id],static_cast<unsigned>(local+j))) ++errors;
            local+=batch;
        } while(omp_get_wtime()-started<seconds);
        consumed+=thread_time()-begin;checks+=local;core[id]=cpu;
        if(sched_getcpu()!=cpu) ++errors;
        #pragma omp barrier
        #pragma omp single
        finished=omp_get_wtime();
    }
    const std::set<int> cpus(core.begin(),core.begin()+count);
    std::printf("%s,%d,%zu,%.3f,%.2f,%llu,%llu\n",names[phase],count,cpus.size(),finished-started,
       consumed/(finished-started),checks,errors);std::fflush(stdout);
    return cpus.size()==static_cast<unsigned>(workers) && errors==0;
}
int main(int argc,char** argv) {
    double sec=argc>1?std::atof(argv[1]):5.; bool ok=true;
    std::puts("phase,workers,unique_cpus,wall_sec,cpu_equivalents,checked_iterations,errors");
    ok &=measure<0>(sec);ok &=measure<1>(sec);ok &=measure<2>(sec);
    ok &=measure<3>(sec);ok &=measure<4>(sec);ok &=measure<5>(sec);ok &=measure<6>(sec);
    ok &=measure<7>(sec);ok &=measure<8>(sec);
    return ok?0:1;
}


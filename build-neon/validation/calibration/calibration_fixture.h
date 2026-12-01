// Compiled only in the disposable detector-calibration executable.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <sched.h>
namespace calibration {
inline unsigned long number(const char* name) {
    const char* s=std::getenv(name);
    return s?std::stoul(s):0;
}
inline const char* mode() {
    const char* s=std::getenv("XLSDFT_CAL_MODE");
    return s?s:"clean";
}
inline bool enabled(unsigned long event) {
    const char* cpu=std::getenv("XLSDFT_CAL_CPU");
    return event==number("XLSDFT_CAL_EVENT") && (!cpu || sched_getcpu()==std::stoi(cpu));
}
template<class T> std::uint64_t bits(T value) {
    std::uint64_t raw=0;
    std::memcpy(&raw,&value,sizeof(T));
    return raw;
}
template<class T> T changed(T value,bool nan=false) {
    if(nan) return std::numeric_limits<T>::quiet_NaN();
    unsigned char bytes[sizeof(T)];
    std::memcpy(bytes,&value,sizeof(T));
    const auto bit=number("XLSDFT_CAL_BIT");
    if(bit>=8*sizeof(T)) throw std::invalid_argument("calibration bit");
    bytes[bit/8]^=static_cast<unsigned char>(1u<<(bit%8));
    std::memcpy(&value,bytes,sizeof(T));
    return value;
}
template<class T> void band(unsigned long event,T* primary,T* checker,size_t nb,size_t n,const std::vector<size_t>& selected) {
    const std::string m=mode();
    if(!enabled(event) || (m!="primary" && m!="checker" && m!="common" && m!="both-nan")) return;
    const size_t b=number("XLSDFT_CAL_BAND"),i=number("XLSDFT_CAL_INDEX");
    if(b>=nb || i>=n) throw std::out_of_range("calibration band index");
    auto slot=std::find(selected.begin(),selected.end(),b);
    std::ofstream truth("calibration-planted.tsv",std::ios::app);
    truth<<event<<'\t'<<b<<'\t'<<i<<'\t'<<std::hex<<bits(primary[b*n+i])<<'\t';
    if(m!="checker") primary[b*n+i]=changed(primary[b*n+i],m=="both-nan");
    if(m!="primary") {
        if(slot==selected.end()) throw std::out_of_range("calibration checker band");
        size_t k=(slot-selected.begin())*n+i;
        const auto before=bits(checker[k]);
        checker[k]=changed(checker[k],m=="both-nan");
        truth<<bits(primary[b*n+i])<<'\t'<<before<<'\t'<<bits(checker[k]);
    } else {
        truth<<bits(primary[b*n+i]);
    }
    truth<<'\n';
}
template<class T> void witness(unsigned long event,const T*& values,size_t n,std::vector<T>& shadow) {
    const std::string m=mode();
    if(!enabled(event) || (m!="witness" && m!="witness-nan")) return;
    const size_t i=number("XLSDFT_CAL_INDEX");
    if(i>=n) throw std::out_of_range("calibration witness index");
    shadow.assign(values,values+n);
    shadow[i]=changed(shadow[i],m=="witness-nan");
    values=shadow.data();
}
}

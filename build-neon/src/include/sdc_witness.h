#pragma once
#include <cstddef>
namespace sdc_witness {
void record(const char* label,const double* data,std::size_t count);
void record(const char* label,const float* data,std::size_t count);
}

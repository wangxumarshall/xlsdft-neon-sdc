
#include "linalg.h"

#ifdef __ARM_FEATURE_SVE
#pragma message("Building linalg_sve_template.cpp.")
#include <arm_sve.h>

#define STR(x) #x
#define EXPAND(x) x

#if defined(USE_OPENMP)
    #define FOR_WHILE(init, condition, update, chunk) \
    _Pragma(STR(omp for schedule(static, EXPAND(chunk)) nowait)) \
    for (init; condition; update)
#else
    #define FOR_WHILE(init, condition, update, chunk) \
    for (init; condition; update)
#endif

#define SVE_TARGET __attribute__((target("sve")))

namespace Linalg {

template<class T>
struct sve_traits {
    static_assert(sizeof(T) == 0, "sve_traits is not implemented for this type");
};

template<>
struct sve_traits<float> {
    using sv_float__t = svfloat32_t;
    static inline uint64_t svcnt_() {static const uint64_t size = svcntw(); return size;}
    static inline svbool_t svwhilelt_b_(const uint64_t i, const uint64_t n) {return svwhilelt_b32(i, n);}
    static inline sv_float__t svdup_f_(const float x) {return svdup_f32(x);}
    static inline svbool_t svptrue_b_() {return svptrue_b32();}
    static inline float svaddv_f_(svbool_t pg, sv_float__t v) {return svaddv_f32(pg, v);}
};

template<>
struct sve_traits<double> {
    using sv_float__t = svfloat64_t;
    static inline uint64_t svcnt_() {static const uint64_t size = svcntd(); return size;}
    static inline svbool_t svwhilelt_b_(const uint64_t i, const uint64_t n) {return svwhilelt_b64(i, n);}
    static inline sv_float__t svdup_f_(const double x) {return svdup_f64(x);}
    static inline svbool_t svptrue_b_() {return svptrue_b64();}
    static inline double svaddv_f_(svbool_t pg, sv_float__t v) {return svaddv_f64(pg, v);}
};

template<typename T>
SVE_TARGET
T vector_sum(T const* const ptr, uint64_t const length, const MPI_Comm comm) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    #ifdef USE_OPENMP
        static T total_Sum;
        #pragma omp single nowait
        total_Sum = T(0);
        sv_float__t vSum = traits::svdup_f_(T(0));
        FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
            svbool_t pg = traits::svwhilelt_b_(i, length);
            sv_float__t v = svld1(pg, ptr + i);
            vSum = svadd_m(pg, vSum, v);
        }
        T local_Sum = traits::svaddv_f_(traits::svptrue_b_(), vSum);
        #pragma omp barrier
        #pragma omp atomic
        total_Sum += local_Sum;
        #pragma omp barrier
    #else
        sv_float__t vSum = traits::svdup_f_(T(0));
        for (uint64_t i = 0; i < length; i += svcnt) {
            svbool_t pg = traits::svwhilelt_b_(i, length);
            sv_float__t v = svld1(pg, ptr + i);
            vSum = svadd_m(pg, vSum, v);
        }
        T total_Sum = traits::svaddv_f_(traits::svptrue_b_(), vSum);
    #endif

    if (comm == MPI_COMM_NULL) return total_Sum;

    #ifdef USE_OPENMP
        #pragma omp master
    #endif
    MPI_Allreduce(MPI_IN_PLACE, &total_Sum, 1, get_mpi_datatype<T>(), MPI_SUM, comm);
    #ifdef USE_OPENMP
        #pragma omp barrier
    #endif
    return total_Sum;
}
template SVE_TARGET float vector_sum<float>(float const* const ptr, uint64_t const length, const MPI_Comm comm);
template SVE_TARGET double vector_sum<double>(double const* const ptr, uint64_t const length, const MPI_Comm comm);

template<typename T>
SVE_TARGET
T vector_norm_square_sum(T const* const ptr, uint64_t const length, const MPI_Comm comm) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    #ifdef USE_OPENMP
        static T total_Sum;
        #pragma omp single nowait
        total_Sum = T(0);
        sv_float__t vSum = traits::svdup_f_(T(0));
        FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
            svbool_t pg = traits::svwhilelt_b_(i, length);
            sv_float__t v = svld1(pg, ptr + i);
            vSum = svmla_m(pg, vSum, v, v);
        }
        T local_Sum = traits::svaddv_f_(traits::svptrue_b_(), vSum);
        #pragma omp barrier
        #pragma omp atomic
        total_Sum += local_Sum;
        #pragma omp barrier
    #else
        sv_float__t vSum = traits::svdup_f_(T(0));
        for (uint64_t i = 0; i < length; i += svcnt) {
            svbool_t pg = traits::svwhilelt_b_(i, length);
            sv_float__t v = svld1(pg, ptr + i);
            vSum = svmla_m(pg, vSum, v, v);
        }
        T total_Sum = traits::svaddv_f_(traits::svptrue_b_(), vSum);
    #endif

    if (comm == MPI_COMM_NULL) return total_Sum;

    #ifdef USE_OPENMP
        #pragma omp master
    #endif
    MPI_Allreduce(MPI_IN_PLACE, &total_Sum, 1, get_mpi_datatype<T>(), MPI_SUM, comm);
    #ifdef USE_OPENMP
        #pragma omp barrier
    #endif
    return total_Sum;
}
template SVE_TARGET float vector_norm_square_sum<float>(float const* const ptr, uint64_t const length, const MPI_Comm comm);
template SVE_TARGET double vector_norm_square_sum<double>(double const* const ptr, uint64_t const length, const MPI_Comm comm);

template<typename T>
SVE_TARGET
T vector_dot_product(T const* const ptr_A, T const* const ptr_B, uint64_t const length, const MPI_Comm comm) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    #ifdef USE_OPENMP
        static T total_Sum;
        #pragma omp single nowait
        total_Sum = T(0);
        sv_float__t vSum = traits::svdup_f_(T(0));
        FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
            svbool_t pg = traits::svwhilelt_b_(i, length);
            sv_float__t vA = svld1(pg, ptr_A + i);
            sv_float__t vB = svld1(pg, ptr_B + i);
            vSum = svmla_m(pg, vSum, vA, vB);
        }
        T local_Sum = traits::svaddv_f_(traits::svptrue_b_(), vSum);
        #pragma omp barrier
        #pragma omp atomic
        total_Sum += local_Sum;
        #pragma omp barrier
    #else
        sv_float__t vSum = traits::svdup_f_(T(0));
        for (uint64_t i = 0; i < length; i += svcnt) {
            svbool_t pg = traits::svwhilelt_b_(i, length);
            sv_float__t vA = svld1(pg, ptr_A + i);
            sv_float__t vB = svld1(pg, ptr_B + i);
            vSum = svmla_m(pg, vSum, vA, vB);
        }
        T total_Sum = traits::svaddv_f_(traits::svptrue_b_(), vSum);
    #endif

    if (comm == MPI_COMM_NULL) return total_Sum;

    #ifdef USE_OPENMP
        #pragma omp master
    #endif
    MPI_Allreduce(MPI_IN_PLACE, &total_Sum, 1, get_mpi_datatype<T>(), MPI_SUM, comm);
    #ifdef USE_OPENMP
        #pragma omp barrier
    #endif
    return total_Sum;
}
template SVE_TARGET float vector_dot_product<float>(float const* const ptr_A, float const* const ptr_B, uint64_t const length, const MPI_Comm comm);
template SVE_TARGET double vector_dot_product<double>(double const* const ptr_A, double const* const ptr_B, uint64_t const length, const MPI_Comm comm);

template<typename T>
SVE_TARGET
void vector_norm_square(T* const out_ptr, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svmul_m(pg, vOut, vOut);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void vector_norm_square<float>(float* const out_ptr, const uint64_t length);
template SVE_TARGET void vector_norm_square<double>(double* const out_ptr, const uint64_t length);

template<typename T>
SVE_TARGET
void vector_norm_square(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes = svmul_m(pg, vA, vA);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void vector_norm_square<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length);
template SVE_TARGET void vector_norm_square<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length);

template<typename T>
SVE_TARGET
void vector_norm_square(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length, const T alpha) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vSq = svmul_m(pg, vA, vA);
        sv_float__t vRes = svmul_m(pg, vSq, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void vector_norm_square<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length, const float alpha);
template SVE_TARGET void vector_norm_square<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length, const double alpha);

template<typename T>
SVE_TARGET
void accumulate_vector_norm_square(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length, const T alpha) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA   = svld1(pg, ptr_A + i);
        sv_float__t vSq  = svmul_m(pg, vA, vA);
        sv_float__t vRes = svmla_m(pg, vOut, vSq, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_vector_norm_square<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length, const float alpha);
template SVE_TARGET void accumulate_vector_norm_square<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length, const double alpha);

template<typename T>
SVE_TARGET
void set_value_general(T* const __restrict__ out_ptr, const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    sv_float__t vnum = traits::svdup_f_(num);
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        svst1(pg, out_ptr + i, vnum);
    }
    return;
}
template SVE_TARGET void set_value_general<float>(float* const out_ptr, const float num, const uint64_t length);
template SVE_TARGET void set_value_general<double>(double* const out_ptr, const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void set_value_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        svst1(pg, out_ptr + i, vA);
    }
    return;
}
template SVE_TARGET void set_value_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length);
template SVE_TARGET void set_value_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_plus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes = svadd_m(pg, vOut, vA);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_plus_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length);
template SVE_TARGET void hadamard_plus_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_minus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes = svsub_m(pg, vOut, vA);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_minus_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length);
template SVE_TARGET void hadamard_minus_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes = svmul_m(pg, vOut, vA);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_divide_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes = svdiv_m(pg, vOut, vA);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_divide_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length);
template SVE_TARGET void hadamard_divide_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length, T const alpha) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes = svmul_m(pg, vOut, vA);
        vRes = svmul_m(pg, vRes, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length, float const alpha);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length, double const alpha);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length, T const alpha, T const beta) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes1 = svmul_m(pg, vOut, vA);
        sv_float__t vRes = svmla_m(pg, svmul_m(pg, vOut, beta), vRes1, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length, float const alpha, float const beta);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length, double const alpha, double const beta);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const uint64_t length,
                                T const alpha, T const beta, T const gamma) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    sv_float__t vGamma = traits::svdup_f_(gamma);
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vRes1 = svmul_m(pg, vOut, vA);
        sv_float__t vRes = svmla_m(pg, svmla_m(pg, vGamma,vOut, beta), vRes1, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, const uint64_t length,
                                                        float const alpha, float const beta, float const gamma);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, const uint64_t length,
                                                        double const alpha, double const beta, double const gamma);

template<typename T>
SVE_TARGET
void hadamard_plus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svadd_m(pg, vA, vB);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_plus_general<float>(float* const out_ptr, float const* const ptr_A, float const* const ptr_B, const uint64_t length);
template SVE_TARGET void hadamard_plus_general<double>(double* const out_ptr, double const* const ptr_A, double const* const ptr_B, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_minus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svsub_m(pg, vA, vB);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_minus_general<float>(float* const out_ptr, float const* const ptr_A, float const* const ptr_B, const uint64_t length);
template SVE_TARGET void hadamard_minus_general<double>(double* const out_ptr, double const* const ptr_A, double const* const ptr_B, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svmul_m(pg, vA, vB);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, float const* const ptr_B, const uint64_t length);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, double const* const ptr_B, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_divide_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svdiv_m(pg, vA, vB);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_divide_general<float>(float* const out_ptr, float const* const ptr_A, float const* const ptr_B, const uint64_t length);
template SVE_TARGET void hadamard_divide_general<double>(double* const out_ptr, double const* const ptr_A, double const* const ptr_B, const uint64_t length);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, T const* const __restrict__ ptr_B, const uint64_t length, T const alpha) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svmul_m(pg, vA, vB);
        vRes = svmul_m(pg, vRes, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, float const* const ptr_B, const uint64_t length, float const alpha);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, double const* const ptr_B, const uint64_t length, double const alpha);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, T const* const __restrict__ ptr_B, const uint64_t length, T const alpha, T const beta) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vAB = svmul_m(pg, vA, vB);
        sv_float__t vRes = svmla_m(pg, svmul_m(pg, vAB, alpha), vOut, beta);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, float const* const ptr_B, const uint64_t length, float const alpha, float const beta);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, double const* const ptr_B, const uint64_t length, double const alpha, double const beta);

template<typename T>
SVE_TARGET
void hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, T const* const __restrict__ ptr_B, const uint64_t length, T const alpha, T const beta, T const gamma) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    sv_float__t vGamma = traits::svdup_f_(gamma);
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vAB = svmul_m(pg, vA, vB);
        sv_float__t vRes = svmla_m(pg, svmla_m(pg, vGamma, vAB, alpha), vOut, beta);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A, float const* const ptr_B, const uint64_t length, float const alpha, float const beta, float const gamma);
template SVE_TARGET void hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A, double const* const ptr_B, const uint64_t length, double const alpha, double const beta, double const gamma);

template<typename T>
SVE_TARGET
void accumulate_hadamard_plus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svadd_m(pg, vA, vB);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vRes = svadd_m(pg, vRes, vOut);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_hadamard_plus_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                float const* const ptr_B, const uint64_t length);
template SVE_TARGET void accumulate_hadamard_plus_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                double const* const ptr_B, const uint64_t length);

template<typename T>
SVE_TARGET
void accumulate_hadamard_minus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svsub_m(pg, vA, vB);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vRes = svadd_m(pg, vRes, vOut);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_hadamard_minus_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                float const* const ptr_B, const uint64_t length);
template SVE_TARGET void accumulate_hadamard_minus_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                double const* const ptr_B, const uint64_t length);

template<typename T>
SVE_TARGET
void accumulate_hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vRes = svmla_m(pg, vOut, vA, vB);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                float const* const ptr_B, const uint64_t length);
template SVE_TARGET void accumulate_hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                double const* const ptr_B, const uint64_t length);

template<typename T>
SVE_TARGET
void accumulate_hadamard_divide_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        T const* const __restrict__ ptr_B, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vRes = svdiv_m(pg, vA, vB);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vRes = svadd_m(pg, vRes, vOut);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_hadamard_divide_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                float const* const ptr_B, const uint64_t length);
template SVE_TARGET void accumulate_hadamard_divide_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                double const* const ptr_B, const uint64_t length);


template<typename T>
SVE_TARGET
void accumulate_hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        T const* const __restrict__ ptr_B, const uint64_t length, T const alpha) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vAB = svmul_m(pg, vA, vB);
        sv_float__t vRes = svmla_m(pg, vOut, vAB, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                float const* const ptr_B, const uint64_t length, float const alpha);
template SVE_TARGET void accumulate_hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                double const* const ptr_B, const uint64_t length, double const alpha);

template<typename T>
SVE_TARGET
void accumulate_hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        T const* const __restrict__ ptr_B, const uint64_t length,
                                        T const alpha, T const beta) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    sv_float__t vBeta_p1 = traits::svdup_f_(beta + T(1.0));
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vAB = svmul_m(pg, vA, vB);
        sv_float__t vRes = svmla_m(pg, svmul_m(pg, vOut, vBeta_p1), vAB, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                float const* const ptr_B, const uint64_t length,
                                                                float const alpha, float const beta);
template SVE_TARGET void accumulate_hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                double const* const ptr_B, const uint64_t length,
                                                                double const alpha, double const beta);

template<typename T>
SVE_TARGET
void accumulate_hadamard_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        T const* const __restrict__ ptr_B, const uint64_t length,
                                        T const alpha, T const beta, T const gamma) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    sv_float__t vBeta_p1 = traits::svdup_f_(beta + T(1.0));
    sv_float__t vGamma = traits::svdup_f_(gamma);
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vAB = svmul_m(pg, vA, vB);
        sv_float__t vRes = svmla_m(pg, svmla_m(pg, vGamma, vOut, vBeta_p1), vAB, alpha);
        svst1(pg, out_ptr + i, vRes);
    }
    return;
}
template SVE_TARGET void accumulate_hadamard_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                float const* const ptr_B, const uint64_t length,
                                                                float const alpha, float const beta, float const gamma);
template SVE_TARGET void accumulate_hadamard_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                double const* const ptr_B, const uint64_t length,
                                                                double const alpha, double const beta, double const gamma);

template<typename T>
SVE_TARGET
void scalar_plus_general(T* const __restrict__ out_ptr, const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svadd_m(pg, vOut, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_plus_general<float>(float* const out_ptr, const float num, const uint64_t length);
template SVE_TARGET void scalar_plus_general<double>(double* const out_ptr, const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void scalar_minus_general(T* const __restrict__ out_ptr, const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svsub_m(pg, vOut, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_minus_general<float>(float* const out_ptr, const float num, const uint64_t length);
template SVE_TARGET void scalar_minus_general<double>(double* const out_ptr, const double num, const uint64_t length);

template<typename T1, typename T2>
SVE_TARGET
void scalar_product_general(T1* const __restrict__ out_ptr, const T2 num, const uint64_t length) {
    using traits = sve_traits<T1>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svmul_m(pg, vOut, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, const float num, const uint64_t length);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void scalar_divide_general(T* const __restrict__ out_ptr, const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svdiv_m(pg, vOut, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_divide_general<float>(float* const out_ptr, const float num, const uint64_t length);
template SVE_TARGET void scalar_divide_general<double>(double* const out_ptr, const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void scalar_product_general(T* const __restrict__ out_ptr, const T num, const uint64_t length, T const* const __restrict__ ptr_B) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        vOut = svmla_m(pg, vB, vOut, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, const float num, const uint64_t length, float const* const ptr_B);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, const double num, const uint64_t length, double const* const ptr_B);

template<typename T1, typename T2>
SVE_TARGET
void scalar_product_general(T1* const __restrict__ out_ptr, const T2 num, const uint64_t length, T1 const* const __restrict__ ptr_B, T2 const beta) {
    using traits = sve_traits<T1>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        vOut = svmla_m(pg, svmul_m(pg, vB, beta), vOut, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, const float num, const uint64_t length, float const* const ptr_B, float const beta);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, const double num, const uint64_t length, double const* const ptr_B, double const beta);

template<typename T>
SVE_TARGET
void scalar_product_general(T* const __restrict__ out_ptr, const T num, const uint64_t length, T const* const __restrict__ ptr_B, T const beta, T const gamma) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    sv_float__t vGamma = traits::svdup_f_(gamma);
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        vOut = svmla_m(pg, svmla_m(pg, vGamma, vB, beta), vOut, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, const float num, const uint64_t length, float const* const ptr_B, float const beta, float const gamma);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, const double num, const uint64_t length, double const* const ptr_B, double const beta, double const gamma);

template<typename T>
SVE_TARGET
void scalar_plus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vOut = svadd_m(pg, vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_plus_general<float>(float* const out_ptr, float const* const ptr_A, const float num, const uint64_t length);
template SVE_TARGET void scalar_plus_general<double>(double* const out_ptr, double const* const ptr_A, const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void scalar_minus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vOut = svsub_m(pg, vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_minus_general<float>(float* const out_ptr, float const* const ptr_A, const float num, const uint64_t length);
template SVE_TARGET void scalar_minus_general<double>(double* const out_ptr, double const* const ptr_A, const double num, const uint64_t length);

template<typename T1, typename T2>
SVE_TARGET
void scalar_product_general(T1* const __restrict__ out_ptr, T1 const* const __restrict__ ptr_A, const T2 num, const uint64_t length) {
    using traits = sve_traits<T1>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vOut = svmul_m(pg, vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, float const* const ptr_A, const float num, const uint64_t length);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, double const* const ptr_A, const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void scalar_divide_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vOut = svdiv_m(pg, vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_divide_general<float>(float* const out_ptr, float const* const ptr_A, const float num, const uint64_t length);
template SVE_TARGET void scalar_divide_general<double>(double* const out_ptr, double const* const ptr_A, const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void scalar_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const T num, const uint64_t length, T const* const __restrict__ ptr_B) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svmla_m(pg, vB, vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, float const* const ptr_A, const float num, const uint64_t length, float const* const  ptr_B);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, double const* const ptr_A, const double num, const uint64_t length, double const* const  ptr_B);

template<typename T>
SVE_TARGET
void scalar_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const T num, const uint64_t length, T const* const __restrict__ ptr_B, T const beta) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svmla_m(pg, svmul_m(pg, vB, beta), vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, float const* const ptr_A, const float num, const uint64_t length, float const* const  ptr_B, float const beta);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, double const* const ptr_A, const double num, const uint64_t length, double const* const  ptr_B, double const beta);

template<typename T>
SVE_TARGET
void scalar_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A, const T num, const uint64_t length,
                            T const* const __restrict__ ptr_B, T const beta, T const gamma) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    sv_float__t vGamma = traits::svdup_f_(gamma);
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svmla_m(pg, svmla_m(pg, vGamma, vB, beta), vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void scalar_product_general<float>(float* const out_ptr, float const* const ptr_A, const float num, const uint64_t length, float const* const  ptr_B, float const beta, float const gamma);
template SVE_TARGET void scalar_product_general<double>(double* const out_ptr, double const* const ptr_A, const double num, const uint64_t length, double const* const  ptr_B, double const beta, double const gamma);

template<typename T>
SVE_TARGET
void accumulate_scalar_plus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                            const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        vA = svadd_m(pg, vA, num);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svadd_m(pg, vOut, vA);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void accumulate_scalar_plus_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                const float num, const uint64_t length);
template SVE_TARGET void accumulate_scalar_plus_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void accumulate_scalar_minus_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                            const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        vA = svsub_m(pg, vA, num);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svadd_m(pg, vOut, vA);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void accumulate_scalar_minus_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                const float num, const uint64_t length);
template SVE_TARGET void accumulate_scalar_minus_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                const double num, const uint64_t length);

template<typename T1, typename T2>
SVE_TARGET
void accumulate_scalar_product_general(T1* const __restrict__ out_ptr, T1 const* const __restrict__ ptr_A,
                                        const T2 num, const uint64_t length) {
    using traits = sve_traits<T1>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svmla_m(pg, vOut, vA, num);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void accumulate_scalar_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                const float num, const uint64_t length);
template SVE_TARGET void accumulate_scalar_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void accumulate_scalar_divide_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                            const T num, const uint64_t length) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        vA = svdiv_m(pg, vA, num);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svadd_m(pg, vOut, vA);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void accumulate_scalar_divide_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                const float num, const uint64_t length);
template SVE_TARGET void accumulate_scalar_divide_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                const double num, const uint64_t length);

template<typename T>
SVE_TARGET
void accumulate_scalar_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                            const T num, const uint64_t length, T const* const ptr_B) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svmla_m(pg, vOut, vA, num);
        vOut = svadd_m(pg, vOut, vB);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void accumulate_scalar_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                const float num, const uint64_t length, float const* const ptr_B);
template SVE_TARGET void accumulate_scalar_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                const double num, const uint64_t length, double const* const ptr_B);

template<typename T>
SVE_TARGET
void accumulate_scalar_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                            const T num, const uint64_t length, T const* const ptr_B, T const beta) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svmla_m(pg, vOut, vA, num);
        vOut = svmla_m(pg, vOut, vB, beta);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void accumulate_scalar_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                const float num, const uint64_t length, float const* const ptr_B, float const beta);
template SVE_TARGET void accumulate_scalar_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                const double num, const uint64_t length, double const* const ptr_B, double const beta);

template<typename T>
SVE_TARGET
void accumulate_scalar_product_general(T* const __restrict__ out_ptr, T const* const __restrict__ ptr_A,
                                        const T num, const uint64_t length, T const* const ptr_B,
                                        T const beta, T const gamma) {
    using traits = sve_traits<T>;
    using sv_float__t = typename traits::sv_float__t;
    const uint64_t svcnt = traits::svcnt_();
    FOR_WHILE (uint64_t i = 0, i < length, i += svcnt, (length - 1)/(omp_get_num_threads() * svcnt) + 1) {
        svbool_t pg = traits::svwhilelt_b_(i, length);
        sv_float__t vA = svld1(pg, ptr_A + i);
        sv_float__t vB = svld1(pg, ptr_B + i);
        sv_float__t vOut = svld1(pg, out_ptr + i);
        vOut = svmla_m(pg, vOut, vA, num);
        vOut = svmla_m(pg, vOut, vB, beta);
        vOut = svadd_m(pg, vOut, gamma);
        svst1(pg, out_ptr + i, vOut);
    }
    return;
}
template SVE_TARGET void accumulate_scalar_product_general<float>(float* const out_ptr, float const* const ptr_A,
                                                                const float num, const uint64_t length, float const* const ptr_B,
                                                                float const beta, float const gamma);
template SVE_TARGET void accumulate_scalar_product_general<double>(double* const out_ptr, double const* const ptr_A,
                                                                const double num, const uint64_t length, double const* const ptr_B,
                                                                double const beta, double const gamma);



} //Linalg

#undef FOR_WHILE
#undef SVE_TARGET
#undef STR
#undef EXPAND

#endif //__ARM_FEATURE_SVE

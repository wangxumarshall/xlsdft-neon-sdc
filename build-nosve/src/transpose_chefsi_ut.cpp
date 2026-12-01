#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "chefsi_layout.h"
#include "transpose.h"

namespace {

void untile_rotation_ref(const size_t M, const size_t K, double* out,
                         const double* in) {
  for (size_t g = 0; g < K; ++g) {
    for (size_t b = 0; b < M; ++b) {
      const size_t gb = g / 16;
      const size_t gl = g % 16;
      out[g + b * K] = in[gb * M * 16 + b * 16 + gl];
    }
  }
}

void transpose_scalar_ref(const size_t M, const size_t K, const size_t K_IN,
                          double* __restrict__ out,
                          const double* __restrict__ in) {
  const size_t KL = K_IN / NT;
  for (size_t gb = 0; gb < (K_IN + 15) / 16; ++gb) {
    const size_t g0 = gb * 16;
    for (size_t b = 0; b < M; ++b) {
      for (size_t gl = 0; gl < 16; ++gl) {
        const size_t g = g0 + gl;
        if (g >= K_IN) {
          out[gb * M * 16 + b * 16 + gl] = 0.0;
          continue;
        }
        const size_t tid = g % NT;
        const size_t ploc = g / NT;
        const size_t bt = b / 16;
        const size_t bl = b % 16;
        const double* src =
            in + tid * (M / 16) * KL * 16 + bt * KL * 16 + ploc * 16;
        out[gb * M * 16 + b * 16 + gl] = src[bl];
      }
    }
  }
}

int run_case(const size_t M, const size_t K) {
  const size_t k_in = chefsi_layout::k_in(K);
  const size_t k_out = chefsi_layout::k_out(K);
  const size_t in_elems = static_cast<size_t>(NT) * (M / 16) * (k_in / NT) * 16;
  const size_t out_elems = (k_out / 16) * M * 16;

  double* nat = new double[M * K];
  double* nat_ref = new double[M * K];
  double* nat_out = new double[M * K];
  double* packed_in = new double[in_elems];
  double* packed_out = new double[out_elems];
  double* packed_ref = new double[out_elems];

  for (size_t i = 0; i < M * K; ++i) {
    nat[i] = static_cast<double>(rand()) / RAND_MAX;
  }

  chefsi_layout::tile_16t(M, K, packed_in, nat);
  std::memset(packed_out, 0, out_elems * sizeof(double));
  std::memset(packed_ref, 0, out_elems * sizeof(double));
  transpose_16t_to_16(M, K, packed_out, packed_in);
  transpose_scalar_ref(M, K, k_in, packed_ref, packed_in);
  chefsi_layout::untile_16t(M, K, nat_ref, packed_in);
  untile_rotation_ref(M, K, nat_out, packed_out);

  int packed_errors = 0;
  double packed_max = 0.0;
  for (size_t i = 0; i < out_elems; ++i) {
    const double err = std::fabs(packed_out[i] - packed_ref[i]);
    if (err > 1e-12) {
      ++packed_errors;
    }
    packed_max = std::max(packed_max, err);
  }

  int errors = 0;
  double max_err = 0.0;
  size_t arg_g = 0;
  size_t arg_b = 0;
  int gl_hist[16] = {};
  for (size_t g = 0; g < K; ++g) {
    for (size_t b = 0; b < M; ++b) {
      const double ref = nat_ref[g + b * K];
      const double got = nat_out[g + b * K];
      const double err = std::fabs(ref - got);
      if (err > 1e-12) {
        ++errors;
        ++gl_hist[g % 16];
      }
      if (err > max_err) {
        max_err = err;
        arg_g = g;
        arg_b = b;
      }
    }
  }

  std::cout << "transpose_chefsi_ut K=" << K << " M=" << M << " k_in=" << k_in
            << " k_out=" << k_out << " packed_err=" << packed_errors << '/'
            << out_elems << " packed_max=" << packed_max << " nat_err=" << errors
            << '/' << M * K << " nat_max=" << max_err << " arg(g,b)=(" << arg_g
            << ',' << arg_b << ") g%16=" << arg_g % 16 << std::endl;
  for (int gl = 0; gl < 16; ++gl) {
    if (gl_hist[gl]) {
      std::cout << "  gl=" << gl << " errors=" << gl_hist[gl] << std::endl;
    }
  }

  delete[] nat;
  delete[] nat_ref;
  delete[] nat_out;
  delete[] packed_in;
  delete[] packed_out;
  delete[] packed_ref;
  return (errors == 0 && packed_errors == 0) ? 0 : 1;
}

}  // namespace

int main() {
  int rc = 0;
  rc |= run_case(32, 512);
  rc |= run_case(32, 480);
  return rc;
}

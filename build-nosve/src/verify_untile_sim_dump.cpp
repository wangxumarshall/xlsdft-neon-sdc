#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

#include "chefsi_layout.h"

namespace {

bool read_tile16(const char* path, size_t& K, size_t& M, size_t& n,
                 std::vector<double>& packed) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return false;
  }
  char magic[8];
  std::uint64_t hdr[3];
  in.read(magic, 8);
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (std::string(magic, 8) != "CHEFT16P") {
    return false;
  }
  K = hdr[0];
  M = hdr[1];
  n = hdr[2];
  packed.resize(n);
  in.read(reinterpret_cast<char*>(packed.data()), sizeof(double) * n);
  return static_cast<bool>(in);
}

bool read_nat(const char* path, size_t& K, size_t& M, std::vector<double>& nat) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return false;
  }
  char magic[8];
  std::uint64_t hdr[2];
  in.read(magic, 8);
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (std::string(magic, 8) != "CHEFSIPS") {
    return false;
  }
  K = hdr[0];
  M = hdr[1];
  nat.resize(K * M);
  in.read(reinterpret_cast<char*>(nat.data()), sizeof(double) * K * M);
  return static_cast<bool>(in);
}

double max_err(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

}  // namespace

int main() {
  const char* tile16 =
      "/tmp/chefsi_debug_sim/opt_after_rotate_psi_out_tile16.psi.bin";
  const char* ref_nat =
      "/tmp/chefsi_debug_sim/ref_after_rotate_psi_out_nat.psi.bin";
  const char* opt_nat_dbg =
      "/tmp/chefsi_debug_sim/opt_after_rotate_psi_out_nat.psi.bin";

  size_t K = 0, M = 0, n = 0;
  std::vector<double> packed;
  if (!read_tile16(tile16, K, M, n, packed)) {
    std::printf("FAIL read tile16 %s\n", tile16);
    return 1;
  }

  std::vector<double> nat_ref(K * M), nat_opt(K * M), nat_prod(K * M);
  chefsi_layout::untile_16_ref(M, K, nat_ref.data(), packed.data());
  chefsi_layout::untile_16_opt(M, K, nat_opt.data(), packed.data());
  chefsi_layout::untile_16_production(M, K, nat_prod.data(), packed.data());

  const double ref_vs_opt = max_err(nat_ref, nat_opt);
  const double prod_vs_ref = max_err(nat_prod, nat_ref);
  std::printf("sim_dump K=%zu M=%zu k_out=%zu wf_stride=%zu\n", K, M,
              chefsi_layout::k_out(K), chefsi_layout::wf_stride(K, M));
  std::printf("untile_16_ref vs untile_16_opt max_err=%g\n", ref_vs_opt);
  std::printf("untile_16_production vs ref max_err=%g\n", prod_vs_ref);

  size_t Kr = 0, Mr = 0, Ko = 0, Mo = 0;
  std::vector<double> dbg_ref, dbg_opt;
  if (read_nat(ref_nat, Kr, Mr, dbg_ref) && read_nat(opt_nat_dbg, Ko, Mo, dbg_opt)) {
    std::printf("debug ref_nat vs untile_ref max_err=%g\n",
                max_err(dbg_ref, nat_ref));
    std::printf("debug opt_nat vs untile_opt max_err=%g\n",
                max_err(dbg_opt, nat_opt));
    std::printf("debug ref_nat vs debug opt_nat max_err=%g\n",
                max_err(dbg_ref, dbg_opt));
  } else {
    std::printf("WARN missing debug nat dumps\n");
  }

  return (ref_vs_opt < 1e-12 && prod_vs_ref < 1e-12) ? 0 : 1;
}

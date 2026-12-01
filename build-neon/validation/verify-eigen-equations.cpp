// Check matrices saved by eigen-replay.py. Link with the LAPACK already used by XLSDFT.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void dsyev_(const char*, const char*, const int*, double*, const int*,
                       double*, double*, const int*, int*);
using Values = std::vector<double>;
using Wide = std::vector<long double>;

Values read(const std::string& path, size_t expected = 0) {
    const auto bytes = std::filesystem::file_size(path);
    if (bytes == 0 || bytes % sizeof(double) || (expected && bytes / sizeof(double) != expected))
        throw std::runtime_error("Unexpected array size in " + path);
    Values v(bytes / sizeof(double));
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(v.data()), bytes))
        throw std::runtime_error("Unable to read " + path);
    return v;
}

void require_finite(long double x) {
    if (!std::isfinite(x)) throw std::runtime_error("Nonfinite value in defined input or arithmetic");
}

// Only the saved upper triangle of H and S is mathematically defined.
void symmetrize(Values& a, size_t n) {
    for (size_t col = 0; col < n; ++col)
        for (size_t row = 0; row <= col; ++row) {
            require_finite(a[row + col*n]);
            a[col + row*n] = a[row + col*n];
        }
}

Values spectrum(Values a, int n) {
    Values values(n);
    int info, lwork = -1;
    double query;
    dsyev_("N", "U", &n, a.data(), &n, values.data(), &query, &lwork, &info);
    if (info) throw std::runtime_error("DSYEV workspace query failed");
    lwork = static_cast<int>(query);
    Values work(lwork);
    dsyev_("N", "U", &n, a.data(), &n, values.data(), work.data(), &lwork, &info);
    if (info) throw std::runtime_error("DSYEV failed");
    for (double value : values) require_finite(value);
    return values;
}

struct Maximum {
    long double value = 0;
    size_t row = 0, col = 0;
    void update(long double x, size_t i, size_t j) {
        require_finite(x);
        if (x > value) { value = x; row = i; col = j; }
    }
};

long double ratio(long double diff, long double scale) {
    return scale == 0 && diff == 0 ? 0 : diff / scale;
}

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "Usage: verify-eigen-equations /path/to/eigen-EVENT controlCPU\n";
        return 2;
    }
    const std::string prefix(argv[1]), out = prefix + "-round0-cpu" + argv[2];
    const auto w = read(out + "-w.bin");
    const size_t n = w.size();
    if (n > static_cast<size_t>(std::numeric_limits<int>::max()) || n > std::numeric_limits<size_t>::max()/n)
        throw std::runtime_error("Unsupported matrix order");
    auto h = read(prefix + "-input-h.bin", n*n);
    auto s = read(prefix + "-input-s.bin", n*n);
    const auto v = read(out + "-v.bin", n*n), u = read(out + "-u.bin", n*n);
    symmetrize(h,n); symmetrize(s,n);
    for (double x : v) require_finite(x);
    for (double x : w) require_finite(x);
    const auto se = spectrum(s, static_cast<int>(n)), he = spectrum(h, static_cast<int>(n));
    if (se.front() <= 0) throw std::runtime_error("S is not positive definite in DSYEV");
    const long double snorm = se.back();
    const long double hnorm = std::max(std::abs(he.front()),std::abs(he.back()));
    Wide sv(n*n);
    Maximum rel, backward, chol, ortho;
    bool positive_diagonal = true;
    for (size_t j = 0; j < n; ++j) {
        long double d2=0, h2=0, sw2=0, v2=0;
        for (size_t i = 0; i < n; ++i) {
            long double hv=0, overlap=0;
            for (size_t k=0; k<n; ++k) {
                const long double vk=v[k+j*n];
                hv+=h[k+i*n]*vk; overlap+=s[k+i*n]*vk;
            }
            sv[i+j*n]=overlap;
            const long double sw=overlap*w[j], d=hv-sw, vi=v[i+j*n];
            d2+=d*d; h2+=hv*hv; sw2+=sw*sw; v2+=vi*vi;
        }
        rel.update(ratio(std::sqrt(d2),std::sqrt(h2)+std::sqrt(sw2)),0,j);
        backward.update(ratio(std::sqrt(d2),(hnorm+std::abs(w[j])*snorm)*std::sqrt(v2)),0,j);
        positive_diagonal &= u[j+j*n]>0;
        for (size_t i=0; i<=j; ++i) {
            long double sum=0, abs_sum=0;
            for (size_t k=0; k<=i; ++k) {
                const long double p=static_cast<long double>(u[k+i*n])*u[k+j*n];
                sum+=p; abs_sum+=std::abs(p);
            }
            chol.update(ratio(std::abs(sum-s[i+j*n]),abs_sum+std::abs(s[i+j*n])),i,j);
        }
    }
    for (size_t j=0; j<n; ++j)
        for (size_t i=0; i<n; ++i) {
            long double dot=0;
            for (size_t k=0; k<n; ++k) dot+=static_cast<long double>(v[k+i*n])*sv[k+j*n];
            ortho.update(std::abs(dot-(i==j)),i,j);
        }
    std::cout << std::boolalpha << std::setprecision(17)
              << "{\"n\":" << n << ",\"long_double_significand_bits\":" << std::numeric_limits<long double>::digits
              << ",\"s_condition_2\":" << snorm/se.front()
              << ",\"max_column_relative_eigen_residual\":" << rel.value
              << ",\"worst_eigenvector\":" << rel.col
              << ",\"max_normwise_backward_error\":" << backward.value
              << ",\"max_relative_cholesky_residual\":" << chol.value
              << ",\"max_absolute_orthogonality_error\":" << ortho.value
              << ",\"positive_cholesky_diagonal\":" << positive_diagonal
              << ",\"ordered_eigenvalues\":" << std::is_sorted(w.begin(),w.end()) << "}\n";
    return 0;
} catch (const std::exception& exc) {
    std::cerr << exc.what() << '\n';
    return 1;
}

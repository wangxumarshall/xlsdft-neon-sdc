#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
jobs=${JOBS:-8}
sha256sum -c sources.sha256
flags=-march=armv8-a
mkdir -p deps/{hypre,scalapack,openblas} upstream
tar -xf hypre.tgz -C deps/hypre; tar -xf scalapack.tgz -C deps/scalapack; tar -xf openblas.tgz -C deps/openblas; tar -xf upstream.tar.gz -C upstream
python3 - <<'PY'
from pathlib import Path
for p in Path('deps/openblas').rglob('*'):
 if p.is_file() and not p.is_symlink():
  d=p.read_bytes()
  if b'\r\n' in d and b'\0' not in d:p.write_bytes(d.replace(b'\r\n',b'\n'))
PY
cmake -S deps/hypre/src -B deps/hypre/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" -DCMAKE_Fortran_FLAGS="$flags" -DHYPRE_ENABLE_BIGINT=ON -DCMAKE_INSTALL_PREFIX="$base/deps/install" -DCMAKE_INSTALL_LIBDIR=lib64 >hypre-build.log 2>&1
cmake --build deps/hypre/build -j"$jobs" >>hypre-build.log 2>&1
cmake --install deps/hypre/build >>hypre-build.log 2>&1
cmake -S deps/scalapack -B deps/scalapack/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags" -DCMAKE_Fortran_FLAGS="$flags -fallow-argument-mismatch" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF  -DCMAKE_INSTALL_PREFIX="$base/deps/install" >scalapack-build.log 2>&1
cmake --build deps/scalapack/build --target scalapack -j"$jobs" >>scalapack-build.log 2>&1
(cd deps/openblas && make -j"$jobs" TARGET=ARMV8 DYNAMIC_ARCH=0 USE_OPENMP=1 NUM_THREADS=128 NO_AFFINITY=1 NO_LAPACK=1 NO_LAPACKE=1 NO_SHARED=1 CFLAGS="$flags" FFLAGS="$flags" libs) >openblas-build.log 2>&1
mkdir -p deps/install/lib; cp -L deps/openblas/libopenblas.a deps/install/lib/libopenblas-nosve.a

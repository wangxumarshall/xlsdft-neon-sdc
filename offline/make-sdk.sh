#!/usr/bin/env bash
# Rebuild the SDK on an AArch64 openEuler 24.03 LTS SP3 packaging host with public repositories.
set -euo pipefail
if [[ $# != 1 || $EUID != 0 || $(uname -m) != aarch64 ]]; then
    echo "Usage as root on openEuler AArch64: make-sdk.sh EMPTY_OUTPUT_DIRECTORY" >&2
    exit 2
fi
mkdir -p "$1"
out=$(cd "$1" && pwd)
[[ -z $(ls -A "$out") ]] || { echo "Output directory must be empty" >&2; exit 2; }
root="$out/sysroot"
mkdir "$root"
packages=(bash coreutils findutils diffutils sed grep gawk tar gzip util-linux hostname which
          gcc gcc-c++ gcc-gfortran make cmake python3 perl pkgconf binutils openmpi openmpi-devel
          fftw-devel lapack-devel openblas-devel jsoncpp-devel openssl-devel file)
dnf -y --installroot "$root" --releasever=24.03 --setopt=install_weak_deps=False \
    --setopt=keepcache=False --setopt=max_parallel_downloads=10 --setopt=tsflags=nodocs \
    --disablerepo='*' --enablerepo=OS,everything,update \
    --setopt=OS.gpgcheck=1 --setopt=everything.gpgcheck=1 --setopt=update.gpgcheck=1 \
    --setopt='*.gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-openEuler' install "${packages[@]}"
rpm --root "$root" -qa --qf '%{NAME}\t%{VERSION}-%{RELEASE}\t%{ARCH}\t%{SOURCERPM}\n' \
    | LC_ALL=C sort >"$out/packages.tsv"
cd "$root"
[[ -z $(awk -F: '$2!~/^[!*]/ && $2!="" {print $1}' etc/shadow) ]]
compress=(gzip -3 -n)
if command -v pigz >/dev/null; then compress=(pigz -5 -p 8 -n); fi
tar --sort=name --numeric-owner --exclude='./var/cache/*' --exclude='./var/log/*' \
    --exclude='./run/*' --exclude='./tmp/*' --exclude='./root/*' --exclude='./var/lib/dnf/*' \
    --exclude='./var/lib/dbus/machine-id' --exclude='./var/lib/systemd/random-seed' \
    --exclude='./etc/machine-id' --exclude='./etc/ssh/ssh_host_*' --exclude='./etc/shadow-' \
    --exclude='./etc/gshadow-' --exclude='./etc/passwd-' --exclude='./etc/group-' \
    --exclude='./proc/*' --exclude='./sys/*' --exclude='./dev/*' -cf - . \
    | "${compress[@]}" | split -b 32M -d -a 3 - "$out/sdk.tar.gz.part-"
(cd "$out" && sha256sum sdk.tar.gz.part-* >sdk.sha256)


#!/usr/bin/env bash
# Build the committed sources inside the bundled openEuler SDK with networking disabled.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# != 1 || $(uname -m) != aarch64 ]]; then
    echo "Usage on AArch64 Linux: bash offline/build.sh NEW_WORK_DIRECTORY" >&2
    exit 2
fi
mkdir -p -- "$1"
work=$(cd "$1" && pwd)
if [[ -n $(ls -A -- "$work") ]]; then
    echo "Choose an empty work directory for a clean build." >&2
    exit 2
fi
cd "$repo/offline"
sha256sum --check sdk.sha256
# Stage only the source directories, preserving links and omitting host build products.
git -c safe.directory="$repo" -C "$repo" archive HEAD -- 0903-NUMA3-report-materials build-nosve build-neon | tar -x -C "$work"
jobs=${JOBS:-8}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo "JOBS should be a positive integer" >&2; exit 2; }
cat >"$work/verify.sh" <<'BUILD'
#!/usr/bin/env bash
set -euo pipefail
cd /work
bash build-nosve/build-deps.sh
make -C build-neon -j"$JOBS" xlsdft xlsdft-recheck >build-neon.log 2>&1
make -C build-nosve -j"$JOBS" >build-nosve.log 2>&1
for bin in build-neon/xlsdft build-neon/xlsdft-recheck build-nosve/xlsdft; do
    ldd "$bin" | tee "$bin.ldd"
    if grep -Fq 'not found' "$bin.ldd"; then exit 1; fi
done
mkdir smoke
cp build-neon/sdc/case/Si.* smoke/
(cd smoke && ../build-neon/run-neon --threads 1 Si >run.log 2>&1)
python3 - <<'PY'
import math, pathlib, re
log=pathlib.Path('smoke/run.log').read_text()
number=r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?'
residual=float(re.findall(r'scf error = ('+number+')',log)[-1])
energy=float(re.findall(r'^Etot\s*=\s*('+number+')',log,re.M)[-1])
if 'The program took' not in log or not (0 <= residual <= 1e-6 and math.isfinite(energy) and abs(energy+32.89993644)<1e-4):
    raise SystemExit('SCF validation failed')
print(f'Offline build and SCF passed. Residual {residual:.6g}, total energy {energy:.12f} Ha.')
PY
BUILD
if command -v podman >/dev/null && [[ ${XLSDFT_OFFLINE_BACKEND:-podman} == podman ]]; then
    tag="localhost/xlsdft-sdk:$(sha256sum sdk.sha256 | cut -c1-16)"
    if ! podman image exists "$tag"; then
        cat sdk.tar.gz.part-* | podman import --arch arm64 --os linux - "$tag"
    fi
    args=()
    if (( EUID != 0 )); then args+=(--userns=keep-id); fi
    podman run --rm --pull=never --network=none --shm-size=512m "${args[@]}" \
        -e JOBS="$jobs" -e HOME=/tmp -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
        -v "$work:/work:Z" --workdir=/work "$tag" /bin/bash /work/verify.sh
elif (( EUID == 0 )); then
    # Use a private mount and network namespace on Linux hosts without Podman.
    sdkroot="$work/.sdk-root"
    mkdir "$sdkroot"
    cat sdk.tar.gz.part-* | tar -xz -C "$sdkroot"
    mkdir -p "$sdkroot"/{dev,proc,sys,work}
    export XLSDFT_SDKROOT="$sdkroot" XLSDFT_WORK="$work" JOBS="$jobs"
    unshare --mount --net --fork bash -eu <<'NS'
mount --make-rprivate /
mount -t proc proc "$XLSDFT_SDKROOT/proc"
mount --rbind /sys "$XLSDFT_SDKROOT/sys"
mount -t tmpfs tmpfs "$XLSDFT_SDKROOT/dev"
for name in null zero random urandom full tty; do
    touch "$XLSDFT_SDKROOT/dev/$name"
    mount --bind "/dev/$name" "$XLSDFT_SDKROOT/dev/$name"
done
mkdir -p "$XLSDFT_SDKROOT/dev/shm"
mount -t tmpfs -o mode=1777,size=512m tmpfs "$XLSDFT_SDKROOT/dev/shm"
mount --bind "$XLSDFT_WORK" "$XLSDFT_SDKROOT/work"
export HOME=/tmp OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
chroot "$XLSDFT_SDKROOT" /bin/bash -ec '
python3 - <<PY
import fcntl,socket,struct
sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
req=struct.pack("16sH22x",b"lo",0)
flags=struct.unpack("16sH22x",fcntl.ioctl(sock,0x8913,req))[1]
fcntl.ioctl(sock,0x8914,struct.pack("16sH22x",b"lo",flags|1))
PY
exec bash /work/verify.sh'
NS
else
    echo "Install Podman on the host or run the chroot backend as root." >&2
    exit 2
fi


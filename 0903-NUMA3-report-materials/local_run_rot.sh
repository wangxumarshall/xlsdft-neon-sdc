#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /work_ssd/software/HPCKit/26.1.RC1/setvars.sh
export LD_LIBRARY_PATH="${SCRIPT_DIR}/lib:${LD_LIBRARY_PATH:-}"

NP=16
EXE="${SCRIPT_DIR}/src/a.out"
TARGET_HOST=${TARGET_HOST:-cn23154}

# ppr：原来的绑定方式
# rotate：用 rankfile 显式轮换 rank 与 NUMA 的对应关系
BIND_MODE=${BIND_MODE:-ppr}

# rotate 模式下：
# 0: rank r -> NUMA r
# 1: rank r -> NUMA (r + 1) % 16
NUMA_SHIFT=${NUMA_SHIFT:-0}


export OMP_NUM_THREADS=36
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DISPLAY_ENV=VERBOSE
export CHEFSI_USE_OPT=1
export NUMA_SHIFT

ldd "$EXE" | grep -E 'memkind|numa|omp|mpi|ucx' || true
numactl --hardware

RANKFILE=""
if [[ "$BIND_MODE" == "ppr" ]]; then
    BIND_ARGS=(
        --bind-to core
        --map-by ppr:1:numa:PE=36
    )
elif [[ "$BIND_MODE" == "rotate" ]]; then
    RANKFILE=$(mktemp /tmp/xlsdft-rankfile.XXXXXX)
    trap 'rm -f "$RANKFILE"' EXIT

    # 920F：每个 CPU NUMA 域间隔 38 个 core。
    # 每个 rank 使用其中前 36 个 core。
    for ((rank = 0; rank < NP; rank++)); do
        numa=$(((rank + NUMA_SHIFT) % 16))
        first_cpu=$((numa * 38))
        last_cpu=$((first_cpu + 35))
        echo "rank ${rank}=${TARGET_HOST} slot=${first_cpu}-${last_cpu}"
    done > "$RANKFILE"

    echo "===== rankfile ====="
    cat "$RANKFILE"
    BIND_ARGS=(--rankfile "$RANKFILE")
else
    echo "Unknown BIND_MODE: $BIND_MODE" >&2
    exit 1
fi

mpirun --allow-run-as-root \
    -np "$NP" \
    "${BIND_ARGS[@]}" \
    --report-bindings \
    --display-map \
    --tag-output \
    -x LD_LIBRARY_PATH \
    -x OMP_NUM_THREADS \
    -x OMP_PROC_BIND \
    -x OMP_PLACES \
    -x OMP_DISPLAY_ENV \
    -x CHEFSI_USE_OPT \
    -x NUMA_SHIFT \
    bash -c '
        binding=$(taskset -pc $$ 2>&1)
        numa_policy=$(numactl --show 2>&1 | tr "\n" ";")
        echo "RANK_BIND rank=${OMPI_COMM_WORLD_RANK} local_rank=${OMPI_COMM_WORLD_LOCAL_RANK} host=$(hostname) pid=$$ ${binding} numa={${numa_policy}}"
        exec "$@"
    ' bash "$EXE" -name Si \
    2>&1 | tee "logs/log.debug.cn23154.${BIND_MODE}.shift${NUMA_SHIFT}.jzptest"

# XLSDFT 的 AArch64 NEON 单板移植

这个仓库提供 XLSDFT 实空间密度泛函计算的源码、可离线构建的数值依赖、硅算例和逐核重复计算工具。推荐入口是 `build-neon/run-neon`。它按 NUMA 拓扑分配本机的 MPI 进程和 OpenMP 线程。NEON 版本使用 128 位 Advanced SIMD 实现 Hamiltonian 有限差分和 Chebyshev 滤波。

## 离线构建与验收

Git 主仓库直接保存 AArch64 openEuler 24.03 LTS SP3 用户空间、GCC/G++/GFortran、Open MPI、CMake、开发头文件和运行库。16 个普通 Git 文件组成 SDK，逐片校验值在 `offline/sdk.sha256`，已安装软件包的版本、架构和来源 RPM 名称在 `offline/packages.tsv`。首次取得整个仓库后可以断网构建，无需访问软件源、容器镜像仓库或 Git LFS。

在 AArch64 Linux 主机准备 Git、Bash、tar、sha256sum 及 Podman。主机已有 root 权限和 util-linux 时，也可使用随附的 chroot 启动方式。两种方式都使用主机内核，创建仅有回环接口的网络环境。请保留约 6 GiB 空闲空间，并从仓库根目录运行

```bash
git clone https://github.com/wangxumarshall/xlsdft-neon-sdc.git
cd xlsdft-neon-sdc
JOBS=8 bash offline/build.sh "$HOME/xlsdft-offline-build"
```

参数是一个新的或空的工作目录。脚本校验分片，从当前 Git 提交导出源码，离线构建三套第三方数值库与两个 XLSDFT 可执行文件，检查动态链接，然后以真实 8 原子 Si 输入执行 SCF 并校验残差和总能量。编译日志、`smoke/run.log` 和 ELF 均保存在工作目录。使用 root 的 chroot 后端时可运行

```bash
sudo env XLSDFT_OFFLINE_BACKEND=chroot JOBS=8 \
  bash offline/build.sh /var/tmp/xlsdft-clean
```

Podman 用户可在同一 SDK 内继续运行自己的算例。在上面的构建成功后，下面的命令在断网容器里再次运行 8 原子输入

```bash
image="localhost/xlsdft-sdk:$(sha256sum offline/sdk.sha256 | cut -c1-16)"
podman run --rm --pull=never --network=none --userns=keep-id \
  -e HOME=/tmp -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  -v "$HOME/xlsdft-offline-build:/work:Z" -w /work/smoke \
  "$image" /work/build-neon/run-neon --threads 1 Si
```

SDK 从全新的安装根目录用 openEuler 签名软件包生成。`offline/make-sdk.sh` 保留打包步骤。发行版软件源可能后续更新，复现实验时使用仓库中的分片和版本清单。

自定义输入、外部赝势和原始 920F 专有库的适用范围见下文。原始专用构建配置用于阅读和对照。离线验收覆盖本仓库的通用 ARM 和 NEON 移植版本。

## 使用宿主机工具链

已在 openEuler 24.03、GCC 12、Open MPI 4.1 的 AArch64 Linux 节点上构建。TSV110 单板实测为 2 个插槽、4 个 NUMA 节点、128 个在线 CPU。构建时检测本机 CPU，显式添加 `+nosve`。更换 CPU 型号后，请在新机器重新编译。启动器依赖 Linux 的 CPU affinity 和 NUMA sysfs，使用 Open MPI 的单板共享内存传输。

以下命令以普通用户运行，安装系统软件包时需要管理员权限。在 openEuler 24.03 上准备开发环境可使用

```bash
sudo dnf install git gcc gcc-c++ gcc-gfortran make cmake python3 pkgconf \
  binutils openmpi openmpi-devel fftw-devel lapack-devel openblas-devel \
  jsoncpp-devel openssl-devel
command -v mpicc mpicxx mpifort mpirun
```

其他发行版需要提供 C、C++17 和 Fortran 编译器、与 `mpirun` 配套的 Open MPI 开发包，以及 FFTW 的单精度和双精度库、BLAS、LAPACK、LAPACKE、JsonCpp、OpenSSL 开发包。集群使用 environment modules 时，先加载同一套 GCC 和 Open MPI。构建使用 Bash、GNU make、CMake、Python 3、tar 和 sha256sum。源码包随仓库提供。

## 从干净目录构建

```bash
git clone https://github.com/wangxumarshall/xlsdft-neon-sdc.git
cd xlsdft-neon-sdc
export JOBS=8
bash build-nosve/build-deps.sh
make -C build-neon -j"$JOBS"
make -C build-nosve -j"$JOBS"
ldd build-neon/xlsdft
```

首先校验四个源码归档的 SHA-256，然后构建 HYPRE、ScaLAPACK 和固定目标为 ARMV8 的 OpenBLAS。编译日志在 `build-nosve/{hypre,scalapack,openblas}-build.log`。两套可执行文件共用本地依赖。跨机器传送源码时请保留相对符号链接，尤其是 `build-neon/deps` 和 `build-neon/upstream`。若 `ldd` 显示缺库，请先检查 Open MPI 模块及对应开发包。

## 运行第一个 SCF 算例

```bash
repo=$PWD
work=$(mktemp -d)
cp "$repo"/build-neon/sdc/case/Si.* "$work"/
(cd "$work" && "$repo/build-neon/run-neon" --threads 1 Si > run.log 2>&1)
grep -E 'iteration:|^Etot |The program took' "$work/run.log" | tail -3
```

`Si` 是输入前缀，程序读取同一目录的 `Si.inpt`、`Si.ion` 和赝势。随附算例是 8 原子 Si、16³ 网格、12 阶差分、固定随机种子，SCF 收敛阈值为 `1e-6`。TSV110 单核参考的最后残差约为 `9.5e-7`，总能量约为 `-32.89993644 Ha`。编译器、数学库、并行归约或体系变化后，应重新建立本机对照。

## 使用整块单板

```bash
work128=$(mktemp -d)
cp -L "$repo"/build-neon/sdc/fullboard101/Si.* "$work128"/
python3 "$repo/build-neon/sdc/monitor-job.py" "$work128" Si
```

128 原子算例使用 `80×40×40` 网格和 `4×2×2` 个 MPI 进程组。128 核、4 个等大 NUMA 节点上，每个进程使用 8 个线程。启动器打印每个 rank 的实际 CPU 列表，监控脚本在算例目录输出 `run.log`、`utilization.csv` 和 `utilization.json`。在较小机器上，先运行 8 原子算例。调整 `XLSDFT_NCOMMS` 时也需满足输入中的元素分区和 MPI 拓扑。每个 MPI 进程会预留应用内存池，需结合物理内存和作业限制选择规模。

`build-neon/benchmark/si32` 是固定三次 SCF 的计时输入。运行 `python3 build-neon/benchmark/compare101.py` 可在同一单板交错比较两套构建，记录三次计时及能量。编译优化级别与内核实现均有差异，结果表示两个构建的整体差异。

## 核对计算结果及指令集

```bash
cd "$repo/build-neon"
python3 validation/audit-isa.py
g++ -std=c++17 -O3 -march=armv8-a -fopenmp validation/check_stencil.cpp -o validation/check_stencil
OMP_NUM_THREADS=2 validation/check_stencil
mpicxx -std=c++17 -DUSE_SSTRUCTMG -Isrc/include -Ideps/install/include \
  ../build-nosve/validation/check_grid.cpp obj/wrapper_sstructmg.o \
  deps/install/lib64/libHYPRE.a -fopenmp -lm -o validation/check_grid
OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader \
  mpirun --bind-to none -np 2 validation/check_grid
```

指令审计扫描应用和动态链接的 LAPACKE、LAPACK、单精度及双精度 FFTW。系统库若包含可分派的 SVE 实现，静态审计也会报告。网格验证独立构造右端项，覆盖周期和 Dirichlet 边界的 CG、GMRES，双精度最大绝对误差阈值为 `1e-8`。

逐核复算前用 `lscpu -e=CPU,NODE,SOCKET,ONLINE` 查看当前可用 CPU，从同一 NUMA 节点选两个对照核，并填写需要检查的 CPU。下面的核号适用于原测试板。每次使用新输出目录。

```bash
cd "$repo/build-neon"
python3 sdc/replay.py --controls 120,121 --targets 122,123 --scan --jobs 8 \
  --out "sdc/evidence-$(date +%Y%m%d-%H%M%S)"
```

每次运行绑定一个 CPU，以相同输入计算滤波后的波函数、本征值和电子密度的 SHA-256。查看 `summary.json` 的状态、覆盖核数、退出码、SCF 残差和首个不同事件。一个对照超时或无效时，该批次停止比较。可用 `--timeout 秒数` 为新的完整批次设置每次运行上限，并保留已中止的记录。各次运行的 `rank0.tsv` 和日志保存在对应子目录。出现差异时应结合交叉复跑、位级原始数据和独立数值对照判断。未收敛、异常退出、绑核失效及非有限值各自记录。零差异仅说明本次工作负载和观测时段的结果。

要让同一 NUMA 节点的目标核与对照核同时执行独立 XLSDFT，可添加 `--paired-rounds 16`。每轮等所有实例结束后再进入下一轮，并保留每个实例的指纹。

另有两种固定种子的输入。

| 输入目录 | 验证目的 |
|---|---|
| `sdc/case24` | 24³ 网格，Chebyshev 阶数 32，增大波函数工作集 |
| `sdc/case-forces` | 19×16×17 非等距网格、GMRES、Chebyshev 阶数 28，输出逐原子 Cartesian force |

可在相同逐核命令上加 `--case sdc/case24` 或 `--case sdc/case-forces` 并更换结果目录。运行 `python3 sdc/summarize.py 结果目录` 可核对有效核数、浮点检查点指纹、最终能量，以及日志中打印的所有原子力分量。单核位级比较应首先在同板、同二进制、同输入下建立基线。

原始算例每个元素有 640 个态。要复核其局部计算，可运行 `python3 sdc/fixed-step.py --control 120 --targets 122,123 --out sdc/width640-test`。随附的 `sdc/case640` 使用原始 10.0/9.2/9.2 缓冲和相应的局部网格宽度，在一个 8 原子元素上执行固定一步。工具比较中间数组和能量，并保留对照–目标–对照序列。其能量是固定步的输出，完整 5120 原子自洽收敛需要独立验证。运行前请为每个同时执行的实例留出足够内存。

四元素整板输入位于 `sdc/case640-mpi4`。在 `build-neon` 下运行 `python3 sdc/production-width-board.py --out sdc/wideboard-test`，可用 4 个 MPI rank 同时处理 32 个 Si 原子，每个元素保留 640 个态。程序保留每个 rank 的检查点、整板线程采样和可用内存水位；这里也只运行固定一步。

历史输入中 5120 个硅原子的坐标含有位移。`sdc/derive-displacements.py` 将全部原子与理想金刚石晶格的参考位点逐一对应，选取最大位移所在晶胞，保留各原子的原始位移并构造周期子体系。`sdc/case-displaced` 包含 8 原子及力输出，`sdc/board-displaced` 包含 128 原子。每份 `geometry.json` 记录来源索引、原始坐标文件 SHA-256 和晶胞位置。前者可供 `sdc/replay.py --case sdc/case-displaced` 使用，后者可用整板启动器或监控脚本执行。

`sdc/case5120` 保留原始全部坐标、赝势、220×160×160 网格、10×8×8 个元素、每元素 640 态以及 16 个 MPI 进程，将迭代限制为 3 步并固定随机种子，用于核对原日志的前两步故障窗口。其资源需求显著高于小算例，应先通过单元素和四元素作业估计本机容量。若需要完整生产输入，原始配置保存在 `0903-NUMA3-report-materials/Si.inpt`。

需要检查并行线程映射时，可用 `sdc/thread-swap.py --fixed 116,117,118 --control 120 --targets 122,123 --out sdc/swap-test` 固定前三个工作线程，只交换最后一个线程。对照核自身的重复运行用于衡量浮点归约次序引起的波动。

TSV110 另提供独立的指令自检。在确认 `/proc/cpuinfo` 支持该机型的扩展后，可运行下列命令。程序按指令组记录唯一 CPU 数、线程 CPU 时间和错误数。其他微架构应单独适配 MIDR 检查及指令集合。

```bash
g++ -std=gnu++17 -O3 -fopenmp -march=armv8.4-a+crypto+fp16+fp16fml+dotprod+nosve \
  validation/tsv110-features.cpp -o validation/tsv110-features
OMP_NUM_THREADS=$(nproc) OMP_DYNAMIC=false OMP_PLACES=cores OMP_PROC_BIND=spread \
  timeout 100 validation/tsv110-features 5
```

## 在同一组波函数上验证跨核计算

诊断程序 `xlsdft-recheck` 会在正在运行的 XLSDFT 中保存选中能带的输入，使用同一个 NEON Chebyshev 核在另一工作线程上重算，然后按位比较该能带的全部输出。默认每个工作线程抽取一条能带，每次调用轮换抽样位置。请在 `build-neon` 目录运行以下示例，并将 CPU 编号改成本机允许绑定的在线核。

```bash
make -j8 xlsdft-recheck
python3 validation/audit-isa.py --program ./xlsdft-recheck
python3 sdc/check-bands.py --cores 0,1,2,3 --case sdc/case-displaced --out sdc/bands-test
python3 sdc/production-width-board.py --recheck --out sdc/verified-board-test
```

第一项算例先建立同核对照，再按正序和逆序绑定工作线程，保存自洽残差、能量和 CPU 对。第二项在四个 MPI rank 上运行 32 个硅原子、每元素 640 态的固定步。若自行启动诊断程序，请将 `XLSDFT_BAND_RECHECK_DIR` 指向已创建的可写目录，并为各线程绑定物理核。每个 `rank*-bands.tsv` 依次记录调用编号、能带编号、两次运算开始和结束时的 CPU、数值个数、单值字节数和比较结果。遇到差异时还会记录第一个不同值的位置和原始位模式，并为每个 rank 的首次差异保存输入、首算与复算的二进制数组。应使用同板同核对照、换核重复和同输入独立验证定位差异来源。


32 个位移 Si 的历史窗口可用 `python3 sdc/production-width-board.py --historical-window --recheck --out sdc/window32-test` 执行。它保留原始网格的局部尺寸、每元素 640 态和原子实际位移，第一步进行 4 轮滤波，最多观察 3 步 SCF。输出含每步残差和每个 rank 的预期及实际检查点数，便于在约 30 GiB 内存的单板核对原始日志的早期阶段。

## 用已知差异验收 SDC 检测工具

在已完成普通 NEON 构建的 `build-neon` 目录执行以下命令。将示例的 CPU 编号换成本机可用的物理核。校准程序在新的目录中复用现有编译参数和数学库，单独构建两份测试对象并链接为 `calibration-xlsdft`。常规 `xlsdft` 和 `xlsdft-recheck` 的构建不包含校准代码。

```bash
make -j8 xlsdft xlsdft-recheck
caldir=$(mktemp -d)
python3 validation/calibration/build-fixture.py "$caldir/fixture"
python3 validation/calibration/check-bands.py --cores 0,1,2,3 \
  --fixture "$caldir/fixture/calibration-xlsdft" --out "$caldir/bands"
python3 validation/calibration/check-replay.py --cores 0,1,2 \
  --fixture "$caldir/fixture/calibration-xlsdft" --out "$caldir/replay"
python3 validation/calibration/check-complement.py --cpu 2 \
  --fixture "$caldir/fixture/calibration-xlsdft" --out "$caldir/complement"
```

- `check-bands.py` 预先指定滤波调用、能带、数组元素和位。它覆盖首算与复算的单边差异、相同有限值变化、未抽中能带、双侧 NaN，以及正反绑核的干净运行。对每次有限失配，验收程序独立读取两个完整的二进制数组，核对实际 CPU 对、首个异常元素、异或位和对应字节。
- `check-replay.py` 在两个对照核及一个目标核运行真实的逐核复算入口。测试只改变目标核送入数组见证函数的数值副本，预期在滤波波函数、本征值和密度三种阶段捕获单比特失配，并验证带有 NaN 的密度样本分类。对照和目标应输出相同的最终打印能量。
- `check-complement.py` 使用固定的单线程计算顺序和完整 2,048,000 字节波函数，与正式诊断版建立对照。它验证未抽中能带和两侧同向改变的数据在全数组见证上的可见性。
- 对已完成的普通单核复算批次，可运行 `python3 validation/calibration/check-traces.py --out "$caldir/schema.json" sdc/evidence-你的批次`。给定 `--band-trial 四线程运行目录` 时还会检查跨核样本被截断、重复或 CPU 映射被破坏的情况。

校准产生的差异来自测试程序，有独立的测试目录、计划、二进制摘要和预期结果。自然硬件 SDC 的归因仍需正式程序原始证据和换核复测。跨核抽样对一次滤波调用的空间覆盖率为抽取能带数除以该次能带总数，轮换覆盖多个调用时，同一能带的输入可能已经变化。

## 用已知故障核检验实际触发能力

完成同板指令审计和空载逐核对照后，可在有独立故障记录的板上只用 XLSDFT 自身提供背景负载。以下示例对应 102 的 NUMA 7。176、177 是对照核，179 是候选，178 为第四个跨核复算位置。请按本机拓扑选择核并使用新的结果目录。

```bash
python3 sdc/replay.py --controls 176,177 --targets 179 --paired-rounds 4 --jobs 3 \
  --case sdc/case-displaced --timeout 300 --out sdc/idle-example
python3 sdc/loaded-control.py --controls 176,177 --candidate 179 --extra 178 \
  --group-size 8 --rounds 128 --out sdc/loaded-example
python3 sdc/loaded-control.py --controls 176,177 --candidate 179 --extra 178 \
  --group-size 8 --width-only --out sdc/loaded-width-example
```

脚本给前景预留上述四个核，将其余可用 CPU 按 NUMA 分组，启动独立的 640 态 XLSDFT 作业作为负载。小体系的逐核复算记录原始数组与相同输入的能量；四线程试验对同一能带跨核复算。640 态模式依次在对照、候选、候选、对照上计算固定一步。运行前按每组 4 GiB 和额外 8 GiB 余量检查可用内存，运行中记录后台实际 CPU 时间、线程与前景物理核的交集和内存余量。不同工作负载的历史故障率仅供解释对照板选择。

要检验广义本征求解，可使用诊断版从正在执行的 XLSDFT 投影步骤读取哈密顿矩阵 H 和重叠矩阵 S 的上三角。两个对照核与一个候选核各自对相同输入执行原有的单线程 LAPACK 求解，第四个核比较全部本征值、上三角 Cholesky 因子和全部本征向量。结果文件包含实际 CPU、LAPACK 返回码、差异位置、原始位模式和首次异常快照。保存的首轮对照另用独立标量计算抽查 H·V=S·V·Λ 和 S=UᵀU，每组残差取 16 个预定矩阵坐标。特征向量符号或简并子空间的基底会随实现变化，应在相同程序、库和输入上先建立对照核的一致性。

```bash
make -j8 xlsdft-recheck
python3 sdc/eigen-replay.py --cores 176,177,179,178 --case sdc/case-displaced \
  --events 4 --rounds 16 --out sdc/eigen-example
python3 sdc/loaded-control.py --controls 176,177 --candidate 179 --extra 178 \
  --eigen-program ./xlsdft-recheck --eigen-rounds 2000 --out sdc/eigen-loaded-example
```

带载模式分别使用 4 份由计算生成的 32 阶矩阵和一份 640 阶矩阵，保留两组规模各自的逐轮结果。使用 `eigen-replay.py --serial` 可在同一线程依次换核，复核并发结果。校准专用程序还可在独立目录运行 `python3 validation/calibration/check-eigen.py --cores 0,1,2,3 --fixture "$caldir/fixture/calibration-xlsdft" --out "$caldir/eigen"`，验证三类输出的单比特报警，以及对照核之间出现差异时的分类。


若各核给出相同结果，可将保存的第一轮矩阵复制到另一台机器，逐项核验本征方程、Cholesky 分解与本征向量的 S 正交性。以下命令在 `build-neon/` 下执行，第二个参数为该次运行的第一个对照核。验证器适用于小端 Linux 上的双精度快照，依赖 C++17 和 SDK 已含的 LAPACK。

```bash
g++ -std=c++17 -O2 validation/verify-eigen-equations.cpp -llapack deps/install/lib/libopenblas-nosve.a -fopenmp -lgfortran -ldl -lm -o /tmp/verify-eigen-equations
/tmp/verify-eigen-equations sdc/eigen-example/eigen-0 176
```

输出记录 S 的二范数条件数、所有本征对中的最大列相对残差、范数后向误差、Cholesky 分量残差和 S 正交性误差。矩阵乘积以 `long double` 累加，同时记录其有效位数。对于病态的 S，解释列相对残差时应同时查看后向误差，并以相同的 H、S 在独立机器复算。


### 用同一份密度复核跨板差异

源算例使用 `PRINT_DENSITY: 1` 时，XLSDFT 在退出时把双精度密度写入 `DENSITY_OUT`。将整份目录复制到另一台板上，保持晶胞、离子、网格、MPI 拓扑、随机种子及程序一致。以下命令在 `build-neon/` 下执行。两台先固定相同的每 rank 线程数，并分别重复运行。另设 `--threads all` 可比较本机原生线程布局。

```bash
python3 sdc/frozen-step.py --case sdc/case5120 --density /path/to/DENSITY_OUT \
  --threads 6 --out /path/to/new-observation
```

程序读取相同密度，重新建立波函数。每个 rank 写出第一个滤波数组摘要及第一组完整本征值后，驱动会主动结束这次观测，并在 `result.json` 中记下停止原因、实际绑定、静电势样本与快照摘要。验收看 `valid`、`reason` 和 `problems`。主动结束时 MPI 启动器可能返回非零。该观测只覆盖首个局部求解阶段；完整 SCF 的退出状态由正常运行单独记录。跨板比较先核对 `plan.json` 中的密度、输入文件和程序 SHA-256，再对齐 MPI rank 与能带下标。

## 源码与支持范围

| 目录 | 内容 |
|---|---|
| `0903-NUMA3-report-materials/` | 原始 920F 实现、头文件、构建配置、脚本和 5120 原子输入 |
| `build-nosve/` | 通用 ARMv8-A 对照实现、上游源码快照、依赖源码包和制造解验证 |
| `build-neon/src/` | NEON 主实现、混合波函数存储、结构网格 Poisson 适配器及可选数值检查点 |
| `build-neon/validation/` | 模板核误差检查、指令审计、TSV110 自检和功能算例脚本 |
| `build-neon/benchmark/`、`build-neon/sdc/` | 计时输入、全板收敛输入、进程绑核监控及逐核复算 |

单板已验证 XLSDFT-SCF 主路径、GGA-PBE、LDA-PZ、两种电子展宽、CG/GMRES、AAR 多种预条件、HYPRE、力、本征值、密度输出及密度重启。常规 KS 路径 `XLSDFT_FLAG=0`、先单精度后双精度 SCF 和自旋分支在原始代码中有未完成实现。原始入口只支持 SCF。私有 LVTX/SStructMG 及 920F 专用硬件路径保留在原始源码中，单板 NEON 构建采用公开替代实现和 DDR。5120 原子输入保留供有足够内存的环境验证。

上游和第三方组件保留各自声明。公开源码快照及数值库分别来自 [XLSDFT](https://github.com/NSCCSZ-HPC/XLSDFT/tree/9905ba444671da54ed93c4c6bb7ff0e54901f9ef)、[HYPRE 3.1.0](https://github.com/hypre-space/hypre/tree/v3.1.0)、[ScaLAPACK 2.2.2](https://github.com/Reference-ScaLAPACK/scalapack/tree/v2.2.2) 和 [OpenBLAS 0.3.25](https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.25)。


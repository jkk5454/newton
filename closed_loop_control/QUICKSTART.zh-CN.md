# 通用闭链台架快速开始

用同一份机构描述、控制器和测量口径切换四个动力学后端，包含 Kamino 的三种算法。示例包括固定基座的双球头推杆、平面四杆和双轴点约束。客户可用自己的杆长、锚点、质量和惯量替换示例。台架的共同验证范围为固定基座、无碰撞、有限行程旋转关节。

## 阅读报告

[下载中文离线报告](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/customer-guide.html)，保存到本地并用浏览器打开。三段视频、容差计算、参数扫描数据和控制代码均已内嵌。也可以从克隆后的仓库打开 `reports/closed_loop_study/customer-guide.html`。GitHub 网页上的文件预览只显示文件信息。

从报告底部下载的「闭链台架代码与工况数据.zip」包含四后端适配器和逐步数据。解压后可直接查阅 `study/runs.csv`。运行时按下方步骤准备干净的 Newton 克隆，若克隆的版本缺少 Kamino 适配器，请将包内的 `closed_loop_control/` 和 `reports/closed_loop_study/` 两个目录复制到克隆的同名路径。该下载包不含引擎、编译产物和报告视频。重建带视频的整页需使用包含六方案数据的 `guide-evidence.zip`。

## 获取分支与依赖

以下命令从 Linux x86-64 环境开始。GPU 示例需要可用的 NVIDIA GPU 和驱动，Python 环境由 uv 按本分支的 `uv.lock` 安装。大文件使用 Git LFS。

```bash
git lfs install
git clone --recurse-submodules --branch jkk5454/closed-loop-backends https://github.com/jkk5454/newton.git newton-closed-loop
cd newton-closed-loop
git lfs pull
uv sync --locked --extra sim --python 3.12
uv run --locked --extra sim -m unittest closed_loop_control.test_control reports.closed_loop_study.test_operating_range_view
```

| 后端 | 本分支提供 | 安装依据 |
| --- | --- | --- |
| MuJoCo Warp | 带惯量球头杆、点等式、施力和状态回读 | Newton 官方基线 `5e514c60` 的锁文件，MuJoCo 和 MuJoCo Warp 3.17.0，Warp 1.19.0 |
| Newton Kamino | 默认算法 PADMM，另提供 SCC 和实验性 LOX | 本分支自带 SolverKamino，使用仓库根目录的 Newton 与锁定的 Warp 1.19.0 |
| 块稀疏 VBD | 相同刚体和约束的适配器；启动器选择块稀疏关节模式 | [Newton 实验源码](https://github.com/skulkar22/newton/tree/d734988948883c6db96fb0c00f5b2e0d47e736c5)作为 `external/newton-sparse` 子模块固定在 `d7349889`，复用同一 Python 环境 |
| PhysX GPU | 原生 C++ 桥接、执行器通道、球铰位姿回读和构建脚本 | 自备 PhysX SDK 5.9.2 的 Linux x86-64 checked 静态库及 GPU 动态库、CUDA 头文件、C++17 编译器和 NVIDIA 驱动 |

仅运行 Kamino、MuJoCo Warp 或块稀疏 VBD 时可跳过下面的 PhysX 编译。运行 PhysX 时将两个变量设为本机目录。构建脚本采用本次验证的 SDK 目录布局，该布局将库放在 `bin/linux.x86_64/checked`。

```bash
export PHYSX_SDK=/path/to/physxsdk
export CUDA_INCLUDE=/path/to/cuda/include
bash closed_loop_control/build_physx_gpu.sh
```

## 运行台架

下列命令采用 0.25 kg 双推杆、1 ms 物理步和控制周期，各跑 1 s。目标幅值按两个输出轴给出，单位 rad。每次运行根据本后端的位姿和速度计算电机力矩。`kamino` 保持原来的 SCC 演示配置（T = 1 ms），`padmm` 和 `lox` 分别使用相应的算法默认设置。

```bash
model=closed_loop_control/fixtures/two_rods.json
bash closed_loop_control/run_backend.sh kamino "$model" --amplitude 0.10 -0.07
bash closed_loop_control/run_backend.sh padmm "$model" --amplitude 0.10 -0.07
bash closed_loop_control/run_backend.sh lox "$model" --amplitude 0.10 -0.07
bash closed_loop_control/run_backend.sh mjwarp "$model" --amplitude 0.10 -0.07
bash closed_loop_control/run_backend.sh vbd-sparse "$model" --amplitude 0.10 -0.07
bash closed_loop_control/run_backend.sh physx "$model" --amplitude 0.10 -0.07
```

查看输出中的 `output_rms`（逐轴跟踪 RMS，旋转示例为 rad）、`closure_peak_m`（任一铰点的最大分离量，m）和 `motor_abs_peak`（各电机峰值，旋转示例为 N·m）。切换为单输入四杆时，用 `closed_loop_control/fixtures/fourbar.json` 和单个幅值。`--device` 可指定设备；两个 Newton 源码版本的导入顺序由启动器处理。

## 文件入口

- [控制、几何和示例清单](README.md)给出装配方程、输出目标到电机的速度与力矩映射、限幅和反馈接口。
- [Python 后端适配器](plants.py)、[PhysX 适配器](physx.py)及[原生桥接源代码](../reports/closed_loop_study/physx_fixture.cpp)实现模型传递、推进和回读。
- [实验协议与复测命令](../reports/closed_loop_study/README.md)解释接触条件、重复次数、闭合误差和控制周期计时口径。
- [报告输入压缩包](../reports/closed_loop_study/guide-evidence.zip)保存通用台架的回放、测量文件及工况包。可在没有 GPU 的环境中从记录重新生成报告。

## Kamino 的三种算法

使用仓库自带 Newton 和一张空闲 GPU，在仓库根目录运行。每种算法独立筛选 9 组参数，再比较 3 组精调参数。匹配组与首轮入选组各重新初始化三次。若首轮全部超限，就选择最大相对超限量最小的一组作参考。提频使用首轮入选组。每份结果保留实际参数，单位换算由适配器完成。

| 启动参数 | 重载扫描 | 27 工况的第二套预设 |
|---|---|---|
| `scc` | 恢复时间 T | T = 1 ms |
| `padmm` | T、初始罚参数 ρ₀、迭代上限 | T = 1 ms、ρ₀ = 0.01 |
| `lox` | 位置和旋转容差、关节修正、迭代上限、罚参数比例 | 位置容差 0.05 µm、关节修正松弛系数 1 |

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scc=build/closed-loop-kamino
variants=build/closed-loop-kamino-variants
for method in scc padmm lox; do
    out="$variants/$method"
    if [ "$method" = scc ]; then out="$scc"; fi
    uv run --locked --extra sim -m reports.closed_loop_study.heavy_tuning "$out/tuned" --kamino-only --kamino-method "$method"
    uv run --locked --extra sim -m reports.closed_loop_study.heavy_tuning "$out/tuned" --kamino-only --kamino-method "$method" --confirm
    uv run --locked --extra sim -m reports.closed_loop_study.operating_range "$out/envelope" --kamino-only --kamino-method "$method"
done
uv run --locked --extra sim -m reports.closed_loop_study.heavy_tuning "$variants/lox/tuned" --kamino-only --kamino-method lox --repeat-diagnostic
```

`tuned/matched/` 存放约 1 µm 目标的复测，`tuned/heavy/` 存放首轮入选组复测，`tuned/holdout/` 存放提频记录。LOX 另有三组输入姿态单位化诊断（索引 12–14），均不参与筛选。诊断索引 12 和原生索引 3 仅在是否对输入四元数归一化上有差异。`tuned/normalized/` 包含索引 12 的三次复测。相同命令还会复测其余两个原生精调配置，存到 `refine-9/` 与 `refine-11/`，不影响主表的选择。读取 `solver_iterations` 和 `solver_converged` 可核查两种新增算法的复测和宽工况状态，状态读取在计时之外。测试未开启跨步 CUDA Graph 回放。

按下方步骤解压历史数据后，使用六组匹配配置的第一次复测渲染。渲染需要 Linux 的 Noto Sans CJK 字体。

```bash
uv run --locked --extra sim --with pillow --with imageio-ffmpeg -m reports.closed_loop_study.gpu_case_report build/guide-inputs/closed-loop-heavy-tuned --matched-only --kamino "$scc" --kamino-variants "$variants"
```

## 姿态归一化与油缸举臂复测

报告附带的 `closed-loop-normalization/` 含三种 Kamino 对标参数的全程归一化轨迹、两份补充 CSV 和 PhysX 举臂的逐步记录。原生组来自各自的 `tuned/matched/`。下面的命令将诊断结果写入新目录。每种算法独立启动三次，从第一步起对输入姿态归一化。

```bash
uv run --locked --extra sim -m reports.closed_loop_study.measure_normalization build/new-normalization
```

运行 PhysX 单缸举臂需先按上文设置 SDK 和 CUDA 头文件目录。命令行步长单位为微秒。程序向标准输出写 CSV，长度为 m，力为 N。报告按两个销心世界坐标之差的范数计算分离量，按目标与实测缸长之差计算 RMS。该单缸模型采用理想轴向力，未包含液压回路与碰撞。

```bash
bash closed_loop_control/build_physx_gpu.sh --boom
mkdir -p build/new-normalization/boom
for us in 500 1000 2500; do
  build/closed-loop/physx-boom "$us" > "build/new-normalization/boom/boom-$us.csv"
done
```

## 从实测记录重建报告

在仓库根目录运行，使用一个新的输出目录。原始工况包的 `study/` 子目录包含三后端 193 个回合，`closed-loop-kamino/envelope/` 含 SCC 的 63 个回合，`closed-loop-kamino-variants/{padmm,lox}/envelope/` 各含 63 个回合。生成器会核验散列、时间轴、各次误差以及报告所用的达标统计。

```bash
mkdir -p build/guide-inputs
unzip -q reports/closed_loop_study/guide-evidence.zip -d build/guide-inputs
unzip -q build/guide-inputs/closed-loop-operating-range-6a1c18eb.zip 'study/*' -d build/guide-inputs
mv build/guide-inputs/study build/guide-inputs/closed-loop-envelope
uv run --locked --extra sim -m reports.closed_loop_study.customer_guide build/guide-inputs build/customer-guide.html
```

## 重跑原三后端 2.5 kg 调参对照

按上文准备三个后端和原生 PhysX 驱动，在仓库根目录、单块空闲 GPU 上运行。选一个新目录保存本次测量。首轮每个后端 9 组，另加 3 组精调。程序分别选择约 1 µm 的匹配点，以及首轮四项误差达标且单环境周期中位数最短的点，两组各自重新初始化复测三次。随后用首轮入选参数各跑一次较快的留出轨迹。按同一程序重跑时，接近的墙钟耗时可能改变速度筛选的结果。

```bash
export PYTHONPATH="$PWD/external/newton-sparse:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=build/new-heavy-calibration
driver=build/closed-loop/physx-fixture-gpu
.venv/bin/python -P -m reports.closed_loop_study.heavy_tuning "$out" --physx-driver "$driver"
.venv/bin/python -P -m reports.closed_loop_study.heavy_tuning "$out" --physx-driver "$driver" --confirm
uv run --locked --extra sim --with pillow --with imageio-ffmpeg -m reports.closed_loop_study.gpu_case_report "$out" --matched-only
```

`comparison.json` 保存四项门槛、36 组候选（含中断原因）、两种选参结果和独立复测。三次匹配复测的 NPZ 位于 `matched/`，首轮速度入选的复测位于 `heavy/`，留出轨迹位于 `holdout/`。每个完整回合保存逐步目标与实测角（rad）、四个球铰分离与两根杆跨距残差（m）、电机力矩（N·m）、单环境周期（ms）。`matched/*-1.npz` 含动画使用的刚体世界位姿。重建分发版 HTML 时，生成器从输入目录的 `closed-loop-heavy-tuned/` 读取这套记录。

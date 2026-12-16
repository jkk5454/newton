# 闭链机构动画与误差复现

[English report, videos and quick start](en/README.md)

六方案交互报告见 `customer-guide.html`。复测及从记录重建请按[中文快速开始](../../closed_loop_control/QUICKSTART.zh-CN.md)操作。以下章节保留早期分项实验的说明和命令。

打开交付包内的 `study/闭链机构动画与误差报告.html` 可离线观看三个夹具的同步动画、输出角曲线和四个球铰的受载分离量。单独的视频与每个物理步的原始数据也在 `study/`。参考模型使用独立构造的固定基座夹具。双杆测试覆盖两个旋转输出自由度、两台电机和两根带质量的双球头杆。

## 实验口径

每套后端分别读取自己的状态并控制电机，步长 1 ms、时长 1 s。基线默认启用重力。X 与 Y 轴的目标分别为一个周期、两个周期的余弦升降。每步记录实际输出角、四对安装点的世界坐标距离和本步电机指令。基线另存刚体的位置及旋转矩阵。角度 RMS 及最大分离量排除初始帧，电机指令对应随后推进的一步。视频使用同一投影显示两个引擎的实际位姿，每八个物理步输出一帧，以 25 帧/秒回放。

## 复现

从解压后的交付包根目录执行。按 [控制器说明](../../closed_loop_control/README.md) 准备指定提交的 Newton、MuJoCo Warp 及其 CUDA 环境。绘图使用 Pillow、imageio-ffmpeg、Matplotlib。渲染脚本使用 Linux 系统字体 Noto Sans CJK。

```sh
study_root="$PWD"
study_output="$study_root/my-study"
study_python="$study_root/newton-runtime/.venv/bin/python"
uv pip install --python "$study_python" matplotlib pillow imageio-ffmpeg
export PYTHONPATH="$study_root/newton-runtime:$study_root"
"$study_python" reports/closed_loop_study/record.py baseline "$study_output/data"
"$study_python" reports/closed_loop_study/record.py sweep "$study_output/data"
"$study_python" reports/closed_loop_study/record.py axes "$study_output/data"
```

用指定实验分支比较局部和块稀疏模式。两个模式采用同一份闭合约束分组，实验分支按相同结构刚度成对运行。

```sh
git clone https://github.com/skulkar22/newton.git newton-sparse-runtime
git -C newton-sparse-runtime checkout --detach d734988948883c6db96fb0c00f5b2e0d47e736c5
PYTHONPATH="$study_root/newton-sparse-runtime:$study_root" "$study_python" reports/closed_loop_study/record.py fork "$study_output/data"
"$study_python" reports/closed_loop_study/render.py "$study_output"
"$study_python" reports/closed_loop_study/report.py "$study_output"
```

`data/*.json` 包含步长、模式、峰值位置、发生时间、跟踪 RMS 和电机峰值等摘要。`data/*.npz` 中的 `t` 单位为秒，`q` 和 `target` 为输出角（rad），`gap` 为各安装点对的三维距离（m），`effort` 为电机力矩（N·m）。双杆按 A 输出端、B 输出端、A 电机端、B 电机端排列。可直接用随包采样重建报告，只需对 `study/` 运行最后两条命令。

## 计算时间与资源

沿用上面的 Python 环境和两份 Newton 源码。在 Linux 单卡 CUDA 环境中串行运行，使用 `nvidia-smi` 读取 NVIDIA 驱动统计。用未占用的输出目录保存本次运行。

```sh
"$study_python" reports/closed_loop_study/run_benchmarks.py --delivery "$study_root/newton-runtime" --sparse "$study_root/newton-sparse-runtime" --output "$study_output/performance"
"$study_python" reports/closed_loop_study/report.py "$study_output"
```

每次启动独立进程。比较两组刚度、五档迭代、局部与块稀疏 VBD，并测试交付版和 MuJoCo Warp。每组 VBD 以及 τ=3 ms 的 MuJoCo 配置各运行两次，其余三个 τ 各一次。批次内部以固定随机种子打乱，CPU 端 OpenBLAS 和 OpenMP 各限一个线程。

一次仿真记录 1,000 个物理步，计时从第 101 步开始。用主机墙钟测从指令写入至 GPU 物理步完成的用时，以及含状态回读、安装点检查、控制器和物理步的完整周期。显存字段 `resident_gpu_mib` 为结束时进程在卡上的驻留量，包含 CUDA 上下文与已加载模块。`warp_pool_peak_mib` 只统计 Warp CUDA 内存池所见分配。`rss_peak_mib` 为该进程主存峰值。约 200 ms 采样一次整卡忙碌比例及板卡功率，短周期可能取得较少样本。计时未启用 CUDA Graph，测试为无碰撞的单个固定基座模块。

## 原生求解器与断环对照

同一双推杆机构分别运行 Newton VBD 的闭链与断环、Newton Featherstone 的树形模型，以及 PhysX 的闭链、断环和虚拟输出轴直驱。正向动力学由各自原生求解器推进。前五组都只向原电机施力。断环在两处台面球铰切开，模拟中仍有两根带质量的杆。第六组将已有的输出轴 PD（3 N·m/rad、0.08 N·m·s/rad，逐轴限幅 1.2 N·m）直接放到两个虚拟输出执行器，只用于演示串联简化的角度效果。

延用本页前述 Python 环境，在交付包根目录执行。PhysX 使用独立的 Linux x86-64 SDK 5.9.2（checked 静态库），只将本仓库的桥接源码编入本地程序。将 `physx_sdk` 指向带 `include/PxPhysicsAPI.h` 及 `bin/linux.x86_64/checked` 的 SDK 根目录。

```sh
export PYTHONPATH="$study_root/newton-runtime:$study_root"
physx_sdk=/path/to/physxsdk
mkdir -p "$study_output"
g++ -std=c++17 -O2 -DNDEBUG -DPX_PHYSX_STATIC_LIB -I"$physx_sdk/include" \
    reports/closed_loop_study/physx_fixture.cpp -L"$physx_sdk/bin/linux.x86_64/checked" \
    -Wl,--start-group -lPhysXExtensions_static_64 -lPhysX_static_64 -lPhysXCommon_static_64 \
    -lPhysXFoundation_static_64 -lPhysXPvdSDK_static_64 -lPhysXCooking_static_64 -Wl,--end-group \
    -ldl -lpthread -o "$study_output/physx-fixture"

"$study_python" reports/closed_loop_study/open_chain.py newton "$study_output/open-chain" --device cuda:0
"$study_python" reports/closed_loop_study/open_chain.py physx "$study_output/open-chain" --physx-driver "$study_output/physx-fixture"
"$study_python" reports/closed_loop_study/report.py "$study_output"
```

PhysX 每步从 SDK 的缩减坐标关节读取角度、速度，按各刚体实际位姿独立重建安装点。滑动、碰撞与地面接触均关闭，按夹具设置关闭关节摩擦与刚体阻尼。驱动使用等大反向力矩。原始文件 `open-chain/*.npz` 含输出角、电机角、施加的各通道力矩、锚点与设计跨距残差。角度用 rad，距离用 m，力矩用 N·m。几何峰值和跟踪 RMS 使用全部 1,000 个已完成的物理步。杆端自由摆动时，球头分离量可能远大于原两安装点间距相对设计杆长的误差。

## 保留球铰闭链，比较三种传动映射

使用上面编译的 PhysX 驱动。三组动力学实验均在完整双推杆机构上，用相同的控制增益和实际输出角反馈。唯一改变的是从输出轴目标到电机角、速度和力矩的换算。目标依次为 (15°, 0°)、(0°, −15°)、(−15°, 0°)、(0°, 15°)、(10°, −10°)，各段都从零位出发、保持、返回零位并再次保持。总时长 7 s。

完整闭链映射按两根杆的几何逐姿态换算。零位双轴耦合近似使用固定矩阵 `[[-0.70, 1.40], [1.28, 0.52]]`（行为电机 A、B，列为输出 X、Y，单位 rad/rad）。独立轴近似保留每台电机的主传动比，矩阵为 `[[0, 1.40], [1.28, 0]]`。另一次运动学回放使用完整闭链组记录的同一条双电机编码器轨迹。将三种映射解出的关节角逐帧写入仅含两个输出铰的原生 PhysX 串联模型，通过驱动的 `--fk` 模式更新正运动学，从台面世界姿态恢复 X、Y 并与闭链读数比较。

```sh
"$study_python" -m reports.closed_loop_study.serial_mapping "$study_output/serial-mapping" --physx-driver "$study_output/physx-fixture"
"$study_python" -m reports.closed_loop_study.render_serial_mapping "$study_output"
"$study_python" reports/closed_loop_study/report.py "$study_output"
```

`serial-mapping/results.json` 汇总两组实验。`modes` 内的 `first_hold_deg` 为首段保持后半程 (0.57, 0.70] s 的实测输出均值；`site_peak_mm` 为两个台面安装点相对目标位置的最大偏移；`gap_peak_um` 为四个球铰的最大锚点分离。`same_encoder` 给出三种换算的估计误差。`serial-mapping/encoders.npz` 保留相同时间和电机读数、闭链实际输出及三组串联模型回读角，其余三个 NPZ 保留各自的命令目标、实测角、力矩、闭合及台面误差和用于回放的刚体位姿。逐步数据每 1 ms 采样，角度为 rad、距离为 m，动画位姿每 20 ms 采样。报告开头可直接播放对照，也可单独打开 `serial-mapping.mp4`。

## 三后端 GPU 台架案例

同一个控制器和清单分别交给原生 PhysX GPU、MuJoCo Warp 和块稀疏 VBD。台面标称 0.25 kg，重载组把台面质量和三个主惯量放大 10 倍。补充的单轴平面四杆沿用同一入口。每组在同一块 GPU 独立运行三次，1 ms 控制周期、1 s 重力轨迹。测量三个后端各自真实的刚体位姿、球铰锚点分离、双推杆两端宿主安装点跨距与名义长度的差，以及输出角跟踪 RMS 和实际电机力矩。程序验证每一个锚点残差。双推杆杆体和惯量在三个模型中均保留。

从交付包根目录运行。沿用前述 Python 环境、固定版本的稀疏 Newton 源码和 Linux 原生 PhysX SDK。将 `CUDA_INCLUDE` 指向含 cuda.h 的目录，`PHYSX_SDK` 指向 SDK 根目录。GPU 静态桥接需要配套的运行时动态库和 NVIDIA 驱动。

```sh
libdir="$PHYSX_SDK/bin/linux.x86_64/checked"
export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}"
g++ -std=c++17 -O2 -DNDEBUG -DPX_PHYSX_STATIC_LIB -DCLOSED_LOOP_PHYSX_GPU \
    -I"$PHYSX_SDK/include" -I"$CUDA_INCLUDE" reports/closed_loop_study/physx_fixture.cpp \
    -L"$libdir" -Wl,-rpath,"$libdir" -Wl,--start-group -lPhysXExtensions_static_64 \
    -lPhysX_static_64 -lPhysXCommon_static_64 -lPhysXFoundation_static_64 \
    -lPhysXPvdSDK_static_64 -lPhysXCooking_static_64 -Wl,--end-group \
    -ldl -lpthread -o physx-fixture-gpu
export PYTHONPATH="$study_root/newton-sparse-runtime:$study_root"
"$study_python" reports/closed_loop_study/gpu_case.py my-gpu-case --physx-driver ./physx-fixture-gpu
"$study_python" reports/closed_loop_study/gpu_case_report.py my-gpu-case
```

打开输出目录中的 `三后端闭链控制案例.html`。GPU 上 PhysX TGS 使用 8 次位置及 1 次速度迭代，块稀疏 VBD 使用 8 次迭代及 10⁵ N/m 的线性刚度和 10⁵ N·m/rad 的角刚度，MuJoCo Warp 使用 3 ms 的点约束时间常数。各引擎独立计算动力学和反馈。原始 NPZ 的时间为秒、角度为 rad、铰点与跨距残差为 m、力矩为 N·m。第一遍记录包含全部刚体位姿，可离线重建动画与复核指标。运行时长和训练吞吐不在此案例的计量范围内。

[本轮三次重复的汇总记录](gpu_case_results.json)覆盖 27 次独立运行。重载双推杆的两轴跟踪 RMS 分别为 PhysX 0.450° / 0.214°，MuJoCo Warp 0.467° / 0.242°，块稀疏 VBD 0.137° / 0.188°。四球铰的最大三维分离量依次为 1.91、25.20、40.06 µm，两根杆的最大绝对跨距残差依次为 1.16、25.15、76.76 µm。三个后端均未触及电机限幅。这些数值对应上面的配置与载荷。

## 双推杆闭链的工作范围

本轮将同一个双轴台架的台面质量（0.25、2.5、10 kg）、X 轴轨迹频率（1、2、4 Hz）和物理步长（1、2.5、5 ms）完全交叉。Y 轴轨迹频率为 X 的两倍。三后端沿用同一个闭链控制器，每 5 ms 根据自身状态更新一次电机指令，子步间保持力矩。共同基线的两台电机各限幅 1.2 N·m。每个 1 s 回合从静止开始，X、Y 的角行程分别为 +0.10 和 −0.07 rad。调整台面质量时同步缩放三个主惯量。

每个后端各测试两套配置、每套 27 个工况。PhysX 将 TGS 位置迭代从 8 提到 32，速度迭代保持 1 次。MuJoCo Warp 将点约束时间常数从固定 10 ms 改为请求 3 ms。在启用时间常数保护时，三种步长下该请求的有效值分别为 3、5、10 ms。块稀疏 VBD 将线性刚度从 10⁵ 提到 5×10⁵ N/m，保持 8 次迭代和 10⁵ N·m/rad 角刚度。上节单步长案例的控制周期为 1 ms、MuJoCo 时间常数为 3 ms，本节另行运行全部对照。[MuJoCo 求解器参数](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters)

另外在两处工况复测基线、比较更多迭代数、刚度和时间常数，在中载工况分别施加 4 cm 台面质心偏移、2.5 倍目标幅值或 0.3 N·m 的电机上限。各运行都有原始采样。角度 RMS 使用相同的 200 个控制时刻，闭合与杆长残差在每个物理子步记录，并另算共同的 5 ms 时刻峰值。默认要求两轴各自 RMS ≤ 1°，四个球铰最大分离 ≤ 0.10 mm，两根杆最大绝对跨距残差 ≤ 0.10 mm。三项都满足才算该点通过。此阈值用于示范，更换客户公差后可在 HTML 内直接重新计算。

沿用上节原生 GPU 驱动和固定版本的稀疏 Newton 运行时。完整复测使用一个新目录。复核交付数据只需运行第二条命令，将目录改为解压后的 `study`。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$study_python" reports/closed_loop_study/operating_range.py my-range --physx-driver ./physx-fixture-gpu
"$study_python" reports/closed_loop_study/operating_range_report.py my-range
```

打开输出目录内的 `三后端闭链参数范围.html`。页首支持点选配置、步长、预置容差和矩阵单元。点格后可并排查看同一工况的六套实测值，关闭脚本仍可操作。在支持脚本的浏览器中，另可展开「27 个工况的汇总与矩阵」逐项输入任意容差。`runs.csv` 可逐组筛选，`results.json` 列出模型散列、实际参数、工具版本与指标，各后端子目录中的 NPZ 存放角度、目标、力矩、四个球铰分离、两根杆的长度残差与每个控制周期的墙钟耗时。计时包含 Python 控制器、实际子步及同步状态回读，剔除每次开头 20 个周期，排除额外的跨距审计、磁盘 I/O 和初始化。显存为后端 GPU 进程结束采样前的驻留量，含运行时缓存。主存为当时相关进程 RSS 之和。批次内复用进程，计时与资源受主机负载、缓存和适配器实现影响。每组仅一个独立环境，无碰撞、足地接触或整机平衡任务。

[本轮实测汇总](operating_range_results.json)记录了 193 个完整回合。示例门槛下，PhysX TGS 8 / 32 分别通过 16 / 18 个点，MuJoCo Warp 时间常数 10 / 请求 3 ms 分别通过 3 / 9 个点，块稀疏 VBD 线性刚度 10⁵ / 5×10⁵ N/m 分别通过 4 / 18 个点。TGS 32 和高刚度 VBD 通过了完全相同的 18 个点。在三个步长下，0.25 kg 均能跟踪 1、2、4 Hz，2.5 kg 均能跟踪 1、2 Hz，10 kg 均只在 1 Hz 通过，频率均指 X 轴。只考察杆长残差，TGS 32 有 27 个点达标，高刚度 VBD 有 24 个点达标。在 10 kg、X 轴 4 Hz、2.5 ms 的工况下，三种替代配置的较差轴 RMS 都在 2.88° 至 2.99° 之间。

中载基线三次重复的单环境控制周期中位数依次为 PhysX 4.28 ms、MuJoCo Warp 8.15 ms、块稀疏 VBD 6.42 ms，运行结束时后端驻留显存分别为 364、322、322 MiB。批量环境吞吐需要独立测量。

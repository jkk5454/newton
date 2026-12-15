# 通用闭链机构的传动与控制

[从本分支安装和运行六种求解方案](QUICKSTART.zh-CN.md)。

这套参考实现把客户的机构描述和控制器分开。客户在本地提供一棵刚体关节树、闭环锚点、执行器与输出坐标名称。程序从这些数据求出传动关系，用同一控制器分别驱动原生 PhysX、Newton VBD、MuJoCo Warp 和 Newton Kamino，并用各自仿真得到的位姿和速度闭合反馈环。各后端独立运行。

```mermaid
flowchart LR
  model[客户关节树、杆长和锚点] --> map[闭合方程和局部传动矩阵]
  target[期望输出角和角速度] --> controller[输出反馈与电机控制]
  map --> controller
  controller -->|限幅后电机力矩| plant[PhysX、VBD、MuJoCo Warp 或 Kamino]
  plant -->|本后端关节位置和速度| controller
  plant --> check[输出跟踪、实际铰点分离量]
```

## 交付内容

| 文件 | 职责 |
| --- | --- |
| `control.py` | 由输出角求电机目标、由电机编码器估计输出状态、速度与力矩映射、位置反馈和限幅 |
| `rods.py` | 从客户定义的两个安装点和杆长生成带质量的双球铰刚杆 |
| `plants.py` | 将同一个动力学模型分别交给 VBD、Kamino 和 MuJoCo Warp，读回关节位置、速度和实际铰点分离量 |
| `physx.py` | 将转动关节树和树外点约束交给原生 PhysX，向电机通道施力并回读关节和球铰锚点 |
| `fixtures/` | 独立编写的数值夹具，覆盖平面四杆、两轴点约束、两根带质量球头杆 |
| `test_control.py`、`verify.py`、`validation.json` | 数学测试、双后端验收入口、随包实测记录 |

当前范围是固定基座机构模块。每个运动体允许一个转动或移动关节，输出由客户声明的独立关节坐标表示，电机数等于独立输出数。闭合处可以是两个点重合，也可以是一根定长双球头杆。可以用多个标量关节描述串联的输出轴。所有名称、轴、安装次序、惯量和传动比均来自输入。示例几何仅用于验算。

## 客户需要提供什么

1. **关节树 `mechanism.xml`**。使用 MJCF，给关节和刚体命名。提供关节类型、轴、父子变换、零位、行程、质量、质心和质心惯量。以实际装配位为零位，固定基座。转动坐标和角速度在接口中使用 rad、rad/s，移动坐标使用 m、m/s。轴向正负与编码器一致。
2. **闭合定义**。点约束使用两个不同刚体上的 site 和 MJCF `<connect site1="..." site2="..."/>`。球头杆在清单 `rods` 中填写两端 site、两球心距离 `length` [m]、质量 `mass` [kg] 和参考圆柱半径 `radius` [m]。两球心参考距离与名义杆长必须一致。杆在控制计算中用长度方程表示，四个动力学后端均保留圆柱惯量、两端球铰以及绕杆轴的自由转动。非圆柱实际惯量须扩展杆的惯量输入。
3. **控制清单 `module.json`**。模型路径相对清单解析。`outputs` 填写目标输出轴，例如客户定义的俯仰、横滚。`motors` 填写电机驱动的关节。两组列表各自定义 API 顺序。`kp`、`kd` 和 `effort_limit` 按电机排序，`output_kp` 和 `output_kd` 按输出排序。力矩为关节侧 N·m，直线执行器使用 N。齿轮比、电流到力矩的换算、零偏和时延在硬件适配层提供。
4. **验收数据**。客户指定工作空间、轨迹、承载、允许误差和实际额定力矩。对两个轴分别正反向扫动，并检查交叉运动。已知载荷下同步记录电机编码器、输出编码器和驱动电流，可用于区分零位偏差、传动误差和受载变形。

可直接以 `fixtures/two_rods.json` 和相邻 XML 为输入格式参考。一个目录可以描述腰部，另一个目录描述踝部，控制代码相同。每个独立模块或并发调用者持有自己的 `Mechanism` 实例。

## 控制周期

1. 从关节树正运动学得到安装点。点约束的残差为两点坐标之差，杆约束为两点间距减去杆长，全部使用 m。雅可比来自 MuJoCo 的解析 site 雅可比。此步骤只计算几何。
2. 给定期望输出坐标 x，固定对应关节，求其余主动和被动坐标使 C(q) = 0。使用 SVD 最小二乘、回溯和关节范围检查。以上一周期的实测或估计关节状态为初值，跟随当前装配支路。
3. 在闭合位形上对 C(q) 微分得到 T = ∂q_motor/∂x。电机目标速度为 T·ẋ；由虚功，输出广义力和电机关节力满足 τ_output = Tᵀ·τ_motor。丝杠等直线通道同样适用，前提是关节树和闭合关系满足本版本的局部满秩条件。
4. 电机 PD 跟踪目标位置和速度。输出 PD 根据测量误差计算校正广义力，在**测量位形**的传动矩阵上映射回电机侧。叠加后按通道限幅，只向电机通道施力。多路限幅可能改变合力方向。独立输出传感器有助于发现柔顺、间隙和受载形变；只有电机编码器时，估计结果依赖刚性闭链模型。

```python
from closed_loop_control.control import Mechanism

module = Mechanism("customer/module.json")
# x_ref、xd_ref 使用 outputs 顺序。q、qd 使用原始关节树顺序。
q_est, qd_est = module.estimate(motor_position, motor_velocity, previous_q)
effort = module.command(x_ref, q_est, qd_est, xd_ref)
# 有输出与被动坐标反馈时可直接传入完整测量状态。
```

`inverse` 可返回已闭合的完整关节位置和 T。`estimate` 使用相同装配方程按电机坐标求完整状态。目标越界、秩不足或局部求解无法收敛会抛出 `TransmissionError`。调用方需在驱动接口定义错误后的停机或保持策略。该 Python 参考实现未测硬实时周期。

## 后端与验证

VBD 使用公开 Newton 基线 `5e514c6022df1d97cf18d9ae2b665bd055b5241f` 的标准局部刚体求解。树关节组成 articulation，额外球铰闭合图中的环。验收使用 20 次迭代和 2×10⁴ 的线性、角向结构刚度（分别为 N/m 和 N·m/rad）。MuJoCo Warp 使用编译后的树和 site 等式，驱动量直接写入对应自由度。脚本按名称映射各引擎的坐标和力索引。当前验收只运行单模块，无足地碰撞、浮动基座、驱动器时延、摩擦、反射转子惯量或间隙。软件仿真步长与能否达到硬件实时频率要分别验证。

解压交付包，在包含 `closed_loop_control/` 的目录执行。以下命令使用 Linux 与 Python 3.12。Newton 锁文件指定了 Warp 的 NVIDIA 软件源。

```sh
git clone https://github.com/newton-physics/newton.git newton-runtime
git -C newton-runtime checkout --detach 5e514c6022df1d97cf18d9ae2b665bd055b5241f
uv sync --project newton-runtime --locked --extra sim --python 3.12

newton-runtime/.venv/bin/python -m unittest closed_loop_control.test_control
newton-runtime/.venv/bin/python -m closed_loop_control.demo closed_loop_control/fixtures/two_rods.json --backend vbd --device cpu --amplitude 0.10 -0.07
newton-runtime/.venv/bin/python -m closed_loop_control.verify --vbd-device cuda:0 --mjwarp-device cuda:0 --output my-validation.json
```

每项验收运行 1 s，共 1,000 个物理步。每个引擎从自己的状态计算控制，不回放另一引擎的电机指令。验收逐轴检查输出 RMS ≤ 0.025 rad、实际输出行程为指令行程的 65%–135%、最大锚点分离 ≤ 1 mm，以及两后端逐帧对齐的各轴输出差 RMS ≤ 0.015 rad。这些是合成台架的门槛。奇异位形和不同装配支路之间不能直接连续插值。当前 VBD 的角度读回用于参考位形附近的单圈运动。双杆样例同时测量每根杆的近端与远端，用实际模拟刚体计算分离量。

随包 GPU 记录使用 NVIDIA RTX PRO 4500 Blackwell。下表中的跟踪误差取各输出轴 RMS 的最大值，铰点误差取全程所有受测安装点对的最大距离。

| 1 s 合成轨迹 | VBD 跟踪 RMS | MuJoCo Warp 跟踪 RMS | VBD / MuJoCo Warp 最大铰点间隙 | 两引擎输出差 RMS，最差轴 |
| --- | ---: | ---: | ---: | ---: |
| 平面四杆，重力开启 | 0.209° | 0.193° | 0.0716 / 0.0026 mm | 0.017° |
| 两轴点约束，零重力 | 0.178° | 0.171° | 0.0066 / 0.0001 mm | 0.007° |
| 两轴双球头推杆，重力开启 | 0.224° | 0.369° | 0.0590 / 0.0043 mm | 0.153° |

客户验收需以其装配零位、几何参数、额定负载及目标频带重新执行，并单独测量关节驱动力。合成轨迹的结果不能替代客户实机、足底冲击或平衡控制试验。

## 六种 GPU 求解方案

同一清单支持 `--backend kamino`（SCC）、`--backend padmm`、`--backend lox`、`--backend physx`、`--backend mjwarp` 和 `--backend vbd-sparse`。原生 PhysX 适配器接收具有有限行程的旋转关节，动力学模型的每个非世界刚体上需要一个关节。清单中的球头杆会生成相应的球铰和刚杆。目前尚未在 PhysX 适配器实现移动副、碰撞或浮动基座。GPU 桥接程序使用原生 SDK 5.9.2，构建方式及工况见[三后端 GPU 对照](../reports/closed_loop_study/README.md#三后端-gpu-台架案例)。块稀疏模式需要该说明所列的实验版 Newton。

```sh
python -m closed_loop_control.demo closed_loop_control/fixtures/two_rods.json --backend physx --device cuda:0 --physx-driver "$PWD/physx-fixture-gpu" --amplitude 0.10 -0.07
```

## 软件来源与交付边界

基础控制包包含本目录和仓库的 Apache-2.0 许可证。六方案案例包另带原生桥接源码、案例脚本、离线报告和实测数据。通用算法、三个数值夹具和示例尺寸为本次独立编写，客户提供的机构描述和测量数据可以留在客户环境。引擎由客户从官方来源安装。软件许可证、客户提供的数据授权以及具体产品机构可能涉及的专利应分别核查；此交付没有开展专利检索或自由实施分析。

维护方可在本分支用 `git archive --format=zip --prefix=closed-loop-control/ -o closed-loop-control.zip HEAD LICENSE.md closed_loop_control` 从版本库生成同样范围的交付包。

参考资料见 [Newton](https://github.com/newton-physics/newton/tree/5e514c6022df1d97cf18d9ae2b665bd055b5241f)、[MuJoCo 的 connect 约束](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-connect)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 和 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)。

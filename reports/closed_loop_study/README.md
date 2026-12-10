# 闭链机构动画与误差复现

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

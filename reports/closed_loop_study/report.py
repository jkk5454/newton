# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001 -- Chinese punctuation and mathematical notation in the report.
"""Build the portable Chinese report from recorded states and synchronized movies."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

VBD, MJ, DARK = "#bd542e", "#007968", "#253a44"


def embed(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def plot(root, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(font.get_file())
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "axes.labelcolor": DARK,
            "axes.titlecolor": DARK,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(11.3, 5.4), layout="constrained", sharex=True)
    for col, axis in enumerate(("X", "Y")):
        for key, color, name in (("vbd", VBD, "Newton VBD"), ("mj", MJ, "MuJoCo Warp")):
            r = records[key]
            target = np.rad2deg(r["target"][:, col])
            actual = np.rad2deg(r["q"][:, col])
            ax[0, col].plot(r["t"], actual, color=color, lw=1.8, label=name)
            ax[1, col].plot(r["t"], actual - target, color=color, lw=1.8)
        ax[0, col].plot(r["t"], target, color=DARK, lw=1.4, ls="--", label="目标")
        ax[0, col].set_title(f"{axis} 轴输出 (°)", loc="left")
        ax[1, col].set_title("实际角 − 目标角 (°)", loc="left")
        ax[1, col].set_xlabel("仿真时间 (s)")
    ax[0, 0].legend(ncol=3, frameon=False, fontsize=8, loc="upper left")
    for a in ax.flat:
        a.grid(alpha=0.22)
    fig.savefig(root / "tracking.png", dpi=125)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 3.0), layout="constrained", sharey=True)
    for a, key, label in zip(axes, ("vbd", "mj"), ("Newton VBD · 局部", "MuJoCo Warp"), strict=True):
        r = records[key]
        for j, (name, color, ls) in enumerate(
            (("A 输出端", VBD, "--"), ("B 输出端", MJ, "--"), ("A 电机端", VBD, "-"), ("B 电机端", MJ, "-"))
        ):
            a.plot(r["t"][:101] * 1000, r["gap"][:101, j] * 1e6, color=color, ls=ls, label=name, lw=1.8)
        a.set_title(label, loc="left")
        a.set_xlabel("启动后的时间 (ms)")
        a.grid(alpha=0.22)
    axes[0].set_ylabel("同一球铰两侧锚点距离 (µm)")
    axes[1].legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
    fig.savefig(root / "anchor-gaps.png", dpi=125)
    plt.close(fig)


def movie(root, name):
    return f'<video controls playsinline preload="metadata" poster="{embed(root / (name + "-poster.png"), "image/png")}" src="{embed(root / (name + ".mp4"), "video/mp4")}"></video>'


def table(head, rows):
    return (
        "<div class=scroll><table><thead><tr>"
        + "".join("<th>" + h + "</th>" for h in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + str(x) + "</td>" for x in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def serial_mapping_section(root):
    directory = root / "serial-mapping"
    if not (directory / "results.json").is_file():
        return ""
    import matplotlib.pyplot as plt

    results = json.loads((directory / "results.json").read_text())
    labels = {
        "closed_geometry": "完整闭链映射",
        "coupled_linear": "零位双轴耦合映射",
        "independent": "独立轴固定传动比",
    }
    colors = {"closed_geometry": MJ, "coupled_linear": "#486dae", "independent": VBD}
    control_rows, encoder_rows = [], []

    def pair(angles, digits=2):
        return " / ".join(f"{v:.{digits}f}" for v in angles)

    with np.load(directory / "encoders.npz") as trace:
        fig, axes = plt.subplots(2, 1, figsize=(10, 4.4), layout="constrained", sharex=True, sharey=True)
        for key, label in labels.items():
            row = results["modes"][key]
            control_rows.append(
                [
                    label,
                    pair(row["first_hold_deg"]),
                    pair(row["rms_deg"]),
                    f"{row['site_peak_mm']:.2f}",
                    f"{row['gap_peak_um']:.2f}",
                ]
            )
            encoder = results["same_encoder"][key]
            encoder_rows.append([label, pair(encoder["rms_deg"], 4), pair(encoder["peak_deg"], 4)])
            err = np.rad2deg(trace[key] - trace["measured"])
            for j, axis in enumerate(axes):
                axis.plot(trace["t"], err[:, j], label=label, color=colors[key], lw=1.8)
        for axis, name in zip(axes, ("X", "Y"), strict=True):
            axis.set_ylabel(f"{name} 轴角差 (°)")
            axis.grid(alpha=0.22)
        axes[0].legend(loc="upper right", ncol=3, frameon=False, fontsize=8)
        axes[1].set_xlabel("仿真时间 (s)")
        fig.savefig(root / "serial-encoder-error.png", dpi=125)
        plt.close(fig)
    control = table(
        [
            "电机指令换算",
            "首段实测 X / Y (°)",
            "全程跟踪 RMS X / Y (°)",
            "台面安装点最大偏移 (mm)",
            "最大球铰分离 (µm)",
        ],
        control_rows,
    )
    encoders = table(["编码器换算", "估计误差 RMS X / Y (°)", "最大绝对估计误差 X / Y (°)"], encoder_rows)
    exact, independent = (results["first_motor_ref_deg"][key] for key in ("closed_geometry", "independent"))
    rows = results["modes"]
    return f"""<section id="serial-mapping"><h2>只让 X 轴转动，Y 轴为什么也动了</h2>
<p>给双推杆台面下发 X = 15°、Y = 0°。完整闭链映射下，Y 轴在保持段平均为 <b>{rows["closed_geometry"]["first_hold_deg"][1]:+.2f}°</b>。将两台电机各自当作一个独立输出轴，Y 轴偏到 <b>{rows["independent"]["first_hold_deg"][1]:+.2f}°</b>。两次都由原生 PhysX 5.9.2 推进，保留相同的两根杆和四个球铰。</p>
{movie(root, "serial-mapping")}
<p class="note">蓝色轮廓为目标台面。下方曲线为 Y 轴实际角减去目标角。仿真 7 s，以 0.5 倍速播放。首段读数取 0.57 s 至 0.70 s 保持区间的平均值，台面安装点偏移取两个杆端相对目标台面相应点的最大三维距离。</p>
<p>本夹具中两个电机都参与 X 轴运动。要达到首段目标，闭链几何要求 A、B 电机分别到 {exact[0]:+.2f}° 和 {exact[1]:+.2f}°。按独立轴换算，会给出 {independent[0]:.2f}° 和 {independent[1]:+.2f}°。两台电机配合发生变化，台面因而倾向 Y 轴。三组均使用同一组增益、真实输出反馈、重力、关节和时间步，电机均未触及力矩限幅。</p>
{control}
<h3>给原生串联模型相同的电机读数</h3>
<p>另取完整闭链运行的同一条双电机编码器记录。逐帧用三种方法换算为 X、Y 角，写入原生 PhysX 双转轴串联模型，读取台面世界姿态，再与闭链运行同一时刻的实际台面角比较。这组试验只回放运动学，没有重新运行控制器。图中正值表示从串联台面读出的角度大于闭链参考。</p>
{encoders}
<img src="{embed(root / "serial-encoder-error.png", "image/png")}" alt="相同电机输入下三种传动映射的 X 与 Y 角估计误差">
<p>串联模型从世界姿态读回的角度与写入的关节角最大相差 {results["native_tree_readback_max_deg"]:.6f}°。同一原生模型采用完整传动映射后，误差随之下降。这里测得的是此合成夹具、运动范围与反馈配置下的传动近似误差。</p></section>"""


def open_chain_section(root):
    directory = root / "open-chain"
    if not directory.exists():
        return ""
    labels = {
        "vbd-closed": "Newton VBD · 闭链",
        "vbd-open": "Newton VBD · 断环",
        "featherstone-open": "Newton Featherstone · 树",
        "physx-closed": "PhysX · 原生球铰闭链",
        "physx-open": "PhysX · 断环",
        "physx-direct": "PhysX · 断环，输出轴直驱",
    }
    rows = []
    curves = {}
    for name, label in labels.items():
        row = json.loads((directory / (name + ".json")).read_text())
        with np.load(directory / (name + ".npz")) as z:
            curves[name] = {k: z[k] for k in ("t", "target", "output", "anchors")}
        rows.append(
            [
                label,
                " / ".join(f"{v:.3f}" for v in row["rms_deg"]),
                " / ".join(f"{v:.2f}" for v in row["travel_deg"]),
                f"{row['gap_peak_mm']:.4f}",
                f"{row['span_peak_mm']:.4f}",
                " / ".join(f"{v:.3f}" for v in row["motor_command_peak_nm"]),
            ]
        )
    metrics = table(
        [
            "配置",
            "X/Y 跟踪 RMS (°)",
            "X/Y 实际行程 (°)",
            "球头分离峰值 (mm)",
            "跨距误差峰值 (mm)",
            "A/B 电机峰值 (N·m)",
        ],
        rows,
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    closed = curves["physx-closed"]
    opened = curves["physx-open"]
    direct = curves["physx-direct"]
    for col, a in enumerate(axes[0]):
        for data, key, label, color, ls in [
            (closed, "target", "角度目标", DARK, "--"),
            (closed, "output", "球铰闭链", MJ, "-"),
            (opened, "output", "断环、电机驱动", VBD, "-"),
            (direct, "output", "断环、输出轴直驱", "#5978a6", ":"),
        ]:
            a.plot(data["t"], np.rad2deg(data[key][:, col]), label=label, color=color, ls=ls, lw=1.7)
        a.set_title(f"PhysX · {'XY'[col]} 轴", loc="left")
        a.set_xlabel("仿真时间 (s)")
        a.set_ylabel("输出角 (°)")
        a.grid(alpha=0.17)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8)
    distances = np.linalg.norm(opened["anchors"][:, :2, 0] - opened["anchors"][:, :2, 1], axis=-1)
    i = np.argmax(distances.max(axis=1))
    projection = np.array([[0.78, -0.626, 0], [0, 0, 1]]).T
    snapshots = [1000 * r["anchors"][i] @ projection for r in (closed, opened)]
    all_points = np.vstack([a.reshape(-1, 2) for a in snapshots])
    for col, (a, points) in enumerate(zip(axes[1], snapshots, strict=True)):
        a.plot(*points[:2, 1].T, color=DARK, lw=5, solid_capstyle="round", label="台面两安装点")
        for j, color in enumerate((VBD, MJ)):
            rod = np.stack([points[2 + j, 1], points[j, 0]])
            a.plot(*rod.T, color=color, lw=3, marker="o", ms=4, label=f"{'AB'[j]} 杆")
            if col:
                a.plot(*points[j].T, ls="--", lw=0.9, color=color)
        a.set_xlim(all_points[:, 0].min() - 15, all_points[:, 0].max() + 15)
        a.set_ylim(all_points[:, 1].min() - 16, all_points[:, 1].max() + 16)
        a.set_aspect("equal", adjustable="box")
        a.set_xlabel("水平投影 (mm)")
        a.set_ylabel("高度 (mm)")
        a.set_title(
            f"{'球铰闭链' if col == 0 else '断环，虚线为脱开距离的投影'} · {int(round(opened['t'][i] * 1000))} ms",
            loc="left",
            fontsize=11,
        )
        if not col:
            a.legend(fontsize=8, loc="lower left", frameon=False)
    path = root / "open-chain-comparison.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return f"""
<section id="open-chain"><h2>去掉闭环后，电机能否驱动输出台</h2>
<p>双推杆夹具的 X/Y 目标从零位分别到达 +5.73° / −4.01°。固定基座、重力开启、无碰撞，两个输出轴在零位受重力矩为零。断环组只去掉两根杆在输出台端的球铰，杆体、质量、惯量和电机端球铰都保留。闭链与断环组在原电机上运行同一个反馈控制器。每组 1,000 步，步长 1 ms。</p>
{metrics}
<p>三种树形运行的输出行程都是零，断环后电机扭矩传不到台面。表中的球头分离量是杆端到台面安装点的实际三维距离。断环时杆会绕电机端的球头自由摆动。另一个可直接用于简化模型的量是跨距误差，即两侧原安装点间距与设计杆长之差的绝对值。它在三组断环电机驱动模型中达到约 6.7 至 6.9 mm。</p>
<img src="{embed(path, "image/png")}" alt="PhysX 三种驱动方式的两轴输出，以及同一时刻闭链与断环的杆件实际位置">
<p>PhysX 5.9.2 使用原生 CPU reduced-coordinate articulation，默认 PGS、4 次位置迭代和 1 次速度迭代。闭链版本增设两个原生 PxSphericalJoint，摩擦、刚体阻尼与夹具的零值对齐。Newton VBD 为交付版 20 次局部迭代，Featherstone 使用无闭合边的关节树。各闭链组使用通用控制器算电机力矩，正向动力学均由所列求解器执行。</p>
<p>输出轴直驱组额外改变了施力位置，将夹具的输出 PD 直接施加在 X/Y 轴，原电机命令恒为零。这种近似可测试输出姿态。用于电机选型、腰踝并联传动或杆件受力时，仍需要客户机构的闭链或经过验证的等效传动。以上均为合成夹具仿真。</p></section>"""


def performance_section(root):
    records = [json.loads(p.read_text()) for p in sorted((root / "performance").glob("*.json"))]
    if not records:
        return ""
    groups = {}
    for row in records:
        key = (row["mode"], row["stiffness"], row["iterations"], row["tau_ms"])
        groups.setdefault(key, []).append(row)
    rows = []
    for (mode, stiffness, iters, tau), trials in groups.items():
        row = {"mode": mode, "stiffness": stiffness, "iterations": iters, "tau_ms": tau, "repeats": len(trials)}
        row["gap"] = max(trial["gap_peak_um"] for trial in trials)
        row["rms"] = np.max([trial["rms_deg"] for trial in trials], axis=0)
        for metric in (
            "physics_median_ms",
            "cycle_median_ms",
            "cycle_p95_ms",
            "resident_gpu_mib",
            "rss_peak_mib",
            "cpu_core_equivalents",
            "board_util_mean_pct",
            "board_power_mean_w",
        ):
            values = [trial[metric] for trial in trials if trial[metric] is not None]
            row[metric] = np.median(values) if values else np.nan
        rows.append(row)
    ordered = {"local": 0, "block_sparse_joints": 1, "delivery": 2, "mjwarp": 3}
    names = {"local": "实验局部", "block_sparse_joints": "块稀疏", "delivery": "交付版局部", "mjwarp": "MuJoCo Warp"}
    rows.sort(key=lambda r: (r["stiffness"] or 0, ordered[r["mode"]], r["iterations"], r["tau_ms"] or 0))

    def cost(r):
        return [f"{r[k]:.2f}" for k in ("physics_median_ms", "cycle_median_ms", "cycle_p95_ms")]

    matches = []
    selected = {}
    for stiffness, tolerance in ((20000, 60), (100000, 10)):
        for mode in ("local", "block_sparse_joints"):
            feasible = [r for r in rows if r["mode"] == mode and r["stiffness"] == stiffness and r["gap"] <= tolerance]
            if feasible:
                best = min(feasible, key=lambda r: r["iterations"])
                selected[stiffness, mode] = best
                matches.append(
                    [
                        f"{stiffness:g} / {tolerance}",
                        names[mode],
                        best["iterations"],
                        f"{best['gap']:.2f}",
                        *cost(best),
                        " / ".join(f"{x:.3f}" for x in best["rms"]),
                    ]
                )
    times = table(
        [
            "材料设置 / 容差 (µm)",
            "模式",
            "实测最少迭代",
            "分离量 (µm)",
            "物理 P50 (ms)",
            "整周期 P50 (ms)",
            "整周期 P95 (ms)",
            "X/Y 跟踪 RMS (°)",
        ],
        matches,
    )
    explanation = ""
    if (100000, "local") in selected and (100000, "block_sparse_joints") in selected:
        local = selected[100000, "local"]
        sparse = selected[100000, "block_sparse_joints"]
        explanation = (
            f"<p><b>在 10 µm 门槛下</b>，局部 {local['iterations']} 次与块稀疏 {sparse['iterations']} 次均达标。"
            f"按中位耗时，块稀疏的物理步速度为局部的 {local['physics_median_ms'] / sparse['physics_median_ms']:.1f} 倍，"
            f"完整反馈周期的速度为 {local['cycle_median_ms'] / sparse['cycle_median_ms']:.1f} 倍。</p>"
        )
    resource_rows, all_rows = [], []
    for r in rows:
        mode = r["mode"]
        setting = f"τ={r['tau_ms']:g} ms" if mode == "mjwarp" else f"K={r['stiffness']:g}，{r['iterations']} 次"
        all_rows.append(
            [names[mode], setting, r["repeats"], f"{r['gap']:.2f}", *cost(r), " / ".join(f"{x:.3f}" for x in r["rms"])]
        )
        if (
            (mode == "mjwarp" and r["tau_ms"] == 3)
            or mode == "delivery"
            or (mode in ("block_sparse_joints", "local") and r["stiffness"] == 100000 and r["iterations"] in (1, 20))
        ):
            resource_rows.append(
                [
                    names[mode] + " · " + setting,
                    *cost(r),
                    f"{r['resident_gpu_mib']:.0f}",
                    f"{r['rss_peak_mib']:.0f}",
                    f"{r['cpu_core_equivalents']:.2f}",
                    f"{r['board_util_mean_pct']:.0f}",
                    f"{r['board_power_mean_w']:.0f}",
                ]
            )
    resources = table(
        [
            "配置",
            "物理 P50 (ms)",
            "整周期 P50 (ms)",
            "整周期 P95 (ms)",
            "进程显存 (MiB)",
            "主存峰值 (MiB)",
            "CPU 核当量",
            "整卡忙碌 (%)",
            "整卡功率 (W)",
        ],
        resource_rows,
    )
    all_results = table(
        [
            "模式",
            "设置",
            "重复",
            "峰值 (µm)",
            "物理 P50 (ms)",
            "整周期 P50 (ms)",
            "整周期 P95 (ms)",
            "X/Y 跟踪 RMS (°)",
        ],
        all_rows,
    )
    return f"""
<section id="performance"><h2>达到同一闭合容差需要多久</h2>
<p>按 1、2、4、8、20 次迭代扫描。下面给出各模式在已测试档位中首次满足指定几何峰值的结果。60 µm 与 10 µm 是比较用的示例门槛。跟踪 RMS 另列，可按客户给定的角度容差再筛选。</p>{explanation}{times}
<p>K 为两项结构参数共同取的数值，线性约束单位 N/m，角向约束单位 N·m/rad。每个同刚度对照使用同一实验分支、闭环分组、重力、限幅和轨迹。块稀疏在一次迭代内同时更新由关节连接的多个刚体，单次成本也会改变。</p>
<h3>单机构 GPU 运行成本</h3>{resources}
<p class="note">一张 RTX PRO 4500 Blackwell，CPU 为 AMD EPYC Genoa，BLAS 和 OpenMP 各限一个线程。MuJoCo Warp 的迭代上限为 100，允许提前停止。采用当前 Python 逐步调用方式，未捕获 CUDA Graph。每配置用新进程运行 1,000 步，每步完成后同步 CUDA。误差统计全部物理步，耗时统计最后 900 步，排除首次编译和预热。物理用时含写入电机指令、物理推进和等待完成。整周期另含状态回读、铰点诊断和 CPU 控制。P50/P95 先在单次运行中按步计算，再取重复间中位数。显存是结束时驱动报告的进程驻留量，主存是进程生命周期峰值 RSS。CPU 核当量为进程 CPU 时间除以墙钟时间。整卡利用率、功率每 200 ms 采样，包含设备上的其他负载，无法用于划分单个内核成本。</p>
<details><summary>查看全部迭代档位与 MuJoCo 时间常数</summary>{all_results}</details></section>
<section><h2>如何确定客户关节的线性刚度</h2>
<p>如果目标是复现实物，在腰部或踝部选几个有代表性的姿态，固定执行器，在输出端施加已知力或力矩。测球铰两侧的相对位移，可由铰点局部受力和位移斜率估计方向刚度 K≈ΔF/Δx。往返加载区分间隙、迟滞与弹性。若只能测输出角，只能直接辨识整套机构的等效角刚度 ΔM/Δθ，需要几何雅可比、更多姿态和载荷或局部测量才能分配各铰点参数。</p>
<p>如果目标是近似理想刚铰，给定工作包络内的铰点反力和该铰点允许分离量，可用 K≈F/δ 选初值。例如单个铰点承受 100 N、允许 50 µm，初值约 2×10⁶ N/m。将实测机构尺寸、载荷、阻尼和时间步长代入，再检验静载、动态跟踪、约束力和控制周期。固定刚度后，将步长减半或增加迭代，对照峰值随求解分辨率的变化。这个数值是算例。当前适配器统一设置多个关节的结构刚度，分关节或分方向的实测刚度需另行映射。可参见<a href="https://arxiv.org/abs/0904.0052">并联机构静刚度分析</a>。</p></section>
<section><h2>MuJoCo Warp 的时间常数</h2><p>本夹具使用正值 solref。τ 是约束修正位移所用的时间尺度。相同阻抗和阻尼比下，恢复加速度的刚度项与 1/τ² 成正比，阻尼项与 1/τ 成正比。在恒定阻抗与静载近似下，稳态位移与 τ² 成正比。缩短 τ 会减小受载分离，但能否匹配实物还要看其柔顺性。默认 refsafe 对本夹具的 connect 等式施加 τ 有效值 ≥ 2Δt，本次 Δt=1 ms。</p>
<p><a href="https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters">MuJoCo 的参考加速度与时间常数公式</a> · <a href="https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-flag-refsafe">refsafe 参数定义</a></p></section>
"""


def build(root):
    metadata = {
        p.stem.removeprefix("two_rods-"): json.loads(p.read_text()) for p in (root / "data").glob("two_rods-*.json")
    }
    traces = {}
    for key in metadata:
        with np.load(root / "data" / f"two_rods-{key}.npz") as r:
            traces[key] = {k: r[k] for k in ("q", "target", "t", "gap")}
    plot(root, traces)

    def rms_between(a, b):
        return np.rad2deg(np.sqrt(np.mean((traces[a]["q"][1:].astype(float) - traces[b]["q"][1:]) ** 2, axis=0)))

    def row(key, name):
        r = metadata[key]
        return [name, f"{r['gap_peak_um']:.2f}", *[f"{v:.3f}" for v in r["output_rms_deg"]]]

    base = metadata["vbd"]["gap_peak_um"]
    mj = metadata["mj"]["gap_peak_um"]
    headers = ["运行配置", "最大铰点分离 (µm)", "X 跟踪 RMS (°)", "Y 跟踪 RMS (°)"]
    default = table(headers, [row("vbd", "交付版 · 局部 VBD"), row("mj", "MuJoCo Warp")])
    sweeps = table(
        headers,
        [
            row(a, b)
            for a, b in [
                ("vbd", "VBD 基线 · 20 次，线性 / 角向各 2 万"),
                ("i80", "仅增加到 80 次迭代"),
                ("linear100", "仅线性刚度升至 10 万"),
                ("angular100", "仅角向刚度升至 10 万"),
                ("k100", "两项刚度均升至 10 万"),
                ("k100i80", "两项 10 万，80 次"),
                ("mj", "MuJoCo Warp · 3 ms / 阻尼比 1"),
                ("mj6ms", "MuJoCo Warp · 仅时间常数改为 6 ms"),
            ]
        ],
    )
    comp = rms_between("vbd", "mj")
    comp_zero = rms_between("vbd0g", "mj0g")
    mode_pairs = [("forklocal", "sparse", "2 万"), ("forklocal100", "sparse100", "10 万")]
    sparse_rows, comparisons = [], []
    for local_key, sparse_key, stiffness in mode_pairs:
        if local_key in metadata and sparse_key in metadata:
            sparse_rows.extend(
                (
                    row(local_key, f"实验分支 · 局部，刚度 {stiffness}"),
                    row(sparse_key, f"实验分支 · 块稀疏，刚度 {stiffness}"),
                )
            )
            local_peak = metadata[local_key]["gap_peak_um"]
            sparse_peak = metadata[sparse_key]["gap_peak_um"]
            comparisons.append(
                f"刚度 {stiffness} 时，两种模式的最大铰点分离相差 {abs(local_peak - sparse_peak):.2f} µm"
            )
    sparse = table(headers, sparse_rows) if sparse_rows else "<p>本次生成报告未提供实验分支的成对记录。</p>"
    sparse_summary = "。".join(comparisons)
    if sparse_summary:
        sparse_summary += "。"
    serial_section = serial_mapping_section(root)
    serial_link = (
        '<p><a style="color:white" href="#serial-mapping">查看 PhysX 独立轴换算与闭链映射对照</a></p>'
        if serial_section
        else ""
    )
    open_chain = open_chain_section(root)
    open_link = (
        '<p><a style="color:white" href="#open-chain">查看原生求解器闭链与断环对比</a></p>' if open_chain else ""
    )
    performance = performance_section(root)
    performance_link = (
        '<p><a style="color:white" href="#performance">查看计算时间、资源占用与选参</a></p>' if performance else ""
    )
    body = f"""
<header><div class="title"><span>机构仿真 / 闭链传动</span><h1>并联机构的运动与闭合误差</h1>
<p>双推杆夹具的两路电机通过球头杆驱动同一个双轴输出台。原生 PhysX 对照检验传动建模误差，Newton VBD 与 MuJoCo Warp 对照检验输出跟踪与球铰闭合。</p>{serial_link}{performance_link}{open_link}</div></header>
<main>{serial_section}<section><h2>双推杆同步回放</h2>{movie(root, "two_rods")}
<p class="note">1 秒仿真以 0.2 倍速播放。上方浅色平台随输出体运动，浅灰轮廓标记初始姿态。橙、绿分别为 A、B 推杆。下方灰杆标记两个固定电机轴的位置。平台轮廓和杆宽用于辨认机构，安装点位置、杆件姿态与输出角取自独立仿真。误差曲线取每 1 ms 的数据，视频每 8 ms 取一帧。</p>
<details><summary>另外两个合成夹具的同步动画</summary><h3>平面四杆</h3>{movie(root, "fourbar")}<h3>相交转轴点约束</h3>{movie(root, "gimbal")}<p class="note">橙绿轮廓用于区分输入端、输出端。点约束夹具的弯折轮廓随刚体姿态绘制。</p></details></section>
<section><h2>角度跟踪与铰点闭合</h2><p>角度跟踪量的是输出轴偏离目标多少。闭合量的是同一球铰两侧的安装点分开多少。后者是仿真约束残差，实际关节的装配间隙需要另外测量。双推杆的交付默认值如下。</p>{default}
<p>最大铰点分离相差 <b>{base / mj:.1f} 倍</b>，绝对差 <b>{base - mj:.2f} µm</b>。VBD 的两轴跟踪 RMS 均较小。两后端在相同时间的输出角之差 RMS 为 X 轴 {comp[0]:.3f}°、Y 轴 {comp[1]:.3f}°。</p>
<img src="{embed(root / "tracking.png", "image/png")}" alt="两轴目标角、实际角与跟踪误差曲线"></section>
<section><h2>铰点分离主要出现在哪里</h2><img src="{embed(root / "anchor-gaps.png", "image/png")}" alt="两后端启动前 100 毫秒四个球铰的分离量">
<p>VBD 在 {1000 * metadata["vbd"]["peak_at_s"]:.0f} ms 出现峰值，位置是 B 杆电机端。MuJoCo Warp 的电机端球铰在运动树中，两侧锚点由同一变换确定。它的最大值出现在 {1000 * metadata["mj"]["peak_at_s"]:.0f} ms 的 A 杆输出端，这一端用柔性 connect 等式闭环。只看同一个 A 杆输出端，VBD / MuJoCo Warp 的全程峰值为 {metadata["vbd"]["gap_per_pair_um"][0]:.2f} / {metadata["mj"]["gap_per_pair_um"][0]:.2f} µm。两引擎的本体惯量与铰点位置取自同一编译模型。</p></section>
<section><h2>刚度、迭代次数和重力各影响多少</h2>{sweeps}
<p>单独把线性刚度从 2×10⁴ 提至 10⁵ N/m，最大分离量降到 <b>{metadata["linear100"]["gap_peak_um"]:.2f} µm</b>。只把迭代次数增加四倍，降到 {metadata["i80"]["gap_peak_um"]:.2f} µm。只提升角向刚度时是 {metadata["angular100"]["gap_peak_um"]:.2f} µm。有限刚度允许受力铰点有位移。增加迭代主要改变对既定模型的近似程度。MuJoCo 的正值 solref 以时间常数和阻尼比描述约束响应，和 VBD 的 N/m 没有直接等值关系。只提高线性刚度也使 X 轴跟踪 RMS 从 {metadata["vbd"]["output_rms_deg"][0]:.3f}° 变为 {metadata["linear100"]["output_rms_deg"][0]:.3f}°，所以客户验收时需要分别给出球铰闭合容差和输出角跟踪容差。</p>
<p>把重力从 9.81 m/s² 降到零，保持指令和控制增益不变，两个后端的 X / Y 输出差 RMS 从 {comp[0]:.3f}° / {comp[1]:.3f}° 降至 {comp_zero[0]:.3f}° / {comp_zero[1]:.3f}°。这一对照说明载荷影响了两套闭环系统的响应。它不能把全部角度差唯一分解为重力、积分和反馈各自的贡献。</p></section>
<section><h2>交付版与块稀疏 VBD</h2><p>交付基线使用公开 Newton <code>5e514c60</code> 的逐刚体局部更新，每次按颜色组解各刚体的 6×6 系统。块稀疏对照使用实验分支 <code>d7349889</code>，在同一分支中将全部树关节和闭环球铰分到同一个 articulation。局部与块稀疏模式均使用相同几何、20 次迭代、相同材料和控制器，块稀疏松弛系数为 1。</p>{sparse}
<p>{sparse_summary}块稀疏模式联立求解同一机构中不同刚体的关节耦合，材料参数仍决定关节的柔顺性。每一对局部与稀疏数据在同一实验分支内比较。交付版的数据另列在前表。</p></section>
{open_chain}{performance}<details><summary>复现实验条件与资料</summary><p>Newton 双后端实验使用 NVIDIA RTX PRO 4500 Blackwell、Warp 1.19.0、MuJoCo / MuJoCo Warp 3.17.0。基线与断环实验各 1,000 步，PhysX 传动映射扫轴实验各 7,000 步，步长均为 1 ms。各反馈回路独立生成电机指令，双杆电机限幅均为 1.2 N·m。计算 RMS 时排除初始帧。最大铰点分离在四个球头和所有完成的物理步中取最大值。各运行的峰值可以落在不同时间或不同球头。测试为固定基座、无碰撞合成夹具，无实体测量。</p>
<p>代码入口为 <code>reports/closed_loop_study/record.py</code>。校核资料包括 <a href="https://github.com/skulkar22/newton/blob/d734988948883c6db96fb0c00f5b2e0d47e736c5/newton/_src/solvers/vbd/solver_vbd.py#L1221-L1231">实验分支的块稀疏 VBD 实现</a> 和 <a href="https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters">MuJoCo 约束参数</a>。</p></details></main>"""
    style = """*{box-sizing:border-box}body{margin:0;font:17px/1.72 system-ui,sans-serif;color:#203736;background:#f6f6f0}
header{background:#163e39;color:white;padding:38px 7vw}.title,main{max-width:1050px;margin:auto}header span{color:#adcec4;font-size:15px}h1{font-size:clamp(30px,4vw,49px);margin:6px 0 12px;line-height:1.25}header p{margin:0;max-width:820px}main{padding:8px 26px 60px}
section{padding:20px 0;border-bottom:1px solid #ccd6cc}h2{font-size:26px;margin:9px 0 14px}h3{font-size:20px}video,img{display:block;width:100%;height:auto;background:white;border:1px solid #ced8cc;border-radius:8px}
p{margin:13px 0}.note{font-size:15px;color:#516a65}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums;background:white}
td,th{padding:8px 12px;text-align:right;border-bottom:1px solid #dae1da;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#e3ede6}details{padding:13px 0}summary{cursor:pointer;color:#155e51;font-weight:620}a{color:#006e61}code{font-size:.91em}
@media(max-width:640px){main{padding:8px 14px 38px}header{padding:26px 18px}body{font-size:16px}h2{font-size:22px}}"""
    (root / "闭链机构动画与误差报告.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>闭链机构动画与误差报告</title><style>'
        + style
        + "</style>"
        + body
        + "</html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)

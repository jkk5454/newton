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
    body = f"""
<header><div class="title"><span>机构仿真 / 闭链传动</span><h1>并联机构的运动与闭合误差</h1>
<p>同一套传动模型、控制器和目标轨迹，在 Newton VBD 与 MuJoCo Warp 上独立运行。双推杆夹具的两路电机通过球头杆驱动同一个双轴输出台。</p></div></header>
<main><section><h2>双推杆同步回放</h2>{movie(root, "two_rods")}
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
<details><summary>复现实验条件与资料</summary><p>NVIDIA RTX PRO 4500 Blackwell、Warp 1.19.0、MuJoCo / MuJoCo Warp 3.17.0。1 ms 固定步长，共 1,000 步。两个独立反馈回路各自生成电机指令，双杆电机限幅均为 1.2 N·m。计算 RMS 时排除初始帧。最大铰点分离在四个球头和所有完成的物理步中取最大值。各运行的峰值可以落在不同时间或不同球头。测试为固定基座、无碰撞合成夹具，无实体测量。</p>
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

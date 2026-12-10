# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001 -- Chinese labels and measurement symbols.
"""Render the recorded heavy-module comparison and a portable customer report."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from reports.closed_loop_study.render import BLUE, GREEN, INK, MUTED, ORANGE, PAPER, Scene, Trace, text
from reports.closed_loop_study.report import embed

ENGINES = {"physx": "PhysX GPU", "mjwarp": "MuJoCo Warp", "sparse": "块稀疏 VBD"}
CASES = {"nominal": "双推杆 · 台面 0.25 kg", "heavy": "双推杆 · 台面 2.50 kg", "fourbar": "平面四杆 · 单输出"}
COLORS = (BLUE, GREEN, ORANGE)


def movie(root, *, matched=False):
    from PIL import Image, ImageDraw

    traces = [Trace(root / ("matched" if matched else "heavy") / f"{key}-1.npz") for key in ENGINES]
    base = Image.new("RGB", (1200, 600), PAPER)
    draw = ImageDraw.Draw(base)
    text(draw, 24, 8, "台面 2.50 kg · 同一双推杆机构", 30, INK, True)
    subtitle = "约 1 µm 匹配 · 首次独立复测" if matched else "实测刚体位姿"
    text(draw, 24, 55, subtitle + "   /   1 ms 物理步   /   0.2 倍速", 16, MUTED)
    for col, name in enumerate(ENGINES.values()):
        left = col * 396 + 12
        draw.rounded_rectangle((left, 92, left + 384, 458), radius=9, fill="white", outline="#c6d5cd")
        text(draw, left + 12, 101, name, 23, INK, True)
    text(draw, 27, 463, "四个球铰中最大的安装点分离量 (µm)", 18, INK, True)
    x0, x1, y0, y1 = 84, 1162, 509, 564
    peak = max(v.gap.max() for v in traces) * 1.08
    for frac in (0, 1):
        y = y1 - (y1 - y0) * frac
        draw.line([x0, y, x1, y], fill="#cad5cb")
        text(draw, 72, y, f"{frac * peak:.2f}", 13, MUTED, anchor="rm")
    for tr, color, name, col in zip(traces, COLORS, ENGINES.values(), range(3), strict=True):
        draw.line(
            [(round(x0 + (x1 - x0) * i / 1000), round(y1 - (y1 - y0) * v / peak)) for i, v in enumerate(tr.gap)],
            fill=color,
            width=2,
        )
        text(draw, 590 + col * 190, 466, name, 16, color, True)
    for frac in (0, 0.25, 0.5, 0.75, 1):
        text(draw, x0 + frac * (x1 - x0), 568, f"{frac:.2f} s", 13, MUTED, anchor="ma")
    writer = imageio_ffmpeg.write_frames(
        str(root / "三后端双推杆同步回放.mp4"),
        base.size,
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for i in range(0, 1001, 8):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            text(draw, 1172, 15, f"仿真 {i / 1000:.3f} s", 21, INK, True, anchor="ra")
            for col, tr in enumerate(traces):
                left = col * 396 + 12
                scene = Scene(draw, left - 90, "two_rods")
                scene.draw_mechanism(tr, i, scale_origin=(left + 295, 161))
                text(draw, left + 12, 140, f"X {tr.q[i, 0]:+.2f}°   Y {tr.q[i, 1]:+.2f}°", 16, MUTED)
                text(draw, left + 368, 427, f"最大分离 {tr.gap[i]:.2f} µm", 16, MUTED, anchor="ra")
            x = round(x0 + (x1 - x0) * i / 1000)
            draw.line((x, y0 - 2, x, y1), fill=INK, width=2)
            if i == 496:
                frame.save(root / "台面双推杆.png")
            writer.send(np.asarray(frame).tobytes())
    finally:
        writer.close()


def report(root):
    summary = json.loads((root / "comparison.json").read_text())
    tables = []
    for case, title in CASES.items():
        rows = []
        for engine, label in ENGINES.items():
            records = [r for r in summary["cases"][case]["rows"] if r["backend"] == engine]
            count = len(records)
            rms = np.sqrt(np.mean(np.square([r["output_rms_deg"] for r in records]), axis=0))
            angles = " / ".join(f"{v:.3f}" for v in rms)
            maximum = max(r["max_gap_mm"] for r in records) * 1000
            span = (
                "—"
                if records[0]["max_abs_span_mm"] is None
                else f"{max(r['max_abs_span_mm'] for r in records) * 1000:.2f}"
            )
            limit = sum(r["saturated_steps"] for r in records)
            rows.append(
                f"<tr><td>{label}</td><td>{angles}</td><td>{maximum:.2f}</td><td>{span}</td><td>{limit} / {count * 1000}</td></tr>"
            )
        axes = "X / Y" if case != "fourbar" else "单轴"
        tables.append(
            f"<h3>{title}</h3><div class='scroll'><table><thead><tr><th>动力学后端</th><th>{axes} 跟踪 RMS (°)</th><th>最大球铰分离 (µm)</th><th>最大杆长残差 (µm)</th><th>力矩饱和步数</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )
    poster = embed(root / "台面双推杆.png", "image/png")
    video = embed(root / "三后端双推杆同步回放.mp4", "video/mp4")
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>通用闭链传动 · 三后端台架实测</title>
<style>*{{box-sizing:border-box}}body{{margin:0;font:16px/1.65 system-ui,sans-serif;background:#f6f7f3;color:#203a3a}}header{{padding:28px max(4vw,20px);background:#193d42;color:white}}header p,h1{{margin:0}}main{{max-width:1180px;margin:auto;padding:18px max(3vw,16px) 60px}}h2{{margin:28px 0 8px}}h3{{margin:18px 0 6px}}p{{margin:7px 0 11px}}video{{width:100%;display:block}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}th,td{{padding:7px 12px;text-align:right;border-bottom:1px solid #d5dfd8;white-space:nowrap}}th{{background:#e2ece5}}th:first-child,td:first-child{{text-align:left}}summary{{cursor:pointer;font-weight:bold}}code{{font-size:.95em}}</style>
<header><h1>通用闭链传动 · 三后端台架实测</h1><p>双轴球头推杆与平面四杆 · 原生 PhysX GPU、MuJoCo Warp、块稀疏 VBD</p></header>
<main><h2>两台电机怎样控制一个双轴台面</h2><p>每根推杆给出一个约束：两个安装点的距离等于设计杆长。给定台面 X、Y 目标，控制器沿当前装配支路求两台电机的目标角。每个后端独立反馈自身的角度和速度，控制器按实时传动比把输出校正力矩换算到电机，并按每路 1.2 N·m 限幅。台面仅由推杆带动。</p>
<h2>增加台面负载后的同步回放</h2><video controls playsinline preload="metadata" poster="{poster}" src="{video}"></video><p>三列为各自第一次运行。画面里的杆件按相同比例显示。下方曲线单独以微米显示四个球铰中最大的安装点分离量。</p>
<h2>相同输入下的跟踪与闭合</h2><p>双推杆台面 X 轴在 1 s 内完成一次 0 到 5.73° 的往返，Y 轴完成两次 0 到 −4.01° 的往返。第二组台面质量与三个主惯量都放大 10 倍，质心、杆件、电机限幅、控制增益和轨迹相同。四杆案例改为单输入单输出，沿用同一控制代码。</p>{"".join(tables)}
<p>RMS 汇总各次运行已完成的 1,000 个物理步，分离与杆长残差取这些样本的最大绝对值。球铰分离是同一球铰两侧锚点的三维距离。杆长残差是两端宿主安装点的实际跨距减去名义杆长。四杆夹具用一个点约束闭环。饱和步数表示至少一路电机达到限幅的步数。</p>
<details open><summary>相同机构如何交给三个后端</summary><ul><li>PhysX 5.9.2 将杆件纳入缩减坐标关节树，用树外原生球铰闭合环。GPU TGS 每步 8 次位置迭代、1 次速度迭代。</li><li>MuJoCo Warp 保留球头杆体和惯量，用树内球铰与树外 connect 点等式闭合。正值 solref 为 3 ms、阻尼比 1。</li><li>Newton VBD 将树关节和闭环球铰列入同一个 articulation，块稀疏联立求解。每步 8 次迭代，结构线性刚度 10⁵ N/m、角刚度 10⁵ N·m/rad。后端的迭代次数不能换算为相同计算成本。</li></ul></details>
<p>固定基座、重力开启、无接触，单环境，控制与物理步长均为 1 ms。GPU 为 {summary["gpu"]}。这些结果覆盖所列合成夹具和配置；足地冲击、整机平衡和批量训练吞吐需要独立试验。每步记录和参数见随包的 comparison.json 及各工况目录。</p></main></html>"""
    (root / "三后端闭链控制案例.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--matched-only", action="store_true", help="Render the 1 µm matched-calibration movie")
    args = parser.parse_args()
    movie(args.root, matched=args.matched_only)
    if not args.matched_only:
        report(args.root)

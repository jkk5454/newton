# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001 -- Chinese labels and mathematical signs in the replay.
"""Render a matched PhysX replay from actual link poses and output angles."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from reports.closed_loop_study.render import BLUE, GREEN, GRID, INK, MUTED, ORANGE, PAPER, H, Scene, W, text
from reports.closed_loop_study.serial_mapping import rotating_points, stage_sites


class Replay:
    def __init__(self, path):
        with np.load(path) as z:
            self.ids, self.pose, self.t = z["frame_id"], z["pose"], z["t"]
            self.target, self.q = z["target"], z["output"]
            self.gap = z["gap"].max(axis=1) * 1e6
            self.err = np.rad2deg(self.q[:, 1] - self.target[:, 1])
            self.bodies = {name: i for i, name in enumerate(z["body_names"])}
            sites = rotating_points(self.pose[:, z["site_parent"]], z["site_local"])
            self.sites = {name: sites[:, i] for i, name in enumerate(z["site_names"])}
            pair_names = [
                ("clc_rod_0_tip", "top_a"),
                ("clc_rod_1_tip", "top_b"),
                ("bottom_a", "clc_rod_0_root"),
                ("bottom_b", "clc_rod_1_root"),
            ]
            recovered = np.column_stack([np.linalg.norm(self.sites[a] - self.sites[b], axis=-1) for a, b in pair_names])
            np.testing.assert_allclose(recovered, z["gap"][self.ids], atol=1e-10)

    def body(self, name, i, offset=(0, 0, 0)):
        return rotating_points(self.pose[i, self.bodies[name]], np.asarray(offset))


def render(root):
    from PIL import Image, ImageDraw

    data = root / "serial-mapping"
    traces = [Replay(data / (name + ".npz")) for name in ("closed_geometry", "independent")]
    times, ids = traces[0].t, traces[0].ids
    for key in ("t", "ids", "target"):
        np.testing.assert_array_equal(getattr(traces[0], key), getattr(traces[1], key))
    corners = np.array([[-0.043, -0.025, 0], [0.076, -0.025, 0], [0.076, 0.075, 0], [-0.043, 0.075, 0]])
    desired = stage_sites(traces[0].target[ids], corners)
    canvas = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(canvas)
    text(d, 32, 13, "同一台 PhysX 双杆机构，改变电机角换算", 31, INK, True)
    text(d, 34, 59, "两侧均保留球铰闭链   /   蓝色轮廓为目标台面   /   0.5 倍速", 17, MUTED)
    for j, label in enumerate(("完整闭链映射", "独立轴固定传动比")):
        x = 24 + 582 * j
        d.rounded_rectangle((x, 101, x + 569, 497), radius=10, fill="white", outline=GRID)
        text(d, x + 22, 110, label, 22, INK, True)
    text(d, 34, 510, "Y 轴跟踪误差  (实际 − 目标)", 21, INK, True)
    text(d, 828, 517, "● 完整映射", 16, GREEN, True)
    text(d, 1008, 517, "● 独立轴", 16, ORANGE, True)
    x0, x1, y0, y1 = 107, 1141, 562, 674
    limit = float(np.ceil(max(abs(tr.err).max() for tr in traces)))

    def y_at(err):
        return (y0 + y1) / 2 - err / limit * (y1 - y0) / 2

    for level in (-limit, 0, limit):
        y = y_at(level)
        d.line((x0, y, x1, y), fill=GRID, width=1)
        text(d, x0 - 12, y, f"{level:+.0f}°", 15, MUTED, anchor="rm")
    for sec in range(8):
        x = x0 + (x1 - x0) * sec / times[-1]
        text(d, x, 680, f"{sec} s", 14, MUTED, anchor="ma")
    for tr, color in zip(traces, (GREEN, ORANGE), strict=True):
        d.line(list(zip(x0 + (x1 - x0) * times / times[-1], y_at(tr.err), strict=True)), fill=color, width=3)
    writer = imageio_ffmpeg.write_frames(
        str(root / "serial-mapping.mp4"),
        (W, H),
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for f, i in enumerate(ids):
            im = canvas.copy()
            d = ImageDraw.Draw(im)
            tx, ty = np.rad2deg(traces[0].target[i])
            text(d, 1168, 18, f"仿真 {times[i]:.2f} s", 23, INK, True, anchor="ra")
            text(d, 1168, 58, f"目标 X {tx:+.1f}°   Y {ty:+.1f}°", 18, BLUE, True, anchor="ra")
            for j, (tr, color) in enumerate(zip(traces, (GREEN, ORANGE), strict=True)):
                x = 24 + 582 * j
                scene = Scene(d, x, "two_rods")
                scene.draw_mechanism(tr, f)
                pts = [scene.project(p) for p in desired[f]]
                d.line([*pts, pts[0]], fill=BLUE, width=2)
                ax, ay = np.rad2deg(tr.q[i])
                text(d, x + 22, 145, f"实际 X {ax:+.2f}°    Y {ay:+.2f}°", 16, color, True)
                text(d, x + 543, 456, f"最大球头分离 {tr.gap[i]:.2f} µm", 14, MUTED, anchor="ra")
            pos = x0 + (x1 - x0) * times[i] / times[-1]
            d.line((pos, y0 - 4, pos, y1), fill=INK, width=2)
            for tr, color in zip(traces, (GREEN, ORANGE), strict=True):
                y = y_at(tr.err[i])
                d.ellipse((pos - 4, y - 4, pos + 4, y + 4), fill=color)
            if f == 32:
                im.save(root / "serial-mapping-poster.png")
            writer.send(np.asarray(im).tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)

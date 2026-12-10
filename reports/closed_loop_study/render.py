# SPDX-License-Identifier: Apache-2.0
"""Draw synchronized mechanism movies from measured world poses."""

import argparse
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np

INK, MUTED, PAPER = "#1b3437", "#4b686a", "#f5f5ef"
GREEN, ORANGE, BLUE, GRID = "#008671", "#c56235", "#4f73ab", "#cbd4cf"
TITLES = {"two_rods": "双球头推杆 · 两轴输出", "fourbar": "平面四杆 · 单轴输出", "gimbal": "相交转轴 · 点约束"}
W, H = 1200, 728


@lru_cache
def font(size, bold=False):
    from PIL import ImageFont

    filename = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/" + filename, size, index=2)


def text(draw, x, y, msg, size=18, fill=INK, bold=False, anchor="la"):
    draw.text((x, y), msg, font=font(size, bold), fill=fill, anchor=anchor)


class Trace:
    def __init__(self, path):
        with np.load(path) as data:
            self.q = np.rad2deg(data["q"])
            self.target = np.rad2deg(data["target"])
            self.gap = data["gap"].max(axis=1) * 1e6
            self.pos, self.rot = data["pos"], data["rot"]
            self.bodies = {str(k): i for i, k in enumerate(data["body_names"])}
            parent = data["site_parent"]
            loc = data["pos"][:, parent] + np.einsum("tsij,sj->tsi", data["rot"][:, parent], data["site_local"])
            self.sites = {str(k): loc[:, i] for i, k in enumerate(data["site_names"])}
            i, j = data["pairs"].T
            np.testing.assert_allclose(np.linalg.norm(loc[:, i] - loc[:, j], axis=-1), data["gap"], atol=1e-7)

    def body(self, name, i, offset=(0, 0, 0)):
        b = self.bodies[name]
        return self.pos[i, b] + self.rot[i, b] @ offset


class Scene:
    def __init__(self, draw, left, fixture):
        self.draw = draw
        self.left = left
        self.fixture = fixture
        self.center, self.scale = {
            "two_rods": ([0.062, 0.060, -0.074], 1220),
            "fourbar": ([0.004, 0, 0.04], 1690),
            "gimbal": ([0, 0, 0.084], 1400),
        }[fixture]
        self.basis = np.array([[0.78, -0.626, 0], [-0.25, -0.312, 0.916]])
        if fixture == "fourbar":
            self.basis = np.array([[1, 0, 0], [0, -0.22, 0.975]])

    def project(self, p):
        a, b = self.basis @ (np.asarray(p) - self.center)
        center_y = 335 if self.fixture == "two_rods" else 308
        return (round(self.left + 282 + a * self.scale), round(center_y - b * self.scale))

    def bar(self, a, b, color, width=9):
        points = [self.project(a), self.project(b)]
        self.draw.line(points, fill=INK, width=width + 2)
        self.draw.line(points, fill=color, width=width)

    def pin(self, pos, color, r=5):
        x, y = self.project(pos)
        self.draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=INK, width=2)

    def polygon(self, points, fill):
        points = [self.project(p) for p in points]
        self.draw.polygon(points, fill=fill)
        self.draw.line([*points, points[0]], fill=INK, width=2)

    def draw_mechanism(self, tr, i, *, scale_origin=None):
        def site(name):
            return tr.sites[name][i]

        def body(name, offset=(0, 0, 0)):
            return tr.body(name, i, offset)

        if self.fixture == "two_rods":
            neutral = [
                tr.body("stage_2", 0, p)
                for p in ((-0.043, -0.025, 0), (0.076, -0.025, 0), (0.076, 0.075, 0), (-0.043, 0.075, 0))
            ]
            corners = [self.project(p) for p in neutral]
            self.draw.line([*corners, corners[0]], fill="#bcc7c4", width=3)
            m1, m2 = body("lever_a"), body("lever_b")
            self.bar(m1, m2, "#a0aaa3", 12)
            self.polygon(
                [
                    body("stage_2", p)
                    for p in ((-0.043, -0.025, 0), (0.076, -0.025, 0), (0.076, 0.075, 0), (-0.043, 0.075, 0))
                ],
                "#d4dfd9",
            )
            self.pin(body("stage_2"), BLUE, 7)
            for k, n, color in (("b", 1, GREEN), ("a", 0, ORANGE)):
                motor = body("lever_" + k)
                root, tip = site(f"clc_rod_{n}_root"), site(f"clc_rod_{n}_tip")
                self.bar(motor, site("bottom_" + k), "#869b9d", 13)
                self.bar(root, tip, color, 8)
                self.pin(motor, "#e0e6e0", 7)
                self.pin(root, color)
                self.pin(tip, color)
                x, y = self.project((root + tip) / 2)
                text(self.draw, x + (10 if k == "a" else -23), y - 11, k.upper(), 14, color, True)
        elif self.fixture == "fourbar":
            a, b, d = body("crank"), body("bar"), body("rocker")
            self.bar(a, d, "#9baaa3", 13)
            self.bar(a, body("crank", (0, 0, 0.08)), ORANGE, 10)
            self.bar(b, site("tip"), "#708993", 10)
            self.bar(d, site("pin"), GREEN, 10)
            for p in (a, b, site("tip"), d):
                self.pin(p, PAPER, 6)
        else:
            for name, radius, color, pitch in (
                ("input_ring", 0.049, ORANGE, True),
                ("output_ring", 0.065, GREEN, False),
            ):
                ring = [body(name, (radius * np.cos(a), radius * np.sin(a), 0)) for a in np.linspace(0, 2 * np.pi, 61)]
                self.draw.line([self.project(p) for p in ring], fill=color, width=5)
                tip_body = "input_tip" if pitch else "output_tip"
                wing = body(tip_body, (radius * (0.55 if pitch else -0.55), 0, 0.08))
                tip = site("p" if pitch else "q")
                self.bar(body(name), wing, color, 6)
                self.bar(wing, tip, color, 6)
                self.pin(tip, color)
            self.pin(body("output_ring"), PAPER)
        # The scale bar lies in the image plane.
        x, y = (self.left + 26, 469) if scale_origin is None else scale_origin
        self.draw.line((x, y, x + round(0.05 * self.scale), y), fill=MUTED, width=3)
        text(self.draw, x, y - 21, "50 mm", 13, MUTED)


def movie(root, fixture):
    from PIL import Image, ImageDraw

    traces = [Trace(root / "data" / f"{fixture}-{k}.npz") for k in ("vbd", "mj")]
    static = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(static)
    text(draw, 33, 12, TITLES[fixture], 31, INK, True)
    text(draw, 34, 61, "同一视角和比例尺   /   实际位姿   /   0.2 倍速", 17, MUTED)
    for j, label in enumerate(("Newton VBD · 局部求解", "MuJoCo Warp")):
        left = 24 + 582 * j
        draw.rounded_rectangle((left, 101, left + 569, 497), radius=10, fill="#ffffff", outline=GRID)
        text(draw, left + 22, 113, label, 22, INK, True)
    text(draw, 37, 517, "当前最大铰点分离量", 20, INK, True)
    text(draw, 37, 548, "µm", 15, MUTED)
    x0, x1, y0, y1 = 98, 1139, 574, 673
    peak = max(t.gap.max() for t in traces) * 1.07
    for frac in (0, 0.5, 1):
        y = round(y1 - frac * (y1 - y0))
        draw.line((x0, y, x1, y), fill=GRID, width=1)
        text(draw, x0 - 9, y, format(frac * peak, ".1f"), 13, MUTED, anchor="rm")
    for j in range(5):
        x = (x1 - x0) * j / 4 + x0
        text(draw, x, y1 + 5, f"{j / 4:.2f} s", 14, MUTED, anchor="ma")
    for tr, color in zip(traces, (ORANGE, GREEN), strict=True):
        points = [
            (round(x0 + i * (x1 - x0) / 1000), round(y1 - val / peak * (y1 - y0))) for i, val in enumerate(tr.gap)
        ]
        draw.line(points, fill=color, width=3)
    text(draw, 921, 524, "●  VBD", 16, ORANGE, True)
    text(draw, 1024, 524, "●  MJWarp", 16, GREEN, True)
    path = root / f"{fixture}.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(path),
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
        for i in range(0, 1001, 8):
            frame = static.copy()
            draw = ImageDraw.Draw(frame)
            text(draw, 1168, 33, f"仿真 {i / 1000:.3f} s", 21, INK, True, anchor="ra")
            for j, tr in enumerate(traces):
                left = 24 + 582 * j
                scene = Scene(draw, left, fixture)
                scene.draw_mechanism(tr, i)
                angles = "  /  ".join(f"{v:+.2f}°" for v in tr.q[i])
                text(draw, left + 22, 151, "输出角  " + angles, 16, MUTED)
                text(draw, left + 540, 454, f"铰点  {tr.gap[i]:.2f} µm", 15, MUTED, anchor="ra")
            x = round(x0 + i * (x1 - x0) / 1000)
            draw.line((x, y0 - 3, x, y1), fill=INK, width=2)
            for tr, c in zip(traces, (ORANGE, GREEN), strict=True):
                y = round(y1 - tr.gap[i] / peak * (y1 - y0))
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=c)
            if i == 504:
                frame.save(root / f"{fixture}-poster.png")
            writer.send(np.asarray(frame).tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for name in TITLES:
        movie(args.root, name)

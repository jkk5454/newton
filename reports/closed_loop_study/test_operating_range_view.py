# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Test the standalone result tables consumed by script-restricted HTML previews."""

import unittest

from reports.closed_loop_study.operating_range_design import ENGINES, jobs
from reports.closed_loop_study.operating_range_report import aggregate
from reports.closed_loop_study.operating_range_view import render


class TestOperatingRangeView(unittest.TestCase):
    def test_results_visible_without_scripts(self):
        """Include the summary, measurements, resources and every trial in the HTML body."""
        metrics = {
            "rms_deg": [0.25, 0.5],
            "gap_mm": 0.0625,
            "span_mm": 0.125,
            "sat_pct": 0,
            "cycle_ms": 2.0,
            "cycle_p95_ms": 3.0,
            "pass": False,
            "criteria": {"angle": True, "gap": True, "span": False},
        }
        rows = [
            {
                "backend": engine,
                "mass_kg": mass,
                "x_hz": hz,
                "dt_ms": dt,
                "variant": variant,
                "repeat": repeat,
                "metrics": metrics,
                "settings": {"effective_tau_ms": max(3, 2 * dt)},
                "failure": None,
                "memory": {"gpu_mib": 256, "rss_mib": 512},
            }
            for engine in ENGINES
            for mass, hz, dt, variant, repeat in jobs(engine)
        ]
        body = render({"rows": rows}, aggregate(rows)).split("<script", 1)[0]
        self.assertEqual(body.count("<td>0/27</td>"), 6)
        self.assertEqual(body.count('class="mini"'), 3)
        explorer = body.split('<section id="explorer"', 1)[1].split("</section>", 1)[0]
        self.assertEqual(explorer.count('class="case-matrix"'), 18)
        self.assertEqual(explorer.count("<article data-step="), 27)
        for point in range(9):
            self.assertIn(f'id="pick-point-{point}"', explorer)
            self.assertEqual(explorer.count(f'for="pick-point-{point}"'), 18)
        self.assertIn('<span data-gate="0">杆长</span><span data-gate="1">通过</span>', explorer)
        self.assertIn("<td>0.0625</td><td>0.1250</td>", body)
        self.assertIn("<td>2.00</td><td>3.00</td><td>256</td><td>512</td>", body)
        index = body.split('id="run-index">', 1)[1].split("</section>", 1)[0]
        self.assertEqual(index.count("<td>0.0625</td>"), len(rows))

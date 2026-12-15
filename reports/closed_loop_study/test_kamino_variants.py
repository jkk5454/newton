# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Check the data contract for the three Kamino solver variants."""

import unittest
from unittest.mock import patch

from closed_loop_control.plants import PlantKamino
from reports.closed_loop_study.customer_guide import within_band
from reports.closed_loop_study.heavy_tuning import KAMINO_GRIDS, configure, match_point, pick
from reports.closed_loop_study.operating_range import make_plant
from reports.closed_loop_study.operating_range_design import ALTERNATES, jobs


class TestKaminoVariants(unittest.TestCase):
    def test_equal_grids(self):
        """Cover identical operating points in the baseline and alternative grids."""
        for engine in PlantKamino.METHODS:
            runs = jobs(engine)
            self.assertEqual(len(runs), 63)
            self.assertEqual(len(set(runs)), len(runs))
            base = {j[:3] for j in runs if j[3:] == ("base", 1)}
            alternative = {j[:3] for j in runs if j[3:] == (ALTERNATES[engine], 1)}
            self.assertEqual(len(base), 27)
            self.assertSetEqual(base, alternative)

    def test_native_only(self):
        """Exclude a more accurate diagnostic from the native match selection."""
        rows = [
            {
                "index": i,
                "output_rms_deg": [0.47, 0.2],
                "max_gap_mm": 0.0016,
                "max_abs_span_mm": 0.0012,
                "cycle_median_ms": float(20 - i),
            }
            for i in range(13)
        ]
        rows[-1].update(max_gap_mm=0.001, max_abs_span_mm=0.001)
        self.assertEqual(match_point(rows), 11)
        rows[0]["max_gap_mm"] = 0.00214961
        self.assertFalse(within_band(rows[0]))
        self.assertTrue(within_band(rows[1]))

    def test_no_first_round_pass(self):
        """Keep the least relative violation when the first round has no passing candidate."""
        rows = [
            {
                "index": i,
                "output_rms_deg": [0.47, 0.2],
                "max_gap_mm": g,
                "max_abs_span_mm": 0.0012,
                "cycle_median_ms": c,
            }
            for i, (g, c) in enumerate(((0.004, 1.0), (0.003, 3.0)))
        ]
        self.assertIsNone(match_point(rows))
        self.assertEqual(pick(rows)["index"], 1)

    def test_selected_options(self):
        """Set solver-specific knobs without forwarding joint recovery time to LOX."""
        with (
            patch.object(PlantKamino, "__init__", return_value=None) as init,
            patch.object(PlantKamino, "settings", {}, create=True),
        ):
            for engine, solver in PlantKamino.METHODS.items():
                make_plant(engine, None, None, ALTERNATES[engine])
                kw = init.call_args.kwargs
                self.assertEqual(kw["method"], solver)
                if solver == "lox":
                    self.assertIsNone(kw["recovery_ms"])
                    self.assertEqual(kw["position_um"], 0.05)
                    self.assertEqual(kw["relaxation"], 1.0)
                else:
                    self.assertEqual(kw["recovery_ms"], 1)
            for i, spec in enumerate(KAMINO_GRIDS["lox"]):
                configure(None, "lox", spec, None)
                self.assertEqual(init.call_args.kwargs.get("normalize_state", False), i >= 12)

# SPDX-License-Identifier: Apache-2.0
"""Acceptance tests for local closed-chain transmission mappings."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .control import Mechanism, TransmissionError

FIXTURES = Path(__file__).with_name("fixtures")


class TestControl(unittest.TestCase):
    def test_differential_and_virtual_work(self):
        """Check the local map against finite differences and motor work."""
        system = Mechanism(FIXTURES / "gimbal.json")
        x = np.array([0.12, -0.09])
        q, transmission = system.inverse(x, system.home)
        velocity = np.array([0.3, -0.5])
        dq = (system.inverse(x + 1e-6 * velocity, q)[0] - q) / 1e-6
        np.testing.assert_allclose(dq[system.motors], transmission @ velocity, atol=2e-6)
        task = np.array([0.7, -0.4])
        motor = system.motor_effort(transmission, task)
        self.assertAlmostEqual(motor @ dq[system.motors], task @ velocity, places=5)
        self.assertGreater(abs(transmission[1, 0]), 0.3)
        self.assertLess(np.max(abs(system.constraints(q)[0])), 1e-8)

    def test_passive_link_and_limits(self):
        """Recover the free elbow and reject unreachable joint targets."""
        system = Mechanism(FIXTURES / "fourbar.json")
        q, transmission = system.inverse([0.25], system.home)
        np.testing.assert_allclose(q, [0.25, -0.25, 0.25], atol=1e-7)
        np.testing.assert_allclose(transmission, [[1.0]], atol=1e-7)
        with self.assertRaises(TransmissionError):
            system.inverse([1.8], q)

    def test_reject_singular_axes(self):
        """Reject a rank-deficient input at the reference assembly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gimbal.json").write_bytes((FIXTURES / "gimbal.json").read_bytes())
            xml = (FIXTURES / "gimbal.xml").read_text().replace('axis="-1 1 0"', 'axis="1 1 0"')
            (root / "gimbal.xml").write_text(xml)
            with self.assertRaisesRegex(TransmissionError, "Singular"):
                Mechanism(root / "gimbal.json")

    def test_output_feedback_and_saturation(self):
        """Respond to output encoder error with fixed motor readings and bound effort."""
        system = Mechanism(FIXTURES / "gimbal.json")
        q = system.home.copy()
        q[system.outputs[0]] += 0.01
        effort = system.command(np.zeros(2), q, np.zeros_like(q))
        self.assertGreater(np.linalg.norm(effort), 0.01)
        np.testing.assert_allclose(system.command([0.4, 0.1], system.home, np.full_like(q, -100)), system.limit)

    def test_two_massive_rods_encoder_round_trip(self):
        """Recover two output angles and velocities from two skew motor channels."""
        system = Mechanism(FIXTURES / "two_rods.json")
        q, transmission = system.inverse([0.1, -0.07], system.home)
        velocity = np.array([0.36, -0.18])
        estimated, qd = system.estimate(q[system.motors], transmission @ velocity, system.home)
        np.testing.assert_allclose(estimated, q, atol=1e-8)
        np.testing.assert_allclose(qd[system.outputs], velocity, atol=1e-8)
        self.assertEqual(system.plant_model.nbody - system.model.nbody, 2)
        self.assertEqual(len(system.measure_pairs), 4)
        np.testing.assert_allclose([system.plant_model.body(f"clc_rod_{i}").mass[0] for i in range(2)], [0.035, 0.045])

    def test_slide_units_and_reordered_axes(self):
        """Recover signed slider travel and preserve the motor/output channel order."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def body(joint, axis):
                return (
                    f'<body name="link_{joint}"><joint name="{joint}" type="slide" axis="{axis} 0 0"/>'
                    f'<geom size=".01" mass=".1" contype="0" conaffinity="0"/><site name="site_{joint}"/></body>'
                )

            (root / "slide.xml").write_text(
                "<mujoco><worldbody>"
                + body("passive", -1)
                + body("motor", 1)
                + '</worldbody><equality><connect site1="site_motor" site2="site_passive"/></equality></mujoco>'
            )
            cfg = json.loads((FIXTURES / "fourbar.json").read_text())
            cfg.update(model="slide.xml", outputs=["passive"], motors=["motor"])
            (root / "module.json").write_text(json.dumps(cfg))
            system = Mechanism(root / "module.json")
            q, transmission = system.inverse([0.012], system.home)
            np.testing.assert_allclose(q, [0.012, -0.012], atol=1e-10)
            np.testing.assert_allclose(transmission, [[-1.0]], atol=1e-10)

    def test_inconsistent_reference_rod(self):
        """Reject a nominal rod length incompatible with its reference sites."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "two_rods.xml").write_bytes((FIXTURES / "two_rods.xml").read_bytes())
            cfg = json.loads((FIXTURES / "two_rods.json").read_text())
            cfg["rods"][0]["length"] += 0.002
            (root / "module.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "reference assembly"):
                Mechanism(root / "module.json")

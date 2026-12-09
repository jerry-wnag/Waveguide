"""Actual-candidate capture must preserve the nominal algorithm and provenance.

Run with ``python -m unittest discover -s tests -p 'test_inball_capture.py'``.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.six_local_fixes.inball_capture import InballCapture
from waveguide._engine import chords
from waveguide._engine.native import compile_kernel
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import compile_geometry
from waveguide._engine.surface import SurfaceStage


class RecordingGrid:
    def __init__(self, tree):
        self.tree = tree
        self.calls = []

    def query(self, points, radius):
        self.calls.append((np.asarray(points).copy(), float(radius)))
        return self.tree.query(points)[0] <= radius


class InballCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="wg-inball-capture-")
        root = Path(cls.directory.name)
        cls.kernel = compile_kernel(root / "trace.so")
        cls.geometry = compile_geometry(root / "geometry.so")
        axis = np.arange(10.)
        cls.cube = np.column_stack([z.ravel() for z in np.meshgrid(
            axis, axis, axis, indexing="ij")])
        cls.probe = chords.ChordProbe(cls.cube)
        cls.seed = int(np.linalg.norm(cls.probe.points, axis=1).argmin())
        cls.bank = cls.probe.probe(cls.seed, chords.directions(64))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def decode(self, grid, diagnostics):
        return chords.chord_decode(
            self.probe, self.seed, readout=self.bank, grid=grid,
            test_inball=True, short_circuit=True, diagnostics=diagnostics)

    def assert_provenance(self, records):
        self.assertTrue(records)
        for record in records:
            count = len(record["radii"])
            self.assertEqual(record["vertices"].shape, (count, 4, 3))
            self.assertEqual(record["endpoint_ids"].shape, (count, 3, 2))
            self.assertEqual(record["endpoint_t"].shape, (count, 3))
            self.assertEqual(record["query_points"].shape, (count, 28, 3))
            self.assertEqual(record["query_distances"].shape, (count, 28))
            self.assertTrue(record["provenance_valid"].all())
            t = record["endpoint_t"][:, :, None]
            self.assertTrue(((t >= 0.) & (t <= 1.)).all())
            pair = record["points"][record["endpoint_ids"]]
            reconstructed = (1.-t) * pair[:, :, 0] + t * pair[:, :, 1]
            np.testing.assert_allclose(reconstructed, record["vertices"][:, 1:],
                                       rtol=0., atol=8e-14)
            np.testing.assert_array_equal(
                record["nominal_pass"], record["tested"] & record["oracle_pass"]
                & record["radius_gate"])
            self.assertEqual(record["returned_pass"], bool(record["nominal_pass"].any()))

    def test_decode_return_diagnostics_and_oracle_calls_unchanged(self):
        reference_grid = RecordingGrid(self.probe.tree)
        reference_stats = {}
        reference = self.decode(reference_grid, reference_stats)
        actual_grid = RecordingGrid(self.probe.tree)
        actual_stats = {}
        with InballCapture() as capture:
            actual = self.decode(actual_grid, actual_stats)
        self.assertEqual(actual, reference)
        self.assertEqual(actual_stats, reference_stats)
        self.assertEqual(len(actual_grid.calls), len(reference_grid.calls))
        for (actual_points, actual_radius), (reference_points, reference_radius) in zip(
                actual_grid.calls, reference_grid.calls):
            np.testing.assert_array_equal(actual_points, reference_points)
            self.assertEqual(actual_radius, reference_radius)
        self.assert_provenance(capture.records)
        # The first original call rejects all radii without querying occupancy.
        self.assertTrue(any(not r["tested"].any() for r in capture.records))
        self.assertTrue(any((r["radius_gate"] & ~r["tested"]).any()
                            for r in capture.records))
        self.assertEqual(sum(int(r["tested"].sum()) for r in capture.records),
                         actual_stats["inball_candidates_tested"])
        self.assertEqual(sum(int(r["nominal_pass"].sum()) for r in capture.records),
                         actual_stats["inball_occupancy_passes"])

    def make_model(self, points):
        return WaveguideV1(
            points, kernel=self.kernel, geometry_kernel=self.geometry,
            frame_kernel=self.geometry, stage=SurfaceStage(False, False),
            volume_aabb=True, reuse_relay_geometry=True,
            inball_min_ratio=1.18, inball_fallback_ratio=None)

    def test_native_fit_single_worker_output_and_counters_unchanged(self):
        rotation = Rotation.random(random_state=551).as_matrix()
        points = self.cube[np.random.default_rng(19).permutation(len(self.cube))] @ rotation.T
        expected_model = self.make_model(points)
        expected = expected_model.fit(random_state=73, workers=1)
        actual_model = self.make_model(points)
        with InballCapture() as capture:
            actual = actual_model.fit(random_state=73, workers=1)
        for field in ("labels", "dimensions", "covered", "certified"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
        expected_stats = {k: v for k, v in expected.stats.items() if not k.endswith("seconds")}
        actual_stats = {k: v for k, v in actual.stats.items() if not k.endswith("seconds")}
        self.assertEqual(actual_stats, expected_stats)
        self.assertEqual(actual_model.inball_diagnostics, expected_model.inball_diagnostics)
        for actual_mask, expected_mask in zip(actual_model._volume_masks, expected_model._volume_masks):
            np.testing.assert_array_equal(actual_mask, expected_mask)
        self.assert_provenance(capture.records)

    def test_exception_restores_production_functions(self):
        original_endpoints, original_inball = chords.endpoints, chords.inball_test

        with self.assertRaisesRegex(RuntimeError, "injected inball failure"):
            with InballCapture():
                grid = RecordingGrid(self.probe.tree)
                original_query = grid.query

                def fail_on_occupancy(points, radius):
                    if np.asarray(points).shape == (16 * 28, 3):
                        raise RuntimeError("injected inball failure")
                    return original_query(points, radius)

                grid.query = fail_on_occupancy
                self.decode(grid, {})
        self.assertIs(chords.endpoints, original_endpoints)
        self.assertIs(chords.inball_test, original_inball)
        with InballCapture() as next_capture:
            self.decode(RecordingGrid(self.probe.tree), {})
        self.assertTrue(next_capture.records)

    def test_nested_and_second_execution_thread_rejected(self):
        original_endpoints, original_inball = chords.endpoints, chords.inball_test
        with InballCapture():
            with self.assertRaisesRegex(RuntimeError, "nested or concurrent"):
                with InballCapture():
                    pass
            chords.endpoints(self.probe, self.seed, self.bank, 4.25)
            with ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(chords.endpoints, self.probe, self.seed, self.bank, 4.25)
                with self.assertRaisesRegex(RuntimeError, "single serial execution thread"):
                    job.result()
        self.assertIs(chords.endpoints, original_endpoints)
        self.assertIs(chords.inball_test, original_inball)


if __name__ == "__main__":
    unittest.main()

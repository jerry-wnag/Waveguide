"""Behavioral regressions for the fixed-budget conservative probing pilot.

These tests compare real production calls and a finite candidate pool.  They
do not treat an observational geometric witness as a physical-object label.
"""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.six_local_fixes.bounded_probe_capture import (
    LiteCapture, fixed_budget_audit,
)
from waveguide._engine import chords, hybrid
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
        return self.tree.query(points, eps=0.)[0] <= radius


def cube_points():
    axis = np.arange(10., dtype=float)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)


def assert_witness(test, points, witness):
    """Check evidence against raw observations, independently of its producer."""
    ids = np.asarray(witness["endpoint_ids"])
    t = np.asarray(witness["endpoint_t"])
    vertices = np.asarray(witness["vertices"])
    test.assertEqual(ids.shape, (3, 2))
    test.assertEqual(t.shape, (3,))
    test.assertTrue(np.all((ids >= 0) & (ids < len(points))))
    test.assertTrue(np.isfinite(t).all())
    test.assertTrue(np.all((t >= 0.) & (t <= 1.)))
    pair = points[ids]
    reconstructed = (1. - t[:, None]) * pair[:, 0] + t[:, None] * pair[:, 1]
    np.testing.assert_allclose(reconstructed, vertices[1:], rtol=0., atol=8e-13)
    np.testing.assert_array_equal(points[witness["seed"]], vertices[0])
    query = np.asarray(witness["query_points"])
    test.assertEqual(query.shape, (28, 3))
    support = points[np.asarray(witness["support_ids"])]
    np.testing.assert_allclose(np.linalg.norm(query - support, axis=1),
                               witness["query_distances"], rtol=0., atol=8e-13)
    test.assertTrue(np.all(np.asarray(witness["margins"]) > 0.))


class LiteCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="wg-bounded-probe-")
        path = Path(cls.directory.name)
        cls.kernel = compile_kernel(path / "trace.so")
        cls.geometry = compile_geometry(path / "geometry.so")
        cls.points = cube_points()
        cls.probe = chords.ChordProbe(cls.points)
        cls.seed = int(np.linalg.norm(cls.probe.points, axis=1).argmin())
        cls.bank = cls.probe.probe(cls.seed, chords.directions(64))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def decode(self, grid, stats):
        return chords.chord_decode(
            self.probe, self.seed, readout=self.bank, grid=grid,
            test_inball=True, short_circuit=True, diagnostics=stats)

    def capture(self):
        with LiteCapture() as captured:
            self.decode(RecordingGrid(self.probe.tree), {})
        return captured

    def test_capture_preserves_decode_and_every_original_oracle_call(self):
        reference_grid, actual_grid = RecordingGrid(self.probe.tree), RecordingGrid(self.probe.tree)
        reference_stats, actual_stats = {}, {}
        reference = self.decode(reference_grid, reference_stats)
        with LiteCapture() as captured:
            actual = self.decode(actual_grid, actual_stats)
        self.assertEqual(reference, actual)
        self.assertEqual(reference_stats, actual_stats)
        self.assertEqual(len(reference_grid.calls), len(actual_grid.calls))
        for (want_points, want_radius), (got_points, got_radius) in zip(
                reference_grid.calls, actual_grid.calls):
            np.testing.assert_array_equal(want_points, got_points)
            self.assertEqual(want_radius, got_radius)
        self.assertEqual(len(captured.regions), 1)
        region = captured.regions[0]
        self.assertIs(region["bank"], self.bank)
        self.assertTrue(region["nominal"])
        self.assertEqual(len(region["scales"]), len(reference[2]))
        self.assertEqual(len(region["nominal"]), actual_stats["inball_occupancy_passes"])

    def test_capture_preserves_native_single_worker_fit_outputs_and_counters(self):
        rotation = Rotation.random(random_state=551).as_matrix()
        points = self.points[np.random.default_rng(19).permutation(len(self.points))] @ rotation.T

        def make_model():
            return WaveguideV1(
                points, kernel=self.kernel, geometry_kernel=self.geometry,
                frame_kernel=self.geometry, stage=SurfaceStage(False, False),
                volume_aabb=True, reuse_relay_geometry=True,
                inball_min_ratio=1.18, inball_fallback_ratio=None)

        reference_model, actual_model = make_model(), make_model()
        reference = reference_model.fit(random_state=73, workers=1)
        with LiteCapture() as captured:
            actual = actual_model.fit(random_state=73, workers=1)
        for field in ("labels", "dimensions", "covered", "certified"):
            np.testing.assert_array_equal(getattr(reference, field), getattr(actual, field))
        wanted = {k: v for k, v in reference.stats.items() if not k.endswith("seconds")}
        got = {k: v for k, v in actual.stats.items() if not k.endswith("seconds")}
        self.assertEqual(wanted, got)
        self.assertEqual(reference_model.inball_diagnostics, actual_model.inball_diagnostics)
        for want, value in zip(reference_model._volume_masks, actual_model._volume_masks):
            np.testing.assert_array_equal(want, value)
        self.assertTrue(captured.regions)

    def test_fixed_U_pruning_preserves_same_selected_witnesses(self):
        captured = self.capture()
        saved_queries = [c["query_points"].copy() for c in captured.regions[0]["nominal"]]
        saved_any = False
        for uncertainty in (0., .05, .1, .49):
            full = fixed_budget_audit(captured, uncertainty, max_regions=1, prune=False)
            pruned = fixed_budget_audit(captured, uncertainty, max_regions=1, prune=True)
            self.assertEqual(full["region_accepted"], pruned["region_accepted"])
            self.assertEqual(full["difficult"], pruned["difficult"])
            self.assertEqual(len(full["witnesses"]), len(pruned["witnesses"]))
            self.assertLessEqual(pruned["counters"]["query_points"], full["counters"]["query_points"])
            saved_any |= pruned["counters"]["query_points"] < full["counters"]["query_points"]
            self.assertEqual(pruned["counters"]["spacing_envelope_calls"], 1)
            for want, got in zip(full["witnesses"], pruned["witnesses"]):
                self.assertEqual(want["nominal_candidate_index"], got["nominal_candidate_index"])
                np.testing.assert_array_equal(want["endpoint_ids"], got["endpoint_ids"])
                np.testing.assert_array_equal(want["margins"], got["margins"])
                assert_witness(self, self.probe.points, got)
        self.assertTrue(saved_any, "The fixture must actually exercise upper-bound rejection")
        self.assertTrue(fixed_budget_audit(captured, 0.)["witnesses"])
        for original, candidate in zip(saved_queries, captured.regions[0]["nominal"]):
            np.testing.assert_array_equal(original, candidate["query_points"])

    def test_unknown_or_population_unstable_budget_never_passes(self):
        captured = self.capture()
        unknown = fixed_budget_audit(captured, None)
        self.assertEqual(unknown["reason"], "unknown_error_budget")
        self.assertFalse(unknown["witnesses"])
        # The lattice has exact minimum separation 1; equality is not stable.
        unstable = fixed_budget_audit(captured, .5)
        self.assertEqual(unstable["reason"], "population_unstable")
        self.assertFalse(unstable["population_stable"])
        self.assertFalse(unstable["witnesses"])
        self.assertFalse(unstable["difficult"])
        self.assertEqual(unstable["counters"]["query_points"], 0)
        for invalid in (-.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                fixed_budget_audit(captured, invalid)

    def test_capture_exception_restores_every_patched_entrypoint(self):
        expected = (hybrid.chord_decode, chords.chord_decode, chords.endpoints,
                    chords.query_graph, chords.inball_test)
        grid = RecordingGrid(self.probe.tree)
        original = grid.query

        def injected(points, radius):
            if np.asarray(points).shape == (16 * 28, 3):
                raise RuntimeError("injected query failure")
            return original(points, radius)

        grid.query = injected
        with self.assertRaisesRegex(RuntimeError, "injected query failure"):
            with LiteCapture():
                self.decode(grid, {})
        actual = (hybrid.chord_decode, chords.chord_decode, chords.endpoints,
                  chords.query_graph, chords.inball_test)
        for want, got in zip(expected, actual):
            self.assertIs(want, got)
        self.assertTrue(self.capture().regions)


class BoundedSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.six_local_fixes.bounded_probe import Budget, search_region
        cls.Budget = Budget
        cls.search_region = staticmethod(search_region)
        cls.probe = chords.ChordProbe(cube_points())
        cls.seed = int(np.linalg.norm(cls.probe.points, axis=1).argmin())
        cls.bank = cls.probe.probe(cls.seed, chords.directions(64))
        with LiteCapture() as captured:
            chords.chord_decode(cls.probe, cls.seed, readout=cls.bank,
                                test_inball=True, short_circuit=True)
        cls.scales = captured.regions[0]["scales"]

    def search(self, uncertainty=.1, lower=.8, upper=1.2, **kwargs):
        return self.search_region(
            self.probe, self.seed, self.bank, uncertainty, lower, upper,
            1e-11, observed_scales=self.scales, **kwargs)

    def test_population_stability_requires_explicit_positive_input(self):
        result = self.search(uncertainty=0., lower=1., upper=1.)
        self.assertIsNone(result["witness"])
        self.assertFalse(result["witnesses"])
        for counter in ("candidate_evaluations", "query_points", "rays_added"):
            self.assertEqual(result["counters"][counter], 0)

    def test_limits_bound_work_even_when_no_witness_can_be_returned(self):
        config = self.Budget(extra_rays=2, max_candidates=1, max_query_points=1)
        for mode in ("reuse", "uniform", "directed"):
            result = self.search(mode=mode, population_stable=True, config=config)
            self.assertLessEqual(result["counters"]["candidate_evaluations"], 1)
            self.assertLessEqual(result["counters"]["query_points"], 1)
            self.assertLessEqual(result["counters"]["rays_added"], 2)
            self.assertIsNone(result["witness"])
            self.assertNotEqual(result["reason"], "no_solid")

    def test_zero_supplementary_budget_abstains_without_hidden_work(self):
        result = self.search(
            mode="directed", population_stable=True,
            config=self.Budget(extra_rays=0, max_candidates=0, max_query_points=0))
        self.assertIsNone(result["witness"])
        for key in ("candidate_evaluations", "query_points", "rays_added"):
            self.assertEqual(result["counters"][key], 0)

    def test_reuse_success_is_preserved_without_extra_rays(self):
        base = self.search(uncertainty=0., lower=1., upper=1.,
                           mode="reuse", population_stable=True)
        self.assertIsNotNone(base["witness"], "Positive fixture must find a reusable witness")
        assert_witness(self, self.probe.points, base["witness"])
        for mode in ("uniform", "directed"):
            result = self.search(uncertainty=0., lower=1., upper=1.,
                                 mode=mode, population_stable=True,
                                 snapshot=base["snapshot"])
            self.assertIsNotNone(result["witness"])
            self.assertEqual(result["counters"]["rays_added"], 0)
            np.testing.assert_array_equal(base["witness"]["vertices"], result["witness"]["vertices"])
            np.testing.assert_array_equal(base["witness"]["margins"], result["witness"]["margins"])

    def test_supplementary_modes_preserve_inputs_and_witness_provenance(self):
        # Both the production and bounded reuse candidates fail at U=.2;
        # therefore this test actually executes the extra-ray path.
        bank_anchor = self.bank.anchor.copy()
        original_rays = self.probe.ray_count
        original_bridges = deepcopy(self.probe.bridges)
        original_cache = {k: v.copy() for k, v in self.probe._escape_neighbors.items()}
        base = self.search(uncertainty=.2, lower=.6, upper=1.4,
                           mode="reuse", population_stable=True)
        self.assertIsNone(base["witness"])
        snapshot_counters = deepcopy(base["snapshot"]["counters"])
        snapshot_known = {key: value["known"].copy()
                          for key, value in base["snapshot"]["scales"].items()}
        config = self.Budget(extra_rays=8, max_candidates=128, max_query_points=4096)
        results = [self.search(uncertainty=.2, lower=.6, upper=1.4,
                               mode=mode, population_stable=True,
                               snapshot=base["snapshot"], config=config)
                   for mode in ("uniform", "directed")]
        for result in results:
            self.assertLessEqual(result["counters"]["candidate_evaluations"], 128)
            self.assertLessEqual(result["counters"]["query_points"], 4096)
            self.assertLessEqual(result["counters"]["rays_added"], 8)
            self.assertGreater(result["counters"]["rays_added"], 0)
            for witness in result["witnesses"]:
                assert_witness(self, self.probe.points, witness)
        np.testing.assert_array_equal(bank_anchor, self.bank.anchor)
        self.assertEqual(original_rays, self.probe.ray_count)
        self.assertEqual(original_bridges, self.probe.bridges)
        self.assertEqual(set(original_cache), set(self.probe._escape_neighbors))
        for key in original_cache:
            np.testing.assert_array_equal(original_cache[key], self.probe._escape_neighbors[key])
        self.assertEqual(snapshot_counters, base["snapshot"]["counters"])
        for key, value in snapshot_known.items():
            np.testing.assert_array_equal(value, base["snapshot"]["scales"][key]["known"])

    def test_added_ray_witness_has_reconstructible_original_point_provenance(self):
        # One original ray cannot generate a tetrahedron. Any accepted witness
        # therefore necessarily uses endpoints supplied by additional rays.
        probe = chords.ChordProbe(cube_points())
        bank = probe.probe(0, np.array([[1., 0., 0.]]))
        arguments = dict(U=0., spacing_lower=1., spacing_upper=1.,
                         guard=1e-11, population_stable=True)
        base = self.search_region(probe, 0, bank, mode="reuse", **arguments)
        self.assertIsNone(base["witness"])
        self.assertEqual(base["counters"]["candidate_evaluations"], 0)
        for mode in ("uniform", "directed"):
            result = self.search_region(probe, 0, bank, mode=mode,
                                         snapshot=base["snapshot"], **arguments)
            self.assertIsNotNone(result["witness"])
            self.assertEqual(result["witness"]["source"], "added")
            self.assertGreater(result["counters"]["rays_added"], 0)
            assert_witness(self, probe.points, result["witness"])


if __name__ == "__main__":
    unittest.main()

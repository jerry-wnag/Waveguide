"""Semantic boundary checks for the isolated frozen-witness audit.

The examples use actual point-cloud spacing and nearest-point distances.  They
exercise rejection/abstention and an independent geometric counterexample;
they do not rerun the expensive fit or repeat the bounds module's tests.
"""

import unittest

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from benchmarks.run_bounded_uncertainty import (
    audit_candidates,
    concatenate_records,
    covered_by_balls,
    verify_corresponding_clean,
)
from experiments.six_local_fixes.uncertainty_bounds import spacing_envelope, tetra_geometry
from waveguide._engine.chords import GEOMETRIC_EPS
from waveguide._engine.waveguide_v02 import directions


def witnessed_lattice():
    """Two geometrically supported witnesses; only the first nominally passed."""
    axis = np.arange(9, dtype=float)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    points = np.unique(points, axis=0)
    lookup = {tuple(point): index for index, point in enumerate(points)}
    seed = lookup[(0., 0., 0.)]
    endpoint_coordinates = np.array([
        [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
        [[8., 0., 0.], [0., 8., 0.], [0., 0., 7.]],
    ])
    endpoint_ids = np.array([
        [[lookup[tuple(point)]]*2 for point in row]
        for row in endpoint_coordinates
    ], dtype=np.int64)
    vertices = np.concatenate((np.zeros((2, 1, 3)), endpoint_coordinates), axis=1)
    centers, radii = tetra_geometry(vertices)
    queries = centers[:, None] + (.96*radii)[:, None, None] * directions(28)[None]
    distances = cKDTree(points).query(queries.reshape(-1, 3))[0].reshape(2, 28)
    spacing = spacing_envelope(points, 0., np.array([seed]))["observed_calibrated"][0]
    eps = np.full(2, GEOMETRIC_EPS*spacing)
    if not np.all(distances <= eps[:, None]):
        raise AssertionError("The positive audit fixture must have real observed query support")
    return points, {
        "seed_ids": np.full(2, seed, dtype=np.int64),
        "endpoint_ids": endpoint_ids,
        "endpoint_t": np.zeros((2, 3)),
        "vertices": vertices,
        "centers": centers,
        "radii": radii,
        "query_distances": distances,
        "query_points": queries,
        "eps": eps,
        "nominal_pass": np.array([True, False]),
        "nominal_tested": np.array([True, False]),
        "call_ids": np.zeros(2, dtype=np.int64),
        "provenance_valid": np.ones(2, dtype=bool),
        "reconstruction_error": np.zeros((2, 3)),
    }


class UncertaintyAuditTests(unittest.TestCase):
    def test_unknown_budget_abstains_even_for_a_supported_witness(self):
        points, candidates = witnessed_lattice()
        known = audit_candidates(points, candidates, 0.)
        self.assertTrue(known["geometry_pass"][0])
        self.assertTrue(known["support_pass"][0])
        unknown = audit_candidates(points, candidates, None)
        self.assertEqual(unknown["reason"], "unknown_error_budget")
        self.assertFalse(unknown["population_stable"])
        np.testing.assert_array_equal(unknown["geometry_pass"], [False, False])
        np.testing.assert_array_equal(unknown["support_pass"], [False, False])

    def test_invalid_provenance_abstains_without_dereferencing_invalid_ids(self):
        points, candidates = witnessed_lattice()
        candidates["provenance_valid"][0] = False
        candidates["endpoint_ids"][0] = len(points) + 100
        candidates["endpoint_t"][0] = np.nan
        result = audit_candidates(points, candidates, .025)
        self.assertFalse(result["geometry_pass"][0])
        self.assertFalse(result["support_pass"][0])
        clean = points + np.array([.02, 0., 0.])
        clean_radii, clean_scales, maximum = verify_corresponding_clean(
            points, clean, candidates, result, .025)
        self.assertTrue(np.isnan(clean_radii[0]))
        self.assertTrue(np.isfinite(clean_radii[1]))
        self.assertTrue(np.isfinite(clean_scales).all())
        self.assertLessEqual(maximum, .025 + 1e-12)

    def test_excess_reconstruction_error_abstains(self):
        points, candidates = witnessed_lattice()
        baseline = audit_candidates(points, candidates, 0.)
        self.assertTrue(baseline["support_pass"][0])
        candidates["reconstruction_error"][0, 1] = .5
        result = audit_candidates(points, candidates, 0.)
        self.assertFalse(result["geometry_pass"][0])
        self.assertFalse(result["support_pass"][0])
        clean_radii, _, _ = verify_corresponding_clean(points, points, candidates, result, 0.)
        self.assertTrue(np.isnan(clean_radii[0]))
        self.assertTrue(np.isfinite(clean_radii[1]))

    def test_empty_candidates_preserve_empty_shapes(self):
        points, _ = witnessed_lattice()
        candidates = concatenate_records([], points)
        for U in (0., .05):
            result = audit_candidates(points, candidates, U)
            self.assertEqual(result["geometry_pass"].shape, (0,))
            self.assertEqual(result["support_pass"].shape, (0,))
            self.assertFalse(covered_by_balls(points, candidates, result["geometry_pass"], U).any())
            clean_radii, clean_scales, maximum = verify_corresponding_clean(
                points, points, candidates, result, U)
            self.assertEqual(clean_radii.shape, (0,))
            self.assertEqual(clean_scales.shape, (0,))
            self.assertEqual(maximum, 0.)
        unknown = audit_candidates(points, candidates, None)
        self.assertEqual(unknown["geometry_pass"].shape, (0,))

    def test_retained_sets_are_subsets_and_monotone_for_fixed_observations(self):
        points, candidates = witnessed_lattice()
        initial = audit_candidates(points, candidates, 0.)
        np.testing.assert_array_equal(initial["geometry_pass"], [True, False])
        np.testing.assert_array_equal(initial["support_pass"], [True, False])
        previous_g = initial["geometry_pass"]
        previous_s = initial["support_pass"]
        previous_cover = covered_by_balls(points, candidates, previous_s, 0.)
        for U in (.025, .05, .10, .20, .30, .49, .50):
            current = audit_candidates(points, candidates, U)
            geometry, support = current["geometry_pass"], current["support_pass"]
            self.assertFalse(np.any(geometry & ~candidates["nominal_pass"]))
            self.assertFalse(np.any(support & ~geometry))
            self.assertFalse(np.any(geometry & ~previous_g))
            self.assertFalse(np.any(support & ~previous_s))
            cover = covered_by_balls(points, candidates, support, U)
            self.assertFalse(np.any(cover & ~previous_cover))
            previous_g, previous_s, previous_cover = geometry, support, cover
        self.assertFalse(previous_g.any())
        self.assertFalse(previous_s.any())

    def test_valid_corresponding_geometry_survives_a_common_translation(self):
        points, candidates = witnessed_lattice()
        U = .025
        clean = points + np.array([.02, -.01, 0.])
        result = audit_candidates(points, candidates, U)
        clean_radii, clean_scales, maximum = verify_corresponding_clean(
            points, clean, candidates, result, U)
        np.testing.assert_allclose(clean_radii, candidates["radii"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(clean_scales, candidates["eps"] / GEOMETRIC_EPS,
                                   atol=1e-13, rtol=0)
        self.assertAlmostEqual(maximum, np.linalg.norm([.02, -.01, 0.]), places=12)

    def test_point_containment_requires_two_displacement_budgets(self):
        # This regular tetrahedron has incenter zero, radius 1, and a face x=1.
        # Its support vertices can move -U in x while an independently measured
        # target moves +U.  A point at x=.7 then leaves the true hull for U=.2,
        # even though .7 < r-U=.8.  The stronger r-2U=.6 rule rejects it.
        tetrahedron = np.array([
            [-3., 0., 0.], [1., 2*np.sqrt(2), 0.],
            [1., -np.sqrt(2), np.sqrt(6)], [1., -np.sqrt(2), -np.sqrt(6)],
        ])
        centers, radii = tetra_geometry(tetrahedron[None])
        np.testing.assert_allclose(centers, 0., atol=1e-14)
        np.testing.assert_allclose(radii, 1., atol=1e-14)
        targets = np.array([[0., 0., 0.], [.59, 0., 0.], [.6, 0., 0.], [.7, 0., 0.]])
        points = np.vstack((tetrahedron, targets))
        candidate = {"centers": centers, "radii": radii}
        U = .2
        covered = covered_by_balls(points, candidate, np.array([True]), U)
        np.testing.assert_array_equal(covered[-4:], [True, True, False, False])

        moved_hull = ConvexHull(tetrahedron - [U, 0., 0.])
        equations = moved_hull.equations
        true_bad_target = targets[-1] + [U, 0., 0.]
        true_good_target = targets[1] + [U, 0., 0.]
        self.assertGreater(float((equations[:, :3] @ true_bad_target + equations[:, 3]).max()), 0.)
        self.assertLess(float((equations[:, :3] @ true_good_target + equations[:, 3]).max()), 0.)


if __name__ == "__main__":
    unittest.main()

"""Checks for the isolated bounded-perturbation geometry experiment."""

import unittest

import numpy as np
from scipy.spatial import ConvexHull

from experiments.six_local_fixes.uncertainty_bounds import (
    spacing_envelope,
    tetra_geometry,
)


def lattice(width=3):
    axis = np.arange(width, dtype=float)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)


def perturb(rng, points, U):
    direction = rng.normal(size=points.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return points + U * rng.random((len(points), 1)) * direction


class SpacingEnvelopeTests(unittest.TestCase):
    def test_nested_neighbor_median_counterexample(self):
        points = np.array([
            [0, 0, 0], [.8, 0, 0], [0, .9, 0],
            [1, 0, 0], [-1.000001, 0, 0], [1.01, 0, 0],
        ], dtype=float)
        moved = points.copy()
        moved[4, 0] = -.999999
        U = 2e-6
        observed = spacing_envelope(points, 0, np.array([0]))
        actual = spacing_envelope(moved, 0, np.array([0]))
        bounds = spacing_envelope(points, U, np.array([0]))
        self.assertAlmostEqual(observed["observed_base"][0], .555)
        self.assertAlmostEqual(actual["observed_base"][0], 1.052079728939615)
        self.assertGreater(actual["observed_base"][0], observed["observed_base"][0] + 2*U)
        self.assertLessEqual(actual["observed_calibrated"][0], bounds["upper"][0])
        self.assertGreaterEqual(actual["observed_calibrated"][0], bounds["lower"][0])

    def test_regular_lattice_excludes_calibration(self):
        result = spacing_envelope(lattice(), .2)
        self.assertTrue(result["population_stable"])
        self.assertTrue(result["calibration_excluded"].all())
        np.testing.assert_allclose(result["observed_calibrated"], 1.0)
        np.testing.assert_allclose(result["upper"], 1.4)
        np.testing.assert_allclose(result["lower"], .6)

    def test_cluster_calibration_and_exact_zero_budget(self):
        small = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [.01, .01, 0]])
        ring = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
        points = np.vstack((small, ring))
        exact = spacing_envelope(points, 0)
        self.assertGreater(exact["observed_calibrated"][0], 10*exact["observed_base"][0])
        self.assertFalse(exact["calibration_excluded"][0])
        np.testing.assert_array_equal(exact["lower"], exact["observed_calibrated"])
        np.testing.assert_array_equal(exact["upper"], exact["observed_calibrated"])
        uncertain = spacing_envelope(points, .001)
        self.assertTrue(uncertain["population_stable"])
        self.assertFalse(uncertain["calibration_excluded"][0])
        self.assertGreaterEqual(uncertain["upper"][0], exact["observed_calibrated"][0])

    def test_zero_budget_matches_current_engine_spacing(self):
        from waveguide._engine.baseline.waveguide import Waveguide
        from waveguide._engine.chords import ChordProbe

        rng = np.random.default_rng(91)
        packet = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [.01, .01, 0]])
        ring = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
        for cloud in (lattice(), rng.normal(size=(35, 3)), np.vstack((packet, ring))):
            # The actual constructor sorts with np.unique; compare in that
            # exact identity order rather than assuming the input order.
            points = np.unique(cloud, axis=0)
            bounds = spacing_envelope(points, 0)
            np.testing.assert_array_equal(bounds["observed_base"], Waveguide(points).spacing)
            np.testing.assert_array_equal(bounds["observed_calibrated"], ChordProbe(points).spacing)

    def test_random_perturbations_are_inside_envelope(self):
        rng = np.random.default_rng(60129)
        clouds = [lattice(), rng.normal(size=(40, 3))]
        small = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [.01, .01, 0]])
        ring = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
        clouds.append(np.vstack((small, ring)))
        for points in clouds:
            separation = spacing_envelope(points, 0)["min_pair_distance"]
            for fraction in (.025, .1, .2):
                U = separation*fraction
                envelope = spacing_envelope(points, U)
                self.assertTrue(envelope["population_stable"])
                for _ in range(15):
                    actual = spacing_envelope(perturb(rng, points, U), 0)["observed_calibrated"]
                    self.assertTrue(np.all(actual >= envelope["lower"] - 1e-12))
                    self.assertTrue(np.all(actual <= envelope["upper"] + 1e-12))

    def test_budget_monotonicity(self):
        rng = np.random.default_rng(117)
        points = np.r_[lattice(), rng.uniform(-.04, .04, size=(5, 3)) + [5, 0, 0]]
        previous = spacing_envelope(points, 0)
        for U in (.001, .005, .01, .025, .05, .1, .2):
            current = spacing_envelope(points, U)
            self.assertTrue(np.all(current["lower"] <= previous["lower"] + 1e-14))
            self.assertTrue(np.all(current["upper"] >= previous["upper"] - 1e-14))
            self.assertTrue(np.all(~current["calibration_excluded"] | previous["calibration_excluded"]))
            previous = current

    def test_small_population_collision_and_unknown_budget(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        result = spacing_envelope(points, .1)
        self.assertTrue(result["population_stable"])
        self.assertTrue(result["calibration_excluded"].all())
        self.assertFalse(spacing_envelope(points, .5)["population_stable"])
        np.testing.assert_array_equal(
            spacing_envelope(points, .1, np.array([2, 0]))["upper"],
            result["upper"][[2, 0]],
        )
        for invalid in (None, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                spacing_envelope(points, invalid)
        with self.assertRaises(ValueError):
            spacing_envelope(points[:2], .1)
        with self.assertRaises(ValueError):
            spacing_envelope(np.vstack((points, points[0])), .1)
        with self.assertRaises(ValueError):
            spacing_envelope(points, .1, np.array([3]))


class TetraGeometryTests(unittest.TestCase):
    def test_known_tetrahedron_translation_and_degeneracy(self):
        right = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        radius = 1 / (3 + np.sqrt(3))
        centers, radii = tetra_geometry(np.stack((right, right + [9, -3, 4])))
        np.testing.assert_allclose(radii, radius, rtol=1e-14)
        np.testing.assert_allclose(centers[0], [radius]*3, rtol=1e-14)
        np.testing.assert_allclose(centers[1] - centers[0], [9, -3, 4], atol=1e-14)
        flat = right.copy()
        flat[3] = [1, 1, 0]
        centers, radii = tetra_geometry(np.stack((flat, np.zeros((4, 3)))))
        np.testing.assert_array_equal(radii, 0)
        np.testing.assert_allclose(centers, np.stack((flat.mean(axis=0), [0, 0, 0])))
        centers, radii = tetra_geometry(np.zeros((0, 4, 3)))
        self.assertEqual(centers.shape, (0, 3))
        self.assertEqual(radii.shape, (0,))

    def test_inradius_lower_bound_and_fixed_center_containment(self):
        rng = np.random.default_rng(89210)
        tetrahedra = rng.normal(size=(80, 4, 3))
        centers, radii = tetra_geometry(tetrahedra)
        for U in (.025, .05, .1, .2):
            moved = perturb(rng, tetrahedra.reshape(-1, 3), U).reshape(-1, 4, 3)
            _, actual = tetra_geometry(moved)
            self.assertTrue(np.all(actual >= np.maximum(0, radii-U) - 2e-13))
            # Independently inspect all face halfspaces of the moved hull.
            # A ball fits iff every normalized face margin is >= its radius.
            for index in np.flatnonzero(radii >= U):
                equations = ConvexHull(moved[index]).equations
                margins = -(equations[:, :3] @ centers[index] + equations[:, 3])
                self.assertGreaterEqual(float(margins.min()), radii[index]-U-2e-13)

    def test_zero_truncation_does_not_certify_center_when_r_less_than_U(self):
        right = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        centers, radii = tetra_geometry(right[None])
        U = .3
        self.assertLess(radii[0], U)
        moved = right + [U, 0, 0]
        equations = ConvexHull(moved).equations
        signed = equations[:, :3] @ centers[0] + equations[:, 3]
        self.assertGreater(float(signed.max()), 0)
        self.assertEqual(max(0, radii[0]-U), 0)

    def test_frozen_convex_combinations_preserve_vertex_budget(self):
        rng = np.random.default_rng(519)
        points = rng.normal(size=(9, 3))
        U = .12
        moved = perturb(rng, points, U)
        parents = np.array([[1, 2], [3, 4], [5, 6]])
        t = np.array([.2, .6, .9])[:, None]
        endpoints = (1-t)*points[parents[:, 0]] + t*points[parents[:, 1]]
        actual_endpoints = (1-t)*moved[parents[:, 0]] + t*moved[parents[:, 1]]
        self.assertTrue(np.all(np.linalg.norm(actual_endpoints-endpoints, axis=1) <= U+1e-14))
        observed = np.vstack((points[0], endpoints))[None]
        actual = np.vstack((moved[0], actual_endpoints))[None]
        _, radii = tetra_geometry(observed)
        _, actual_radii = tetra_geometry(actual)
        self.assertGreaterEqual(actual_radii[0], max(0, radii[0]-U)-1e-13)


if __name__ == "__main__":
    unittest.main()

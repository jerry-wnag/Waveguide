"""Tests for the frozen directional-covering Proposition 2 error bound."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.six_local_fixes.prop2_uncertainty import (
    FROZEN_28_COS_DELTA, FROZEN_28_DELTA_DEGREES,
    proposition2_max_error, proposition2_radius, spherical_covering_cosine,
)
from waveguide._engine.waveguide_v02 import directions


class Proposition2UncertaintyTests(unittest.TestCase):
    def test_frozen_28_direction_covering_value(self):
        self.assertAlmostEqual(FROZEN_28_COS_DELTA, 0.869552590401604, places=12)
        self.assertAlmostEqual(FROZEN_28_DELTA_DEGREES, 29.593310821064822, places=10)

    def test_covering_cosine_is_rotation_invariant(self):
        base = spherical_covering_cosine(directions(28))
        for seed in range(12):
            rotation = Rotation.random(random_state=np.random.default_rng(seed)).as_matrix()
            self.assertAlmostEqual(spherical_covering_cosine(directions(28) @ rotation.T),
                                   base, places=10)

    def test_proposition2_subtracts_occupancy_and_object_deviation(self):
        lam, eps, eta = 2.0, 0.3, 0.2
        expected = lam * FROZEN_28_COS_DELTA - eps - eta
        self.assertAlmostEqual(proposition2_radius(lam, eps, eta), expected, places=12)

    def test_maximum_eta_for_required_radius(self):
        lam, eps, required = 2.0, 0.3, 0.4
        expected = lam * FROZEN_28_COS_DELTA - eps - required
        self.assertAlmostEqual(proposition2_max_error(lam, eps, required), expected, places=12)
        self.assertAlmostEqual(proposition2_radius(lam, eps, expected, required), 0.0, places=12)

    def test_negative_margin_is_not_clipped_to_a_certificate(self):
        margin = proposition2_radius(0.1, 0.2, 0.3)
        self.assertLess(margin, 0.0)

    def test_invalid_or_negative_error_inputs_rejected(self):
        with self.assertRaises(ValueError):
            proposition2_radius(1.0, -0.1, 0.0)
        with self.assertRaises(ValueError):
            proposition2_radius(1.0, 0.1, np.inf)


if __name__ == "__main__":
    unittest.main()

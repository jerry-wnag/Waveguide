"""Regression tests for the tighter interval-feasible nested-spacing envelope."""
import unittest
import numpy as np
from scipy.spatial import cKDTree

from experiments.six_local_fixes.uncertainty_bounds import (
    spacing_envelope, spacing_envelope_feasible,
)


def calibrated_spacing(points, seed):
    tree=cKDTree(points)
    distances,neighbors=tree.query(points,k=min(9,len(points)))
    pitch=distances[:,2]
    count=min(4,len(points))
    base=float(np.median(pitch[neighbors[seed,:count]]))
    if len(points)<9:
        return base
    small=distances<=.23*distances[:,-1,None]
    first=np.where(~small,distances,np.inf).min(axis=1)
    last=np.where(small,distances,0.).max(axis=1)
    clustered=((small.sum(axis=1)>=3)&(first>=4.*last)&(base<.40*first))
    return float(first[seed] if clustered[seed] else base)


class TightSpacingEnvelopeTests(unittest.TestCase):
    def test_zero_budget_is_exact_and_matches_wide_envelope(self):
        rng=np.random.default_rng(111)
        points=rng.uniform(-4,4,size=(48,3))
        ids=np.array([0,3,7,12,21])
        wide=spacing_envelope(points,0.,ids)
        tight=spacing_envelope_feasible(points,0.,ids)
        np.testing.assert_array_equal(tight["lower"],wide["lower"])
        np.testing.assert_array_equal(tight["upper"],wide["upper"])

    def test_tight_interval_is_nested_inside_original_safe_interval(self):
        rng=np.random.default_rng(112)
        points=rng.uniform(-5,5,size=(60,3))
        ids=np.array([0,5,11,19,27])
        for budget in (.001,.01,.03):
            wide=spacing_envelope(points,budget,ids)
            tight=spacing_envelope_feasible(points,budget,ids)
            self.assertTrue(np.all(tight["lower"]>=wide["lower"]-1e-12))
            self.assertTrue(np.all(tight["upper"]<=wide["upper"]+1e-12))
            self.assertTrue(np.all(tight["lower"]<=tight["upper"]+1e-12))

    def test_random_corresponding_perturbations_remain_inside_tight_interval(self):
        rng=np.random.default_rng(113)
        points=rng.uniform(-6,6,size=(42,3))
        budget=.002
        ids=np.array([0,2,8,17,31])
        env=spacing_envelope_feasible(points,budget,ids)
        self.assertTrue(env["population_stable"])
        for _ in range(40):
            direction=rng.normal(size=points.shape)
            direction/=np.linalg.norm(direction,axis=1,keepdims=True)
            radius=budget*rng.uniform(0,1,size=(len(points),1))
            perturbed=points+direction*radius
            actual=np.asarray([calibrated_spacing(perturbed,int(i)) for i in ids])
            self.assertTrue(np.all(actual>=env["lower"]-1e-10))
            self.assertTrue(np.all(actual<=env["upper"]+1e-10))

    def test_neighbor_switch_counterexample_is_covered(self):
        points=np.array([[0.,0.,0.],[.8,0.,0.],[0.,.9,0.],[1.,0.,0.],
                         [-1.000001,0.,0.],[1.01,0.,0.]])
        moved=points.copy()
        moved[4,0]=-.999999
        budget=2e-6
        env=spacing_envelope_feasible(points,budget,np.array([0]))
        actual=calibrated_spacing(moved,0)
        self.assertGreaterEqual(actual,env["lower"][0]-1e-10)
        self.assertLessEqual(actual,env["upper"][0]+1e-10)

    def test_envelope_is_monotone_as_budget_increases(self):
        rng=np.random.default_rng(114)
        points=rng.uniform(-5,5,size=(50,3))
        ids=np.array([0,4,9])
        budgets=(0.,.001,.003,.006)
        envs=[spacing_envelope_feasible(points,u,ids) for u in budgets]
        for left,right in zip(envs,envs[1:]):
            self.assertTrue(np.all(right["lower"]<=left["lower"]+1e-12))
            self.assertTrue(np.all(right["upper"]>=left["upper"]-1e-12))


if __name__=="__main__":
    unittest.main()

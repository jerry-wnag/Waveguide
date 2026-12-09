"""Tests for maximum worst-case error budget over accepted WG witnesses."""
import unittest
import numpy as np
from benchmarks.run_bounded_uncertainty import (
    maximize_prop2_error_budget, maximize_worst_case_budget,
)
from experiments.six_local_fixes.uncertainty_bounds import (
    spacing_envelope_feasible, tetra_geometry,
)


class MaxWorstCaseBudgetTests(unittest.TestCase):
    def fixture(self):
        axis=np.arange(9.,dtype=float)
        points=np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),axis=-1).reshape(-1,3)
        points=np.unique(points,axis=0)
        lookup={tuple(p):i for i,p in enumerate(points)}
        seed=lookup[(0.,0.,0.)]
        endpoints=np.array([
            [[8.,0.,0.],[0.,8.,0.],[0.,0.,8.]],
            [[8.,0.,0.],[0.,8.,0.],[0.,0.,7.]],
        ])
        vertices=np.concatenate((np.zeros((2,1,3)),endpoints),axis=1)
        centers,radii=tetra_geometry(vertices)
        from waveguide._engine.waveguide_v02 import directions
        queries=centers[:,None]+(.96*radii)[:,None,None]*directions(28)[None]
        from scipy.spatial import cKDTree
        distances=cKDTree(points).query(queries.reshape(-1,3))[0].reshape(2,28)
        # The first witness has actual support; the second is deliberately not accepted.
        spacing=np.median(cKDTree(points).query(points,k=3)[0][:,2])
        eps=np.full(2,.94*spacing)
        return points,{
            "seed_ids":np.full(2,seed,dtype=int),
            "radii":radii,"centers":centers,"query_points":queries,
            "query_distances":distances,"nominal_pass":np.array([True,False]),
            "provenance_valid":np.ones(2,dtype=bool),
            "reconstruction_error":np.zeros((2,3)),
        }

    def test_only_actual_accepted_witness_is_considered(self):
        points,candidates=self.fixture()
        result=maximize_worst_case_budget(points,candidates)
        self.assertEqual(result["accepted_witnesses"],1)
        self.assertEqual(result["eligible_witnesses"],1)
        self.assertGreater(result["best_witness_U"],0.)
        self.assertEqual(result["best_candidate_index"],0)

    def test_global_search_selects_the_most_robust_accepted_candidate(self):
        points,candidates=self.fixture()
        candidates["nominal_pass"][:]=True
        result=maximize_worst_case_budget(points,candidates)
        self.assertEqual(result["accepted_witnesses"],2)
        self.assertEqual(result["eligible_witnesses"],2)
        self.assertEqual(result["best_candidate_index"],0)
        self.assertGreater(result["best_witness_U"],0.)

    def test_larger_error_never_improves_the_fixed_witness_margin(self):
        points,candidates=self.fixture()
        result=maximize_worst_case_budget(points,candidates)
        self.assertGreater(result["best_witness_U"],0.)
        for key in ("best_radius_margin_at_U","best_inside_margin_at_U",
                    "best_support_margin_at_U"):
            self.assertGreater(result[key],-1e-9)

    def test_unknown_or_empty_candidates_do_not_claim_a_budget(self):
        points,candidates=self.fixture()
        candidates["nominal_pass"][:]=False
        result=maximize_worst_case_budget(points,candidates)
        self.assertEqual(result["best_witness_U"],0.)
        self.assertEqual(result["best_candidate_index"],-1)

    def test_tight_spacing_envelope_never_reduces_prop2_budget(self):
        points,candidates=self.fixture()
        same=np.array([True,False])
        wide=maximize_prop2_error_budget(points,candidates,same,True,0.0)
        tight=maximize_prop2_error_budget(
            points,candidates,same,True,0.0,
            spacing_function=spacing_envelope_feasible)
        self.assertGreaterEqual(tight["prop2_best_U"]+1e-10,wide["prop2_best_U"])
        self.assertGreaterEqual(
            tight["prop2_supported_candidates_at_budget"],
            wide["prop2_supported_candidates_at_budget"])

    def test_prop2_budget_requires_same_object_oracle_premise(self):
        points,candidates=self.fixture()
        no_owner=maximize_prop2_error_budget(
            points,candidates,np.zeros(2,dtype=bool),True,0.0)
        self.assertEqual(no_owner["prop2_best_U"],0.)
        owned=maximize_prop2_error_budget(
            points,candidates,np.array([True,False]),True,0.0)
        self.assertGreater(owned["prop2_theorem_Umax"],0.)
        self.assertGreater(owned["prop2_best_U"],0.)
        self.assertGreater(owned["prop2_best_ball_radius_at_budget"],0.)

    def test_prop2_unknown_convexity_abstains(self):
        points,candidates=self.fixture()
        result=maximize_prop2_error_budget(
            points,candidates,np.array([True,False]),False,0.0)
        self.assertEqual(result["prop2_best_U"],0.)
        self.assertEqual(result["prop2_eligible_candidates"],0)

    def test_candidate_failing_at_zero_uncertainty_is_not_selected(self):
        points,candidates=self.fixture()
        candidates["query_distances"][0,:]=1e6
        result=maximize_worst_case_budget(points,candidates)
        self.assertEqual(result["best_witness_U"],0.)
        self.assertEqual(result["best_candidate_index"],-1)


if __name__=="__main__":
    unittest.main()

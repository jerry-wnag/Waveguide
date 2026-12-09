"""Regression checks for the optional retry's observable state and seed order.

Run with ``python -m unittest discover -s tests -p 'test_lf1_fallback.py'``.
The high=10 cube is a deliberately forced retry, not a threshold-quality claim.
"""
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from waveguide._engine.baseline.waveguide import ProbeConfig
from waveguide._engine.hybrid import ChordSurface
from waveguide._engine.native import compile_kernel
from waveguide._engine.pressure import fixture
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import compile_geometry
from waveguide._engine.surface import SurfaceStage


class FallbackStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory(prefix="wg-lf1-state-")
        root=Path(cls.directory.name)
        cls.kernel=compile_kernel(root/"trace.so")
        cls.geometry=compile_geometry(root/"geometry.so")
        seed=72031
        cls.sheets=fixture("sheets","uniform",np.random.default_rng(seed))
        cls.sheets=cls.sheets@Rotation.random(random_state=np.random.default_rng(seed+500)).as_matrix().T
        axis=np.arange(-4.,5.)
        cube=np.column_stack([z.ravel() for z in np.meshgrid(axis,axis,axis,indexing="ij")])
        cube=cube@Rotation.random(random_state=550).as_matrix().T
        # Input reconstruction must retain duplicate rows and their original order.
        cube=np.vstack((cube,cube[[0,5,350,5]]))
        cls.cube=cube[np.random.default_rng(17).permutation(len(cube))]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def model(self,points,high=1.18,low=None,**extra):
        options=dict(kernel=self.kernel,geometry_kernel=self.geometry,
                     frame_kernel=self.geometry,stage=SurfaceStage(False,False),
                     volume_aabb=True,reuse_relay_geometry=True)
        options.update(extra)
        return WaveguideV1(points,inball_min_ratio=high,inball_fallback_ratio=low,**options)

    def assert_fit_equal(self,actual,expected):
        for name in ("labels","dimensions","covered","certified"):
            np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name),err_msg=name)

    def assert_state_equal(self,actual,expected):
        for name in ("points","inverse","_original"):
            np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name),err_msg=name)
        for a,b in zip(actual._volume_masks,expected._volume_masks):
            np.testing.assert_array_equal(a,b)
        for name in ("frame_rays","frame_steps","extended","native_fallbacks","rank_fallbacks",
                     "chord_checks","chord_rejected","chord_split_channels","inball_diagnostics",
                     "shell_added","volume_containment_edges","volume_contact_edges",
                     "volume_pairs_possible","volume_pairs_candidates","relay_stats",
                     "relay_proposals"):
            self.assertEqual(getattr(actual,name),getattr(expected,name),name)
        self.assertEqual(len(actual.audit_channels),len(expected.audit_channels))
        for a,b in zip(actual.audit_channels,expected.audit_channels):
            for field in fields(a):
                av,bv=getattr(a,field.name),getattr(b,field.name)
                if isinstance(av,np.ndarray):
                    np.testing.assert_array_equal(av,bv,err_msg=field.name)
                else:
                    self.assertEqual(av,bv,field.name)
            self.assertEqual(actual.endpoints.get(id(a)),expected.endpoints.get(id(b)))

    def test_rejected_retry_preserves_high_state_and_generator(self):
        expected_rng=np.random.default_rng(74749)
        actual_rng=deepcopy(expected_rng)
        expected=self.model(self.sheets)
        expected_raw=expected.fit(random_state=expected_rng)
        actual=self.model(self.sheets,low=.9)
        actual_raw=actual.fit(random_state=actual_rng)
        self.assertEqual(actual_raw.stats["inball_fallback_tried"],1)
        self.assertEqual(actual_raw.stats["inball_fallback_adopted"],0)
        self.assertEqual(actual_rng.bit_generator.state,expected_rng.bit_generator.state)
        self.assert_fit_equal(actual_raw,expected_raw)
        self.assert_state_equal(actual,expected)
        self.assert_fit_equal(actual.refine(actual_raw,SurfaceStage()),
                              expected.refine(expected_raw,SurfaceStage()))
        self.assertEqual(actual.inball_min_ratio,1.18)
        self.assertEqual(actual.inball_fallback_ratio,.9)

    def test_success_adopts_one_pass_state_with_original_input_and_options(self):
        options=dict(config=ProbeConfig(aspect=11.5),soft_shell=True,
                     intersection_fragments=True,rank_guard=False,exterior_witness=False,
                     volume_contacts=False,protected_volume=True,wide_profile_horizon=False,
                     stage=SurfaceStage(False,False,False))
        expected_rng=np.random.default_rng(80)
        actual_rng=deepcopy(expected_rng)
        expected=self.model(self.cube,**options)
        expected_raw=expected.fit(random_state=expected_rng)
        actual=self.model(self.cube,high=10.,low=1.18,**options)
        actual_raw=actual.fit(random_state=actual_rng)
        self.assertEqual(actual_raw.stats["inball_fallback_tried"],1)
        self.assertEqual(actual_raw.stats["inball_fallback_adopted"],1)
        self.assertEqual(actual_rng.bit_generator.state,expected_rng.bit_generator.state)
        self.assert_fit_equal(actual_raw,expected_raw)
        self.assert_state_equal(actual,expected)
        for name in ("config","soft_shell","intersection_fragments","rank_guard",
                     "exterior_witness","volume_contacts","protected_volume",
                     "wide_profile_horizon","volume_aabb","reuse_relay_geometry","stage"):
            self.assertEqual(getattr(actual,name),getattr(expected,name),name)
        self.assert_fit_equal(actual.refine(actual_raw,SurfaceStage()),
                              expected.refine(expected_raw,SurfaceStage()))
        self.assertEqual(actual.inball_min_ratio,10.)
        self.assertEqual(actual.inball_fallback_ratio,1.18)
        self.assertEqual(len(actual_raw.labels),len(self.cube))
        self.assertGreater(actual_raw.stats["inball_fallback_seconds"],0.)

    def test_retry_exception_leaves_high_state_and_generator(self):
        expected_rng=np.random.default_rng(74749)
        actual_rng=deepcopy(expected_rng)
        expected=self.model(self.sheets)
        expected.fit(random_state=expected_rng)
        original_fit=ChordSurface.fit

        def fail_after_low_fit(model,**kwargs):
            result=original_fit(model,**kwargs)
            if model.inball_min_ratio<1.:
                raise RuntimeError("injected retry failure after channel construction")
            return result

        actual=self.model(self.sheets,low=.9)
        with patch.object(ChordSurface,"fit",fail_after_low_fit):
            with self.assertRaisesRegex(RuntimeError,"injected retry failure"):
                actual.fit(random_state=actual_rng)
        self.assertEqual(actual_rng.bit_generator.state,expected_rng.bit_generator.state)
        self.assert_state_equal(actual,expected)
        self.assertEqual(actual.inball_min_ratio,1.18)
        self.assertEqual(actual.inball_fallback_ratio,.9)

    def test_nontriggered_fit_keeps_single_pass_state_and_generator(self):
        expected_rng=np.random.default_rng(80)
        actual_rng=deepcopy(expected_rng)
        expected=self.model(self.cube)
        expected_raw=expected.fit(random_state=expected_rng)
        actual=self.model(self.cube,low=.9)
        actual_raw=actual.fit(random_state=actual_rng)
        self.assertEqual(actual_raw.stats["inball_fallback_tried"],0)
        self.assertEqual(actual_raw.stats["inball_fallback_adopted"],0)
        self.assertEqual(actual_raw.stats["inball_fallback_seconds"],0.)
        self.assertEqual(actual_rng.bit_generator.state,expected_rng.bit_generator.state)
        self.assert_fit_equal(actual_raw,expected_raw)
        self.assert_state_equal(actual,expected)


if __name__=="__main__":
    unittest.main()

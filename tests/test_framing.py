"""Regression tests for shot scale, gaze invariance and vocal lid accents."""
import unittest

import numpy as np

from mmd_to_arkit.constants import ARKIT_52
from mmd_to_arkit.framing import apply_framing, distance_gain
from mmd_to_arkit.solver import SolverConfig, _smooth_gaussian_1d, solve_mmd_to_arkit


class FramingTests(unittest.TestCase):
    def setUp(self):
        self.n = 151
        self.t = np.arange(self.n)
        self.cfg = SolverConfig(distance_strength=1.)
        self.far = np.full(self.n, .055)
        self.src = {k: np.zeros(self.n) for k in ARKIT_52}
        self.score = np.ones((4, self.n))
        self.smile = .68 * np.exp(-((self.t - 75.) / 10.) ** 2)
        for side in ('Left', 'Right'):
            self.src['mouthSmile' + side] = self.smile
            self.src['cheekSquint' + side] = self.smile
            self.src['eyeLookOut' + side] = .3 + .1 * np.sin(self.t)
            self.src['eyeWide' + side].fill(.1)
        self.src['jawOpen'].fill(.41)

    def run_layer(self, sizes=None, vocal=True, protect=False):
        result = {k: v.copy() for k, v in self.src.items()}
        apply_framing(result, self.far if sizes is None else sizes, 30., self.cfg,
                      self.score if vocal else None, np.full(self.n, float(protect)),
                      np.zeros(self.n), _smooth_gaussian_1d)
        return result

    def test_solver_compatibility(self):
        mmd = {'あ': .2 + .5 * self.smile, 'にっこり': self.smile}
        baseline = solve_mmd_to_arkit(mmd, 30.)
        for cfg, sizes in [(SolverConfig(), self.far), (self.cfg, None),
                           (self.cfg, np.full(self.n, .18))]:
            result = solve_mmd_to_arkit(mmd, 30., config=cfg, framing=sizes)
            for name in ARKIT_52:
                np.testing.assert_array_equal(baseline[name], result[name])
        for invalid in (self.far[:-1], self.far * np.nan):
            with self.assertRaises(ValueError):
                solve_mmd_to_arkit(mmd, 30., config=self.cfg, framing=invalid)

    def test_projection_smoothing(self):
        for fps in (24., 30., 60.):
            sizes = np.where(self.t < 75, .18, .055)
            gain = distance_gain(sizes, fps, _smooth_gaussian_1d)
            self.assertEqual(gain[0], 0.)
            self.assertAlmostEqual(gain[-1], 1.)
            self.assertTrue(np.all(np.diff(gain) >= -1e-10))
            self.assertLess(np.max(np.diff(gain)) * fps, 3.6)
            jitter = distance_gain(.085 + .003 * (-1.) ** self.t, fps, _smooth_gaussian_1d)
            self.assertLess(np.ptp(jitter[35:-35]), .001)

    def test_accent_and_gaze(self):
        result = self.run_layer()
        self.assertGreater(result['eyeBlinkRight'].max(), .98)
        self.assertGreater(result['mouthSmileLeft'][75], self.smile[75])
        for name in ARKIT_52:
            if name.startswith('eyeLook'):
                np.testing.assert_array_equal(self.src[name], result[name])
            elif name.startswith('eyeWide'):
                self.assertTrue(np.all(result[name] <= self.src[name]))
        self.cfg.distance_smile = False
        self.assertEqual(self.run_layer()['eyeBlinkLeft'].max(), 0.)

    def test_no_added_blink_on_wink_zoom_or_silence(self):
        self.assertEqual(self.run_layer(vocal=False)['eyeBlinkRight'].max(), 0.)
        sizes = np.where(self.t < 75, .18, .055)
        self.assertEqual(self.run_layer(sizes)['eyeBlinkRight'].max(), 0.)
        self.src['eyeBlinkLeft'][73:78] = 1.
        result = self.run_layer()
        for side in ('Left', 'Right'):
            key = 'eyeBlink' + side
            np.testing.assert_array_equal(result[key], self.src[key])

    def test_closed_lips_round_vowels_and_brows(self):
        for protect in ('mouthPucker', 'mouthFunnel', 'mouthClose'):
            self.src[protect].fill(.8)
            result = self.run_layer(protect=True)
            for name in ('jawOpen', 'mouthSmileLeft', 'mouthStretchRight', 'browOuterUpLeft'):
                np.testing.assert_array_equal(result[name], self.src[name])
            self.src[protect].fill(0.)
        self.cfg.include_mouth = self.cfg.include_brows = self.cfg.include_eyes = False
        result = self.run_layer()
        for name in self.src:
            np.testing.assert_array_equal(result[name], self.src[name])

    def test_no_synthetic_expression_from_camera_alone(self):
        self.smile.fill(0.)
        result = self.run_layer(np.linspace(.2, .03, self.n))
        for name in self.src:
            np.testing.assert_array_equal(result[name], self.src[name])


if __name__ == '__main__':
    unittest.main()

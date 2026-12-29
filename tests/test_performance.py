"""v0.16 expression layers. Synthetic inputs only, at several sample rates."""
import unittest

import numpy as np

from mmd_to_arkit.constants import ARKIT_52
from mmd_to_arkit.gaze import angles_to_arkit_eye_look
from mmd_to_arkit.solver import SolverConfig, solve_mmd_to_arkit, _smooth_gaussian_1d
from mmd_to_arkit.performance import settle_lids, phrase_timing, singing_release
from mmd_to_arkit.framing import apply_framing


def empty(n):
    return {name: np.zeros(n) for name in ARKIT_52}


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        self.n = 151
        self.t = np.arange(self.n) / 30.
        self.peak = np.exp(-((self.t - 2.5) / .16)**2)
        self.score = np.stack([np.ones(self.n), self.peak, np.ones(self.n), self.peak * 0])
        self.zero = np.zeros(self.n)

    def solve(self, write=True, score=True, **options):
        return solve_mmd_to_arkit(
            {'あ': .35 + .45 * self.peak, '笑い': .18 * self.peak}, 30.,
            config=SolverConfig(**options), write_eye_look_curves=write,
            gaze_angles_deg=(12 * np.sin(self.t * 2.), 8 * np.cos(self.t * 2.)),
            vocal_score=self.score if score else None, framing=self.zero + .05)

    def test_zero_default_and_silent_fallback(self):
        ref = self.solve(score=False, distance_strength=1.)
        for k, v in self.solve(score=False, singing_detail=1., distance_strength=1.).items():
            np.testing.assert_array_equal(v, ref[k])
        self.assertEqual((SolverConfig().gaze_response, SolverConfig().phrase_detail,
                          SolverConfig().singing_detail), (0., 0., 0.))

    def test_physical_limits(self):
        angles = np.linspace(0., 18., 181)
        profile = {'eyeLookOutLeft': 7., 'eyeLookInRight': 10.}
        base = angles_to_arkit_eye_look(angles, angles, profile, paired_limits=True)
        out = angles_to_arkit_eye_look(angles, angles, profile, paired_limits=True, soft_limit=1.)
        for k in out:
            np.testing.assert_array_equal(out[k][:56], base[k][:56])
            self.assertTrue(np.all((out[k] >= 0) & (out[k] <= 1)))
        self.assertTrue(np.all(np.diff(out['eyeLookOutLeft']) > 0))
        np.testing.assert_allclose(out['eyeLookOutLeft'] * 7., out['eyeLookInRight'] * 10.)

    def test_no_double_gaze_and_blink_preserved(self):
        for write in [True, False]:
            base = self.solve(write, distance_strength=1.)
            new = self.solve(write, gaze_response=1., phrase_detail=1.,
                             singing_detail=1., distance_strength=1.)
            for k, x in new.items():
                self.assertTrue(np.isfinite(x).all() and np.all((x >= 0.) & (x <= 1.)))
                if k.startswith('eyeBlink') or (not write and k.startswith('eyeLook')):
                    np.testing.assert_array_equal(x, base[k])
        self.assertTrue(np.any(self.solve(gaze_response=1.)['eyeLookOutLeft']
                               != self.solve()['eyeLookOutLeft']))

    def test_disabled_groups(self):
        for key, prefix in [('include_eyes', 'eye'), ('include_brows', 'brow'),
                            ('include_mouth', 'mouth')]:
            base = self.solve(**{key: False})
            new = self.solve(**{key: False}, gaze_response=1., phrase_detail=1., singing_detail=1.)
            for k, v in new.items():
                if k.startswith(prefix):
                    np.testing.assert_array_equal(base[k], v)

    def test_landing_and_closure(self):
        for fps in (24, 30, 60):
            t = np.arange(fps * 3) / fps
            c = empty(len(t))
            target = angles_to_arkit_eye_look(5. * (t >= 1.), t * 0)
            held = (t >= 2.).astype(float)
            for side in ['Left', 'Right']:
                c['eyeBlink' + side] = held.copy()
            settle_lids(c, target, .6 + t * 0., held, fps, 1., _smooth_gaussian_1d)
            self.assertTrue(1.04 <= t[np.argmax(c['eyeSquintLeft'])] < 1.27)
            self.assertGreater(c['cheekSquintLeft'][-1], .08)
            self.assertEqual(c['eyeSquintLeft'][0], 0.)
            np.testing.assert_array_equal(c['eyeBlinkRight'], held)
            np.testing.assert_array_equal(c['cheekSquintLeft'], c['cheekSquintRight'])

    def test_sparse_phrase_and_protection(self):
        score = self.score.copy()
        score[1] += .81 * np.exp(-((self.t - 2.94) / .11)**2)
        for protected in [0., 1.]:
            c = empty(self.n)
            phrase_timing(c, 30., 1., 1., 1., 0., self.zero, self.zero, score,
                          self.peak, self.zero + protected, self.zero, self.peak, _smooth_gaussian_1d)
            if protected:
                self.assertFalse(c['browInnerUp'].any())
            else:
                b = c['browInnerUp']
                self.assertEqual(np.sum((b[1:-1] > b[:-2]) & (b[1:-1] >= b[2:])), 1)
                self.assertLess(b.argmax(), c['mouthSmileLeft'].argmax())
                self.assertLess(c['mouthSmileLeft'].argmax(), c['cheekSquintLeft'].argmax())

    def test_release_and_round_vowel_guards(self):
        score = self.score.copy()
        score[0] = (self.t < 2.).astype(float)
        for guard in [None, 'mouthClose', 'mouthPucker', 'mouthFunnel']:
            c = empty(self.n)
            c['jawOpen'].fill(.6)
            if guard:
                c[guard].fill(.7)
            singing_release(c, 30., 1., score, self.zero, _smooth_gaussian_1d)
            if guard:
                np.testing.assert_array_equal(c['jawOpen'], .6)
            else:
                self.assertLess(c['jawOpen'].min(), .58)
                self.assertEqual(c['jawOpen'][0], .6)
                self.assertGreater(c['cheekSquintLeft'].max(), 0.)

    def test_far_smile_headroom_and_silence(self):
        def solve(level, singing, voice):
            c = empty(self.n)
            for side in ['Left', 'Right']:
                c['mouthSmile' + side].fill(level)
                c['cheekSquint' + side].fill(.67)
            apply_framing(c, self.zero + .05, 30., SolverConfig(distance_strength=1., distance_smile=False),
                          self.score * voice, self.zero, self.zero, _smooth_gaussian_1d, singing=singing)
            return c['mouthSmileLeft']
        self.assertLess(solve(.83, 1., 1.).max(), 1.)
        self.assertGreater(solve(.83, 1., 1.).max(), solve(.7, 1., 1.).max())
        np.testing.assert_array_equal(solve(.6, 1., 0.), solve(.6, 0., 0.))

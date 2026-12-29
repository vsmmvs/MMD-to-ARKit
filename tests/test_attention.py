"""Actor-independent regression cases for v0.17."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mmd_to_arkit.attention import direct_angles, support_cheeks, phrase_acting
from mmd_to_arkit.calibration import measure_expression_travel
from mmd_to_arkit.constants import ARKIT_52
from mmd_to_arkit.solver import SolverConfig, solve_mmd_to_arkit, _smooth_gaussian_1d as smooth
from mmd_to_arkit.vocal import load_direction


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(121) / 30.
        self.cue = np.zeros((8, len(self.t)))
        self.cue[[0, 3, 5], 50:70] = 1.
        self.zero = 0. * self.t
        self.c = {key: self.zero.copy() for key in ARKIT_52}

    def test_relative_travel(self):
        a = np.ones((20, 3))
        a[0] *= 200
        d = {k+s: a*v for k, v in [('eyeBlink', 1.), ('eyeSquint', .5), ('cheekSquint', .05)]
             for s in ('Left', 'Right')}
        measured = measure_expression_travel(d)
        self.assertEqual(measured['eyeSquint'], .5)
        self.assertEqual(measured, measure_expression_travel({k: v*200 for k, v in d.items()}))
        del d['eyeBlinkRight']
        self.assertEqual(measure_expression_travel(d), {})

    def test_lid_availability(self):
        for k in ('Left', 'Right'):
            self.c['cheekSquint'+k][:] = .86
            self.c['eyeBlink'+k][90:] = 1.
        self.c['eyeBlinkLeft'][50:70] = 1.
        travel = dict(eyeBlink=1., eyeSquint=.5, cheekSquint=.4)
        support_cheeks(self.c, travel, 1., 30., smooth)
        self.assertFalse(self.c['eyeSquintLeft'].any())
        travel['cheekSquint'] = .05
        support_cheeks(self.c, travel, 1., 30., smooth)
        for k in ('Left', 'Right'):
            sq = self.c['eyeSquint'+k]
            self.assertGreater(sq[20], .10)
            self.assertEqual(sq[60], 0.)
            self.assertEqual(sq[97], 0.)

    def test_directed_timing_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'test.json'
            def read(row):
                p.write_text(json.dumps({'direction': [row, row]}), encoding='utf8')
                return load_direction(p, self.t)
            x = read(dict(time=2., yaw=4., pitch=-2., mode='soft'))
            self.assertEqual(x.shape, self.cue.shape)
            self.assertEqual(x[0, 60], 4.)
            self.assertEqual(x[-1, 60], 1.)
            self.assertFalse(x[:, :50].any() or x[:, 75:].any())
            for row in [{'time': 2., 'mode': 'oops'}, {'time': np.nan}, {'time': 2., 'attack': 0.},
                        {'time': 2., 'yaw': 5.}, {'time': 2., 'contact': -.1}]:
                with self.assertRaises(ValueError):
                    read(row)
            p.write_text('{}', encoding='utf8')
            self.assertIsNone(load_direction(p, self.t))

    def test_lead_bounded_and_no_drift(self):
        for fps in [24, 30, 60]:
            t = np.arange(3*fps)/fps
            lids = np.zeros((len(t), 2))
            x = 12. * (t >= 1.)
            y = x * .5
            u, v = direct_angles((x, y), lids, fps, 1., {}, None, smooth)
            self.assertGreater(u[fps-1], 0.)
            np.testing.assert_array_equal(u[2*fps:], x[2*fps:])
            cue = np.ones((8, len(t)))
            cue[0] *= -4.
            lids[-1, 0] = 1.
            u, v = direct_angles((x, y), lids, fps, 1., {}, cue, smooth)
            self.assertLessEqual(np.hypot(u-x, v-y).max(), 3.700001)
            self.assertEqual(u[-1], x[-1])

    def solve(self, enabled, source=True, write=True, **settings):
        return solve_mmd_to_arkit({'あ': .4 + .2*np.sin(self.t*6)}, 30.,
            config=SolverConfig(active_attention=enabled, phrase_character=enabled,
                                expression_fit=enabled, **settings),
            gaze_angles_deg=(5*np.sin(self.t*4), self.zero) if source else None,
            write_eye_look_curves=write, direction=self.cue)

    def test_compatibility_and_protected_channels(self):
        cfg = SolverConfig()
        self.assertEqual((cfg.active_attention, cfg.phrase_character, cfg.expression_fit), (0.,)*3)
        for settings in [{}, {'write': False}, {'source': False}, {'include_eyes': False},
                         {'include_mouth': False}, {'include_brows': False}]:
            old, new = [self.solve(power, **settings) for power in [0., 1.]]
            for k, v in new.items():
                self.assertTrue(np.all((0. <= v) & (v <= 1.)))
                if (k.startswith(('eyeBlink', 'mouthClose', 'mouthPucker', 'mouthFunnel', 'jaw'))
                    or settings.get('source') is False or settings.get('include_eyes') is False
                    or (settings.get('write') is False and k.startswith('eyeLook'))
                    or (settings.get('include_brows') is False and k.startswith('brow'))
                    or (settings.get('include_mouth') is False and k.startswith('mouth'))):
                    np.testing.assert_array_equal(v, old[k])
            if not settings:
                self.assertGreater(np.max(abs(new['eyeLookOutLeft']-old['eyeLookOutLeft'])), .01)

    def test_smile_contrast_and_silence(self):
        self.c['mouthSmileLeft'][:] = .72
        self.c['mouthPucker'][55:57] = .9
        self.cue[6, 85:97] = 1.
        def act(score, cues):
            phrase_acting(self.c, 30., 1., .7, 1., .5, self.zero, self.zero, self.zero,
                          score, cues, smooth)
        act(np.zeros((4, 121)), None)
        np.testing.assert_array_equal(self.c['mouthSmileLeft'], .72)
        act(None, self.cue)
        self.assertEqual(self.c['mouthSmileLeft'][55], .72)
        self.assertLess(self.c['mouthSmileLeft'][60], .72)
        self.assertGreater(self.c['mouthSmileLeft'][90], .72)

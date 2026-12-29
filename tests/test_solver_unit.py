"""Pure-Python unit tests for MMD->ARKit solver, calibration math, RDP, and text exporters."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mmd_to_arkit.action_io import extract_shapekey_name, simplify_curve_rdp
from mmd_to_arkit.calibration import load_default_profile, solve_bounded_nnls, solve_eye_channel_deg_per_unit
from mmd_to_arkit.constants import ARKIT_52
from mmd_to_arkit.exporters import export_curves_json, export_livelink_csv, export_unity_anim_yaml
from mmd_to_arkit.gaze import angles_to_arkit_eye_look
from mmd_to_arkit.solver import SolverConfig, solve_mmd_to_arkit


class TestCalibrationAndUtils(unittest.TestCase):
    def test_extract_shapekey_name(self):
        self.assertEqual(extract_shapekey_name('key_blocks["あ"].value'), "あ")
        self.assertEqual(extract_shapekey_name("key_blocks['jawOpen'].value"), "jawOpen")
        self.assertIsNone(extract_shapekey_name('pose.bones["Head"].location'))

    def test_bounded_nnls_recovers_exact_weights(self):
        rng = np.random.default_rng(7)
        A = rng.normal(size=(300, 5))
        w_true = np.array([0.72, 0.0, 0.35, 0.0, 0.50])
        y = A @ w_true
        w_est, r2, cos_sim = solve_bounded_nnls(A, y, l2_reg=1e-5, l1_reg=1e-5)
        self.assertGreater(r2, 0.999)
        self.assertGreater(cos_sim, 0.999)
        np.testing.assert_allclose(w_est, w_true, atol=0.02)

    def test_rdp_simplification_respects_tolerance(self):
        frames = np.arange(0, 120, dtype=np.float64)
        vals = 0.5 * (1.0 + np.sin(frames * 0.15))
        tol = 0.005
        kf_f, kf_v = simplify_curve_rdp(frames, vals, tol)
        self.assertLess(len(kf_f), len(frames))
        self.assertEqual(kf_f[0], frames[0])
        self.assertEqual(kf_f[-1], frames[-1])
        reconstructed = np.interp(frames, kf_f, kf_v)
        self.assertLessEqual(float(np.max(np.abs(reconstructed - vals))), tol + 1e-9)


class TestFullFaceSolver(unittest.TestCase):
    def _make_synthetic_song(self, n: int = 180) -> dict[str, np.ndarray]:
        t = np.arange(n, dtype=np.float64)
        # Alternating vowel pulses with silence gaps
        a = np.clip(np.sin((t - 10) * 0.25), 0.0, 1.0) * ((t >= 10) & (t < 45))
        i = np.clip(np.sin((t - 45) * 0.28), 0.0, 1.0) * ((t >= 45) & (t < 75))
        u = np.clip(np.sin((t - 75) * 0.25), 0.0, 1.0) * ((t >= 75) & (t < 105))
        o = np.clip(np.sin((t - 115) * 0.25), 0.0, 1.0) * ((t >= 115) & (t < 150))

        # Sharp blink around frame 30, smiling eyes 70..110, left wink 130..145, 'にこり' 150..170
        blink = np.zeros(n)
        blink[28:34] = [0.4, 1.0, 1.0, 0.6, 0.2, 0.0]
        warai = np.clip(1.0 - np.abs(t - 90) / 20.0, 0.0, 1.0)
        wink_l = np.clip(1.0 - np.abs(t - 137) / 6.0, 0.0, 1.0)
        nikori = np.clip(1.0 - np.abs(t - 160) / 8.0, 0.0, 1.0)

        return {
            "あ": a,
            "い": i,
            "う": u,
            "お": o,
            "まばたき": blink,
            "笑い": warai,
            "ウィンク": wink_l,
            "にこり": nikori,
        }

    def test_bounds_and_anatomical_invariants(self):
        mmd = self._make_synthetic_song()
        out = solve_mmd_to_arkit(mmd, fps=30.0)
        self.assertEqual(set(out.keys()), set(ARKIT_52))
        for k, arr in out.items():
            self.assertEqual(arr.shape, (180,))
            self.assertFalse(np.isnan(arr).any(), f"NaN in {k}")
            self.assertGreaterEqual(float(arr.min()), 0.0, f"Negative in {k}")
            self.assertLessEqual(float(arr.max()), 1.0, f">1 in {k}")

        # Strict ARKit spec: mouthClose never exceeds jawOpen
        self.assertTrue(np.all(out["mouthClose"] <= out["jawOpen"] * 0.92 + 1e-6))

    def test_bilabial_closure_and_eye_expressiveness(self):
        mmd = self._make_synthetic_song()
        out = solve_mmd_to_arkit(mmd, fps=30.0)

        # Bilabial pulse injected near vowel onset/offset
        self.assertGreater(float(out["mouthPressLeft"].max()), 0.08)
        self.assertGreater(float(out["mouthRollLower"].max()), 0.10)

        # Blink has crisp closure & soft lingering release (frame 34 still slightly closing/opening)
        self.assertGreater(float(out["eyeBlinkLeft"][29:32].max()), 0.75)
        self.assertGreater(float(out["eyeBlinkLeft"][34]), 0.05)

        # '笑い' drives cheekSquint + eyeSquint + joyful mouthSmile
        self.assertGreater(float(out["cheekSquintLeft"][85:95].max()), 0.40)
        self.assertGreater(float(out["eyeSquintLeft"][85:95].max()), 0.40)
        self.assertGreater(float(out["mouthSmileLeft"][85:95].max()), 0.20)

        # Unilateral left wink preserved (left >> right) with contralateral eyeWideRight lift
        self.assertGreater(float(out["eyeBlinkLeft"][137]), 0.65)
        self.assertLess(float(out["eyeBlinkRight"][137]), 0.15)
        self.assertGreater(float(out["cheekSquintLeft"][137]), float(out["cheekSquintRight"][137]))

        # 'にこり' produces brow + cheek response
        self.assertGreater(float(out["browOuterUpLeft"][158:164].max()), 0.20)

    def test_anime_restraint_and_determinism(self):
        mmd = self._make_synthetic_song()
        mmd["怒り"] = np.ones(180)
        cfg = SolverConfig(anime_restraint=1.0, random_seed=123)
        prof = load_default_profile()
        out1 = solve_mmd_to_arkit(mmd, fps=30.0, profile=prof, config=cfg)
        out2 = solve_mmd_to_arkit(mmd, fps=30.0, profile=prof, config=cfg)

        # Deterministic reproducibility
        for k in ARKIT_52:
            np.testing.assert_array_equal(out1[k], out2[k])

        # Anime restraint clamps noseSneer to <= 0.25
        self.assertLessEqual(float(out1["noseSneerLeft"].max()), prof.anime_clamps["noseSneerLeft"] + 1e-6)

    def test_v02_eye_gaze_prosody_brows_and_no_double_rotation_mode(self):
        mmd = self._make_synthetic_song(180)
        # Synthetic gaze: frames 20..60 look left & up, frames 80..120 look right & down
        gx = np.zeros(180)
        gy = np.zeros(180)
        gx[20:60] = 0.8
        gy[20:60] = 0.7
        gx[80:120] = -0.75
        gy[80:120] = -0.65

        cfg = SolverConfig(
            eye_gaze_strength=1.0,
            eye_lid_gaze_tracking=0.9,
            prosody_brow_strength=0.85,
            eye_vocal_coupling=0.85,
            asymmetry_strength=0.7,
            micro_motion_strength=0.7,
        )
        out_full = solve_mmd_to_arkit(mmd, fps=30.0, config=cfg, gaze_xy=(gx, gy), write_eye_look_curves=True)

        # Look left -> eyeLookOutLeft & eyeLookInRight clearly active
        self.assertGreater(float(out_full["eyeLookOutLeft"][35:50].mean()), 0.50)
        self.assertGreater(float(out_full["eyeLookInRight"][35:50].mean()), 0.50)
        # Look up -> eyeLookUp + eyeWide eyelid tracking active
        self.assertGreater(float(out_full["eyeLookUpLeft"][35:50].mean()), 0.40)
        self.assertGreater(float(out_full["eyeWideLeft"][35:50].max()), 0.20)
        # Prosody brows & lively mouth lateral drift are visibly alive even with no brow keys
        self.assertGreater(float(out_full["browOuterUpLeft"][10:50].max()), 0.22)
        self.assertGreater(float(out_full["browInnerUp"][10:50].max()), 0.15)
        self.assertGreater(float(np.maximum(out_full["mouthLeft"], out_full["mouthRight"]).max()), 0.04)

        # Anti-double-rotation mode: eyeLook* stays strictly 0 while eyelid gaze tracking still works!
        out_no_look = solve_mmd_to_arkit(mmd, fps=30.0, config=cfg, gaze_xy=(gx, gy), write_eye_look_curves=False)
        self.assertEqual(float(out_no_look["eyeLookOutLeft"].max()), 0.0)
        self.assertEqual(float(out_no_look["eyeLookUpLeft"].max()), 0.0)
        self.assertGreater(float(out_no_look["eyeWideLeft"][35:50].max()), 0.20)

    def test_v03_eye_bone_distance_calibration_matches_millimeter_travel(self):
        # Construct synthetic eyeball iris at 25mm in front of bone pivot (0, 0, 0)
        # Rotating by 10 deg around +Z shifts iris by +25 * sin(10 deg) = +4.341mm in +X
        pivot = np.array([0.0, 0.0, 0.0])
        iris = np.column_stack([
            np.linspace(-0.003, 0.003, 20),
            np.full(20, -0.025),
            np.linspace(-0.003, 0.003, 20),
        ])
        # Plus 10 distant back-of-head FX vertices that bone moves but ARKit does NOT move
        hidden_fx = np.column_stack([
            np.zeros(10),
            np.full(10, +0.050),
            np.linspace(-0.005, 0.005, 10),
        ])
        basis = np.vstack([iris, hidden_fx])
        bone_weights = np.ones(30, dtype=np.float64)

        # Suppose ARKit eyeLookOutLeft at weight=1.0 shifts iris by 4.341mm (exact 10 deg),
        # while eyeLookInRight at weight=1.0 only shifts iris by 2.1705mm (5 deg)!
        import math
        shift_10 = 0.025 * math.sin(math.radians(10.0))
        d_ak_out = np.zeros_like(basis)
        d_ak_out[:20, 0] = shift_10
        d_ak_in = np.zeros_like(basis)
        d_ak_in[:20, 0] = shift_10 * 0.5

        dpu_out, meta_out = solve_eye_channel_deg_per_unit(basis, d_ak_out, bone_weights, pivot, "Z", math.radians(10.0))
        dpu_in, meta_in = solve_eye_channel_deg_per_unit(basis, d_ak_in, bone_weights, pivot, "Z", math.radians(10.0))

        self.assertIsNotNone(dpu_out)
        self.assertIsNotNone(dpu_in)
        self.assertEqual(meta_out["shared_verts"], 20)  # Must ignore the 10 hidden_fx verts!
        self.assertAlmostEqual(dpu_out, 10.0, delta=0.3)
        self.assertAlmostEqual(dpu_in, 5.0, delta=0.2)

        # Verify angles_to_arkit_eye_look produces EQUAL physical shift on both eyes for a 4 deg left glance!
        yaw = np.array([4.0])
        pitch = np.array([0.0])
        el = angles_to_arkit_eye_look(yaw, pitch, {"eyeLookOutLeft": dpu_out, "eyeLookInRight": dpu_in}, gain=1.0)
        shift_left_eye = float(el["eyeLookOutLeft"][0]) * shift_10
        shift_right_eye = float(el["eyeLookInRight"][0]) * (shift_10 * 0.5)
        self.assertAlmostEqual(shift_left_eye, shift_right_eye, places=5)

    def test_v04_anti_chatter_and_calm_human_brow_speed(self):
        # Simulate aggressive 166-BPM rapid alternating VMD spikes (every 4 frames!)
        n = 300  # 10 seconds at 30fps
        a = np.zeros(n)
        i_v = np.zeros(n)
        u = np.zeros(n)
        for k in range(15, 270, 12):
            a[k : k + 3] = [0.5, 1.0, 0.5]
            i_v[k + 4 : k + 7] = [0.5, 1.0, 0.5]
            u[k + 8 : k + 11] = [0.5, 1.0, 0.5]
        out = solve_mmd_to_arkit({"あ": a, "い": i_v, "う": u}, fps=30.0)

        def reversals_per_sec(arr):
            dv = np.diff(arr) * 30.0
            return float(np.sum(np.diff(np.sign(np.where(np.abs(dv) > 0.15, dv, 0.0))) != 0)) / (n / 30.0)

        # Brows & eyeWide & smile MUST stay calm (human timescale, NOT bouncing 10x/sec!)
        self.assertLess(reversals_per_sec(out["browInnerUp"]), 2.0)
        self.assertLess(reversals_per_sec(out["browOuterUpLeft"]), 2.0)
        self.assertGreater(float(out["browOuterUpLeft"].max() - out["browOuterUpLeft"].min()), 0.14)
        self.assertLess(reversals_per_sec(out["eyeWideLeft"]), 2.0)
        self.assertLess(reversals_per_sec(out["mouthSmileLeft"]), 2.5)
        self.assertLess(reversals_per_sec(out["mouthPressLeft"]), 2.0)
        # Lip shaping muscles must be slew-limited (responsive yet far below v0.3's 28/s 1-frame snap!)
        self.assertLess(float(np.max(np.abs(np.diff(out["mouthStretchLeft"]) * 30.0))), 10.5)

    def test_v05_closed_eyes_never_lift_brows_and_micro_expressions(self):
        # 6s clip:
        #   frames 15..55: eyes OPEN + looking UP (+6 deg) + singing -> brows MUST lift cleanly!
        #   frames 75..115: eyes CLOSED smiling (笑い=0.90) + singing -> brows MUST NOT lift (<=0.05)!
        #   frames 130..160: rapid 10 deg horizontal gaze jump (eyes open) -> triggers saccade blink!
        n = 180
        a = np.zeros(n)
        warai = np.zeros(n)
        a[15:55] = 0.75
        a[75:115] = 0.70
        warai[72:118] = 0.90
        yaw = np.zeros(n)
        pitch = np.zeros(n)
        pitch[15:55] = 6.0
        yaw[142:] = 10.0  # Sharp 10 deg saccade at frame 142!

        out = solve_mmd_to_arkit({"あ": a, "笑い": warai}, fps=30.0, gaze_angles_deg=(yaw, pitch))

        # 1) Open eyes + upward gaze + singing lifts brows clearly
        self.assertGreater(float(out["browOuterUpLeft"][22:48].max()), 0.35)
        self.assertGreater(float(out["browInnerUp"][22:48].max()), 0.30)

        # 2) Closed eyes (笑い=0.90): brows MUST NEVER lift while eyes are closed!
        self.assertLess(float(out["browOuterUpLeft"][82:108].max()), 0.05)
        self.assertLess(float(out["browInnerUp"][82:108].max()), 0.05)
        # And brows softly relax/lower with closed lids
        self.assertGreater(float(out["browDownLeft"][82:108].max()), 0.15)

        # 3) Saccade jump at frame 142 triggers a natural light blink
        self.assertGreater(float(out["eyeBlinkLeft"][138:150].max()), 0.45)

        # 4) Micro-expressions fire cleanly at phrase settle & warm joy peak
        self.assertGreater(float(out["mouthShrugLower"][52:72].max()), 0.10)
        self.assertGreater(float(out["noseSneerLeft"][75:115].max()), 0.04)


class TestPerformanceTiming(unittest.TestCase):
    def test_wink_preserves_opposite_target_and_legacy_switch(self):
        n = 90
        wink = np.zeros(n)
        wink[25:55] = 1.0
        gaze = (np.full(n, 4.0), np.zeros(n))
        def solve(strength):
            return solve_mmd_to_arkit(
                {"ウィンク": wink}, 30, gaze_angles_deg=gaze,
                config=SolverConfig(performance_strength=strength),
            )
        old, new = solve(0.0), solve(1.0)
        self.assertAlmostEqual(old["eyeLookInRight"][40], 0.0)
        self.assertAlmostEqual(new["eyeLookInRight"][40], 0.4)
        self.assertLess(new["eyeLookOutLeft"][40], 0.01)
        self.assertGreater(new["eyeBlinkLeft"][40], 0.90)

    def test_silent_glance_does_not_add_a_smile(self):
        yaw = np.zeros(100)
        yaw[30:70] = 8.0
        out = solve_mmd_to_arkit({}, 30, gaze_angles_deg=(yaw, yaw * 0))
        for side in ("Left", "Right"):
            np.testing.assert_array_equal(out["mouthSmile" + side], 0.0)

    def test_round_lip_anticipation_and_short_rest(self):
        for fps in (30, 60):
            t = np.arange(fps * 3) / fps
            vowel = ((t >= 0.5) & (t < 2.5)).astype(float)
            vowel[(t >= 1.0) & (t < 1.1)] = 0.0
            cfg = SolverConfig(performance_strength=1.0, micro_expression_strength=0)
            new = solve_mmd_to_arkit({"う": vowel}, fps, config=cfg)
            cfg.performance_strength = 0.0
            old = solve_mmd_to_arkit({"う": vowel}, fps, config=cfg)
            lead = fps // 2 - 1
            self.assertGreater(new["mouthPucker"][lead], old["mouthPucker"][lead] + 0.04)
            rest = round(fps * 1.05)
            self.assertGreater(new["mouthClose"][rest], old["mouthClose"][rest])
            self.assertLessEqual(new["jawOpen"].max(), old["jawOpen"].max() + 1e-6)

    def test_mouth_corner_precedes_cheek_on_accent(self):
        n = 120
        a = np.full(n, 0.36)
        a[50:62] = 0.95
        cfg = SolverConfig(performance_strength=1, asymmetry_strength=0, eye_saccade_strength=0)
        out = solve_mmd_to_arkit({"あ": a}, 30, config=cfg)
        smile, cheek = out["mouthSmileLeft"], out["cheekSquintLeft"]
        self.assertGreater(smile.max() - smile[25], 0.15)
        self.assertTrue(1 <= cheek.argmax() - smile.argmax() <= 4)

    def test_strong_smile_closure_without_excess_squint(self):
        pose = {"笑い": np.full(45, 0.88)}
        new = solve_mmd_to_arkit(pose, 30)
        old = solve_mmd_to_arkit(pose, 30, config=SolverConfig(performance_strength=0))
        self.assertGreater(new["eyeBlinkLeft"][20], 0.87)
        self.assertLessEqual(new["eyeSquintLeft"][20], old["eyeSquintLeft"][20])


class TestCaptureReference(unittest.TestCase):
    def test_vowel_balance_without_global_scaling(self):
        for fps in (30, 60):
            x = np.ones(2 * fps) * 0.8
            cfg = SolverConfig(asymmetry_strength=0, eye_saccade_strength=0)
            def pose(k):
                out = solve_mmd_to_arkit({k: x}, fps, config=cfg)
                return {ch: v[fps] for ch, v in out.items()}
            open_a, round_u = pose("あ"), pose("う")
            self.assertGreater(open_a["mouthSmileLeft"], round_u["mouthSmileLeft"] + 0.10)
            self.assertGreater(open_a["mouthLowerDownLeft"], round_u["mouthLowerDownLeft"] + 0.12)
            cfg.capture_strength = 0
            self.assertAlmostEqual(open_a["jawOpen"], pose("あ")["jawOpen"])

    def test_captured_blink_duration_and_asymmetric_release(self):
        from mmd_to_arkit.capture import shape_lids
        for fps in (30, 60, 120):
            t = np.arange(-fps, fps + 1) / fps
            blink = np.maximum(0, 1.0 - abs(t) / 0.15)
            lids = np.column_stack((blink, blink))
            out = shape_lids(lids, blink, blink * 0, fps, 1.0)
            self.assertEqual(np.argmax(out[:, 0]), fps)
            self.assertAlmostEqual(out[fps, 0], 1.0)
            self.assertGreater(out[fps + fps // 15, 0], out[fps - fps // 15, 0] + 0.15)
            np.testing.assert_array_equal(out[:, 0], out[:, 1])

    def test_no_retiming_of_held_smile_or_wink(self):
        from mmd_to_arkit.capture import shape_lids
        blink = np.r_[np.zeros(12), np.ones(30), np.zeros(12)]
        lids = np.column_stack((blink, blink))
        np.testing.assert_array_equal(shape_lids(lids, blink, blink, 30, 1.0), lids)
        lids[:, 1] = 0
        np.testing.assert_array_equal(shape_lids(lids, blink * 0, blink * 0, 30, 1.0), lids)

    def test_timing_zero_bypasses_reference(self):
        curves = {"え": np.linspace(0, 1, 60), "まばたき": np.linspace(1, 0, 60)}
        a, b = [solve_mmd_to_arkit(curves, 30, config=SolverConfig(
            performance_strength=0, capture_strength=c)) for c in (0, 1)]
        for k in ARKIT_52:
            np.testing.assert_array_equal(a[k], b[k])

    def test_short_clips_and_scope_switches(self):
        for n in (1, 2, 5, 8):
            x = np.arange(n) % 2
            out = solve_mmd_to_arkit({"まばたき": x, "う": x}, 30,
                                      config=SolverConfig(include_mouth=False, include_brows=False))
            for k, v in out.items():
                self.assertTrue(np.isfinite(v).all())
                if k.startswith(("jaw", "mouth", "brow")):
                    self.assertFalse(v.any(), k)


class TestNaturalBrowGaze(unittest.TestCase):
    def test_brows_ignore_seed_and_generated_scans(self):
        vowels = {"あ": np.full(300, 0.64)}
        a, b = [solve_mmd_to_arkit(vowels, 30, config=SolverConfig(random_seed=i))
                for i in (1, 19)]
        for key in ARKIT_52:
            if key.startswith("brow"):
                np.testing.assert_array_equal(a[key], b[key])
                self.assertLess(np.ptp(a[key][30:-30]), 1e-6)

    def test_brief_blink_does_not_drop_tail_or_reset_horizontal_target(self):
        for fps in (24, 30, 60):
            t = np.arange(4 * fps) / fps
            blink = np.maximum(0, 1.0 - np.abs(t - 2) / 0.075)
            gaze = np.full(len(t), 4.0)
            out = solve_mmd_to_arkit({"まばたき": blink}, fps, gaze_angles_deg=(gaze, gaze))
            self.assertGreater(out["eyeBlinkLeft"][2 * fps], 0.80)
            self.assertLess(np.ptp(out["browOuterUpLeft"]), 0.032)
            np.testing.assert_allclose(out["eyeLookOutLeft"], 0.40, atol=1e-6)
            self.assertLess(out["eyeLookUpLeft"][2 * fps], 0.15)

    def test_sustained_look_moves_tail_without_copying_inner(self):
        pitch = np.zeros(210)
        pitch[60:150] = 5.0
        out = solve_mmd_to_arkit({}, 30, gaze_angles_deg=(pitch * 0, pitch))
        self.assertGreater(out["browOuterUpLeft"][105], 0.30)
        self.assertLess(out["browInnerUp"].max(), 0.01)
        self.assertLess(abs(np.diff(out["browOuterUpLeft"])).max(), 0.05)

    def test_alternating_looks_do_not_drive_brow_chatter(self):
        for fps in (30, 60):
            t = np.arange(fps * 5) / fps
            pitch = np.where(np.sin(t * 10 * np.pi + 0.2) > 0, 5.0, -5.0)
            out = solve_mmd_to_arkit({}, fps, gaze_angles_deg=(pitch * 0, pitch))
            for k in ARKIT_52:
                if k.startswith("brow"):
                    self.assertLess(np.ptp(out[k][fps:-fps]), 0.01, k)

    def test_paired_travel_in_degrees(self):
        angle = np.array([0.0, 3.0, 8.0, 12.0])
        dpu = {"eyeLookOutLeft": 11.0, "eyeLookInRight": 7.0,
               "eyeLookUpLeft": 6.0, "eyeLookUpRight": 5.0}
        out = angles_to_arkit_eye_look(angle, angle, dpu, paired_limits=True)
        for key, length in dpu.items():
            limit = 5.0 if "Up" in key else 7.0
            np.testing.assert_allclose(out[key] * length, np.minimum(angle, limit))

    def test_unchanged_mouth_and_one_sided_authored_brow(self):
        t = np.arange(150)
        curves = {"左上": ((t >= 50) & (t <= 100)).astype(float), "あ": np.sin(t / 6) ** 2}
        old, new = [solve_mmd_to_arkit(curves, 30, config=SolverConfig(natural_brow_gaze=on))
                    for on in (False, True)]
        for k in ARKIT_52:
            if not k.startswith(("eye", "brow")):
                np.testing.assert_array_equal(new[k], old[k])
        self.assertGreater(new["browOuterUpLeft"][75], 0.65)
        self.assertLess(new["browOuterUpRight"][75], 0.01)


class TestGazeLidLink(unittest.TestCase):
    def test_up_lags_but_down_tracks_without_extra_blink(self):
        for fps in (24, 30, 60, 120):
            t = np.arange(4 * fps) / fps
            p = np.where(t < 1, 0., np.where(t < 2, 4., -3.))
            out = solve_mmd_to_arkit({}, fps, config=SolverConfig(micro_expression_strength=0),
                                     gaze_angles_deg=(p * 0, p))
            def half(key):
                y = out[key + "Left"]
                return int(np.argmax(y >= y.max() * .5))
            lag = half("eyeWide") - half("eyeLookUp")
            self.assertGreater(lag, 0)
            self.assertLessEqual(lag, .075 * fps)
            self.assertLessEqual(abs(half("eyeBlink") - half("eyeLookDown")), 1)
            self.assertLess(out["eyeBlinkLeft"].max(), .32)

    def test_change_of_target_stays_monotone_and_stops(self):
        y = np.interp(np.arange(120), [0, 38, 45, 119], [0., 0., 4., 4.])
        versions = [solve_mmd_to_arkit({}, 30, config=SolverConfig(gaze_lid_link=m),
                    gaze_angles_deg=(y, 0*y)) for m in (0., 1.)]
        old, new = [v["eyeLookOutLeft"] for v in versions]
        self.assertGreater(np.max(np.diff(new)), 1.15 * np.max(np.diff(old)))
        self.assertGreaterEqual(np.min(np.diff(new)), -1e-8)
        np.testing.assert_allclose(new[60:], .4)
        np.testing.assert_allclose(new, versions[1]["eyeLookInRight"])

    def test_no_authored_target_preserves_old_result(self):
        x = np.sin(np.arange(300) * .2) ** 2
        for opts in ({}, {"gaze_angles_deg": (x * 0, x * 0)}):
            versions = [solve_mmd_to_arkit({"あ": x}, 30, config=SolverConfig(gaze_lid_link=m),
                        **opts) for m in (0., 1.)]
            for k in ARKIT_52:
                np.testing.assert_array_equal(versions[0][k], versions[1][k])

    def test_speaking_hold_refixation_is_bounded(self):
        t = np.arange(180)
        y = np.where(t >= 30, 3., 0.)
        out = solve_mmd_to_arkit({"あ": (t > 40) * .7}, 30, gaze_angles_deg=(y, y*0))
        static = solve_mmd_to_arkit({"あ": (t > 40) * .7}, 30, gaze_angles_deg=(y, y*0),
                                    config=SolverConfig(micro_expression_strength=0.))
        np.testing.assert_allclose(static["eyeLookOutLeft"][50:], .3)
        shift = out["eyeLookOutLeft"][50:]
        self.assertGreater(shift.min(), .13)
        self.assertLess(shift.min(), .27)
        self.assertLessEqual(shift.max(), .301)
        self.assertEqual(np.count_nonzero(np.diff((shift < .28).astype(int)) == 1), 1)

    def test_lids_only_and_other_features_unchanged(self):
        t = np.arange(180)
        p = np.sin(t / 12) * 5
        b = ((t >= 70) & (t <= 99)).astype(float)
        a, v = [solve_mmd_to_arkit({"まばたき": b, "あ": .5 + .4*np.sin(t/3)}, 30,
                config=SolverConfig(gaze_lid_link=m), gaze_angles_deg=(p, p),
                write_eye_look_curves=False) for m in (0., 1.)]
        for k in ARKIT_52:
            if not k.startswith("eye"):
                np.testing.assert_array_equal(a[k], v[k])
            if k.startswith("eyeLook"):
                self.assertFalse(np.any(v[k]))
        self.assertGreater(abs(a["eyeWideLeft"] - v["eyeWideLeft"]).max(), .04)
        np.testing.assert_allclose(a["eyeBlinkLeft"][76:93], v["eyeBlinkLeft"][76:93])



class TestFixationRelax(unittest.TestCase):
    def test_subdegree_twitch_damped_without_creating_drift(self):
        for fps in (24, 30, 60):
            x = np.full(fps*3, 3.0)
            x[fps] += .6
            old, new = [solve_mmd_to_arkit({}, fps, gaze_angles_deg=(x, x*0),
                        config=SolverConfig(fixation_relax=amount)) for amount in (0., 1.)]
            k = "eyeLookOutLeft"
            self.assertLess(np.ptp(new[k]), .7 * np.ptp(old[k]))
            np.testing.assert_allclose(new[k][2*fps:], .30)
            np.testing.assert_allclose(new[k], new["eyeLookInRight"])
            self.assertGreaterEqual(new[k].min(), .30 - 1e-8)

    def test_quiet_static_pose_has_no_added_glance_or_blink(self):
        t = np.full(480, 2.)
        out = solve_mmd_to_arkit({}, 30, gaze_angles_deg=(t, t*0))
        np.testing.assert_allclose(out["eyeLookOutLeft"], .2)
        np.testing.assert_allclose(out["eyeLookInRight"], .2)
        self.assertLess(out["eyeBlinkLeft"].max(), .1)

    def test_relaxes_large_auto_lift_and_does_not_change_other_features(self):
        t = np.arange(240)
        p = np.where((t >= 45) & (t <= 150), 6., 0.)
        c = {"あ": .45 + .2*np.cos(t/7), "まばたき": .26 * np.ones(len(t))}
        a, b = [solve_mmd_to_arkit(c, 30, gaze_angles_deg=(p*0, p),
                config=SolverConfig(fixation_relax=m)) for m in (0., 1.)]
        for k in ARKIT_52:
            if not k.startswith("eye"):
                np.testing.assert_array_equal(a[k], b[k])
        self.assertLess(b["eyeWideLeft"][65:140].mean(), .8*a["eyeWideLeft"][65:140].mean())
        self.assertGreater(b["eyeBlinkLeft"][65:140].mean(), a["eyeBlinkLeft"][65:140].mean())
        self.assertGreater(b["eyeWideLeft"][65:140].mean(), .08)

    def test_no_return_glance_beyond_half_degree(self):
        x = np.where(np.arange(150) > 35, 4., 0.)
        out = solve_mmd_to_arkit({"あ": np.full(len(x), .7)}, 30, gaze_angles_deg=(x, x*0))
        travel = out["eyeLookOutLeft"][50:] * 10.
        self.assertGreater(travel.min(), 3.5)
        self.assertLess(travel.min(), 3.85)
        np.testing.assert_allclose(travel[-3:], 4.)

    def test_weak_second_blink_keeps_its_beat(self):
        from mmd_to_arkit.capture import blink_rhythm
        for fps in (24, 30, 60):
            t = np.arange(3*fps) / fps
            i, j = fps, fps + round(.32 * fps)
            raw = np.maximum(np.maximum(0., 1-abs(t-t[i])/.1),
                             .75*np.maximum(0., 1-abs(t-t[j])/.1))
            lids = np.column_stack((raw,raw))
            result = blink_rhythm(lids,raw,raw*0,fps,1.)
            self.assertGreater(result[i,0], .98)
            self.assertTrue(.5 < result[j,0] < .75)
            self.assertEqual(np.argmax(result[j-2:j+3,0]), 2)
            wink = lids.copy()
            wink[:, 0] = 0.
            np.testing.assert_array_equal(blink_rhythm(wink,raw,raw*0,fps,1.), wink)
            np.testing.assert_array_equal(blink_rhythm(lids,raw,np.ones(len(t)),fps,1.), lids)

    def test_short_clips_and_bounds(self):
        for n in (1, 2, 5, 7, 11, 23):
            t = np.arange(n)
            x = np.where(t == n//2, 1., .0)
            out = solve_mmd_to_arkit({"まばたき": x}, 60, gaze_angles_deg=(x*4+1, x*2))
            for v in out.values():
                self.assertTrue(np.all((0 <= v) & (v <= 1)))



class TestHeldFocus(unittest.TestCase):
    def test_high_fixation_moves_once_in_bounds_across_frame_rates(self):
        from mmd_to_arkit.solver import _focus_holds
        for fps in (24, 30, 60, 120):
            t = np.arange(3 * fps) / fps
            yaw, pitch = np.full(len(t), -2.3), np.full(len(t), 5.67)
            jaw = .26 + .14 * np.sin(2 * np.pi * 4 * t)
            lids = np.full((len(t), 2), .24)
            (x, y), tension = _focus_holds((yaw, pitch), lids, jaw, fps, 1.)
            distance = np.hypot(x-yaw, y-pitch)
            self.assertTrue(.3 < distance.max() < .5)
            self.assertEqual(np.count_nonzero(np.diff((distance > .20).astype(int)) == 1), 1)
            np.testing.assert_allclose(distance[[0, -1]], 0.)
            self.assertTrue((x < 0).all() and (y > 0).all())
            self.assertGreater(tension.max(), .5)
            self.assertLess(tension.min(), -.3)

    def test_motion_and_silence_do_not_get_extra_targets(self):
        from mmd_to_arkit.solver import _focus_holds
        for fps in (24, 30, 60):
            t = np.arange(4*fps) / fps
            for yaw, jaw in ((3*t-5, .5+t*0), (3+t*0, t*0), (t*0, .4+t*0)):
                (x, y), _ = _focus_holds((yaw, t*0), np.zeros((len(t), 2)), jaw, fps, 1.)
                np.testing.assert_allclose(x, yaw)
                np.testing.assert_allclose(y, 0.)

    def test_partial_closure_and_wink_protection(self):
        from mmd_to_arkit.solver import _focus_holds
        p = np.full(120, 4.)
        for level in ((.8, .8), (.05, .55), (.8, .1)):
            (x, y), tension = _focus_holds((p, p), np.tile(level, (120, 1)), p*.1, 30, 1.)
            np.testing.assert_allclose(x, p)
            np.testing.assert_allclose(y, p)
            np.testing.assert_allclose(tension, 0.)

    def test_eye_wide_never_rises_and_lids_only_mode_works(self):
        y = np.full(180, -2.3)
        p = np.full(180, 5.5)
        curves = {"あ": np.full(180, .55), "まばたき": np.full(180, .36)}
        for write in (False, True):
            old, new = [solve_mmd_to_arkit(curves, 30, config=SolverConfig(held_focus=m),
                        gaze_angles_deg=(y,p), write_eye_look_curves=write) for m in (0., 1.)]
            for k in ARKIT_52:
                if k.startswith('eyeWide'):
                    self.assertLessEqual((new[k] - old[k]).max(), 1.e-8)
                if not k.startswith('eye') or (not write and k.startswith('eyeLook')):
                    np.testing.assert_array_equal(old[k], new[k])
            self.assertGreater(np.max(abs(old['eyeBlinkLeft']-new['eyeBlinkLeft'])), .02)
            if write:
                self.assertGreater(np.max(abs(old['eyeLookInLeft']-new['eyeLookInLeft'])), .02)
                np.testing.assert_allclose(new['eyeLookInLeft'],new['eyeLookOutRight'])

    def test_previous_switches_and_disabled_channels(self):
        x = np.full(150, 3.)
        for options in (dict(micro_expression_strength=0.), dict(fixation_relax=0.),
                        dict(include_mouth=False), dict(include_eyes=False), dict(gaze_lid_link=0.)):
            versions = [solve_mmd_to_arkit({"あ": x*.2}, 30, gaze_angles_deg=(x,x),
                        config=SolverConfig(held_focus=m, **options)) for m in (0., 1.)]
            for k in ARKIT_52:
                np.testing.assert_array_equal(versions[0][k], versions[1][k])



class TestBlinkContinuity(unittest.TestCase):
    def test_partial_blink_holds_bilateral_pitch_until_contact(self):
        for fps in (24, 30, 60):
            t = np.arange(4 * fps) / fps
            blink = np.maximum(0., 1. - np.abs(t - 2.) / .18)
            gaze = np.full(len(t), 4.)
            for direction, sign in (("Up", 1.), ("Down", -1.)):
                key = "eyeLook" + direction
                angles = (gaze, gaze * sign)
                old, new = [solve_mmd_to_arkit({"まばたき": .75 * blink}, fps,
                            gaze_angles_deg=angles, config=SolverConfig(stable_blink=v))
                            for v in (False, True)]
                peak = 2 * fps
                self.assertGreater(new[key+"Left"][peak], old[key+"Left"][peak] + .1)
                np.testing.assert_allclose(new[key+"Left"], new[key+"Right"], atol=.001)
                for name in ARKIT_52:
                    if not name.startswith(key):
                        np.testing.assert_array_equal(new[name], old[name])
                full = solve_mmd_to_arkit({"まばたき": blink}, fps, gaze_angles_deg=angles)
                self.assertLess(full[key+"Left"][peak], .01)
                self.assertGreater(full["eyeBlinkLeft"][peak], .94)

    def test_quick_turn_lid_phase_and_large_blink(self):
        for travel in (8., 12.):
            yaw = np.clip((np.arange(120) - 59) / 2., 0., 1.) * travel - 4.
            old, new = [solve_mmd_to_arkit({"まばたき": np.full(120, .27)}, 30,
                        gaze_angles_deg=(yaw, yaw * 0. + 4.), config=SolverConfig(stable_blink=v))
                        for v in (False, True)]
            if travel == 8.:
                def gap(curves):
                    return np.max(abs(curves["eyeBlinkLeft"] - curves["eyeBlinkRight"]))
                self.assertLess(gap(new), .75 * gap(old))
            else:
                self.assertGreater(new["eyeBlinkLeft"].max(), .75)
            for name in ARKIT_52:
                if not name.startswith("eye") or name.startswith(("eyeLookIn", "eyeLookOut")):
                    np.testing.assert_array_equal(old[name], new[name])

    def test_held_lids_wink_and_bone_mode(self):
        x = np.full(150, 3.)
        for write in (True, False):
            for morph in ("まばたき", "ウィンク"):
                old, new = [solve_mmd_to_arkit({morph: np.full(150, .82)}, 30,
                            gaze_angles_deg=(x, x), config=SolverConfig(stable_blink=v),
                            write_eye_look_curves=write) for v in (False, True)]
                for name in ARKIT_52:
                    np.testing.assert_array_equal(new[name][30:-30], old[name][30:-30])
                    if not write and name.startswith("eyeLook"):
                        np.testing.assert_array_equal(new[name], 0.)

    def test_no_link_or_no_relax_preserves_old_output(self):
        x = np.linspace(0., 1., 120)
        for settings in (dict(gaze_lid_link=0.), dict(fixation_relax=0.), dict(include_eyes=False)):
            old, new = [solve_mmd_to_arkit({"まばたき": x}, 30, gaze_angles_deg=(x, x * 6.),
                        config=SolverConfig(stable_blink=v, **settings)) for v in (False, True)]
            for name in ARKIT_52:
                np.testing.assert_array_equal(old[name], new[name])


class TestPhraseExpression(unittest.TestCase):
    @staticmethod
    def versions(curves, fps, angles, **opts):
        return [solve_mmd_to_arkit(curves, fps, gaze_angles_deg=angles,
                config=SolverConfig(phrase_expression=m, **opts)) for m in (0., 1.)]

    def test_corner_cheek_and_brow_on_a_single_accent(self):
        for fps in (24, 30, 60, 120):
            t = np.arange(5 * fps) / fps
            vowel = .18 + .8 * np.exp(-((t - 2.) / .23) ** 2)
            old, new = self.versions({"い": vowel}, fps, (t*0 + 2., t*0))
            for key in ARKIT_52:
                if not key.startswith(("mouthSmile", "cheekSquint", "eyeSquint", "browInnerUp")):
                    np.testing.assert_array_equal(new[key], old[key], err_msg=key)
            corner, cheek, lid, inner = [new[k] - old[k] for k in
                          ("mouthSmileLeft", "cheekSquintLeft", "eyeSquintLeft", "browInnerUp")]
            self.assertGreater(corner.max(), .12)
            self.assertGreater(inner.max(), .04)
            self.assertGreater(lid.max(), .05)
            self.assertTrue(0. < t[cheek.argmax()] - t[corner.argmax()] < .12)
            self.assertTrue(0. < t[cheek.argmax()] - t[inner.argmax()] < .12)

    def test_look_changes_alone_and_round_vowels_never_add_a_smile(self):
        t = np.arange(180) / 30
        for k in (None, "う", "お"):
            curves = {k: .5 + .45*np.sin(t*5.)} if k else {}
            old, new = self.versions(curves, 30, (5.*np.sin(t*9.), t*0))
            for key in ("mouthSmileLeft", "eyeSquintLeft", "cheekSquintRight", "eyeLookInLeft"):
                np.testing.assert_array_equal(old[key], new[key])

    def test_reserved_expressions_override_added_smile(self):
        t = np.arange(180) / 30
        for key in ("怒り", "真面目", "困る", "口角下げ", "ｷﾘｯ"):
            old, new = self.versions({key: np.ones(len(t)), "あ": .5+.45*np.cos(t*5.)},
                                     30, (t*0+3., t*0))
            for channel in ("mouthSmileLeft", "cheekSquintLeft", "eyeSquintLeft"):
                np.testing.assert_array_equal(old[channel], new[channel])

    def test_guard_authored_brows_and_no_iris_changes_in_a_wink(self):
        t = np.arange(180) / 30
        source = {"左上": np.ones(len(t)), "あ": .4 + .4*np.cos(t*5.),
                  "ウィンク": np.maximum(1.-abs(t-3.)/.14, 0.)}
        old, new = self.versions(source, 30, (np.sin(t)*5., np.cos(t)*3.))
        for key in ARKIT_52:
            if key.startswith(("brow", "eyeLook", "eyeBlink", "eyeWide")):
                np.testing.assert_array_equal(old[key], new[key])
        self.assertEqual(old["eyeSquintLeft"][90], new["eyeSquintLeft"][90])

    def test_brow_spacing_and_coefficient_timebase(self):
        from mmd_to_arkit.solver import _phrase_gestures
        for fps in (24, 30, 60):
            t = np.arange(8 * fps) / fps
            z = t * 0
            jaw = .45 + .4 * np.cos(2.*np.pi * t / .57)
            corner, inner, cheek = _phrase_gestures(jaw, z+1, z, z, z, z, fps)
            peaks = np.flatnonzero((inner[1:-1] >= inner[:-2]) & (inner[1:-1] > inner[2:]))+1
            self.assertGreater(len(peaks), 2)
            self.assertGreater(np.diff(t[peaks]).min(), .88)
            self.assertLess(abs(np.diff(inner)).max() * fps, 3.1)
            self.assertGreater((inner > .5).sum(), (corner > .5).sum())
            self.assertGreater((cheek > .5).sum(), (corner > .5).sum())

    def test_disable_and_missing_source(self):
        t = np.arange(150) / 30
        for settings in (dict(include_eyes=False), dict(include_mouth=False),
                         dict(emotion_coupling_strength=0.), dict(natural_brow_gaze=False),
                         dict(capture_strength=0.), dict(eye_gaze_strength=0.), {}):
            old, new = self.versions({"あ": .5+.45*np.cos(t*6.)}, 30,
                                     (t*0+3., t*0) if settings else None, **settings)
            for key in ARKIT_52:
                np.testing.assert_array_equal(old[key], new[key], err_msg=key)


class TestVocalPerformance(unittest.TestCase):
    def test_wav_salience_silence_and_timebase(self):
        import wave
        from mmd_to_arkit.vocal import load_score
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "voice.wav")
            for rate in (16000, 44100):
                t = np.arange(rate*3) / rate
                level = np.where((t > .55) & (t < 2.45), .04, 0.)
                level[(t > 1.4) & (t < 1.7)] = .4
                signal = (np.sin(2*np.pi*420*t) * level * 32767).astype("<i2")
                with wave.open(path, "wb") as f:
                    f.setparams((1, 2, rate, 0, "NONE", ""))
                    f.writeframes(signal.tobytes())
                seconds = (np.arange(120)-9)/30.
                score = load_score(path, seconds)
                self.assertEqual(score.shape, (4, 120))
                self.assertTrue(1.35 < seconds[score[1].argmax()] < 1.75)
                np.testing.assert_array_equal(score[:, :9], 0.)
                np.testing.assert_array_equal(score[:, -18:], 0.)
                np.testing.assert_array_equal(score[:, 50:70], load_score(path, seconds[50:70]))

    def test_cue_interpolation_and_invalid_files(self):
        from mmd_to_arkit.vocal import load_score
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cue.json")
            doc = {"format": "facial-score-1", "rate": 50, "voice": [[1., .5]]*150,
                   "cues": [{"time": 0., "warmth": -1., "tender": .8},
                            {"time": 2., "warmth": 1., "tender": 0.}]}
            def parse(data):
                with open(path, "w", encoding="utf8") as f:
                    json.dump(data, f)
                return load_score(path, np.array([.5, 1., 1.5]))
            np.testing.assert_allclose(parse(doc)[2:], [[-.5, 0., .5], [.6, .4, .2]])
            for changes in ({"voice": [[1., np.nan]]}, {"voice": []},
                            {"rate": 25}, {"cues": doc["cues"][::-1]}, {"cues": [{}]}):
                with self.assertRaises(ValueError):
                    parse({**doc, **changes})

    @staticmethod
    def render(fps, colour, soft, stress=.65, level=1., gain=1., extra=None):
        t = np.arange(fps*4)/fps
        z = t*0.
        angles = (2.+.2*np.sin(t*4), 2.+np.cos(t))
        source = {"あ": z+.48, **(extra or {})}
        score = np.stack((z+level, z+stress, z+colour, z+soft))
        return solve_mmd_to_arkit(source, fps, gaze_angles_deg=angles,
                                  config=SolverConfig(vocal_strength=gain), vocal_score=score)

    def test_opposite_readings_preserve_targets_and_lip_sync(self):
        for fps in (24, 30, 60):
            old = self.render(fps, 1., 0., gain=0.)
            happy = self.render(fps, 1., -.2)
            unsure = self.render(fps, -.85, .95)
            self.assertGreater(np.mean(happy["mouthSmileLeft"] - unsure["mouthSmileLeft"]), .28)
            self.assertGreater(np.mean(unsure["browInnerUp"] - happy["browInnerUp"]), .12)
            self.assertGreater(np.mean(happy["eyeSquintLeft"] - old["eyeSquintLeft"]), .06)
            silent = self.render(fps, -1., 1., level=0.)
            for result in (happy, unsure, silent):
                for k in ARKIT_52:
                    if k.startswith(("eyeLook", "eyeBlink", "browOuter", "jaw", "mouthClose",
                                     "mouthPucker", "mouthFunnel", "mouthStretch")):
                        np.testing.assert_array_equal(result[k], old[k])
                    if k.startswith("eyeWide"):
                        self.assertTrue(np.all(result[k] <= old[k]))
            for k in ARKIT_52:
                np.testing.assert_array_equal(silent[k], old[k])

    def test_fast_accents_cannot_make_brow_chatter(self):
        for fps in (24, 30, 60):
            t = np.arange(fps*4)/fps
            # Exact periodic duty cycle even where sin(k*pi) would change sign
            # due to round-off. For irregular pulses allow slow envelope changes.
            period = fps // 6
            fast = (np.arange(len(t)) % period < period // 2).astype(float)
            irregular = (np.random.default_rng(27).random(len(t)) > .5).astype(float)
            varied = self.render(fps, .8, .85, stress=irregular)["browInnerUp"][fps:-fps]
            self.assertLess(np.max(abs(np.diff(varied, n=2))) * fps**2, 6.)
            curves = self.render(fps, .8, .85, stress=fast)
            self.assertLess(np.ptp(curves["browInnerUp"][fps:-fps]), .005)
            quiet = self.render(fps, .8, .85, stress=0.)
            loud = self.render(fps, .8, .85, stress=1.)
            self.assertGreater(np.mean(loud["mouthSmileLeft"]-quiet["mouthSmileLeft"]), .10)

    def test_authored_expressions_override_vocal_direction(self):
        for k in ("怒り", "困る", "真面目"):
            pose = {k: np.ones(120)}
            a, b = [self.render(30, .95, 1., gain=m, extra=pose) for m in (0., 1.)]
            for key in ARKIT_52:
                np.testing.assert_array_equal(a[key], b[key])
        a, b = [self.render(30, .95, 1., gain=m, extra={"左上": np.ones(120)}) for m in (0., 1.)]
        np.testing.assert_array_equal(a["browInnerUp"], b["browInnerUp"])


class TestTextExporters(unittest.TestCase):
    def test_unity_anim_json_and_livelink_csv(self):
        frames = np.arange(0, 60, dtype=np.float64)
        curves = {
            "jawOpen": 0.5 * (1.0 - np.cos(frames * 0.2)),
            "eyeBlinkLeft": np.where((frames >= 20) & (frames <= 24), 1.0, 0.0),
            "cheekSquintLeft": np.linspace(0.0, 0.6, 60),
        }

        with tempfile.TemporaryDirectory() as tmp:
            anim_path = os.path.join(tmp, "test.anim")
            res_anim = export_unity_anim_yaml(
                filepath=anim_path,
                clip_name="TestClip",
                mesh_hierarchy_path="Body",
                frames=frames,
                curves=curves,
                fps=30.0,
                simplify_tolerance=0.002,
            )
            self.assertEqual(res_anim["channels"], 3)
            with open(anim_path, "r", encoding="utf-8") as f:
                text = f.read()
            self.assertIn("%YAML 1.1", text)
            self.assertIn("attribute: blendShape.jawOpen", text)
            self.assertIn("path: Body", text)
            self.assertIn("classID: 137", text)
            self.assertIn("value: 100.0000", text)

            json_path = os.path.join(tmp, "test.json")
            export_curves_json(json_path, "TestClip", frames, curves, fps=30.0)
            with open(json_path, "r", encoding="utf-8") as f:
                jdata = json.load(f)
            self.assertEqual(jdata["format"], "mmd_to_arkit_curves_v1")
            self.assertIn("jawOpen", jdata["curves"])

            csv_path = os.path.join(tmp, "test_livelink.csv")
            export_livelink_csv(csv_path, frames, curves, fps=30.0)
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 61)  # header + 60 frames
            self.assertEqual(len(rows[0]), 54)  # Timecode + BlendshapeCount + 52 ARKit
            self.assertEqual(rows[0][2], "BrowInnerUp")
            self.assertIn("JawOpen", rows[0])


if __name__ == "__main__":
    unittest.main()

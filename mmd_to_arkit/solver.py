"""Multi-Timescale Human Co-Articulation & Phrase-Acting Solver (MMD -> ARKit 52, v0.8).

Core biomechanical principle (eliminates 'chattering/鬼畜' lip flicker & 'bouncing' eyebrows):
  1. MACRO EMOTION / PHRASE LAYER (0.2 - 0.6 Hz, ~1.5-4s):
     Brows (`browInnerUp/OuterUp/Down`), eye warmth (`eyeWide`/`eyeSquint`), cheeks
     (`cheekSquint`), and smile posture (`mouthSmile`/`mouthDimple`) evolve CALMLY on
     the musical phrase & emotion timescale — NEVER bouncing on individual syllables!
  2. CO-ARTICULATION & LEGATO SYLLABLE LAYER (1.5 - 3.5 Hz):
     - Duration-dependent vowel undershoot: rapid 3-5 frame passing syllables soften lip
       extremes (`mouthPucker`/`mouthStretch`/`mouthFunnel`/`mouthUpperUp`/`mouthLowerDown`)
       so the mouth glides effortlessly; sustained notes (>0.22s) bloom into rich ARKit shapes.
     - Legato jaw floor: during continuous singing phrases, `jawOpen` maintains a smooth
       vocal support floor instead of slamming shut to 0 every 4 frames.
     - Biomechanical muscle slew-rate limiting: prevents unnatural 1-frame 0->1 lip snaps.
  3. SPARSE EVENT & SACCADE-HOLD LAYER:
     - Phrase seals at real breaks plus light lip contact at short rests.
     - Calibrated gaze targets with per-eye visibility and staggered facial accents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .calibration import MappingProfile, load_default_profile, resolve_mmd_key_name
from .constants import (
    ARKIT_52,
    ARKIT_INDEX,
    ARKIT_LR_PAIRS,
)
from .gaze import angles_to_arkit_eye_look
from .framing import apply_framing
from .performance import phrase_timing, settle_lids, singing_release
from .attention import support_cheeks, direct_angles, attention_lids, phrase_acting
from .capture import (BROW_WIDTHS, EXPRESSION, FOCUS, GAZE_TIMING, HOLD_DISPLACEMENT, blink_rhythm,
                      shape_lids, spread_cue, vowel_targets)

# Channels governed by each biomechanical timescale
_LIP_SHAPE_KEYS: tuple[str, ...] = (
    "mouthFunnel",
    "mouthPucker",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthRollUpper",
    "mouthRollLower",
    "mouthShrugUpper",
    "mouthShrugLower",
    "jawForward",
)
_MOOD_CORNER_KEYS: tuple[str, ...] = (
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "cheekSquintLeft",
    "cheekSquintRight",
    "cheekPuff",
    "noseSneerLeft",
    "noseSneerRight",
)
_BROW_KEYS: tuple[str, ...] = (
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "browOuterUpLeft",
    "browOuterUpRight",
)


@dataclass
class SolverConfig:
    """Tunable parameters exposed in Blender UI and presets."""

    # Scope switches
    include_mouth: bool = True
    include_eyes: bool = True
    include_brows: bool = True

    # Calibration fusion
    geometry_blend: float = 0.35
    use_eye_bone_calibration: bool = True
    gaze_fallback_max_yaw_deg: float = 10.0

    # 1. Biomechanical smoothing & crisp singing dynamics
    dynamics_strength: float = 0.78
    jaw_freq: float = 7.8                   # Crisp, beat-accurate jaw response (no sluggishness)
    jaw_damping: float = 0.96               # Critically damped — zero spring ringing
    lip_freq: float = 8.4                   # Responsive lip vowel articulation (あ/い/う/え/お)
    lip_damping: float = 0.95
    corner_freq: float = 2.6                # Slow warm smile/cheek inertia (~0.38s)
    corner_damping: float = 1.00
    brow_freq: float = 1.8                  # Calm human eyebrow speed (~0.6s+)
    brow_damping: float = 1.00

    # 2. Co-articulation, legato flow & phrase-break bilabial seals
    mouth_contrast: float = 0.72            # Clear open/close vocal punch & held-note blooming
    coarticulation_strength: float = 0.55   # Gentle fast-syllable polish (keeps vowels crisp!)
    bilabial_strength: float = 0.65         # Clean lip seal ONLY at real phrase starts/ends

    # 3. Eye gaze (1:1 bone calibrated, saccade-and-hold), eyelid tracking & blink
    eye_dynamics_strength: float = 0.88
    eye_blink_close_tau: float = 0.014
    eye_blink_open_tau: float = 0.055
    eye_blink_rebound: float = 0.08
    eye_gaze_strength: float = 1.00         # 1.00 = exact 1:1 eye-bone millimeter distance
    eye_lid_gaze_tracking: float = 0.85
    eye_saccade_strength: float = 0.55      # Used ONLY when no eye-bone source is supplied
    eye_vocal_coupling: float = 0.65        # Calm phrase-level bright eyes (never syllable-flickering)

    # 4. Phrase-level brow acting & emotion coupling (slow 0.25-0.6 Hz human rhythm)
    prosody_brow_strength: float = 0.72
    emotion_coupling_strength: float = 0.80

    # 5. Slow organic asymmetry, micro-motion & real-human micro-expressions (v0.5)
    asymmetry_strength: float = 0.55
    micro_motion_strength: float = 0.45
    micro_expression_strength: float = 0.78
    random_seed: int = 42

    # 6. Anime stylization clamp
    anime_restraint: float = 0.70
    performance_strength: float = 0.85  # Zero preserves the v0.5.1 timing
    capture_strength: float = 0.85      # Zero preserves the v0.6.0 timing
    gaze_lid_link: float = 1.0
    natural_brow_gaze: bool = True      # Disable to restore v0.7.0
    fixation_relax: float = 1.0
    held_focus: float = 1.0
    stable_blink: bool = True
    phrase_expression: float = 1.0
    vocal_strength: float = 1.0
    distance_strength: float = 0.0
    distance_smile: bool = True
    gaze_response: float = 0.
    phrase_detail: float = 0.
    singing_detail: float = 0.
    expression_fit: float = 0.
    active_attention: float = 0.
    phrase_character: float = 0.


def _idx(name: str) -> int:
    return ARKIT_INDEX[name]


def _smooth_gaussian_1d(sig: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Zero-phase 1D Gaussian filter (never introduces phase lag!)."""
    if sigma_frames <= 0.15 or sig.shape[0] < 3:
        return sig.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_frames)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_frames) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(sig, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _smooth_gaussian_2d(mat: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Zero-phase Gaussian filter along time axis (axis=0) for T x C arrays."""
    if sigma_frames <= 0.15 or mat.shape[0] < 3:
        return mat.copy()
    out = np.empty_like(mat, dtype=np.float64)
    for c in range(mat.shape[1]):
        out[:, c] = _smooth_gaussian_1d(mat[:, c], sigma_frames)
    return out


def _asymmetric_ar_filter(
    x: np.ndarray,
    dt: float,
    tau_attack: float,
    tau_release: float,
) -> np.ndarray:
    """One-pole asymmetric attack/release envelope filter (T x C)."""
    n_frames = x.shape[0]
    if n_frames <= 1:
        return x.copy()

    a_att = 1.0 - np.exp(-dt / max(tau_attack, 1e-4))
    a_rel = 1.0 - np.exp(-dt / max(tau_release, 1e-4))

    y = np.empty_like(x, dtype=np.float64)
    y[0] = x[0]
    for i in range(1, n_frames):
        prev = y[i - 1]
        diff = x[i] - prev
        alpha = np.where(diff >= 0.0, a_att, a_rel)
        y[i] = prev + alpha * diff
    return y


def _slew_limit_2d(x: np.ndarray, dt: float, max_up_per_sec: float, max_down_per_sec: float) -> np.ndarray:
    """Biomechanical muscle speed limiter (caps physically impossible 1-frame snaps)."""
    n_frames = x.shape[0]
    if n_frames <= 1:
        return x.copy()
    step_up = max_up_per_sec * dt
    step_dn = max_down_per_sec * dt
    y = np.empty_like(x, dtype=np.float64)
    y[0] = x[0]
    for i in range(1, n_frames):
        delta = x[i] - y[i - 1]
        y[i] = y[i - 1] + np.clip(delta, -step_dn, step_up)
    return y


def _smooth_noise(n_frames: int, fps: float, cutoff_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Deterministic organic 3-harmonic slow wave in [-1, 1]."""
    if n_frames <= 1:
        return np.zeros(n_frames, dtype=np.float64)
    t = np.arange(n_frames, dtype=np.float64) / max(float(fps), 1.0)
    f0 = max(float(cutoff_hz), 0.05)
    freqs = (f0 * 0.72, f0 * 1.17, f0 * 1.93)
    amps = (0.58, 0.28, 0.14)
    sig = np.zeros(n_frames, dtype=np.float64)
    for freq, amp in zip(freqs, amps):
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        sig += amp * np.sin(2.0 * np.pi * freq * t + phase)
    peak = max(float(np.max(np.abs(sig))), 0.65)
    return np.clip(sig / peak, -1.0, 1.0)


def _shift_fractional(arr: np.ndarray, shift_frames: float) -> np.ndarray:
    n = arr.shape[0]
    if n <= 1 or abs(shift_frames) < 1e-4:
        return arr.copy()
    grid = np.clip(np.arange(n, dtype=np.float64) - shift_frames, 0.0, n - 1.0)
    return np.interp(grid, np.arange(n, dtype=np.float64), arr)


def _soft_mutex_pair(a: np.ndarray, b: np.ndarray, strength: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    overlap = np.minimum(a, b) * strength
    dom_a = a >= b
    a_out = np.where(dom_a, a, np.maximum(0.0, a - overlap))
    b_out = np.where(dom_a, np.maximum(0.0, b - overlap), b)
    return a_out, b_out


def _detect_true_phrase_breaks(open_energy: np.ndarray, fps: float, min_silence_sec: float = 0.16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify TRUE phrase silence gaps (>= min_silence_sec) vs brief inter-syllable dips.

    Returns:
      in_phrase : float array in [0, 1] — 1.0 throughout continuous singing/speaking phrases,
                  0.0 only during genuine breath/silence pauses.
      phrase_starts : pulse array peaking ONLY when a new phrase starts after genuine silence.
      phrase_ends   : pulse array peaking ONLY when a phrase truly ends into silence.
    """
    n = len(open_energy)
    min_gap = max(3, int(round(min_silence_sec * fps)))
    is_low = open_energy < 0.08

    # Morphological closing on speech (= only keep silence runs >= min_gap frames!)
    true_silence = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if is_low[i]:
            j = i
            while j < n and is_low[j]:
                j += 1
            if (j - i) >= min_gap:
                true_silence[i:j] = True
            i = j
        else:
            i += 1

    in_phrase_bin = (~true_silence).astype(np.float64)
    in_phrase = _smooth_gaussian_1d(in_phrase_bin, sigma_frames=max(1.2, fps * 0.06))

    starts = np.zeros(n, dtype=np.float64)
    ends = np.zeros(n, dtype=np.float64)
    for k in range(1, n):
        if true_silence[k - 1] and not true_silence[k]:
            # Place onset seal pulse ~1.5 frames before opening
            idx = max(0, k - max(1, int(round(fps * 0.04))))
            starts[idx] = 1.0
        elif not true_silence[k - 1] and true_silence[k]:
            # Place closing seal pulse ~1 frame into silence
            idx = min(n - 1, k + max(1, int(round(fps * 0.03))))
            ends[idx] = 1.0

    # Broaden sparse event pulses cleanly (~0.08s soft bell)
    starts = _smooth_gaussian_1d(starts, sigma_frames=max(1.0, fps * 0.040))
    ends = _smooth_gaussian_1d(ends, sigma_frames=max(1.2, fps * 0.055))
    if starts.max() > 1e-6:
        starts /= starts.max()
    if ends.max() > 1e-6:
        ends /= ends.max()
    return in_phrase, starts, ends


def _performance_accents(
    jaw: np.ndarray, closure: np.ndarray, joy: np.ndarray, gaze_velocity: np.ndarray, fps: float,
) -> np.ndarray:
    """Pick distinct changes of intent, ignoring syllables on an even plateau."""
    def smooth(x, seconds):
        return _smooth_gaussian_1d(x, fps * seconds)

    voice = smooth(jaw, 0.105)
    prominence = np.clip((voice - smooth(jaw, 0.38) - 0.045) * 6.5, 0.0, 1.0)
    lids = smooth(closure, 0.055)
    opening = np.clip((_shift_fractional(lids, fps * 0.16) - lids - 0.12) * 2.5, 0.0, 1.0)
    attention = smooth(np.clip((gaze_velocity - 18.0) / 50.0, 0.0, 1.0), 0.045)
    score = np.maximum.reduce((prominence, opening, attention, smooth(joy, 0.08)))
    peaks = np.flatnonzero((score[1:-1] > 0.26) & (score[1:-1] > score[:-2])
                           & (score[1:-1] >= score[2:])) + 1
    # Prefer the strongest cue in a burst. Fast attack and a lingering release.
    busy = np.zeros(len(jaw), dtype=bool)
    gap = max(1, round(0.68 * fps))
    accent = np.zeros_like(jaw)
    for i in peaks[np.argsort(-score[peaks], kind="stable")]:
        if busy[i]:
            continue
        busy[max(0, i - gap):i + gap + 1] = True
        a, b = max(0, i - round(0.26 * fps)), min(len(jaw), i + round(0.55 * fps) + 1)
        t = (np.arange(a, b) - i) / fps
        envelope = np.exp(-0.5 * (t / np.where(t < 0, 0.08, 0.17)) ** 2)
        accent[a:b] = np.maximum(accent[a:b], envelope * score[i])
    return accent


def _articulate_lips(
    arkit: np.ndarray, raw_open: np.ndarray, fps: float, strength: float, seal_strength: float,
) -> None:
    """Round ahead of the jaw, let the lower lip follow and preserve short rests."""
    jaw = arkit[:, _idx("jawOpen")]
    # Dampen isolated single-frame spikes without shifting vowel peaks.
    jaw += 0.55 * strength * (_smooth_gaussian_1d(jaw, 0.022 * fps) - jaw)
    for name in _LIP_SHAPE_KEYS:
        if name in ("mouthPucker", "mouthFunnel"):
            offset = -0.026
        elif name.startswith("mouthUpperUp"):
            offset = -0.013
        elif name.startswith("mouthLowerDown"):
            offset = 0.016
        else:
            continue
        lip = arkit[:, _idx(name)]
        lip += strength * (_shift_fractional(lip, offset * fps) - lip)

    # Only bridge short rests between two voiced spans. Long rests already have
    # phrase seals. No phoneme or audio inference from a single low sample.
    edges = np.flatnonzero(np.diff(np.r_[False, raw_open < 0.055, False]))
    contact = np.zeros_like(jaw)
    for start, stop in edges.reshape(-1, 2):
        if start == 0 or stop == len(jaw) or not 0.06 <= (stop - start) / fps < 0.16:
            continue
        contact[start:stop] = min(1.0, 3.0 * min(raw_open[start - 1], raw_open[stop]))
    seal = _smooth_gaussian_1d(contact, fps * 0.026) * strength * seal_strength
    arkit[:, _idx("mouthClose")] += np.minimum(jaw, 0.20) * seal
    for side in ("Left", "Right"):
        arkit[:, _idx("mouthPress" + side)] += 0.15 * seal


def _held_closure(lids: np.ndarray, fps: float) -> np.ndarray:
    """Grayscale opening removes short blink peaks without spreading them."""
    radius = min(len(lids) - 1, max(1, round(0.093 * fps)))

    def windows(x):
        padded = np.pad(x, radius, mode="edge")
        return np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)

    return windows(windows(lids).min(axis=1)).max(axis=1)


def _phrase_gestures(jaw, spread, smile, lids, speed, conflict, fps):
    """Choose a few voiced, unrounded accents. Only timing comes from FaceCap."""
    def smooth(x, seconds):
        return _smooth_gaussian_1d(x, seconds * fps)

    energy = smooth(jaw, .115)
    lift = np.maximum(0., energy - smooth(energy, .49))
    vowel = smooth(spread, .12)
    warm = smooth(smile, .14)
    voice = np.clip((energy - .12) / .22, 0., 1.)
    # A glance can soften an accent, never create one. Ignore a short blink.
    settled = 1. - .52 * smooth(np.clip((speed - 12.) / 32., 0., 1.), .13)
    open_eyes = np.clip((.80 - smooth(_held_closure(lids, fps), .11)) / .42, 0., 1.)
    support = voice * np.clip((vowel + .08) / .42, 0., 1.)
    drive = np.clip((lift - .013) / .105, 0., 1.) * support
    drive = np.maximum(drive, np.clip((warm - smooth(warm, .46)) * 3., 0., 1.))
    score = smooth(drive * settled * open_eyes * (1. - conflict), .075)
    peaks = np.flatnonzero((score[1:-1] > score[:-2]) & (score[1:-1] >= score[2:])
                           & (score[1:-1] > .21)) + 1
    # Leave space for release. Do not retrigger a brow for every syllable.
    accepted = np.zeros(len(jaw), dtype=bool)
    radius = max(1, round(.92 * fps))
    curves = np.zeros((3, len(jaw)))
    for i in peaks[np.argsort(-score[peaks], kind="stable")]:
        if accepted[i]:
            continue
        accepted[max(0, i-radius):i+radius+1] = True
        a, b = max(0, i-radius), min(len(jaw), i+radius+1)
        t = (np.arange(a, b) - i) / fps
        weight = np.clip((score[i] - .21) / .51, 0., 1.)
        for y, name in zip(curves, ("corner", "inner", "cheek")):
            timing = EXPRESSION[name]
            z = (t - timing["offset_s"]) * 2.355 / timing["width_s"]
            y[a:b] += weight * np.exp(-.5 * z * z)
    return curves


def _express_phrase(arkit, gestures, power, fps, ed, conflict, source_lids):
    """Carry the smile into the lower lids. Never write eyeLook, eyeWide or blink."""
    corner, _, cheek = gestures
    avoid = np.clip(1. - 1.6 * conflict, 0., 1.)
    rounded = _smooth_gaussian_1d(arkit[:, _idx("mouthPucker")], .055 * fps)
    # Keep the corner through the jaw release. Round vowels still take priority.
    release = _shift_fractional(corner, .095 * fps)
    corners = power * (.68 * corner + .32 * release) * avoid * np.clip(1. - 3.4 * rounded, 0., 1.)
    lids = arkit[:, [_idx("eyeBlinkLeft"), _idx("eyeBlinkRight")]]
    visible = np.clip((.74 - lids.max(1)) / .39, 0., 1.)
    support = np.clip((.78 - _smooth_gaussian_1d(source_lids, fps * .095)) / .4, 0., 1.)
    warmth = power * ed * cheek * avoid * support
    for side in ("Left", "Right"):
        smile = arkit[:, _idx("mouthSmile" + side)]
        frown = arkit[:, _idx("mouthFrown" + side)]
        ready = np.clip((smile - frown) / .11, 0., 1.)
        smile += .39 * corners * ready * np.clip(1. - smile / .82, 0., 1.)
        # On this style of rig cheekSquint barely moves the lower lid.
        # Share a little of the cheek gesture with eyeSquint, within headroom.
        for name, amount, cap in (("cheekSquint", .20, .68), ("eyeSquint", .16, .46)):
            curve = arkit[:, _idx(name + side)]
            response = warmth if name == "cheekSquint" else warmth * visible
            curve += amount * response * np.clip((cap - curve) / .21, 0., 1.)



def _vocal_acting(arkit, score, fps, power, brow_power, lid_power, authored, conflict, joy):
    """Separate a sustained lyric intention from short vocal accents."""
    def smooth(x, width):
        return _smooth_gaussian_1d(x, width * fps)

    def take(name):
        return arkit[:, _idx(name)]

    active, stress, warmth, tender = score
    # The brow receives one broad motion even across clusters of fast accents.
    voice = np.clip(smooth(active, .135) * 1.45, 0., 1.)
    beat = np.clip(smooth(stress, .095) * 1.36, 0., 1.)
    colour = smooth(warmth, .105)
    soft = smooth(tender, .16)
    bright = np.maximum(0., colour)
    reserved = np.maximum(0., -colour)
    free = np.clip(1. - 1.8 * conflict, 0., 1.)
    weight = power * voice * free
    lids = np.maximum(take("eyeBlinkLeft"), take("eyeBlinkRight"))
    visible = np.clip((.76 - lids) / .4, 0., 1.)
    visible = np.minimum(visible, smooth(visible, .064))
    if brow_power:
        inner = take("browInnerUp")
        clear = np.clip(1. - 3. * smooth(authored, .12), 0., 1.)
        open_hold = np.clip((.82 - _held_closure(lids, fps)) / .42, 0., 1.)
        # Suppress a generic lift in the guarded passages. Let vulnerability
        # read through the centre of the brow without chasing each vowel.
        lift = np.maximum(0., soft) * (.33 + .22 * beat) + .12 * bright * beat
        target = smooth((.067 + lift) * open_hold, .205)
        blend = .83 * brow_power * clear * smooth(weight, .17)
        inner += blend * (target - inner)

    # Smile persists through a syllable release. The cheek follows slightly later.
    intent = bright * (.49 + .51 * beat)
    grin = _shift_fractional(smooth(intent, .080), fps * .026)
    cheek = _shift_fractional(smooth(intent, .108), fps * .072)
    round_lip = np.maximum(take("mouthPucker"), .68 * take("mouthFunnel"))
    # Anticipate rounding instead of letting a large smile snap shut on /u/.
    room = np.clip(1. - 3.4 * smooth(round_lip, .096), 0., 1.)
    room = smooth(room, .046)
    quiet = reserved * np.clip(1. - 2.5 * joy, 0., 1.)
    for side in ("Left", "Right"):
        smile = take("mouthSmile" + side)
        dimple = take("mouthDimple" + side)
        down = take("mouthFrown" + side)
        smile *= 1. - weight * .94 * quiet
        dimple *= 1. - weight * .72 * quiet
        smile += weight * room * grin * np.maximum(0., .69 - .67 * smile)
        dimple += weight * room * grin * np.maximum(0., .16 - .40 * dimple)
        down += weight * quiet * room * (.08 + .12 * beat) * np.clip(1. - 3. * smile, 0., 1.)
        # Protect the original sight line and blink. Never add eyeWide.
        eye = take("eyeSquint" + side)
        wide = take("eyeWide" + side)
        face = take("cheekSquint" + side)
        response = weight * lid_power * visible
        thoughtful = reserved * (.40 + .45 * np.maximum(0., -soft))
        eye += response * (cheek + .38 * thoughtful) * np.clip(.56 - eye, 0., .26)
        face += weight * lid_power * cheek * np.clip(.72 - face, 0., .32)
        wide *= 1. - response * (.51 * cheek + .64 * thoughtful)



def _natural_brows(
    arkit: np.ndarray, fps: float, cfg: SolverConfig, authored: np.ndarray,
    pitch: np.ndarray, yaw: np.ndarray, closure: np.ndarray, voice: np.ndarray,
    joy: np.ndarray, anger: np.ndarray, sad: np.ndarray,
    phrase: np.ndarray | None = None, power: float = 0.,
) -> None:
    """Drive distinct slow gestures. Do not read the generated scan or RNG."""
    def smooth(x, seconds):
        return _smooth_gaussian_1d(x, fps * seconds)

    # Convert measured median half-height widths to Gaussian time scales.
    speed = np.clip(1.8 / max(cfg.brow_freq, 0.5), 0.80, 1.5)
    inner_s, outer_s, down_s = [BROW_WIDTHS[k] * speed / 2.355 for k in ("inner", "outer", "down")]
    amount = np.clip(cfg.prosody_brow_strength, 0.0, 1.0)
    free = np.clip(1.0 - 2.5 * smooth(authored, 0.10), 0.0, 1.0)
    held = _held_closure(closure, fps)
    lowered = smooth(np.clip((held - 0.32) / 0.36, 0.0, 1.0), 0.095)
    gate = np.clip(1.0 - lowered * 1.22, 0.0, 1.0)
    gate = gate * gate * (3.0 - 2.0 * gate)
    lift = amount * free * gate * (1.0 - anger * 0.9)

    # The centre responds to sustained effort and phrase contour. A local
    # baseline lets emphasis fade on an even vocal plateau.
    effort = smooth(arkit[:, _idx("jawOpen")], inner_s * 1.65)
    supported = np.clip((effort - 0.10) / 0.42, 0.0, 1.0) * voice
    emphasis = np.clip((effort - smooth(effort, 0.70) - 0.025) / 0.125, 0.0, 1.0)
    inner = 0.36 * supported + 0.33 * emphasis + 0.24 * supported ** 3
    inner = smooth(inner, inner_s)
    inner = smooth(lift * np.minimum(inner, 0.71), 0.115)
    if phrase is not None:
        # Reduce repetitive automatic lifts; protect authored brow poses, anger
        # and sustained closures. No input from the random asymmetry channels.
        safe = np.clip(1. - 2. * smooth(anger + sad, .11), 0., 1.) * free
        calm = smooth(inner, .14)
        accent = smooth(phrase * amount * gate, .115)
        target = .64 * calm + .235 * accent
        # A soft limit avoids notching the centre of an already high brow.
        target = .52 * np.tanh(target / .52)
        inner += power * safe * (target - inner)
    arkit[:, _idx("browInnerUp")] += inner + 0.30 * amount * free * sad

    # Tail follows a held upward look or a sustained opening of the lids.
    # An ordinary blink leaves the underlying gaze gesture intact.
    up = smooth(np.clip(pitch / 5.5, 0.0, 1.0), outer_s)
    down = smooth(np.clip(-pitch / 5.5, 0.0, 1.0), down_s)
    aperture = smooth(held, outer_s)
    opening = np.clip((smooth(aperture, 0.62) - aperture - 0.045) / 0.19, 0.0, 1.0)
    outer = 0.59 * up + 0.19 * opening + 0.25 * smooth(voice, 0.26)
    outer = _shift_fractional(smooth(outer, 0.07), fps * 0.045)
    dip = smooth(0.57 * lowered * (1.0 - 0.32 * joy) + 0.38 * down, down_s)
    # Crossfade opposing actions continuously to avoid snapping at equality.
    balance = smooth(lift * outer - amount * free * dip, 0.105)
    side = 0.09 * cfg.asymmetry_strength * np.tanh(smooth(yaw, 0.22) / 4.0)
    tail = smooth(np.maximum(balance, 0.0), 0.055)
    lower = smooth(np.maximum(-balance, 0.0), 0.055)
    for name, sign in (("Left", 1.0), ("Right", -1.0)):
        arkit[:, _idx("browOuterUp" + name)] += tail * (1.0 + sign * side)
        arkit[:, _idx("browDown" + name)] += lower


def _steady_fixation(yaw, pitch, fps, mix):
    """Damp sub-target oscillation without quantizing a pan or adding noise."""
    if mix <= 0 or len(yaw) < 5:
        return yaw, pitch
    # Reject a brief excursion only if the gaze comes back to the same target.
    # A deliberate step and a one-way pan have little or no median residual.
    r = max(1, round(.085 * fps))

    def median(x):
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, r, mode="edge"), r * 2 + 1)
        return np.median(windows, axis=1)

    coords = (yaw, pitch)
    error = [v - median(v) for v in coords]
    strength = mix * .84 * np.exp(-np.square(np.hypot(*error) / .92))
    yaw, pitch = (v - strength * e for v, e in zip(coords, error))
    center = [_smooth_gaussian_1d(v, fps * .072) for v in (yaw, pitch)]
    residual = np.hypot(yaw - center[0], pitch - center[1])
    # Art-directed conversion from normalized motion to a sub-degree tolerance.
    threshold = 10.0 * HOLD_DISPLACEMENT
    confidence = np.exp(-np.square(residual / threshold))
    motion = np.hypot(*(np.gradient(v) * fps for v in (yaw, pitch)))
    weight = .88 * mix * confidence * np.exp(-np.square(_smooth_gaussian_1d(motion, fps * .035) / 12.))
    return tuple(x + weight * (mu - x) for x, mu in zip((yaw, pitch), center))


def _blink_gaze(arkit, targets, fps, mix):
    """Use final blink depth for brief closures only, preserving direct input."""
    lids = arkit[:, [_idx("eyeBlinkLeft"), _idx("eyeBlinkRight")]]
    # A small lid phase offset must not split a single fixation in two.
    # Use the deeper closure for both eyes, fading to independent gates for winks.
    pair = np.clip((.16 - np.abs(lids[:, 0] - lids[:, 1])) / .10, 0., 1.)
    deeper = lids.max(axis=1)
    for i, side in enumerate(("Left", "Right")):
        lid = lids[:, i]
        depth = lid + pair * (deeper - lid)
        # Keep held squints intact. Near contact, retire vertical keys because
        # some rigs move the upper lash with the iris.
        held = _held_closure(depth, fps)
        brief = mix * np.clip((.70 - held) / .24, 0., 1.)
        t = np.clip((depth - .80) / .14, 0., 1.)
        visible = 1. - t * t * (3. - 2. * t)
        for direction in ("Up", "Down"):
            key = "eyeLook" + direction + side
            target, previous = targets[key]
            arkit[:, _idx(key)] += brief * (visible - previous) * target


def _resting_lids(arkit, baseline, pre_wide, authored, smile, fps, power):
    """Let a brief lift resolve into a softer hold, keeping winks and smiles intact."""
    pair = [_idx("eyeBlink" + side) for side in ("Left", "Right")]
    lids = arkit[:, pair].copy()
    for i, side in enumerate(("Left", "Right")):
        lid = lids[:, i]
        wide = arkit[:, _idx("eyeWide" + side)]
        optional = np.maximum(wide - pre_wide[:, i], 0.)
        opened = np.clip((.55 - lid) / .27, 0., 1.)
        # Preserve the early response. Relax a sustained lift over the next 150 ms.
        level = _shift_fractional(_smooth_gaussian_1d(optional, fps * .072), fps * .105)
        sustained = np.minimum(level, optional)
        budget = .32 * np.tanh((optional - .18 * sustained) / .35)
        wide -= power * (optional - budget)
        # Avoid cancelling authored partial closure while looking up.
        restore = np.maximum(0., np.minimum(baseline[:, i], .38) - lid)
        lid += power * opened * (.64 * restore + .075 * sustained + .12 * optional)
    arkit[:, pair] = blink_rhythm(lids, authored, smile, fps, power)


def _focus_holds(angles, lids, jaw, fps, power):
    """One coordinated correction inside a voiced fixation. No free-running motion."""
    yaw, pitch = angles
    n = len(yaw)
    correction = np.zeros(n)
    tension = np.zeros(n)
    if n < max(5, .55 * fps) or power <= 0.:
        return angles, tension
    velocity = np.hypot(*(np.gradient(v) * fps for v in angles))
    still = _smooth_gaussian_1d(velocity, fps * .042) < 5.
    visible = (lids.max(axis=1) < .59) & (np.abs(lids[:, 0] - lids[:, 1]) < .16)
    edges = np.flatnonzero(np.diff(np.r_[False, still & visible, False]))
    voice = _smooth_gaussian_1d(jaw, fps * .09)
    # The transition uses the measured duration of a horizontal gaze change.
    attack = max(.035, GAZE_TIMING["horizontal"]["travel_s"] / 1.5)
    for a, b in edges.reshape(-1, 2):
        duration = (b-a) / fps
        if duration < .32:
            continue
        # Reject slow pans. Fixation adjustments should not pull against tracking.
        spread = np.hypot(np.ptp(yaw[a:b]), np.ptp(pitch[a:b]))
        if duration < .55 or spread > 1.65:
            # Short stops after a clear shift can soften the lower lid but
            # must not change eye direction, especially during a pan.
            prior = velocity[max(0, a-round(.20*fps)):a]
            if (len(prior) and prior.max() > 18. and spread < 1.25
                    and voice[a:b].max() > .15):
                t = np.linspace(0., 1., b-a)
                tension[a:b] = .44 * power * np.sin(np.pi*t)**2
            continue
        lo = a + round(.19 * fps)
        hi = b - round(.23 * fps)
        if lo >= hi or voice[lo:hi].max() < .15:
            continue
        # Pick one phrase accent, leaving room for the gaze to settle on both sides.
        u = (np.arange(lo, hi) - a) / (b-a)
        score = np.minimum(voice[lo:hi], .42) - .74 * np.abs(u - .34)
        score -= .95 * lids[lo:hi].max(axis=1)
        i = lo + int(np.argmax(score))
        t = (np.arange(a, b) - i) / fps
        amp = power * np.clip((duration - .38) / .52, 0., 1.)
        hold = min(.56, .23 * duration, .46 * (b-i) / fps)
        settle = .5 * (np.tanh(t / attack) - np.tanh((t - hold) / .081))
        window = np.clip(np.minimum(t-t[0], t[-1]-t) / .13, 0., 1.)
        window *= window * (3. - 2. * window)
        correction[a:b] = amp * window * settle
        # The lower lid follows after acquisition. A gentle release precedes
        # the next authored move, with no repeated cycle during a long pause.
        delay = GAZE_TIMING["up"]["lid_half_lag_s"]
        tighten = np.exp(-.5 * ((t-delay-.075) / .11)**2)
        rest = np.exp(-.5 * ((t-hold-.10) / .15)**2)
        # An eyelid settles again as the fixation is held. Bind that motion
        # to the source lid excursion, never to a repeating timer.
        baseline = .5 * (lids[a] + lids[b - 1])
        retained = np.clip((lids[a:b].mean(axis=1) - baseline.mean()) / .20, 0., 1.)
        recovery = np.clip((t - hold - .14) / .30, 0., 1.)
        tension[a:b] = amp * window * (tighten - .76 * rest - .65 * retained * recovery)
    # Limit the *combined* correction in degrees and keep each axis on its
    # original side. Use the same pair of angles for both calibrated eyes.
    dx = np.clip(yaw * .26, -.44, .44)
    dy = np.clip(pitch * .11, -.34, .34)
    # The factor 11 maps the normalized radius to this rig style, in degrees.
    scale = correction / np.maximum(1., np.hypot(dx, dy) / (11. * FOCUS["radius_p75"]))
    return (yaw - scale * dx, pitch - scale * dy), tension


def _focus_lids(arkit, tension):
    """Relax only from partial closure. Never raise eyeWide or force a blink."""
    left, right = (arkit[:, _idx("eyeBlink" + s)] for s in ("Left", "Right"))
    visible = np.clip((.58 - np.maximum(left, right)) / .20, 0., 1.)
    visible *= np.clip((.16 - np.abs(left-right)) / .10, 0., 1.)
    amount = tension * visible
    for side, lid in (("Left", left), ("Right", right)):
        wide = arkit[:, _idx("eyeWide" + side)]
        squint = arkit[:, _idx("eyeSquint" + side)]
        # A release cannot open a neutral or already bright eye any further.
        release = np.clip((lid - .15) / .11, 0., 1.)
        shift = np.maximum(amount, 0.) + np.minimum(amount, 0.) * release
        old = lid.copy()
        lid += FOCUS["lid_range_p75"][0] * shift
        squint += np.maximum(-.4 * squint, .044 * shift)
        # Offset the blink-dependent wide gate below when the lid releases.
        wide *= 1. - 1.5 * np.maximum(old - lid, 0.) / np.maximum(.01, 1. - 1.5 * lid)


def _return_glance(yaw, pitch, lids, speech, fps, mix, relax=0.):
    """One small refixation within a long speaking hold following a genuine glance."""
    if mix <= 0 or len(yaw) < fps:
        return yaw, pitch
    speed = np.hypot(np.diff(yaw, prepend=yaw[0]), np.diff(pitch, prepend=pitch[0])) * fps
    calm = (_smooth_gaussian_1d(speed, fps * .055) < 4.5) & (lids < .42)
    edges = np.flatnonzero(np.diff(np.r_[False, calm, False]))
    voice = _smooth_gaussian_1d(speech, fps * .075)
    result = yaw.copy()
    for a, b in edges.reshape(-1, 2):
        if b - a < 1.05 * fps or a == 0:
            continue
        if speed[max(0, a-round(fps*.55)):a].max() < 10:
            continue
        lo, hi = a + round(.34 * fps), b - round(.52 * fps)
        if lo >= hi:
            continue
        i = lo + np.argmax(voice[lo:hi])
        if voice[i] < .20 or abs(yaw[i]) < 1.15 or abs(pitch[i]) > 3.5:
            continue
        # Keep the original side of fixation and release before the next cue.
        t = (np.arange(a, b) - i) / fps
        width = GAZE_TIMING["horizontal"]["travel_s"] / 2.197
        pulse = .5 * (np.tanh(t / width) - np.tanh((t - .36) / (1.6 * width)))
        excursion = np.clip(.84 * yaw[a:b], -1.65, 1.65)
        if relax:
            # One small adjustment toward center, no repeated scanning.
            cap = 15. * HOLD_DISPLACEMENT
            compact = np.clip(.16 * yaw[a:b], -cap, cap)
            excursion += relax * (compact - excursion)
        result[a:b] -= pulse * mix * excursion
    return result, pitch


def _gaze_clock(yaw, pitch, fps, mix):
    """Accelerate isolated changes of target. Preserve the path and steady pans."""
    grid = np.arange(len(yaw), dtype=float)
    radius = max(2, round(0.115 * fps))
    if len(grid) <= 2 * radius or not mix:
        return yaw, pitch
    xy = np.column_stack((yaw, pitch))
    span = 2 * radius
    distance = np.linalg.norm(xy[span:] - xy[:-span], axis=1)
    travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    clock = grid.copy()
    used = np.zeros(len(grid), dtype=bool)
    for j in np.argsort(-distance, kind="stable"):
        if distance[j] < 1.35:
            break
        end = j + span
        if used[j:end].any() or distance[j] < 0.88 * (travel[end] - travel[j]):
            continue
        # Reject a uniform camera track and changes already completed in a frame.
        prior = travel[j] - travel[max(0, j-radius)]
        after = travel[min(len(grid)-1, end+radius)] - travel[end]
        contrast = np.clip((1.0 - (prior + after) / distance[j]) * 1.5, 0, 1)
        if contrast < 0.12:
            continue
        seg = slice(j, end + 1)
        u = (travel[seg] - travel[j]) / (travel[end] - travel[j])
        duration = (np.interp(.9, u, grid[seg]) - np.interp(.1, u, grid[seg])) / fps
        delta = np.abs(xy[end] - xy[j])
        axis = "horizontal" if delta[0] > delta[1] else ("up" if pitch[end] > pitch[j] else "down")
        target = GAZE_TIMING[axis]["travel_s"]
        amount = mix * contrast * np.clip((duration - target) / .095, 0, 1)
        amount *= np.clip((13.0 - distance[j]) / 6.0, 0, 1)
        if amount < .01:
            continue
        center = np.clip(np.interp(.5, u, grid[seg]), j + .5 * radius, end - .5 * radius)
        # Resample time jointly for both eyes. Endpoints stay locked.
        weight = np.tanh((grid[seg] - center) / max(.8, target * fps / 2.197))
        weight = (weight - weight[0]) / (weight[-1] - weight[0])
        clock[seg] += amount * (np.interp(weight, u, grid[seg]) - grid[seg])
        clock[j], clock[end] = j, end
        used[j:end] = True
    return np.interp(clock, grid, yaw), np.interp(clock, grid, pitch)


def _link_lids(arkit, target, fps, mix, track, blink_extra, old_up, old_down):
    """Drive lids from the unoccluded target. Never feed blink-gated gaze back into lids."""
    def smooth(x, seconds):
        return _smooth_gaussian_1d(x, fps * seconds)

    def delayed(x, seconds):
        return _shift_fractional(x, fps * seconds)

    def mean(direction):
        return (target["eyeLook" + direction + "Left"] + target["eyeLook" + direction + "Right"]) * .5

    pitch = smooth(mean("Up") - mean("Down"), .021)
    yaw = smooth((target["eyeLookOutLeft"] - target["eyeLookInLeft"]
                  + target["eyeLookInRight"] - target["eyeLookOutRight"]) * .5, .021)
    # Rising wide has a later half-response than the eye. Lowering tracks immediately.
    up = delayed(pitch, GAZE_TIMING["up"]["lid_half_lag_s"])
    down = delayed(pitch, GAZE_TIMING["down"]["lid_half_lag_s"])
    lift = np.clip(np.minimum(up, down), 0, 1)
    drop = np.clip(-down, 0, 1)
    dy = pitch - delayed(pitch, .115)
    dx = yaw - delayed(yaw, .115)
    movement = np.clip((np.hypot(dx, dy) - .085) / .52, 0, 1)
    arrival = smooth(delayed(movement, .085), .050)
    refocus = smooth(delayed(movement, .215), .065)
    fall = smooth(np.clip(-dy, 0, 1), .035)
    # Cancel only procedural blink additions, never the authored blink/wink.
    for i, side in enumerate(("Left", "Right")):
        lid = arkit[:, _idx("eyeBlink" + side)]
        wide = arkit[:, _idx("eyeWide" + side)]
        squint = arkit[:, _idx("eyeSquint" + side)]
        lid -= mix * .88 * blink_extra[:, i]
        visible = np.clip((.66 - lid) / .32, 0, 1)
        visible *= visible * (3 - 2 * visible)
        power = mix * track * visible
        # Replace v0.8 tracking in the open range. Full closure takes priority.
        lid += power * (.24 * drop + .135 * fall + .066 * movement
                        - .60 * lift * lid - .46 * arrival * lid) - mix * visible * old_down
        wide += power * (.39 * lift + .235 * arrival - .18 * fall
                         - .11 * refocus - .21 * drop) - mix * visible * old_up
        squint += power * (.085 * lift + .16 * refocus - .105 * arrival)
        np.maximum(lid, 0., out=lid)
        np.maximum(wide, 0., out=wide)
        np.maximum(squint, 0., out=squint)




def solve_mmd_to_arkit(
    mmd_curves: Mapping[str, np.ndarray],
    fps: float,
    profile: MappingProfile | None = None,
    config: SolverConfig | None = None,
    gaze_xy: tuple[np.ndarray, np.ndarray] | None = None,
    gaze_angles_deg: tuple[np.ndarray, np.ndarray] | None = None,
    write_eye_look_curves: bool = True,
    vocal_score: np.ndarray | None = None,
    framing: np.ndarray | None = None,
    direction: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Convert sampled MMD morph curves (+ optional physical eye-bone angles) to ARKit 52 curves."""
    prof = profile if profile is not None else load_default_profile()
    cfg = config if config is not None else SolverConfig()
    fps = max(float(fps), 1.0)
    dt = 1.0 / fps
    timing = float(np.clip(cfg.performance_strength, 0.0, 1.0))

    if not mmd_curves and gaze_xy is None and gaze_angles_deg is None:
        return {name: np.zeros(0, dtype=np.float64) for name in ARKIT_52}

    if mmd_curves:
        n_frames = len(next(iter(mmd_curves.values())))
    elif gaze_angles_deg is not None:
        n_frames = len(gaze_angles_deg[0])
    else:
        n_frames = len(gaze_xy[0])  # type: ignore[index]
    if n_frames == 0:
        return {name: np.zeros(0, dtype=np.float64) for name in ARKIT_52}

    if direction is not None and (direction.shape != (8, n_frames) or not np.isfinite(direction).all()):
        raise ValueError("Expected eight finite direction tracks")
    rig_travel = prof.eye_calibration_info.get('expression_travel', {})
    attention_mix = 0.
    canonical_mmd: dict[str, np.ndarray] = {}
    for raw_name, curve in mmd_curves.items():
        arr = np.asarray(curve, dtype=np.float64)
        cname = resolve_mmd_key_name(raw_name)
        if cname in canonical_mmd:
            canonical_mmd[cname] = np.maximum(canonical_mmd[cname], arr)
        else:
            canonical_mmd[cname] = arr.copy()

    def _mmd(name: str) -> np.ndarray:
        return canonical_mmd.get(name, np.zeros(n_frames, dtype=np.float64))

    rng = np.random.default_rng(int(cfg.random_seed))

    # ------------------------------------------------------------------
    # Stage 1: Duration-Aware Co-Articulated Base Mapping (Anti-Chatter Core!)
    # ------------------------------------------------------------------
    eff_map = prof.build_effective_map(
        geometry_blend=cfg.geometry_blend,
        include_mouth=cfg.include_mouth,
        include_eyes=cfg.include_eyes,
        include_brows=cfg.include_brows,
    )

    capture = timing * float(np.clip(cfg.capture_strength, 0.0, 1.0))
    natural = cfg.natural_brow_gaze and capture > 0.0
    if capture and cfg.include_mouth:
        eff_map = vowel_targets(eff_map, capture)
    coart = float(np.clip(cfg.coarticulation_strength, 0.0, 1.0))
    vowel_keys = ("あ", "い", "う", "え", "お", "ワ")
    raw_mouth_open = np.zeros(n_frames, dtype=np.float64)
    for vk in vowel_keys:
        raw_mouth_open = np.maximum(raw_mouth_open, _mmd(vk))

    # Compute phrase continuity & true silence breaks BEFORE mapping
    in_phrase, phrase_starts, phrase_ends = _detect_true_phrase_breaks(raw_mouth_open, fps, min_silence_sec=0.16)

    # Pre-compute per-vowel "sustainedness" (0..1):
    # Rapid 3-frame passing vowels -> low sustainedness (~0.35) -> gentle lip undershoot!
    # Sustained melodic vowels (>8 frames) -> high sustainedness (~0.95) -> lush full ARKit shape!
    lip_shape_set = set(_LIP_SHAPE_KEYS)
    mood_corner_set = set(_MOOD_CORNER_KEYS)
    arkit = np.zeros((n_frames, len(ARKIT_52)), dtype=np.float64)

    for mmd_name, curve in canonical_mmd.items():
        if mmd_name not in eff_map:
            continue
        is_vowel = mmd_name in vowel_keys
        if is_vowel and coart > 0.0:
            held_env = _smooth_gaussian_1d(curve, sigma_frames=max(1.2, fps * 0.070))
            # Keep quick syllables clearly readable (0.72 floor) while letting sustained vowels bloom (1.14)
            lip_duration_gain = (1.0 - coart) * 1.0 + coart * (0.72 + 0.42 * np.clip(held_env * 1.85, 0.0, 1.0))
            lip_curve = _smooth_gaussian_1d(curve, sigma_frames=max(0.45, fps * 0.018 * coart)) * lip_duration_gain
            jaw_curve = _smooth_gaussian_1d(curve, sigma_frames=max(0.35, fps * 0.011 * coart))
            mood_curve = _smooth_gaussian_1d(curve, sigma_frames=max(1.8, fps * 0.12 * coart))
        else:
            lip_curve = curve
            jaw_curve = curve
            mood_curve = curve

        for ak_name, w in eff_map[mmd_name].items():
            if ak_name in lip_shape_set:
                src_c = lip_curve
            elif ak_name in mood_corner_set:
                src_c = mood_curve
            else:
                src_c = jaw_curve
            arkit[:, _idx(ak_name)] += src_c * w

    # Soft ceiling
    over = np.maximum(0.0, arkit - 0.94)
    arkit = np.where(arkit > 0.94, 0.94 + 0.16 * np.tanh(over / 0.25), arkit)

    authored_brow_energy = (
        arkit[:, _idx("browInnerUp")]
        + 0.5 * (arkit[:, _idx("browDownLeft")] + arkit[:, _idx("browDownRight")])
        + 0.5 * (arkit[:, _idx("browOuterUpLeft")] + arkit[:, _idx("browOuterUpRight")])
    )

    # ------------------------------------------------------------------
    # Stage 2: Multi-Timescale Biomechanical Filtering (Separate Muscle Speeds!)
    # ------------------------------------------------------------------
    dyn = float(np.clip(cfg.dynamics_strength, 0.0, 1.0))
    if dyn > 0.0:
        if cfg.include_mouth:
            # 2a. Jaw: responsive zero-phase biomechanical inertia + light legato vocal support
            jaw_i = _idx("jawOpen")
            jaw_raw = arkit[:, jaw_i].copy()
            jaw_sigma = max(0.38, (fps / max(cfg.jaw_freq, 1.0)) * 0.16 * dyn)
            jaw_sm = _smooth_gaussian_1d(jaw_raw, sigma_frames=jaw_sigma)

            # Light Legato Vocal Floor: avoids robotic dead-zero slams mid-phrase while preserving
            # crisp open/close vertical articulation on every sung beat!
            mc = float(np.clip(cfg.mouth_contrast, 0.0, 1.0))
            phrase_energy_slow = _smooth_gaussian_1d(jaw_sm, sigma_frames=max(2.0, fps * 0.16))
            legato_floor = np.clip(phrase_energy_slow * 0.22, 0.0, 0.11) * in_phrase * mc
            jaw_legato = np.maximum(jaw_sm, legato_floor)

            # Crisp vowel punch + lush sustained-note bloom
            held_jaw = _smooth_gaussian_1d(np.clip(jaw_sm - 0.22, 0.0, 1.0), sigma_frames=max(1.8, fps * 0.10))
            jaw_legato = jaw_legato * (1.0 + 0.18 * mc) + held_jaw * 0.24 * mc

            # Responsive physiological speed cap (crisp 166-BPM sync without 1-frame snap glitches)
            max_up = 9.2 / max(dyn, 0.25)
            max_dn = 7.8 / max(dyn, 0.25)
            arkit[:, jaw_i] = _slew_limit_2d(jaw_legato[:, None], dt, max_up_per_sec=max_up, max_down_per_sec=max_dn)[:, 0]

            # 2b. Lip articulation muscles (funnel/pucker/stretch/upperUp/lowerDown):
            # Snappy vowel clarity with smooth muscle velocity cap (ZERO 鬼畜 28/s spikes!)
            lip_ids = [_idx(k) for k in _LIP_SHAPE_KEYS]
            lip_raw = arkit[:, lip_ids].copy()
            lip_sigma = max(0.35, (fps / max(cfg.lip_freq, 1.0)) * 0.22 * dyn)
            lip_sm = _smooth_gaussian_2d(lip_raw, sigma_frames=lip_sigma)
            arkit[:, lip_ids] = _slew_limit_2d(
                lip_sm, dt, max_up_per_sec=7.4 / max(dyn, 0.25), max_down_per_sec=6.2 / max(dyn, 0.25)
            )

            # 2c. Smile / Cheek / Mood corners: slow emotional timescale (~0.25-0.45s, zero dry-wet spike leak!)
            mood_ids = [_idx(k) for k in _MOOD_CORNER_KEYS]
            mood_raw = arkit[:, mood_ids].copy()
            mood_sigma = max(1.0, (fps / max(cfg.corner_freq, 0.5)) * 0.32 * dyn)
            mood_sm = _smooth_gaussian_2d(mood_raw, sigma_frames=mood_sigma)
            arkit[:, mood_ids] = _asymmetric_ar_filter(
                mood_sm, dt, tau_attack=0.10 * dyn, tau_release=0.30 * dyn
            )

        if cfg.include_brows:
            # 2d. Authored MMD brow keys: calm human brow timescale
            brow_ids = [_idx(k) for k in _BROW_KEYS]
            brow_raw = arkit[:, brow_ids].copy()
            brow_sigma = max(1.0, (fps / max(cfg.brow_freq, 0.5)) * 0.26 * dyn)
            arkit[:, brow_ids] = _smooth_gaussian_2d(brow_raw, sigma_frames=brow_sigma)

    # ------------------------------------------------------------------
    # Stage 3: Lip anticipation, short contacts and phrase-boundary seals
    # ------------------------------------------------------------------
    if timing and cfg.include_mouth and dyn:
        _articulate_lips(arkit, raw_mouth_open, fps, timing * dyn, np.clip(cfg.bilabial_strength, 0.0, 1.0))
    if cfg.include_mouth and cfg.bilabial_strength > 0.0:
        bs = float(np.clip(cfg.bilabial_strength, 0.0, 1.0))
        # Fires ONLY on real phrase onset/offset (0.3-1.0 times/sec), NEVER mid-phrase!
        seal_pulse = np.clip(phrase_starts * 0.90 + phrase_ends * 0.75, 0.0, 1.0) * bs
        arkit[:, _idx("mouthPressLeft")] += seal_pulse * 0.48
        arkit[:, _idx("mouthPressRight")] += seal_pulse * 0.48
        arkit[:, _idx("mouthRollLower")] += seal_pulse * 0.26
        arkit[:, _idx("mouthRollUpper")] += seal_pulse * 0.12
        arkit[:, _idx("mouthClose")] += seal_pulse * 0.45 * np.clip(arkit[:, _idx("jawOpen")] * 2.5, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Stage 4: Slow Macro Emotion & Phrase-Level Brow/Eye Acting (0.25 - 0.6 Hz!)
    # ------------------------------------------------------------------
    # Macro phrase envelope: genuinely slow (tau_attack = 0.28s, tau_release = 0.70s!)
    # Tracks entire sung lines & held high-note climaxes — completely immune to syllable chatter!
    macro_phrase_env = _asymmetric_ar_filter(
        in_phrase[:, None], dt, tau_attack=0.26, tau_release=0.65
    )[:, 0]
    macro_phrase_env = _smooth_gaussian_1d(macro_phrase_env, sigma_frames=max(2.0, fps * 0.18))

    # Sustained melodic climax detector: ONLY triggers when mouth is open widely for > 0.35s!
    sustained_open = _smooth_gaussian_1d(
        np.clip(arkit[:, _idx("jawOpen")] - 0.28, 0.0, 1.0),
        sigma_frames=max(4.0, fps * 0.28),
    )
    climax_env = np.clip(sustained_open * 2.4, 0.0, 1.0)

    joy_sig = np.clip(
        _mmd("笑い") * 0.95
        + _mmd("にこり") * 0.80
        + _mmd("にっこり") * 0.85
        + _mmd("にやり") * 0.55
        + _mmd("にやり２") * 0.70
        + _mmd("口角上げ") * 0.50
        + _mmd("ワ") * 0.45,
        0.0,
        1.0,
    )
    anger_sig = np.clip(_mmd("怒り") * 0.95 + _mmd("ｷﾘｯ") * 0.50 + _mmd("真面目") * 0.35, 0.0, 1.0)
    sad_sig = np.clip(_mmd("困る") * 0.85 + _mmd("口角下げ") * 0.55 + _mmd("はぅ") * 0.45, 0.0, 1.0)
    surprise_sig = np.clip(_mmd("びっくり") * 0.95, 0.0, 1.0)

    # Smooth macro emotion envelopes (lingering warm mood across whole phrases)
    joy_env = _smooth_gaussian_1d(_asymmetric_ar_filter(joy_sig[:, None], dt, 0.08, 0.45)[:, 0], max(1.5, fps * 0.08))
    anger_env = _smooth_gaussian_1d(_asymmetric_ar_filter(anger_sig[:, None], dt, 0.08, 0.35)[:, 0], max(1.5, fps * 0.08))
    sad_env = _smooth_gaussian_1d(_asymmetric_ar_filter(sad_sig[:, None], dt, 0.10, 0.40)[:, 0], max(1.5, fps * 0.08))

    ec = float(np.clip(cfg.emotion_coupling_strength, 0.0, 1.0))
    if ec > 0.0:
        if cfg.include_mouth:
            # Continuous, graceful smile posture carried smoothly across the phrase (NO syllable bounce!)
            smile_arc = (
                joy_env * 0.36
                + macro_phrase_env * (0.14 + 0.12 * climax_env) * (1.0 - anger_env) * (1.0 - sad_env)
            ) * ec
            arkit[:, _idx("mouthSmileLeft")] += smile_arc
            arkit[:, _idx("mouthSmileRight")] += smile_arc
            arkit[:, _idx("mouthDimpleLeft")] += smile_arc * 0.42
            arkit[:, _idx("mouthDimpleRight")] += smile_arc * 0.42
            arkit[:, _idx("cheekSquintLeft")] += (joy_env * 0.34 + macro_phrase_env * 0.14 + climax_env * 0.12) * ec
            arkit[:, _idx("cheekSquintRight")] += (joy_env * 0.34 + macro_phrase_env * 0.14 + climax_env * 0.12) * ec
            arkit[:, _idx("mouthFrownLeft")] *= 1.0 - 0.75 * joy_env * ec
            arkit[:, _idx("mouthFrownRight")] *= 1.0 - 0.75 * joy_env * ec

            arkit[:, _idx("noseSneerLeft")] += anger_env * 0.16 * ec
            arkit[:, _idx("noseSneerRight")] += anger_env * 0.16 * ec
            arkit[:, _idx("mouthUpperUpLeft")] += anger_env * 0.14 * ec
            arkit[:, _idx("mouthUpperUpRight")] += anger_env * 0.14 * ec

            arkit[:, _idx("jawOpen")] *= 1.0 - 0.16 * sad_env * ec
            arkit[:, _idx("mouthFrownLeft")] += sad_env * 0.18 * ec
            arkit[:, _idx("mouthFrownRight")] += sad_env * 0.18 * ec

        if cfg.include_eyes:
            # Calm smile-eye warmth (follows slow joy + smile posture, capped cleanly vs blink later)
            warm_smile = np.clip(joy_env * 0.55 + macro_phrase_env * 0.14, 0.0, 1.0) * ec
            arkit[:, _idx("eyeSquintLeft")] += warm_smile * 0.32
            arkit[:, _idx("eyeSquintRight")] += warm_smile * 0.32

    # ------------------------------------------------------------------
    # Stage 5: Confident Eye Performance, Exact 1:1 Bone Gaze & Saccade-Blink Micro-Acting
    # ------------------------------------------------------------------
    vis_yaw = np.zeros(n_frames, dtype=np.float64)
    vis_pitch = np.zeros(n_frames, dtype=np.float64)
    yaw_deg = np.zeros(n_frames, dtype=np.float64)
    pitch_up_deg = np.zeros(n_frames, dtype=np.float64)
    blink_l_idx = _idx("eyeBlinkLeft")
    blink_r_idx = _idx("eyeBlinkRight")
    squint_l_idx = _idx("eyeSquintLeft")
    squint_r_idx = _idx("eyeSquintRight")
    wide_l_idx = _idx("eyeWideLeft")
    wide_r_idx = _idx("eyeWideRight")
    me = float(np.clip(cfg.micro_expression_strength, 0.0, 1.0))

    attention_velocity = np.zeros(n_frames)
    link = 0.0
    gaze_response = 0.
    focus_power = 0.0
    vertical_targets = {}
    has_source_gaze = False
    source_lids = np.zeros(n_frames)
    if cfg.include_eyes:
        ed = float(np.clip(cfg.eye_dynamics_strength, 0.0, 1.0))

        pre_wide = arkit[:, [wide_l_idx, wide_r_idx]].copy()
        if ed > 0.0:
            raw_blinks = arkit[:, [blink_l_idx, blink_r_idx]].copy()
            # Give half-open resting lids more range; keep a full blink intact.
            if timing:
                # A strong authored smile should seal the lashes even when its
                # semantic blink weight alone stops short of closure.
                smile_close = np.clip((_mmd("笑い")[:, None] - 0.60) / 0.30, 0.0, 1.0)
                raw_blinks += timing * smile_close * np.clip(1.0 - raw_blinks, 0.0, 0.25)
                rest = np.clip(1.0 - joy_sig[:, None] * 2.0, 0.0, 1.0)
                raw_blinks -= timing * rest * 0.57 * raw_blinks * (1.0 - raw_blinks) ** 2
            shaped_blinks = _asymmetric_ar_filter(
                raw_blinks,
                dt,
                tau_attack=cfg.eye_blink_close_tau,
                tau_release=cfg.eye_blink_open_tau,
            )
            arkit[:, [blink_l_idx, blink_r_idx]] = (1.0 - ed) * raw_blinks + ed * shaped_blinks

            if capture:
                arkit[:, [blink_l_idx, blink_r_idx]] = shape_lids(
                    arkit[:, [blink_l_idx, blink_r_idx]], _mmd("まばたき"), joy_sig, fps, capture * ed,
                )
            squint_raw = arkit[:, [squint_l_idx, squint_r_idx]]
            if timing:
                squint_raw *= 1.0 - 0.20 * timing * ed * smile_close
            squint_shaped = _asymmetric_ar_filter(squint_raw, dt, tau_attack=0.06, tau_release=0.18)
            arkit[:, [squint_l_idx, squint_r_idx]] = (1.0 - ed) * squint_raw + ed * squint_shaped

        # Keep procedural saccades and blinks out of the brow control signal.
        source_lids = np.minimum(arkit[:, blink_l_idx], arkit[:, blink_r_idx])
        # 5b. Eye Gaze: Exact 1:1 Calibrated Bone Displacement + Rock-Steady Fixations
        has_angle_gaze = gaze_angles_deg is not None and (
            float(np.max(np.abs(gaze_angles_deg[0]))) > 1e-3 or float(np.max(np.abs(gaze_angles_deg[1]))) > 1e-3
        )
        has_norm_gaze = (not has_angle_gaze) and gaze_xy is not None and (
            float(np.max(np.abs(gaze_xy[0]))) > 1e-4 or float(np.max(np.abs(gaze_xy[1]))) > 1e-4
        )

        fb_deg = max(float(cfg.gaze_fallback_max_yaw_deg), 1.0)
        if has_angle_gaze:
            gaze_sig = max(0.5, fps * 0.020)
            yaw_deg = _smooth_gaussian_1d(np.asarray(gaze_angles_deg[0], dtype=np.float64), gaze_sig)  # type: ignore[index]
            pitch_up_deg = _smooth_gaussian_1d(np.asarray(gaze_angles_deg[1], dtype=np.float64), gaze_sig)  # type: ignore[index]
        elif has_norm_gaze:
            gaze_sig = max(0.5, fps * 0.020)
            yaw_deg = _smooth_gaussian_1d(np.asarray(gaze_xy[0], dtype=np.float64) * fb_deg, gaze_sig)  # type: ignore[index]
            pitch_up_deg = _smooth_gaussian_1d(np.asarray(gaze_xy[1], dtype=np.float64) * (fb_deg * 0.80), gaze_sig)  # type: ignore[index]
        elif cfg.eye_saccade_strength > 0.0 and n_frames > 4:
            sc = float(np.clip(cfg.eye_saccade_strength, 0.0, 1.0))
            t_idx = 0
            cur_y, cur_p = 0.0, 0.0
            while t_idx < n_frames:
                hold = max(12, int(rng.uniform(1.2, 2.6) * fps))
                end_idx = min(n_frames, t_idx + hold)
                yaw_deg[t_idx:end_idx] = cur_y
                pitch_up_deg[t_idx:end_idx] = cur_p
                if rng.random() < 0.70:
                    cur_y = float(rng.uniform(-7.5, 7.5)) * sc
                    cur_p = float(rng.uniform(-3.5, 4.8)) * sc
                else:
                    cur_y, cur_p = 0.0, 0.0
                t_idx = end_idx
            sacc_sigma = max(0.6, fps * 0.028)
            yaw_deg = _smooth_gaussian_1d(yaw_deg, sacc_sigma)
            pitch_up_deg = _smooth_gaussian_1d(pitch_up_deg, sacc_sigma)

        # 5b-micro: Saccade-Triggered Natural Blink (real humans blink softly on big >=5 deg gaze shifts!)
        gaze_vel = np.hypot(np.gradient(yaw_deg, dt), np.gradient(pitch_up_deg, dt)) if n_frames > 2 else np.zeros(n_frames)
        if has_angle_gaze or has_norm_gaze:
            attention_velocity = gaze_vel
            has_source_gaze = True
        lt = float(np.clip(cfg.eye_lid_gaze_tracking, 0.0, 1.0))
        if natural and (has_angle_gaze or has_norm_gaze) and lt and cfg.eye_gaze_strength > 0 and n_frames > 4:
            link = float(np.clip(cfg.gaze_lid_link, 0, 1)) * min(1., capture * ed * 1.5)
        relax = float(np.clip(cfg.fixation_relax, 0., 1.)) * link
        gaze_response = relax * float(np.clip(cfg.gaze_response, 0., 1.))
        continuity = relax if cfg.stable_blink else 0.
        if link:
            before_saccade = arkit[:, [blink_l_idx, blink_r_idx]].copy()
        if me > 0.0 and n_frames > 6:
            min_gap_f = max(18, int(round(1.15 * fps)))
            guard_win = max(5, int(round(0.28 * fps)))
            existing_bl = np.maximum(arkit[:, blink_l_idx], arkit[:, blink_r_idx])
            sacc_blink = np.zeros(n_frames, dtype=np.float64)
            last_sb = -min_gap_f
            close_f = max(2, int(round(0.055 * fps)))
            open_f = max(3, int(round(0.115 * fps)))
            for i in range(2, n_frames - 2):
                if i - last_sb < min_gap_f:
                    continue
                if gaze_vel[i] >= 36.0 and gaze_vel[i] >= gaze_vel[i - 1] and gaze_vel[i] >= gaze_vel[i + 1]:
                    w0 = max(0, i - guard_win)
                    w1 = min(n_frames, i + guard_win + 1)
                    if float(existing_bl[w0:w1].max()) < 0.58:
                        peak = min(0.92, (0.68 + 0.24 * min(gaze_vel[i] / 95.0, 1.0)) * (0.45 + 0.55 * me))
                        # Avoid a nearly identical blink on every moderate glance.
                        peak *= 1.0 - timing * 0.78 * np.clip((90.0 - gaze_vel[i]) / 45.0, 0.0, 1.0)
                        for k in range(-close_f, open_f + 1):
                            idx_k = i + k
                            if 0 <= idx_k < n_frames:
                                if k <= 0:
                                    u = 1.0 + k / float(close_f)
                                    val = peak * (0.5 - 0.5 * np.cos(np.pi * u))
                                else:
                                    u = 1.0 - k / float(open_f)
                                    val = peak * (0.5 - 0.5 * np.cos(np.pi * u))
                                if val > sacc_blink[idx_k]:
                                    sacc_blink[idx_k] = val
                        last_sb = i
            arkit[:, blink_l_idx] = np.maximum(arkit[:, blink_l_idx], sacc_blink)
            arkit[:, blink_r_idx] = np.maximum(arkit[:, blink_r_idx], sacc_blink)

        if link:
            blink_extra = arkit[:, [blink_l_idx, blink_r_idx]] - before_saccade
            # Preserve a protective blink on a large, abrupt redirection.
            half = .085 * fps
            travel = np.hypot(*(_shift_fractional(x, -half) - _shift_fractional(x, half)
                                for x in (yaw_deg, pitch_up_deg)))
            # A one-sample travel peak can turn a small automatic lid dip into
            # a twitch. Stabilize only moderate turns. Preserve large reflexes.
            if continuity:
                softer = _smooth_gaussian_1d(travel, fps * .027)
                weight = continuity * np.clip((10. - travel) / 1.5, 0., 1.)
                travel -= weight * np.maximum(0., travel - softer)
            blink_extra *= np.clip((10.0 - travel[:, None]) / 3.0, 0, 1)
        # Gentle post-blink freshness rebound (after real full blinks!)
        if ed > 0.0:
            blink_avg = 0.5 * (arkit[:, blink_l_idx] + arkit[:, blink_r_idx])
            d_blink = np.gradient(blink_avg, dt) if n_frames > 1 else np.zeros(n_frames)
            reopen_pulse = np.clip(-d_blink / 10.0, 0.0, 1.0) * np.clip(1.0 - blink_avg / 0.50, 0.0, 1.0)
            reopen_pulse = _smooth_gaussian_1d(reopen_pulse, max(1.5, fps * 0.07))
            rebound = reopen_pulse * float(cfg.eye_blink_rebound) * 1.4 * ed * (1.0 - joy_env * 0.6)
            arkit[:, wide_l_idx] += rebound
            arkit[:, wide_r_idx] += rebound

        open_mask = np.clip(1.0 - np.maximum(arkit[:, blink_l_idx], arkit[:, blink_r_idx]) * 1.40, 0.0, 1.0)
        vis_yaw = yaw_deg * open_mask
        vis_pitch = pitch_up_deg * open_mask

        # Calm Phrase-Level Eye Brightness (strictly gated by open eyes!)
        vc = float(np.clip(cfg.eye_vocal_coupling, 0.0, 1.0))
        if vc > 0.0:
            calm_sparkle = _smooth_gaussian_1d(
                np.clip(climax_env * 0.34 + macro_phrase_env * 0.10, 0.0, 0.45),
                sigma_frames=max(3.0, fps * 0.25),
            ) * vc * open_mask * (1.0 - anger_env * 0.7) * (1.0 - joy_env * 0.4)
            arkit[:, wide_l_idx] += calm_sparkle
            arkit[:, wide_r_idx] += calm_sparkle

        dpu_map = prof.eye_bone_deg_per_unit if (cfg.use_eye_bone_calibration and prof.eye_bone_deg_per_unit) else None
        eye_look_weights = angles_to_arkit_eye_look(
            yaw_left_deg=vis_yaw,
            pitch_up_deg=vis_pitch,
            deg_per_unit_map=dpu_map,
            fallback_max_yaw_deg=fb_deg,
            gain=float(np.clip(cfg.eye_gaze_strength, 0.0, 1.8)),
        )

        if timing:
            # A wink must not recenter the opposite eye. Attenuate each iris
            # only near full closure, separately from eyelid/brow visibility.
            target = angles_to_arkit_eye_look(
                yaw_deg, pitch_up_deg, dpu_map, fallback_max_yaw_deg=fb_deg,
                gain=float(np.clip(cfg.eye_gaze_strength, 0.0, 1.8)),
            )
            for side, index in (("Left", blink_l_idx), ("Right", blink_r_idx)):
                closed = np.clip((arkit[:, index] - 0.62) / 0.32, 0.0, 1.0)
                visible = 1.0 - closed * closed * (3.0 - 2.0 * closed)
                for key in target:
                    if key.endswith(side):
                        eye_look_weights[key] += timing * (visible * target[key] - eye_look_weights[key])
        if link:
            # When eye bones stay active, follow their original time base.
            actual = (yaw_deg, pitch_up_deg)
            if cfg.include_mouth:
                focus_power = relax * min(1., 1.25 * me) * float(np.clip(cfg.held_focus, 0., 1.))
            focus_angles = actual
            if write_eye_look_curves:
                actual = _gaze_clock(*actual, fps, .73 * link)
                actual = _steady_fixation(*actual, fps, relax)
                focus_angles = actual
                actual = _return_glance(*actual, before_saccade.max(axis=1), arkit[:, _idx("jawOpen")],
                                        fps, link * min(.96, 1.2 * me), relax)
            if focus_power:
                adjusted, focus_lids = _focus_holds(focus_angles, before_saccade, arkit[:, _idx("jawOpen")],
                                                    fps, focus_power)
                # Replace the previous return glance instead of stacking two events.
                adjusted = tuple(new + (1. - focus_power) * (prev - src)
                                 for new, prev, src in zip(adjusted, actual, focus_angles))
            attention_mix = link * float(np.clip(cfg.active_attention, 0., 1.))
            directed = adjusted if focus_power and write_eye_look_curves else actual
            if attention_mix and write_eye_look_curves:
                directed = direct_angles(directed, before_saccade, fps, attention_mix, rig_travel,
                                         direction, _smooth_gaussian_1d)
            # Keep the v0.10 lid baseline independent of the small iris
            # correction. Otherwise its speed can trigger another wide pulse.
            linked_target = angles_to_arkit_eye_look(
                *actual, dpu_map, fallback_max_yaw_deg=fb_deg,
                gain=float(np.clip(cfg.eye_gaze_strength, 0.0, 1.8)), paired_limits=True,
            )
        if write_eye_look_curves:
            output_look = eye_look_weights
            if natural:
                # The gaze target persists behind a blink. Retire horizontal
                # travel only during a sustained closure. Vertical keys also
                # move lids on some rigs, so continue to guard those per eye.
                if link and not focus_power and not gaze_response and not attention_mix:
                    output_look = {k: v.copy() for k, v in linked_target.items()}
                else:
                    angles = directed if link else (yaw_deg, pitch_up_deg)
                    output_look = angles_to_arkit_eye_look(
                        *angles, dpu_map, fallback_max_yaw_deg=fb_deg,
                        gain=float(np.clip(cfg.eye_gaze_strength, 0., 1.8)), paired_limits=True,
                        soft_limit=gaze_response,
                    )
                for side, index in (("Left", blink_l_idx), ("Right", blink_r_idx)):
                    lid = arkit[:, index]
                    if link:
                        lid = lid - .88 * link * blink_extra[:, int(side == "Right")]
                    held = _smooth_gaussian_1d(_held_closure(lid, fps), fps * 0.05)
                    for key in output_look:
                        if key.endswith(side):
                            closing = lid if key.startswith(("eyeLookUp", "eyeLookDown")) else held
                            t = np.clip((closing - 0.64) / 0.30, 0.0, 1.0)
                            visibility = 1.0 - t * t * (3.0 - 2.0 * t)
                            if continuity and key.startswith(("eyeLookUp", "eyeLookDown")):
                                vertical_targets[key] = (output_look[key].copy(), visibility)
                            output_look[key] *= visibility
            for ak_key, arr in output_look.items():
                arkit[:, _idx(ak_key)] += arr

        # Smooth eyelid vertical gaze tracking (gentle 0.16 downward blink drop)
        if lt > 0.0:
            up_smooth = _smooth_gaussian_1d(
                0.5 * (eye_look_weights["eyeLookUpLeft"] + eye_look_weights["eyeLookUpRight"]),
                sigma_frames=max(1.5, fps * 0.08),
            ) * lt
            dn_smooth = _smooth_gaussian_1d(
                0.5 * (eye_look_weights["eyeLookDownLeft"] + eye_look_weights["eyeLookDownRight"]),
                sigma_frames=max(1.5, fps * 0.08),
            ) * lt

            arkit[:, wide_l_idx] += up_smooth * 0.34 * open_mask
            arkit[:, wide_r_idx] += up_smooth * 0.34 * open_mask
            arkit[:, blink_l_idx] += dn_smooth * 0.16 * open_mask
            arkit[:, blink_r_idx] += dn_smooth * 0.16 * open_mask

        # 5b-micro: Focus Lower-Lid Micro-Squint (real-human alive focal tension during steady gaze / hooded eyes!)
        if me > 0.0:
            raw_cl_tmp = np.maximum(arkit[:, blink_l_idx], arkit[:, blink_r_idx])
            slow_cl_tmp = _smooth_gaussian_1d(raw_cl_tmp, sigma_frames=max(3.0, fps * 0.14))
            gaze_steady = _smooth_gaussian_1d(np.clip(1.0 - gaze_vel / 28.0, 0.0, 1.0), sigma_frames=max(2.5, fps * 0.12))
            hooded_focus = np.clip((slow_cl_tmp - 0.18) / 0.35, 0.0, 1.0) * np.clip((0.78 - slow_cl_tmp) / 0.25, 0.0, 1.0)
            focus_sq = (0.14 * (1.0 - 0.75 * timing) * gaze_steady * macro_phrase_env + 0.22 * hooded_focus) * me * (1.0 - joy_env * 0.4)
            focus_sq = _smooth_gaussian_1d(focus_sq, sigma_frames=max(2.5, fps * 0.14))
            arkit[:, squint_l_idx] += focus_sq
            arkit[:, squint_r_idx] += focus_sq

    # ------------------------------------------------------------------
    # Stage 5d: Brow acting with separate short-blink and sustained-closure response.
    # ------------------------------------------------------------------
    raw_closure = np.maximum(arkit[:, blink_l_idx], arkit[:, blink_r_idx])
    slow_closure = _smooth_gaussian_1d(raw_closure, sigma_frames=max(3.5, fps * 0.15))
    guard_closure = _smooth_gaussian_1d(raw_closure, sigma_frames=max(2.0, fps * 0.075))
    eff_closure = np.maximum(slow_closure, guard_closure)
    # Strict anatomical gate: 1.0 when open (<=0.26), 0.0 whenever eyes are half-closed/closing (>=0.50)!
    eye_open_gate = np.clip((0.50 - eff_closure) / 0.24, 0.0, 1.0)

    # Keep a short blink from cancelling an ongoing brow gesture. Sustained
    # eye closure still relaxes the brow, and the eyelids keep their own gate.
    brow_gate = eye_open_gate
    if capture and not natural:
        held = _smooth_gaussian_1d(raw_closure, fps * 0.135)
        brow_gate = (1.0 - capture) * eye_open_gate + capture * np.clip((0.58 - held) / 0.28, 0.0, 1.0)
    pb = float(np.clip(cfg.prosody_brow_strength, 0.0, 1.0))
    gestures = None
    expression = min(1., 1.7 * capture * ec) * float(np.clip(cfg.phrase_expression, 0., 1.))
    if (expression and natural and has_source_gaze and cfg.eye_gaze_strength > 0.
            and cfg.include_mouth and n_frames >= max(5, round(.65 * fps))):
        # A deliberate serious pose can have a small anger weight but still
        # veto the extra smile. Ease in and out around the authored pose.
        reserved = np.maximum.reduce([_mmd(k) for k in ("真面目", "口角下げ", "ｷﾘｯ", "怒り", "困る")])
        conflict = np.maximum(np.clip(anger_env + sad_env, 0., 1.),
                              np.clip(_smooth_gaussian_1d(reserved, .09 * fps), 0., 1.))
        gestures = _phrase_gestures(arkit[:, _idx("jawOpen")], spread_cue(canonical_mmd, n_frames),
                                    joy_sig, source_lids, attention_velocity, conflict, fps)
    if natural and pb > 0.0 and cfg.include_brows:
        _natural_brows(
            arkit, fps, cfg, authored_brow_energy,
            pitch_up_deg if has_source_gaze else np.zeros(n_frames),
            yaw_deg if has_source_gaze else np.zeros(n_frames),
            source_lids, macro_phrase_env, joy_env, anger_env, sad_env,
            gestures[1] if gestures is not None else None, expression,
        )
        # Keep the legacy random stream for unaffected mouth and cheek channels.
        if n_frames > 2:
            rng.random(3)
    elif not natural and pb > 0.0 and cfg.include_brows:
        free_brow_gate = np.clip(1.0 - _smooth_gaussian_1d(authored_brow_energy, max(2.0, fps * 0.15)) * 0.85, 0.25, 1.0)

        # 1) Upward gaze lift (looking UP genuinely lifts brows via frontalis!)
        gaze_up_cue = _smooth_gaussian_1d(np.clip(vis_pitch / 5.5, 0.0, 1.0), sigma_frames=max(3.0, fps * 0.14))

        # 2) Relative eyelid brightness widening (only triggers when eyes actively open wider than baseline!)
        closure_base = float(np.median(slow_closure)) if n_frames > 10 else 0.0
        has_aperture_acting = (float(np.percentile(slow_closure, 90) - np.percentile(slow_closure, 10)) > 0.12) if n_frames > 10 else False
        if has_aperture_acting and closure_base > 0.12:
            wide_open_cue = np.clip((closure_base - slow_closure) / max(closure_base * 0.65, 0.12), 0.0, 1.0)
        else:
            wide_open_cue = np.zeros(n_frames, dtype=np.float64)

        # 3) Open-eyed sustained vocal emphasis (strictly tied to singing energy, never random!)
        bar_energy = _smooth_gaussian_1d(arkit[:, _idx("jawOpen")], sigma_frames=max(4.0, fps * 0.18))
        vocal_lift_cue = np.clip((bar_energy - 0.14) / 0.36, 0.0, 1.0) * macro_phrase_env

        anat_lift_raw = np.clip(
            gaze_up_cue * 0.72 + wide_open_cue * 0.65 + vocal_lift_cue * 0.50,
            0.0,
            1.0,
        )
        # An authored pose can override the automatic closure response below.
        anat_lift = _smooth_gaussian_1d(anat_lift_raw, sigma_frames=max(2.5, fps * 0.12)) * brow_gate

        # 4) Cohesive lid-follow brow dip: when eyelids steadily lower/hood or close, orbicularis oculi lowers brows!
        lid_drop_cue = np.clip((slow_closure - 0.30) / 0.36, 0.0, 1.0)
        gaze_dn_cue = _smooth_gaussian_1d(np.clip(-vis_pitch / 5.5, 0.0, 1.0), sigma_frames=max(3.0, fps * 0.14))
        # Soften browDown during warm smiling closed eyes (笑い) so it relaxes softly rather than looking angry
        smile_soften = 1.0 - 0.38 * joy_env
        anat_dip = np.clip(lid_drop_cue * 0.90 * smile_soften + gaze_dn_cue * 0.52, 0.0, 1.0)
        anat_dip = _smooth_gaussian_1d(anat_dip, sigma_frames=max(2.5, fps * 0.13))

        if capture:
            # Give gaze priority over the lid for the outer brow.
            attention = np.clip(0.78 * gaze_up_cue + 0.46 * wide_open_cue + 0.18 * vocal_lift_cue, 0.0, 1.0)
            anat_lift += capture * (_smooth_gaussian_1d(attention, fps * 0.10) * brow_gate - anat_lift)
        lift_w = anat_lift * pb * free_brow_gate * (1.0 - anger_env * 0.85)
        # Reduce brow compression around isolated blinks, preserve long dips.
        dip_w = anat_dip * pb * free_brow_gate
        if capture:
            dip_w *= 1.0 - 0.72 * capture * np.clip((0.68 - held) / 0.34, 0.0, 1.0)

        # Tiny cohesive L/R charm bias on lifts (kept subtle so brows move as one unified pair!)
        brow_asym = float(np.clip(cfg.asymmetry_strength, 0.0, 1.0))
        brow_side_bias = _smooth_noise(n_frames, fps, cutoff_hz=0.18, rng=rng) if n_frames > 2 else np.zeros(n_frames)
        l_bias = np.clip(1.0 + 0.12 * brow_asym * brow_side_bias, 0.88, 1.12)
        r_bias = np.clip(1.0 - 0.12 * brow_asym * brow_side_bias, 0.88, 1.12)

        # A brief glance or widened eyes can lift the tail without the same
        # strong lift at the inner corner (which can read as worry).
        inner_lift = lift_w
        if timing:
            inner_lift = (1.0 - timing) * lift_w + timing * (
                0.68 * _smooth_gaussian_1d(lift_w, fps * 0.10) + 0.22 * pb * vocal_lift_cue * free_brow_gate * (1.0 - anger_env)
            )
        if capture:
            # The inner brow follows longer vocal phrasing instead of duplicating
            # each glance. Keep upward emphasis for open-eyed sustained notes.
            phrase = _smooth_gaussian_1d(vocal_lift_cue, fps * 0.22)
            intent = (0.76 * phrase + 0.18 * gaze_up_cue) * pb * free_brow_gate * (1.0 - anger_env)
            inner_lift += capture * (intent - inner_lift)
        arkit[:, _idx("browInnerUp")] += inner_lift * 0.82 + sad_env * 0.30 * pb * free_brow_gate
        arkit[:, _idx("browOuterUpLeft")] += lift_w * 0.92 * l_bias
        arkit[:, _idx("browOuterUpRight")] += lift_w * 0.92 * r_bias
        arkit[:, _idx("browDownLeft")] += dip_w * 0.82
        arkit[:, _idx("browDownRight")] += dip_w * 0.82

    # Legacy closure gate. Natural brows already relax on sustained closure.
    if cfg.include_brows and not natural:
        authored_keep = np.clip(_smooth_gaussian_1d(authored_brow_energy, max(1.5, fps * 0.08)) * 1.5, 0.0, 1.0)
        close_suppress = np.maximum(brow_gate, authored_keep)
        arkit[:, _idx("browOuterUpLeft")] *= close_suppress
        arkit[:, _idx("browOuterUpRight")] *= close_suppress
        arkit[:, _idx("browInnerUp")] *= np.maximum(close_suppress, np.clip(sad_env * 1.2, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Stage 6: Staggered performance accents, asymmetry and secondary motion
    # ------------------------------------------------------------------
    asym = float(np.clip(cfg.asymmetry_strength, 0.0, 1.0))
    smirk_wave = _smooth_noise(n_frames, fps, cutoff_hz=0.18, rng=rng) if n_frames > 2 else np.zeros(n_frames)

    if timing and n_frames > 4:
        accent = _performance_accents(arkit[:, _idx("jawOpen")], raw_closure, joy_sig, attention_velocity, fps)
        # Directional bias follows an actual glance; fade the cyclic smile drift.
        side_cue = np.tanh(_smooth_gaussian_1d(yaw_deg, fps * 0.12) / 3.0)
        smirk_wave = (1.0 - timing * 0.7) * smirk_wave + timing * accent * side_cue
        bright = accent * timing * eye_open_gate * (1.0 - joy_env) * (1.0 - anger_env)
        # Gaze arrival drives a brief look of attention, followed by a lower
        # lid response. Keep this separate from the shared mouth accent.
        if natural and has_source_gaze:
            move = _smooth_gaussian_1d(np.clip((attention_velocity - 16.0) / 42.0, 0.0, 1.0), 0.055 * fps)
            arrival = _shift_fractional(move, fps * 0.065) * (1.0 - move)
            focus = arrival * eye_open_gate * (1.0 - joy_env) * (1.0 - anger_env)
            bright = 0.62 * bright + 1.05 * me * _smooth_gaussian_1d(focus, fps * 0.055)
        # Recover from a momentary widening into a soft attentive look.
        settle = _shift_fractional(bright, fps * 0.22) * eye_open_gate
        # A silent glance or blink alone is not a reason to smile.
        warmth = np.clip(_smooth_gaussian_1d(raw_mouth_open, fps * 0.18) * 3.0 + joy_env, 0.0, 1.0)
        warm = timing * ec * warmth * (1.0 - anger_env) * (1.0 - sad_env)
        corner = _shift_fractional(accent, fps * 0.050) * warm
        cheek = _shift_fractional(accent, fps * 0.125) * warm
        round_lip = _smooth_gaussian_1d(arkit[:, _idx("mouthPucker")], fps * 0.17)
        if cfg.include_brows and pb and not natural:
            # Restrict follow-through to generated lifts, respecting authored brows.
            free = np.clip(1.0 - _smooth_gaussian_1d(authored_brow_energy, fps * 0.10) * 4.0, 0.0, 1.0)
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            bias = 1.0 + sign * 0.55 * asym * side_cue
            if cfg.include_eyes:
                lid = arkit[:, _idx("eyeBlink" + side)]
                open_lid = np.clip((0.65 - lid) / 0.25, 0.0, 1.0)
                lid += ed * open_lid * (0.11 * settle * (1.0 - lid) - 0.38 * bright * lid)
                arkit[:, _idx("eyeWide" + side)] += 0.29 * bright * ed
                arkit[:, _idx("eyeSquint" + side)] += 0.14 * cheek * bias * eye_open_gate * ed
                if natural and has_source_gaze:
                    arkit[:, _idx("eyeSquint" + side)] += 0.14 * me * ed * _shift_fractional(focus, 0.14 * fps) * open_lid
            if cfg.include_brows and pb and not natural:
                brow = arkit[:, _idx("browOuterUp" + side)]
                brow += 0.27 * pb * bright * bias * free
                # Let the outer brow settle after the inner brow. Do not delay
                # authored poses or let an accent reopen a sustained smile.
                follow = _shift_fractional(_smooth_gaussian_1d(brow, fps * 0.062), fps * 0.045)
                brow += timing * free * (follow * close_suppress - brow) * 0.75
            if cfg.include_mouth:
                smile = arkit[:, _idx("mouthSmile" + side)]
                # Release the procedural resting grin without erasing an explicit smile.
                smile *= 1.0 - timing * np.clip(0.48 * (1.0 - joy_env) + round_lip, 0.0, 0.82)
                smile += 0.37 * corner * bias * (1.0 - joy_env * 0.55)
                arkit[:, _idx("mouthDimple" + side)] += 0.13 * corner * bias
                arkit[:, _idx("cheekSquint" + side)] += 0.24 * cheek * bias

    if asym > 0.0 and n_frames > 2:
        blink_phase_frames = 0.45 * asym * (fps / 30.0)
        mouth_phase_frames = 0.60 * asym * (fps / 30.0)

        for left_name, right_name in ARKIT_LR_PAIRS:
            li, ri = _idx(left_name), _idx(right_name)
            if left_name.startswith("eyeLook"):
                continue
            l_arr = arkit[:, li]
            r_arr = arkit[:, ri]
            sym_mask = np.clip(1.0 - np.abs(l_arr - r_arr) * 2.5, 0.0, 1.0)

            if left_name == "eyeBlinkLeft":
                r_shifted = _shift_fractional(r_arr, blink_phase_frames)
                arkit[:, ri] = (1.0 - sym_mask) * r_arr + sym_mask * r_shifted
                if link and continuity:
                    # Apply the very same phase to the cancellation term.
                    # Otherwise the right lid subtracts a different frame's pulse.
                    extra = blink_extra[:, 1]
                    extra += continuity * sym_mask * (_shift_fractional(extra, blink_phase_frames) - extra)
            else:
                local_drift = _smooth_noise(n_frames, fps, cutoff_hz=0.22, rng=rng)
                if natural and left_name.startswith("brow"):
                    continue
                scale_amp = 0.14 if left_name == "mouthSmileLeft" else 0.07
                gain = scale_amp * asym * local_drift * sym_mask
                arkit[:, li] = np.maximum(0.0, l_arr * (1.0 + gain))
                r_mod = np.maximum(0.0, r_arr * (1.0 - gain))
                if left_name in ("mouthSmileLeft", "cheekSquintLeft"):
                    r_shifted = _shift_fractional(r_mod, mouth_phase_frames)
                    r_mod = (1.0 - sym_mask) * r_mod + sym_mask * r_shifted
                arkit[:, ri] = r_mod

        if cfg.include_mouth:
            smirk_gate = np.clip(macro_phrase_env * 0.8 + joy_env * 0.7, 0.0, 1.0) * (1.0 - anger_env * 0.7) * (1.0 - sad_env * 0.7)
            smirk_l = np.maximum(0.0, smirk_wave) * 0.16 * asym * smirk_gate
            smirk_r = np.maximum(0.0, -smirk_wave) * 0.16 * asym * smirk_gate
            arkit[:, _idx("mouthSmileLeft")] += smirk_l
            arkit[:, _idx("mouthSmileRight")] += smirk_r
            arkit[:, _idx("mouthDimpleLeft")] += smirk_l * 0.80
            arkit[:, _idx("mouthDimpleRight")] += smirk_r * 0.80

    # Stage 6b: Sparse Real-Human Micro-Expressions (Breath Intake, Post-Phrase Micro-Pout/Settle, Cute Nose-Scrunch)
    if me > 0.0 and n_frames > 4:
        # 1) Pre-Phrase Breath Intake (~0.15s BEFORE phrase_starts after real pauses)
        breath_lead = max(2, int(round(0.14 * fps)))
        breath_env = _shift_fractional(phrase_starts, -float(breath_lead))
        breath_env = _smooth_gaussian_1d(breath_env, sigma_frames=max(1.5, fps * 0.07)) * me
        if cfg.include_mouth:
            closed_for_breath = np.clip((0.14 - arkit[:, _idx("jawOpen")]) / 0.14, 0.0, 1.0)
            arkit[:, _idx("jawOpen")] += breath_env * 0.08 * closed_for_breath
        if cfg.include_eyes:
            arkit[:, wide_l_idx] += breath_env * 0.16 * eye_open_gate
            arkit[:, wide_r_idx] += breath_env * 0.16 * eye_open_gate
        if cfg.include_brows and not natural:
            arkit[:, _idx("browInnerUp")] += breath_env * 0.12 * eye_open_gate
            arkit[:, _idx("browOuterUpLeft")] += breath_env * 0.14 * eye_open_gate
            arkit[:, _idx("browOuterUpRight")] += breath_env * 0.14 * eye_open_gate

        # 2) Sparse Lip Settle & Adorable Chin-Cushion Micro-Pout (ONLY on genuine calm closed rests, >= 1.5s apart!)
        if cfg.include_mouth:
            jaw_cur = arkit[:, _idx("jawOpen")]
            jaw_calm = _smooth_gaussian_1d(jaw_cur, sigma_frames=max(1.5, fps * 0.06))
            settle_pulse = np.zeros(n_frames, dtype=np.float64)
            puff_pulse = np.zeros(n_frames, dtype=np.float64)
            min_settle_gap = max(28, int(round(1.50 * fps)))
            last_settle = -min_settle_gap
            settle_count = 0
            recent_vocal = _smooth_gaussian_1d(jaw_cur, sigma_frames=max(3.0, fps * 0.20))
            for i in range(4, n_frames - 4):
                if i - last_settle < min_settle_gap:
                    continue
                # Require mouth to genuinely rest closed (calmly low for >=3 frames), never mid-rapid-syllable!
                calm_rest = float(jaw_cur[i : min(n_frames, i + 3)].max()) < 0.16
                is_settle_moment = (phrase_ends[i] > 0.35) or (
                    calm_rest and recent_vocal[max(0, i - 5)] > 0.25 and jaw_cur[i - 1] >= jaw_cur[i]
                )
                if is_settle_moment:
                    dur_f = max(6, int(round(0.36 * fps)))
                    for k in range(0, dur_f + 1):
                        idx_k = i + k
                        if idx_k < n_frames:
                            u = k / float(dur_f)
                            bell = np.sin(np.pi * u) ** 1.25
                            closed_gate = float(np.clip((0.22 - jaw_calm[idx_k]) / 0.14, 0.0, 1.0))
                            val = bell * closed_gate
                            if val > settle_pulse[idx_k]:
                                settle_pulse[idx_k] = val
                            if settle_count % 2 == 1 and val > puff_pulse[idx_k]:
                                puff_pulse[idx_k] = val
                    last_settle = i
                    settle_count += 1

            settle_env = _smooth_gaussian_1d(settle_pulse, sigma_frames=max(1.2, fps * 0.05)) * me
            puff_env = _smooth_gaussian_1d(puff_pulse, sigma_frames=max(1.5, fps * 0.06)) * me * (1.0 - anger_env)
            arkit[:, _idx("mouthPressLeft")] += settle_env * 0.34
            arkit[:, _idx("mouthPressRight")] += settle_env * 0.34
            arkit[:, _idx("mouthShrugLower")] += settle_env * 0.34
            arkit[:, _idx("mouthRollLower")] += settle_env * 0.18
            arkit[:, _idx("cheekPuff")] += puff_env * 0.24
            nudge = smirk_wave * settle_env * 0.14
            arkit[:, _idx("mouthLeft")] += np.maximum(0.0, nudge)
            arkit[:, _idx("mouthRight")] += np.maximum(0.0, -nudge)

            # 3) Sparse Playful Cute Nose-Scrunch & Asymmetric Dimple Smirk (warm joyful moments!)
            warm_peak = np.clip(joy_env * 0.95 + climax_env * 0.50 * eye_open_gate, 0.0, 1.0) * (1.0 - anger_env) * (1.0 - sad_env)
            scrunch_env = _smooth_gaussian_1d(np.clip((warm_peak - 0.24) / 0.52, 0.0, 1.0), sigma_frames=max(3.0, fps * 0.14)) * me
            smirk_l_bias = np.clip(1.0 + 0.35 * smirk_wave, 0.65, 1.35)
            smirk_r_bias = np.clip(1.0 - 0.35 * smirk_wave, 0.65, 1.35)
            arkit[:, _idx("cheekSquintLeft")] += scrunch_env * 0.34 * smirk_l_bias
            arkit[:, _idx("cheekSquintRight")] += scrunch_env * 0.34 * smirk_r_bias
            arkit[:, _idx("noseSneerLeft")] += scrunch_env * 0.18 * smirk_l_bias
            arkit[:, _idx("noseSneerRight")] += scrunch_env * 0.18 * smirk_r_bias
            arkit[:, _idx("mouthDimpleLeft")] += scrunch_env * 0.32 * smirk_l_bias
            arkit[:, _idx("mouthDimpleRight")] += scrunch_env * 0.32 * smirk_r_bias
            if cfg.include_eyes:
                arkit[:, squint_l_idx] += scrunch_env * 0.16 * smirk_l_bias
                arkit[:, squint_r_idx] += scrunch_env * 0.16 * smirk_r_bias

    micro = float(np.clip(cfg.micro_motion_strength, 0.0, 1.0))
    if micro > 0.0 and n_frames > 2 and cfg.include_mouth:
        slow_gate = _smooth_gaussian_1d(macro_phrase_env, sigma_frames=max(2.5, fps * 0.20))
        jaw_lat = smirk_wave * 0.11 * micro * slow_gate
        mouth_lat = smirk_wave * 0.11 * micro * slow_gate
        arkit[:, _idx("jawLeft")] += np.maximum(0.0, jaw_lat)
        arkit[:, _idx("jawRight")] += np.maximum(0.0, -jaw_lat)
        arkit[:, _idx("mouthLeft")] += np.maximum(0.0, mouth_lat)
        arkit[:, _idx("mouthRight")] += np.maximum(0.0, -mouth_lat)

    # ------------------------------------------------------------------
    # Stage 7: Mutual-Exclusion, Same-Eye Safety & Anime Restraint Clamps
    # ------------------------------------------------------------------
    if capture and cfg.include_mouth:
        # Blend the speech component into the slower smile without flattening
        # deliberate mood keys or switching smiles at the rate of syllables.
        cue = spread_cue(canonical_mmd, n_frames)
        brief = _smooth_gaussian_1d(cue, fps * 0.080)
        broad = _smooth_gaussian_1d(cue, fps * 0.165)
        # Short alternating pulses cancel out. Only a sustained vowel should
        # get a faster corner response during a dense run of notes.
        spread = broad + (brief - broad) * np.clip((np.abs(brief) - 0.36) / 0.22, 0.0, 1.0)
        width = capture * ec * (1.0 - 0.85 * joy_env) * (1.0 - anger_env) * (1.0 - sad_env)
        roundness = np.clip(-spread * 2.0, 0.0, 1.0)
        support = _smooth_gaussian_1d(arkit[:, _idx("jawOpen")], fps * 0.025)
        speaking = _smooth_gaussian_1d(np.clip(raw_mouth_open * 3.0, 0.0, 1.0), fps * 0.032)
        for side in ("Left", "Right"):
            smile = arkit[:, _idx("mouthSmile" + side)]
            smile *= 1.0 - 0.82 * width * roundness
            smile += 0.31 * width * np.maximum(0.0, spread)
            arkit[:, _idx("mouthDimple" + side)] *= 1.0 - 0.60 * width * roundness
            lower = arkit[:, _idx("mouthLowerDown" + side)]
            # Maintain lower lip/jaw coherence on mixed or rapidly changing vowels.
            lower += capture * 0.46 * speaking * (0.45 * support - lower)

    arkit[:, _idx("mouthClose")] = np.minimum(
        arkit[:, _idx("mouthClose")],
        arkit[:, _idx("jawOpen")] * 0.92,
    )

    pucker = arkit[:, _idx("mouthPucker")]
    stretch_avg = 0.5 * (arkit[:, _idx("mouthStretchLeft")] + arkit[:, _idx("mouthStretchRight")])
    p_clean, s_scale = _soft_mutex_pair(pucker, stretch_avg, strength=0.82)
    arkit[:, _idx("mouthPucker")] = p_clean
    ratio = np.where(stretch_avg > 1e-5, s_scale / np.maximum(stretch_avg, 1e-5), 1.0)
    arkit[:, _idx("mouthStretchLeft")] *= ratio
    arkit[:, _idx("mouthStretchRight")] *= ratio

    # Apply only to the eye outputs, after shared brow and phrase envelopes.
    if link:
        _link_lids(arkit, linked_target, fps, link, lt, blink_extra,
                   up_smooth * .34 * open_mask, dn_smooth * .16 * open_mask)
        if relax:
            _resting_lids(arkit, before_saccade, pre_wide, _mmd("まばたき"), joy_sig, fps, relax)
            if focus_power:
                _focus_lids(arkit, focus_lids)
            if vertical_targets:
                _blink_gaze(arkit, vertical_targets, fps, continuity)

    if gestures is not None:
        _express_phrase(arkit, gestures, expression, fps, ed, conflict, source_lids)
        if vocal_score is not None and cfg.vocal_strength > 0.:
            if vocal_score.shape != (4, n_frames) or not np.isfinite(vocal_score).all():
                raise ValueError("Vocal score must be a finite 4 x frames array")
            _vocal_acting(arkit, vocal_score, fps, expression * min(1., cfg.vocal_strength),
                          min(1., 1.4 * pb) if cfg.include_brows else 0., ed,
                          authored_brow_energy, conflict, joy_sig)

    for side in ("Left", "Right"):
        sm_i, fr_i = _idx(f"mouthSmile{side}"), _idx(f"mouthFrown{side}")
        arkit[:, sm_i], arkit[:, fr_i] = _soft_mutex_pair(arkit[:, sm_i], arkit[:, fr_i], strength=0.90)

        bl_i, wd_i, sq_i = _idx(f"eyeBlink{side}"), _idx(f"eyeWide{side}"), _idx(f"eyeSquint{side}")
        arkit[:, wd_i] *= np.clip(1.0 - arkit[:, bl_i] * 1.5, 0.0, 1.0)
        # Same-eye stacking guard: prevent blink + squint over-stacking from folding lashes
        # while NEVER pulling a closed blink back open!
        squint_cap = np.where(joy_env > 0.35, 0.72, np.clip(1.08 - arkit[:, bl_i] * 0.55, 0.35, 0.85))
        arkit[:, sq_i] = np.minimum(arkit[:, sq_i], squint_cap)

        bd_i, bu_i = _idx(f"browDown{side}"), _idx(f"browOuterUp{side}")
        arkit[:, bd_i], arkit[:, bu_i] = _soft_mutex_pair(arkit[:, bd_i], arkit[:, bu_i], strength=0.60)

    active_score = vocal_score if gestures is not None and cfg.vocal_strength > 0. else None
    jaw_effort = arkit[:, _idx("jawOpen")].copy()
    singing = (expression * min(1., cfg.vocal_strength) * np.clip(cfg.singing_detail, 0., 1.)
               if active_score is not None else 0.)
    if framing is not None and cfg.distance_strength > 0.:
        protected = conflict if gestures is not None else np.maximum(anger_env, sad_env)
        apply_framing({name: arkit[:, i] for i, name in enumerate(ARKIT_52)},
                      framing, fps, cfg, active_score, authored_brow_energy, protected,
                      _smooth_gaussian_1d, singing=singing)

    channels = {name: arkit[:, i] for i, name in enumerate(ARKIT_52)}
    if gaze_response and n_frames >= max(5, round(.45 * fps)):
        settle_lids(channels, linked_target, jaw_effort,
                    _mmd("まばたき"), fps, gaze_response, _smooth_gaussian_1d)
    if gestures is not None and cfg.phrase_detail > 0.:
        phrase_timing(channels, fps, expression * min(1., cfg.phrase_detail),
                      pb if cfg.include_brows else 0., ed, asym, yaw_deg, _mmd("まばたき"),
                      active_score, jaw_effort, authored_brow_energy,
                      conflict, gestures[1], _smooth_gaussian_1d)
    if singing:
        singing_release(channels, fps, singing, active_score, conflict, _smooth_gaussian_1d)

    if link and cfg.expression_fit > 0.:
        support_cheeks(channels, rig_travel, link * min(1., cfg.expression_fit), fps, _smooth_gaussian_1d)
    if attention_mix:
        attention_lids(channels, directed, rig_travel, fps, attention_mix, direction, _smooth_gaussian_1d)
    if gestures is not None and cfg.phrase_character > 0.:
        phrase_acting(channels, fps, expression * min(1., cfg.phrase_character),
                      pb if cfg.include_brows else 0., ed, asym, yaw_deg,
                      authored_brow_energy, conflict, active_score, direction, _smooth_gaussian_1d)

    restraint = float(np.clip(cfg.anime_restraint, 0.0, 1.0))
    if restraint > 0.0 and prof.anime_clamps:
        for ak_name, limit in prof.anime_clamps.items():
            idx = _idx(ak_name)
            eff_cap = (1.0 - restraint) * 1.0 + restraint * float(limit)
            arkit[:, idx] = np.minimum(arkit[:, idx], eff_cap)

    arkit = np.clip(arkit, 0.0, 1.0)
    return {name: arkit[:, i].copy() for i, name in enumerate(ARKIT_52)}

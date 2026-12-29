"""Transfer aggregate FaceCap measurements without replaying an actor's performance.

See presets/ai_speak.json for attribution and tools/measure_ai_speak.py for extraction.
"""
import json
from pathlib import Path

import numpy as np


with (Path(__file__).parent / "presets" / "ai_speak.json").open(encoding="utf8") as f:
    _PROFILE = json.load(f)
_VOWELS = _PROFILE["vowels"]
EXPRESSION = _PROFILE["expression"]
# Upper quartile of the maximum 100 ms displacement in each 600 ms hold.
# This is a dimensionless FaceCap coefficient, not an angle in degrees.
_HOLDS = _PROFILE["rhythm"]
HOLD_DISPLACEMENT = _HOLDS["hold_quartiles"][2][1]
FOCUS = _PROFILE["focus"]
GAZE_TIMING = _PROFILE["gaze"]
BROW_WIDTHS = _PROFILE["brow_half_width_s"]
_KEYS = "あいうえお"
_BLINK = np.array(_PROFILE["blink"])
_BLINK_TIME = (np.arange(len(_BLINK)) - _PROFILE["blink_peak"]) / _PROFILE["fps"]
# Return the final tail smoothly to the local resting lid.
_BLINK = np.r_[_BLINK / _BLINK.max(), 0.0]
_BLINK_TIME = np.r_[_BLINK_TIME, 0.27]


def vowel_targets(mapping: dict, strength: float) -> dict:
    """Keep each rig's peak travel. Borrow only relative differences across vowels."""
    result = dict(mapping)
    for channel, mix in (("jawOpen", 0.44), ("mouthLowerDownLeft", 0.86),
                         ("mouthLowerDownRight", 0.86), ("mouthFunnel", 0.45),
                         ("mouthPucker", 0.66)):
        weights = [mapping.get(k, {}).get(channel, 0.0) for k in _KEYS]
        peak = max(weights)
        if not peak:
            continue
        profile = _VOWELS[channel.removesuffix("Left").removesuffix("Right")]
        for k, w, rel in zip(_KEYS, weights, profile):
            if not mapping.get(k):
                continue
            # Never insert a new opposing shape into the model's wide vowels.
            if not w and not channel.startswith("mouthLowerDown"):
                continue
            result[k] = {**result[k], channel: w + strength * mix * (peak * rel - w)}
    return result


def spread_cue(curves: dict, n: int) -> np.ndarray:
    """Signed vowel-dependent corner motion, separate from the emotional smile."""
    spread = np.zeros(n)
    for k, rel in zip(_KEYS, _VOWELS["mouthSmile"]):
        if k in curves:
            spread += curves[k] * (2.0 * rel - 1.0)
    return np.clip(spread, -1.0, 1.0)


def blink_rhythm(lids: np.ndarray, authored: np.ndarray, smile: np.ndarray,
                 fps: float, power: float) -> np.ndarray:
    """Follow authored peak times. Relax a weak companion in a close pair."""
    n = len(lids)
    if n < 5 or power <= 0:
        return lids
    peaks = np.flatnonzero((authored[1:-1] >= authored[:-2]) &
                           (authored[1:-1] > authored[2:]) & (authored[1:-1] >= .62)) + 1
    radius = max(2, round(.23 * fps))
    # The lower quartile is from same-clip events only. Use it for grouping,
    # never as a metronome or to add unsolicited blinks.
    gap = min(.52, _HOLDS["interval_s"][0] * .45) * fps
    result = lids.copy()
    for j, i in enumerate(peaks):
        prev = peaks[j - 1] if j else -n
        nxt = peaks[j + 1] if j + 1 < len(peaks) else 2 * n
        a = max(0, i - radius, (prev + i + 1) // 2)
        b = min(n - 1, i + radius, (nxt + i) // 2)
        if i - a < 2 or b - i < 2 or smile[a:b+1].max() > .16:
            continue
        window = lids[a:b+1]
        if np.abs(window[:, 0] - window[:, 1]).max() > .16:
            continue
        left = a + np.argmin(authored[a:i])
        right = i + 1 + np.argmin(authored[i+1:b+1])
        if authored[i] - max(authored[left], authored[right]) < .28:
            continue
        if np.sum(authored[left:right+1] >= .60) > fps * .235:
            continue
        companion = ((prev >= 0 and i - prev < gap and authored[prev] >= authored[i]) or
                     (nxt < n and nxt - i < gap and authored[nxt] > authored[i]))
        # Once per event, vary the release with peak depth and available recovery.
        soft = np.clip((.93 - authored[i]) / .25, 0., 1.)
        slow = 1.16 - .24 * soft + .12 * np.clip((nxt - i) / fps - 1., 0., 1.)
        t = (np.arange(left, right+1) - i) / fps
        curve = np.interp(np.where(t > 0., t / slow, t), _BLINK_TIME, _BLINK)
        taper = np.minimum(1., np.minimum(t - t[0], t[-1] - t) / .055)
        floor = np.linspace(lids[left], lids[right], len(t))
        peak = np.maximum(lids[i], min(.99, authored[i] * 1.05))
        if companion:
            peak -= soft * .23 * np.maximum(0., peak - floor[i-left])
        target = floor + curve[:, None] * (peak - floor)
        result[left:right+1] += .77 * power * taper[:, None] * (target - lids[left:right+1])
    return result


def shape_lids(lids: np.ndarray, blink: np.ndarray, smile: np.ndarray,
               fps: float, strength: float) -> np.ndarray:
    """Retain authored closures and winks. Reshape only isolated bilateral peaks."""
    n = len(blink)
    if not strength or n < 5 or blink.max() <= 0:
        return lids
    # MMD often uses a sustained partial blink as a resting pose. Reduce that
    # offset without removing the contour or raising an already closed eye.
    rest = np.clip(1.0 - 2.0 * smile, 0.0, 1.0)
    common = np.minimum(lids.min(axis=1), blink)
    release = common * np.clip((0.78 - common) / 0.48, 0.0, 1.0)
    result = lids - (0.58 * strength * rest * release)[:, None]
    radius = max(2, round(0.23 * fps))
    local = (blink[1:-1] >= blink[:-2]) & (blink[1:-1] > blink[2:]) & (blink[1:-1] >= 0.62)
    for i in np.flatnonzero(local) + 1:
        a, b = max(0, i - radius), min(n - 1, i + radius)
        # Limit the window at a neighbouring smile, keeping the blink itself.
        smiles = np.flatnonzero(smile[a:b + 1] > 0.15) + a
        if len(smiles):
            if np.min(np.abs(smiles - i)) <= round(0.095 * fps):
                continue
            if smiles[0] < i:
                a = smiles[smiles < i][-1] + 1
            if smiles[-1] > i:
                b = smiles[smiles > i][0] - 1
        if a >= i or b <= i or blink[i] < blink[a:b + 1].max():
            continue
        left = a + np.argmin(blink[a:i])
        right = i + 1 + np.argmin(blink[i + 1:b + 1])
        if blink[i] - max(blink[left], blink[right]) < 0.30:
            continue
        if np.count_nonzero(blink[left:right + 1] > 0.6) > fps * 0.235:
            continue
        segment = result[left:right + 1]
        if np.max(np.abs(segment[:, 0] - segment[:, 1])) > 0.15:
            continue
        t = np.arange(left, right + 1) - i
        shape = np.interp(t / fps, _BLINK_TIME, _BLINK)
        # Fade into the adjacent minima, even on a closely spaced double blink.
        shape *= np.minimum(1.0, np.minimum(t - t[0], t[-1] - t) / max(1, 0.05 * fps))
        floor = np.linspace(segment[0], segment[-1], len(t))
        # Normalize a nearly closed source blink by the captured median peak.
        # Incomplete blinks stay partial, fully closed ones stay closed.
        peak = np.maximum(segment[i - left], min(1.0, blink[i] / max(_PROFILE["blink"])))
        segment += strength * (floor + shape[:, None] * (peak - floor) - segment)
    return result

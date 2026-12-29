"""Extract aggregate facial timings from AI-SPEAK v1 (no audio or training required).

Stojicic, Bosnjak, Petrovic, Jovanovic, Suzic & Nosek (2026).
https://doi.org/10.5281/zenodo.20310208 | CC BY 4.0
Run with the local ZIP as argument. Redirect stdout to the preset to regenerate.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmd_to_arkit.constants import ARKIT_52


def brow_widths(x, peaks):
    """Half-prominence widths in seconds after suppressing frame noise."""
    t = np.arange(-10, 11) / 3.0
    kernel = np.exp(-0.5 * t ** 2)
    kernel /= kernel.sum()
    for k, curve in zip(peaks, (x[:, 0], x[:, 3:5].mean(axis=1), x[:, 1:3].mean(axis=1))):
        y = np.convolve(np.pad(curve, 10, mode="edge"), kernel, "valid")
        for i in np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1:
            left, right = y[max(i - 48, 0):i][::-1], y[i + 1:i + 49]
            base = max(left.min(), right.min())
            if y[i] - base >= 0.055:
                half = (y[i] + base) * 0.5
                peaks[k].append((2 + np.argmax(left <= half) + np.argmax(right <= half)) / 60)


def gaze_events(data, events):
    """Pool within-clip changes only. Exclude blinks and one-sided closures."""
    up, down, inward, out, blink, squint, wide = data[:, 5:19].reshape(-1, 7, 2).transpose(1, 0, 2)
    x = (out[:, 0] + inward[:, 1] - inward[:, 0] - out[:, 1]) * 0.5
    y = (up - down).mean(1)
    curves = np.column_stack((x, y, blink.mean(1), squint.mean(1), wide.mean(1)))
    for axis in (0, 1):
        pos = curves[:, axis]
        speed = abs(pos[4:] - pos[:-4])
        for j in np.flatnonzero(speed >= 0.05):
            i = j + 2
            if i < 14 or i + 14 >= len(pos) or np.argmax(speed[j-10:j+11]) != 10:
                continue
            if blink[i-14:i+15].max() > 0.28:
                continue
            trace = curves[i-14:i+15]
            delta = trace - trace[7:11].mean(0)
            shift = delta[18:22, axis].mean()
            if abs(shift) >= 0.05:
                events[('up' if shift > 0 else 'down') if axis else 'horizontal'].append(delta)


def gaze_summary(events):
    result = {}
    for name, samples in events.items():
        tracks = np.stack(samples)
        profile = tracks.mean(0)
        # Compare half response of the mean traces, not a physiological latency.
        def half(signal):
            y = signal / signal[18:22].mean()
            return int(np.flatnonzero(y >= 0.5)[0])
        axis = 0 if name == 'horizontal' else 1
        pos = tracks[:, 6:23, axis]
        start = pos[:, :3].mean(1)
        dist = pos[:, -3:].mean(1) - start
        valid = abs(dist) >= 0.05
        t = (pos[valid] - start[valid, None]) / dist[valid, None]
        duration = (np.argmax(t >= 0.9, axis=1) - np.argmax(t >= 0.1, axis=1)) / 60
        row = {'count': len(samples), 'travel_s': round(float(np.median(duration)), 4)}
        if axis:
            key = 4 if name == 'up' else 2
            row['lid_half_lag_s'] = round((half(profile[:, key]) - half(profile[:, 1])) / 60, 4)
            row['median_delta'] = np.median(tracks[:, 18:22, 1:].mean(1), axis=0).round(5).tolist()
        result[name] = row
    return result


def measure_focus(data, blocks):
    """Long low-motion FaceCap windows. Keep the two eyes separate for common motion."""
    up, down, inward, out, blink, squint, wide = data[:, 5:19].reshape(-1, 7, 2).transpose(1, 0, 2)
    h = (out - inward) * np.array([1., -1.])
    v = up - down
    for a in range(0, len(data)-89, 90):
        sl = slice(a, a+90)
        if blink[sl].max() > .28:
            continue
        eyes = np.stack((h[sl], v[sl]), axis=2).reshape(30, 3, 2, 2).mean(1)
        xy = eyes.mean(1)
        if np.linalg.norm(np.ptp(xy, axis=0)) > .085:
            continue
        lids = np.column_stack([k[sl].mean(1) for k in (blink, squint, wide)]).reshape(30, 3, 3).mean(1)
        move = np.linalg.norm(xy[2:] - xy[:-2], axis=1)
        pick = move.argmax()
        e = eyes[pick + 2] - eyes[pick]
        amplitude = np.ptp(lids, axis=0)
        blocks.append([np.median(move), move[pick], np.max(np.linalg.norm(xy - np.median(xy, axis=0), axis=1)),
                       np.dot(e[0], e[1]) > 0, *amplitude, np.ptp((eyes[:, 0, 0]-eyes[:, 1, 0]) * .5)])


def focus_summary(blocks):
    x = np.asarray(blocks)
    return dict(windows=len(x), paired_fraction=round(float(x[:, 3].mean()), 4),
                move_100ms_median=round(float(np.median(x[:, 0])), 5),
                peak_100ms_median=round(float(np.median(x[:, 1])), 5),
                radius_p75=round(float(np.percentile(x[:, 2], 75)), 5),
                lid_range_p75=np.percentile(x[:, 4:7], 75, axis=0).round(5).tolist(),
                horizontal_difference_median=round(float(np.median(x[:, 7])), 5))


def measured_holds(data, holds):
    """Separate 600 ms intervals without large shifts or blinks (60 fps)."""
    up, down, inward, out, blink, squint, wide = data[:, 5:19].reshape(-1, 7, 2).transpose(1, 0, 2)
    x = (out[:, 0] + inward[:, 1] - inward[:, 0] - out[:, 1]) * .5
    y = (up - down).mean(1)
    for a in range(0, len(data) - 35, 36):
        cut = slice(a, a + 36)
        if blink[cut].max() > .28:
            continue
        xy = np.column_stack((x[cut], y[cut])).reshape(12, 3, 2).mean(1)
        if np.linalg.norm(np.ptp(xy, axis=0)) > .065:
            continue
        drift = np.linalg.norm(xy[2:] - xy[:-2], axis=1)
        holds.append([np.median(drift), np.max(drift), np.ptp(blink[cut].mean(1)),
                      np.ptp(wide[cut].mean(1)), np.median(wide[cut])])


def rhythm_summary(holds, blink_samples, gaps):
    # Measure time above half prominence relative to each event's baseline.
    blink = np.stack(blink_samples)
    half = .5 * (blink[:, 9] + np.minimum(blink[:, :3].mean(1), blink[:, -3:].mean(1)))
    close = np.argmax(blink[:, 9::-1] < half[:, None], axis=1)
    release = np.argmax(blink[:, 9:] < half[:, None], axis=1)
    def summary(v):
        return np.percentile(v, [25, 50, 75], axis=0).round(5).tolist()
    return {"hold_count": len(holds), "hold_quartiles": summary(holds),
            "close_half_s": summary(close[close > 0] / 60),
            "open_half_s": summary(release[release > 0] / 60),
            "interval_count": len(gaps), "interval_s": summary(gaps) if gaps else []}


def corner_events(x, samples):
    """One-second, within-clip windows around broad bilateral smile peaks."""
    blink = x[:, 13:15].max(1)
    curves = (x[:, 37:39].mean(1), x[:, 0], x[:, 20:22].mean(1))
    kernel = np.exp(-.5 * (np.arange(-15, 16) / 5.) ** 2)
    z = np.stack([np.convolve(np.pad(s, 15, mode="edge"), kernel / kernel.sum(), "valid")
                  for s in curves], axis=1)
    for i in range(30, len(x) - 30):
        if z[i, 0] < .06 or blink[i-18:i+19].max() > .30:
            continue
        w = z[i-30:i+31]
        if w[6:-6, 0].argmax() != 24:
            continue
        left, right = w[:7].mean(0), w[-7:].mean(0)
        if w[30, 0] - max(left[0], right[0]) >= .055:
            samples.append(w - (left + right) * .5)


def corner_summary(samples):
    events = np.stack(samples)
    delta = events[:, 27:34].mean(1)
    joint = events[(delta[:, 1] > .015) & (delta[:, 2] > .015)]
    profile = joint.mean(0)
    result = {"count": len(events), "joint": len(joint)}
    for channel, y in zip(("corner", "inner", "cheek"), profile.T):
        result[channel] = {"offset_s": round((int(y.argmax()) - 30) / 60, 5),
                           "width_s": round(int(np.sum(y >= .5 * y.max())) / 60, 5)}
    return result


def summarize(archive):
    header = archive.read("AI-SPEAK/README.md").decode("utf8")
    mapping = re.findall(r"\*\*(\d+)\*\*\s*\|\s*(\w+)", header)
    if dict(mapping) != {str(i): name for i, name in enumerate(ARKIT_52)}:
        raise ValueError("Unexpected FaceCap column order")
    labels = ("A", "I", "U", "E", "O", "M", "P", "B")
    groups = {p: [] for p in labels}
    blink_samples = []
    corners = []
    holds, gaps, focus = [], [], []
    brow_peaks = {"inner": [], "outer": [], "down": []}
    blink_brow_delta = []
    paths = sorted(f for f in archive.namelist() if f.endswith(".csv"))
    eyes = {name: [] for name in ('up', 'down', 'horizontal')}
    frames = 0
    for name in paths:
        data = np.loadtxt(io.BytesIO(archive.read(name)), delimiter=",")
        if data.ndim != 2 or data.shape[1] != 52 or not np.isfinite(data).all():
            raise ValueError(name)
        frames += len(data)
        brow_widths(data, brow_peaks)
        corner_events(data, corners)
        gaze_events(data, eyes)
        measured_holds(data, holds)
        measure_focus(data, focus)
        previous = None
        path = "AI-SPEAK/labels_aligned/per_phoneme/" + Path(name).stem + ".txt"
        for row in archive.read(path).decode("utf8").splitlines():
            if not row.strip():
                continue
            start, end, label = row.split()
            mid = round((float(start) + float(end)) * 30)
            if label in groups and 10 < mid < len(data) - 10:
                groups[label].append(data[mid - 1:mid + 2].mean(axis=0))
        # Keep local maxima with open eyes on both sides within 300 ms.
        z = data[:, 13:15].mean(axis=1)
        candidates = (z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:]) & (z[1:-1] > 0.60)
        for i in np.flatnonzero(candidates) + 1:
            if i < 18 or i + 18 >= len(z) or z[i] < z[i - 18:i + 19].max():
                continue
            if z[i - 18:i].min() <= 0.25 and z[i:i + 19].min() <= 0.25:
                if previous is not None:
                    gaps.append((i - previous) / 60)
                previous = i
                blink_samples.append(z[i - 9:i + 13])
                tail = data[:, 3:5].mean(axis=1)
                blink_brow_delta.append(abs(tail[i] - 0.5 * (tail[i - 6] + tail[i + 6])))
    means = np.stack([np.mean(groups[p], axis=0) for p in labels])
    vowels = {}
    for key in ("jawOpen", "mouthPucker", "mouthFunnel", "mouthSmile", "mouthLowerDown"):
        indices = [i for i, k in enumerate(ARKIT_52) if k.startswith(key)]
        values = means[:, indices].mean(axis=1)
        vowels[key] = ((values[:5] - values.min()) / np.ptp(values)).round(4).tolist()
    return {
        "source": "AI-SPEAK v1.0, Stojicic, Bosnjak, Petrovic, Jovanovic, Suzic & Nosek (2026)",
        "url": "https://doi.org/10.5281/zenodo.20310208",
        "license": "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
        "changes": "Derived joint expression, median blink, fixation, long-hold, gaze and brow timing and normalized phoneme means, no individual recordings.",
        "clips": len(paths), "frames": frames, "fps": 60, "blink_count": len(blink_samples),
        "gaze": gaze_summary(eyes),
        "expression": corner_summary(corners),
        "focus": focus_summary(focus),
        "rhythm": rhythm_summary(holds, blink_samples, gaps),
        "brow_half_width_s": {k: round(float(np.median(v)), 4) for k, v in brow_peaks.items()},
        "brow_peak_counts": {k: len(v) for k, v in brow_peaks.items()},
        "blink_tail_delta_p90": round(float(np.percentile(blink_brow_delta, 90)), 4),
        "blink_peak": 9, "blink": np.median(blink_samples, axis=0).round(4).tolist(),
        "phoneme_counts": {p: len(v) for p, v in groups.items()},
        "vowel_order": list(labels[:5]), "vowels": vowels,
    }


if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as archive:
        print(json.dumps(summarize(archive), indent=2))

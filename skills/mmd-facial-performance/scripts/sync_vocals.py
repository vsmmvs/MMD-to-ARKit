"""Rank sync offsets for an exported jawOpen curve and an isolated PCM16 vocal WAV."""
import argparse
import json
import wave
from pathlib import Path

import numpy as np


def envelope(path):
    with wave.open(str(path), "rb") as audio:
        rate, channels = audio.getframerate(), audio.getnchannels()
        if audio.getsampwidth() != 2 or channels not in (1, 2) or rate < 8000:
            raise ValueError("Use a mono or stereo PCM16 WAV at 8 kHz or higher")
        values = []
        while True:
            data = audio.readframes(rate)
            if not data:
                break
            x = np.frombuffer(data, "<i2").reshape(-1, channels).mean(axis=1)
            edges = np.arange(101) * rate // 100
            power = np.r_[0., np.cumsum(x * x)]
            n = np.searchsorted(edges, len(x), side="right")
            values.extend(np.sqrt(np.diff(power[edges[:n]]) / np.diff(edges[:n])))
    return np.asarray(values)


def candidates(path, wav, start, stop):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if doc["format"] != "mmd_to_arkit_curves_v1" or "jawOpen" not in doc["curves"]:
        raise ValueError("Export an animated jawOpen track as MMD to ARKit JSON")
    fps = float(doc["fps"])
    duration = float(doc["frame_count"]) / fps
    audio = envelope(wav)
    # Same overlap for every candidate. Negative offsets mean the audio begins later.
    first = max(0, -start)
    last = min(int(duration * 100), len(audio) - stop)
    if last - first < 100 or stop < start:
        raise ValueError("Narrow the search range to leave at least one second in common")
    t, v = np.asarray(doc["curves"]["jawOpen"], dtype=float).T
    jaw = np.interp((np.arange(first, last) + .5) / 100., t, v)
    jaw -= jaw.mean()
    norm = np.linalg.norm(jaw)
    if norm < 1e-7:
        raise ValueError("The common window has no jaw movement")
    scores = []
    for lag in range(start, stop + 1):
        y = audio[first + lag:last + lag]
        y = y - y.mean()
        den = norm * np.linalg.norm(y)
        if den > 1e-7:
            scores.append((float(np.dot(jaw, y) / den), lag))
    if not scores:
        raise ValueError("No changing audio in the search window")
    picked = []
    for score, lag in sorted(scores, reverse=True):
        if all(abs(lag - other) >= 15 for other in picked):
            picked.append(lag)
            yield dict(audio_seconds_at_first_frame=lag / 100.,
                       vocal_start_frame=round(doc["frame_start"] - lag * fps / 100., 4),
                       correlation=round(score, 5))
            if len(picked) == 3:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves")
    parser.add_argument("vocals")
    parser.add_argument("--low", type=float, default=-1., help="earliest audio time at clip start (s)")
    parser.add_argument("--high", type=float, default=5., help="latest audio time at clip start (s)")
    args = parser.parse_args()
    print(json.dumps(list(candidates(args.curves, args.vocals, round(args.low * 100),
                                     round(args.high * 100))), indent=2))

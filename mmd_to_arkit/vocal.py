"""Offline vocal intensity and hand-directed phrase cues. No runtime ML dependencies."""
import json
from pathlib import Path
import wave
import numpy as np

RATE = 50


def _smooth(x, seconds):
    radius = max(1, int(round(seconds * RATE * 3)))
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / (seconds * RATE)) ** 2)
    return np.convolve(np.pad(x, radius, mode="edge"), kernel / kernel.sum(), "valid")


def analyze_vocal(path):
    """Measure the local prominence of a PCM16 vocal stem on a 20 ms grid."""
    bands = []
    with wave.open(str(path), "rb") as wav:
        sr, channels = wav.getframerate(), wav.getnchannels()
        if wav.getsampwidth() != 2 or channels not in (1, 2) or not 8000 <= sr <= 192000:
            raise ValueError("请使用单声道或立体声的 16 位 PCM 人声 WAV")
        size = int(np.ceil(sr / RATE))
        freq = np.fft.rfftfreq(size, 1. / sr)
        weights = ((freq >= 150) & (freq <= 3800)).astype(float)
        weights[(freq >= 1400) & (freq <= 3500)] *= 1.6
        win = np.hanning(size)
        while True:
            buf = wav.readframes(sr)
            if not buf:
                break
            x = np.frombuffer(buf, dtype="<i2").reshape(-1, channels).mean(1) / 32768.
            pos = np.arange(int(np.ceil(len(x) * RATE / sr))) * sr // RATE
            blocks = np.pad(x, (0, size))[pos[:, None] + np.arange(size)]
            bands.extend(np.sqrt(np.square(abs(np.fft.rfft(blocks * win))) @ weights) / size)
    if not bands:
        raise ValueError("人声 WAV 为空")
    level = 20 * np.log10(np.maximum(bands, 1.e-7))
    peak = max(-60., float(np.percentile(level, 96)))
    active = _smooth(np.clip((level - peak + 27.) / 18., 0., 1.), .072)
    body = _smooth(np.clip((level - peak + 18.) / 19., 0., 1.), .065)
    contrast = body - _smooth(body, .40)
    stress = _smooth(active * np.clip(.52 * body + 2.45 * contrast, 0., 1.), .052)
    return {"format": "facial-score-1", "rate": RATE,
            "voice": np.column_stack((active, stress)).round(5).tolist(), "cues": []}


def load_score(path, seconds):
    """Sample relative to the song origin, including when only a subrange is baked."""
    path = Path(path)
    try:
        doc = (analyze_vocal(path) if path.suffix.lower() == ".wav"
               else json.loads(path.read_text(encoding="utf-8-sig")))
        if doc["format"] != "facial-score-1" or doc["rate"] != RATE:
            raise ValueError
        voice = np.asarray(doc["voice"], dtype=float)
        cues = doc.get("cues", [])
        if (voice.ndim != 2 or voice.shape[1] != 2 or not len(voice)
                or not np.all((0 <= voice) & (voice <= 1)) or not isinstance(cues, list)):
            raise ValueError
        times = np.arange(len(voice)) / RATE + .5 / RATE
        activity, stress = [np.interp(seconds, times, v, left=0., right=0.) for v in voice.T]
        if not cues:
            return np.array([activity, stress, .58 * activity, .18 * activity])
        cue = np.asarray([[c["time"], c["warmth"], c["tender"]] for c in cues], dtype=float)
        if (not np.isfinite(cue).all() or np.any(np.diff(cue[:, 0]) <= 0.)
                or np.max(abs(cue[:, 1:])) > 1.):
            raise ValueError
        warmth, tender = [np.interp(seconds, cue[:, 0], v) for v in cue.T[1:]]
        return np.array([activity, stress, warmth, tender])
    except (KeyError, TypeError, EOFError, wave.Error, OverflowError) as exc:
        raise ValueError("无效的表演文件，请选用配套 JSON 或 16 位人声 WAV") from exc



def load_direction(path, seconds):
    """Optional independent gaze and acting beats in a facial-score-1 file."""
    path = Path(path)
    if path.suffix.lower() == '.wav':
        return None
    rows = json.loads(path.read_text(encoding='utf-8-sig')).get('direction', [])
    if not isinstance(rows, list):
        raise ValueError('direction 需要事件列表')
    if not rows:
        return None
    seconds = np.asarray(seconds, dtype=float)
    out = np.zeros((8, len(seconds)))
    modes = ('playful', 'bright', 'release', 'soft')

    def ramp(t):
        u = np.clip(t, 0., 1.)
        return u * u * (3. - 2. * u)

    for row in rows:
        try:
            at = float(row['time'])
            attack, hold, fade = [float(row.get(k, v)) for k, v in
                                  [('attack', .12), ('hold', .13), ('fade', .23)]]
            vec = np.array([float(row.get(k, 0.)) for k in ('yaw', 'pitch', 'contact', 'lift')])
            mode = row.get('mode')
            weight = float(row.get('weight', 1.))
            if (not np.isfinite([at, attack, hold, fade, weight, *vec]).all()
                    or min(at, hold) < 0. or min(attack, fade) < .05
                    or abs(vec[0]) > 4. or abs(vec[1]) > 2.5 or not 0. <= vec[2] <= 1.
                    or abs(vec[3]) > 1. or not 0. <= weight <= 1.
                    or (mode is not None and mode not in modes)):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError('无效的注视或乐句事件，请检查时间、方向和强度') from exc
        t = seconds - at
        envelope = ramp(1. + t / attack) * ramp(1. + (hold - t) / fade) * weight
        out[:4] += vec[:, None] * envelope
        if mode is not None:
            out[4 + modes.index(mode)] += envelope
    bounds = np.array([4., 2.5, 1., 1.])[:, None]
    out[:4] = np.clip(out[:4], -bounds, bounds)
    out[4:] /= np.maximum(1., out[4:].sum(axis=0))
    return out

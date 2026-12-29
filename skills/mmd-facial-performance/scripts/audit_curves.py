"""Compare two MMD to ARKit curve exports over the same inclusive frame range."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if doc['format'] != 'mmd_to_arkit_curves_v1':
        raise ValueError('Expected an MMD to ARKit curve export')
    start, end, fps = doc['frame_start'], doc['frame_end'], doc['fps']
    if end < start or fps <= 0 or doc['frame_count'] != end - start + 1:
        raise ValueError('Use a contiguous frame range')
    seconds = np.arange(end - start + 1) / fps
    channels = {}
    for key, points in doc['curves'].items():
        t, v = np.asarray(points, float).T
        if not np.isfinite([t, v]).all() or np.any(np.diff(t) <= 0):
            raise ValueError('Invalid samples for ' + key)
        channels[key] = np.interp(seconds, t, v)
    return (start, end, fps), channels


def compare(old, new):
    meta, a = load(old)
    other, b = load(new)
    if meta != other:
        raise ValueError('Match frame range and fps before comparing')
    start, end, fps = meta
    zero = np.zeros(end - start + 1)
    result = dict(first=start, last=end, fps=fps, changes={})
    for key in sorted(a.keys() | b.keys()):
        d = b.get(key, zero) - a.get(key, zero)
        if not np.any(d):
            continue
        jump = abs(np.diff(d, prepend=d[0]))
        result['changes'][key] = dict(max_difference=round(float(abs(d).max()), 6),
                                     peak_frame=start + int(abs(d).argmax()),
                                     largest_step_of_difference=round(float(jump.max()), 6),
                                     step_frame=start + int(jump.argmax()))
    gaze = [k for k in a.keys() | b.keys() if k.startswith('eyeLook')]
    result['gaze_channels_present'] = len(gaze)
    result['gaze_changed'] = any(k in result['changes'] for k in gaze) if gaze else None
    for side in ('Left', 'Right'):
        blink = 'eyeBlink' + side
        ids = np.flatnonzero((b.get(blink, zero) > .85) & (a.get(blink, zero) < .50))
        result['extra_closure_' + side] = [[start + int(g[0]), start + int(g[-1])]
            for g in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1) if len(g)]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old')
    parser.add_argument('new')
    args = parser.parse_args()
    print(json.dumps(compare(args.old, args.new), ensure_ascii=False, indent=2))

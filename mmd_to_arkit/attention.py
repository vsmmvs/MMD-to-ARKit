"""Character-relative eyelid support and directed gaze. No random oscillators."""
import numpy as np
from .performance import ease, pair, delay


def gain_for(travel, key, reference):
    """Scale only the new correction. Absent calibration uses the nominal gain."""
    value = travel.get(key)
    if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0.:
        return 1.
    return float(np.clip(reference / value, .62, 1.38))


def visibility(c):
    a, b = c['eyeBlinkLeft'], c['eyeBlinkRight']
    return ease((.64 - np.maximum(a, b)) / .39) * ease((.25 - abs(a-b)) / .17)


def support_cheeks(c, travel, power, fps, smooth):
    """Share weak cheek travel with visible lower lids, never add to a closed lid."""
    if not all(k in travel for k in ('eyeBlink', 'cheekSquint', 'eyeSquint')):
        return
    weak = ease((.22 - travel['cheekSquint']) / .19)
    carrier = smooth(pair(c, 'cheekSquint'), .053 * fps)
    effort = ease((carrier - .31) / .51)
    available = visibility(c) * ease((.45 - pair(c, 'eyeWide')) / .27)
    support = (.133 * weak * effort * power * available * smooth(available, .064 * fps)
               * gain_for(travel, 'eyeSquint', .50))
    for side in ('Left', 'Right'):
        lid = c['eyeSquint' + side]
        lid += support * ease((.78 - lid) / .22)



def direct_angles(angles, lids, fps, mix, travel, cues, smooth):
    """Lead a clear shift, then settle both eyes on the same physical target."""
    x, y = angles
    speed = smooth(np.hypot(np.gradient(x), np.gradient(y)) * fps, .043 * fps)
    moving = ease((speed - 6.) / 25.)
    # A bounded anticipatory lead only during real source motion.
    dx, dy = (delay(v, -.052, fps) - v for v in angles)
    length = np.hypot(dx, dy)
    lead = .78 * moving / np.maximum(1., length / 1.95)
    dx, dy = dx * lead, dy * lead
    if cues is not None:
        # Contact draws the gaze towards the head's forward axis. Directed
        # offsets are in degrees and already keyed in the song time domain.
        yaw, pitch, contact = cues[:3]
        dx += yaw * gain_for(travel, 'eyeLookIn', .28) - .80 * contact * (x + dx)
        dy += pitch * gain_for(travel, 'eyeLookUp', .225) - .65 * contact * (y + dy)
    # Apply one shared angular correction before per-eye calibration.
    radius = np.hypot(dx, dy)
    shared = mix * ease((.30 - abs(lids[:, 0] - lids[:, 1])) / .19)
    shared /= np.maximum(1., radius / 3.7)
    return x + shared * dx, y + shared * dy


def attention_lids(c, angles, travel, fps, mix, cues, smooth):
    """Acquire, support and relax without changing blink timing."""
    x, y = angles
    speed = smooth(np.hypot(np.gradient(x), np.gradient(y)) * fps, .05 * fps)
    moving = ease((speed - 8.) / 26.)
    caught = smooth(delay(moving, .125, fps) * (1. - moving), .057 * fps)
    lift = .59 * smooth(moving, .074 * fps) - .54 * caught
    if cues is not None:
        lift += cues[3] + .11 * cues[1]
    lift = np.clip(lift, -1., 1.)
    open_gate = visibility(c)
    gate = mix * open_gate * smooth(open_gate, .053 * fps)
    relax = gate * np.maximum(-lift, 0.)
    alert = gate * np.maximum(lift, 0.)
    for side in ('Left', 'Right'):
        wide, squint = c['eyeWide'+side], c['eyeSquint'+side]
        wide *= 1. - .75 * relax
        wide += .165 * gain_for(travel, 'eyeWide', .33) * alert * ease((.36 - wide) / .25)
        squint *= 1. - .41 * alert
        squint += (.137 * relax + .063 * gate * caught) * gain_for(travel, 'eyeSquint', .50) * ease((.76 - squint) / .31)


def phrase_acting(c, fps, power, brow_power, lid_power, asym, yaw,
                  authored, conflict, score, cues, smooth):
    """Select where a sung accent reads. Preserve vowels, blink and single-eye keys."""
    if cues is not None and np.any(cues[4:]):
        playful, bright, release, soft = cues[4:]
    elif score is not None:
        active, stress, warmth, tender = score
        pulse = smooth(active * stress * np.clip(warmth, 0., 1.), .10 * fps)
        playful = np.zeros_like(active)
        bright = .6 * pulse
        release = .5 * np.maximum(0., delay(pulse, .16, fps) - pulse)
        soft = .6 * smooth(active * np.clip(tender, 0., 1.), .12 * fps)
    else:
        return
    safe = power * ease(1. - 2. * conflict)
    open_gate = visibility(c)
    smile_gate = safe * ease(1. - 4. * np.maximum(c['mouthPucker'], c['mouthFunnel']))
    smile_gate *= ease(1. - 4. * c['mouthClose'])
    lead = delay(bright, -.055, fps)
    trail = delay(playful, .074, fps)
    bias = asym * np.tanh(smooth(yaw, .14 * fps) / 3.)
    brow = safe * brow_power * ease(1. - smooth(authored, .09 * fps) / .32)
    inner = c['browInnerUp']
    inner += brow * (.126 * lead + .059 * soft) * ease((.73 - inner) / .32)
    held = ease((smooth(pair(c, 'eyeBlink'), .12 * fps) - .62) / .27)
    for sign, side in ((1., 'Left'), (-1., 'Right')):
        down = c['browDown'+side]
        down *= 1. - .14 * safe * brow_power * soft * held
        outer = c['browOuterUp'+side]
        outer += brow * (.10 * playful * (1. + sign * bias) + .05 * lead) * (1. - down)
        squint = c['eyeSquint'+side]
        visible = safe * lid_power * open_gate
        squint *= 1. - visible * .19 * bright
        squint += (.094 * trail + .07 * soft) * visible * ease((.74 - squint) / .24)
        c['eyeWide'+side] *= 1. - .57 * visible * soft
        cheek = c['cheekSquint'+side]
        cheek += .089 * safe * lid_power * delay(release, .07, fps) * ease((.91 - cheek) / .28)
        smile = c['mouthSmile'+side]
        smile *= 1. - smile_gate * (.112 * bright + .16 * soft + .056 * playful)
        smile += smile_gate * (.077 * release + .065 * sign * bias * trail) * ease(smile / .32)

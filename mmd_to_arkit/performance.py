"""Optional expression refinements. Operate on solved channel views, never on source keys."""
import numpy as np


def ease(x):
    u = np.clip(x, 0., 1.)
    return u * u * (3. - 2. * u)


def delay(x, seconds, fps):
    t = np.arange(len(x))
    return np.interp(t - seconds * fps, t, x)


def pair(curves, key):
    return .5 * (curves[key + 'Left'] + curves[key + 'Right'])


def settle_lids(c, target, jaw, closure, fps, power, smooth):
    """A brief lower-lid response after landing. No free-running gaze motion."""
    x = .5 * (target['eyeLookOutLeft'] - target['eyeLookInLeft']
              + target['eyeLookInRight'] - target['eyeLookOutRight'])
    y = pair(target, 'eyeLookUp') - pair(target, 'eyeLookDown')
    speed = smooth(np.hypot(np.gradient(x), np.gradient(y)) * fps, .042 * fps)
    travel = ease((speed - .55) / 2.75)
    landing = smooth(delay(travel, .115, fps) * (1. - travel), .049 * fps)
    left, right = c['eyeBlinkLeft'], c['eyeBlinkRight']
    visible = ease((.53 - np.maximum(left, right)) / .33)
    shared = power * ease((.22 - abs(left - right)) / .15)
    settle = shared * visible * (landing - .52 * delay(landing, .16, fps))
    # A sustained source closure may carry effort through the cheeks.
    # Ignore brief blinks, winks and added closed-eye smiles.
    held = ease((smooth(closure, .11 * fps) - .68) / .27)
    effort = smooth(jaw, .078 * fps)
    support = shared * held * ease((np.minimum(left, right) - .50) / .40) * ease((effort - .13) / .55)
    for side in ('Left', 'Right'):
        squint = c['eyeSquint' + side]
        cheek = c['cheekSquint' + side]
        squint += .074 * settle * ease((.72 - squint) / .27)
        cheek += (.041 * settle + .137 * support) * ease((.82 - cheek) / .32)
        c['eyeWide' + side] *= 1. - .35 * np.maximum(0., settle)



def phrase_timing(c, fps, power, brow_power, lid_power, asym, yaw, closure, score,
                  jaw, authored, conflict, gesture, smooth):
    """Give a few phrase peaks a short attack and a softer, offset release."""
    def low(x, seconds):
        return smooth(x, seconds * fps)

    safe = power * ease(1. - conflict * 2.)
    brow = safe * brow_power * ease(1. - low(authored, .095) / .30)
    closed = ease((low(closure, .104) - .61) / .31)
    voice = low(jaw, .10)
    drive = gesture
    if score is not None:
        active, stress, warmth, tender = score
        drive = low(active * stress * np.clip(warmth + .22 * tender, 0., 1.), .09)
    # Require local prominence. Separate nearby peaks by at least a phrase beat.
    peaks = np.flatnonzero((drive[1:-1] > drive[:-2]) & (drive[1:-1] >= drive[2:])
                           & (drive[1:-1] > .22)) + 1
    pulse = np.zeros_like(voice)
    used = np.zeros(len(voice), dtype=bool)
    radius = max(1, round(.84 * fps))
    for i in peaks[np.argsort(-drive[peaks], kind='stable')]:
        if used[i] or conflict[i] > .2:
            continue
        lo, hi = max(0, i-radius), min(len(voice), i+radius+1)
        base = max(drive[lo:i].min(), drive[i+1:hi].min())
        strength = ease((drive[i] - base - .09) / .39)
        if strength < .06:
            continue
        used[lo:hi] = True
        t = (np.arange(lo, hi) - i) / fps + .045
        pulse[lo:hi] += strength * np.exp(-.5 * (t / np.where(t < 0., .104, .158)) ** 2)

    # A slight lead on the active side, decoupled from fast eye motion.
    side = asym * np.tanh(low(yaw, .155) / 4.)
    reaction = pulse * (1. - .56 * closed)
    inner = c['browInnerUp']
    release = closed * ease((voice - .14) / .46)
    inner += brow * (.115 * reaction + .095 * release) * ease((.68 - inner) / .36)
    follow = delay(pulse, .117, fps)
    for sign, suffix in ((1., 'Left'), (-1., 'Right')):
        outer, down = c['browOuterUp' + suffix], c['browDown' + suffix]
        down *= 1. - .48 * brow * low(release, .062)
        lead = sign * side * (reaction - delay(reaction, .105, fps))
        outer += brow * (.088 * delay(reaction, .042, fps) + .068 * lead) * (1. - down)
        cheek = c['cheekSquint' + suffix]
        cheek += safe * lid_power * (.069 * follow + .035 * lead) * ease((.88 - cheek) / .32)
        smile = c['mouthSmile' + suffix]
        room = ease(1. - 3. * np.maximum(c['mouthPucker'], c['mouthFunnel']))
        room *= ease(1. - 3. * c['mouthClose']) * ease((.86 - smile) / .30)
        smile += safe * room * (.05 * delay(pulse, .042, fps) + .062 * lead)



def singing_release(c, fps, power, score, conflict, smooth):
    """Let the lips soften on a vocal release while retaining the vowel and seal."""
    active, _, warmth, _ = score
    level = smooth(active, .063 * fps)
    falling = np.maximum(0., delay(level, .135, fps) - level)
    ease_out = power * falling * ease(1. - 2. * conflict)
    rounded = np.maximum(c['mouthPucker'], c['mouthFunnel'])
    free = ease(1. - rounded / .26) * ease(1. - c['mouthClose'] / .21)
    relax = ease_out * free * ease((c['jawOpen'] - .12) / .28)
    c['jawOpen'] *= 1. - .095 * relax
    afterglow = smooth(ease_out * np.maximum(warmth, 0.), .074 * fps)
    for side in ('Left', 'Right'):
        c['mouthStretch' + side] *= 1. - .19 * relax
        cheek = c['cheekSquint' + side]
        cheek += .072 * afterglow * ease((.88 - cheek) / .35) * ease(1. - conflict * 2.)

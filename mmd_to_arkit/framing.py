"""Shot scale in image heights, independent of render resolution and head yaw."""
from __future__ import annotations
import numpy as np
from .calibration import EYE_BONE_CANDIDATES_LEFT, EYE_BONE_CANDIDATES_RIGHT


def sample_framing(context, armature, frames):
    """Read evaluated cameras and eye pivots without retaining evaluated RNA across frames."""
    if armature is None:
        raise ValueError("没有找到头部骨架")
    names = [next((n for n in group if n in armature.pose.bones), None)
             for group in (EYE_BONE_CANDIDATES_LEFT, EYE_BONE_CANDIDATES_RIGHT)]
    if not all(names):
        raise ValueError("未识别左右眼骨，无法测量景别")
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe, scene.camera
    sizes = np.zeros(len(frames), dtype=float)
    try:
        for index, frame in enumerate(frames):
            scene.frame_set(int(frame))
            cam = scene.camera
            if cam is None or cam.type != 'CAMERA':
                raise ValueError("请设置场景活动相机")
            deps = context.evaluated_depsgraph_get()
            camera = cam.evaluated_get(deps)
            rig = armature.evaluated_get(deps)
            left, right = (rig.matrix_world @ rig.pose.bones[n].head for n in names)
            spacing = (left - right).length
            if spacing < 1.e-8:
                raise ValueError("眼骨中心重合，无法测量景别")
            local = camera.matrix_world.normalized().inverted_safe() @ ((left + right) * .5)
            corners = camera.data.view_frame(scene=scene)
            height = max(p.y for p in corners) - min(p.y for p in corners)
            if camera.data.type == 'PERSP':
                height *= -local.z / max(abs(corners[0].z), 1.e-8)
            elif camera.data.type != 'ORTHO':
                raise ValueError("仅支持透视和正交相机")
            if -local.z > 0. and height > 1.e-8:
                sizes[index] = spacing / height
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
        if scene.camera != saved[2]:
            scene.camera = saved[2]
    if not np.any(sizes > 0.):
        raise ValueError("眼骨不在相机前方")
    return sizes

def _ease(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


def distance_gain(sizes, fps, smooth):
    """The distance between eye pivots as a fraction of the full frame height."""
    valid = sizes > 0.
    raw = _ease((.107 - sizes) / .043) * valid
    # Zero-phase smoothing also softens a one-frame lens change without a trailing pop.
    return smooth(raw, .115 * fps)


def _smile_accents(joy, stress, gain, blink, asymmetry, fps):
    """One smooth lid gesture on an isolated, sustained vocal peak, never on a zoom alone."""
    result = np.zeros_like(joy)
    guard = max(2, round(.36 * fps))
    next_allowed = guard
    for i in np.flatnonzero((joy > .57) & (stress > .48)):
        if i < next_allowed or i + guard >= len(joy):
            continue
        window = slice(i - guard, i + guard + 1)
        if (joy[i] < joy[window].max() or joy[i] - joy[window].min() < .08
                or gain[window].min() < .66 or blink[window].max() > .43
                or asymmetry[window].max() > .16):
            continue
        t = np.arange(-guard, guard + 1) / fps
        result[window] = (_ease((t + .29) / .18) * _ease((.34 - t) / .25))
        next_allowed = i + round(2.8 * fps)
    return result


def apply_framing(curves, sizes, fps, cfg, score, authored_brows, conflict, smooth, singing=0.):
    """Modify only large-scale expression shapes. Input values are already solved."""
    sizes = np.asarray(sizes, dtype=float)
    if sizes.shape != (len(curves['jawOpen']),) or not np.isfinite(sizes).all():
        raise ValueError("Expected one finite framing sample per frame")
    gain = distance_gain(sizes, fps, smooth) * np.clip(cfg.distance_strength, 0., 1.)
    if not np.any(gain):
        return

    def avg(key):
        return .5 * (curves[key + 'Left'] + curves[key + 'Right'])

    def low(x, seconds):
        return smooth(x, seconds * fps)

    def add(key, delta):
        curves[key] += delta

    # Derive intent before changing any channels. Round vowels and closed lips keep their shape.
    joy = low(.62 * avg('cheekSquint') + .38 * avg('mouthSmile'), .10)
    clear = np.clip(1. - 2. * np.maximum(conflict, avg('mouthFrown')), 0., 1.)
    beat = _ease((joy - .255) / .37) * clear
    weight = beat * gain
    left, right = curves['eyeBlinkLeft'], curves['eyeBlinkRight']
    blink = np.maximum(left, right)
    asymmetry = abs(left - right)
    available = _ease((.73 - blink) / .42) * _ease((.32 - asymmetry) / .2)
    if cfg.include_brows:
        # Only low-frequency, shared offsets. No separate left/right noise or per-syllable lift.
        free = 1. - _ease(low(authored_brows, .14) / .36)
        brow = low(weight * free * available, .18) * low(gain * free, .12) * (gain > 0.)
        inner = low(curves['browInnerUp'], .16)
        add('browInnerUp', .13 * brow * _ease((inner - .08) / .2))
        for side in ('Left', 'Right'):
            add('browOuterUp' + side, .11 * brow * (1. - curves['browDown' + side]))

    if cfg.include_mouth:
        rounded = np.maximum(curves['mouthPucker'], curves['mouthFunnel'])
        room = low(_ease((.32 - rounded) / .26), .045) * _ease((.46 - rounded) / .18)
        space = weight * room * _ease((.30 - curves['mouthClose']) / .28)
        opening = _ease((curves['jawOpen'] - .10) / .34)
        accent_space = space
        voice_mix = 0.
        if singing and score is not None:
            activity, stress, warmth, tender = score
            voice_mix = singing * _ease(low(activity, .08) / .65)
            intent = low(activity * (.54 * stress + .46 * warmth - .23 * tender), .079)
            emphasis = .40 + .60 * _ease((intent - .19) / .76)
            accent_space = space * (1. - voice_mix * (1. - emphasis))
        for side in ('Left', 'Right'):
            extra = .32 * space
            if singing:
                # Spend a fraction of the remaining travel. Do not flatten
                # distinct peaks against the shape key's hard stop.
                room = np.maximum(0., 1. - curves['mouthSmile' + side])
                amount = np.minimum(.32, .81 * room) * accent_space
                extra += voice_mix * (amount - extra)
            add('mouthSmile' + side, extra)
            add('mouthDimple' + side, .14 * accent_space)
            add('mouthStretch' + side, .19 * accent_space)
            add('mouthUpperUp' + side, .12 * accent_space * opening)
        add('jawOpen', .13 * accent_space * opening)

    if not cfg.include_eyes:
        return
    accent = np.zeros_like(gain)
    if cfg.distance_smile and score is not None and cfg.include_mouth:
        stress = score[0] * score[1] * _ease(score[2] / .55)
        accent = _smile_accents(joy, stress, gain * clear, blink, asymmetry, fps) * gain
    for side in ('Left', 'Right'):
        add('cheekSquint' + side, .265 * weight * low(available, .068))
        add('eyeSquint' + side, .18 * weight * available)
        curves['eyeWide' + side] *= 1. - weight * available
        for key, target in [('eyeBlink', .993), ('eyeSquint', .21), ('cheekSquint', .83), ('eyeWide', 0.)]:
            value = curves[key + side]
            value += accent * (target - value)

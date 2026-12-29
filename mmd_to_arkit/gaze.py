"""Extract physical eyeball rotation angles (yaw_deg, pitch_up_deg) from MMD VMD
('両目'/'左目'/'右目') or Blender Armature eye bones, and map them to ARKit eyeLook*
blendshapes using exact per-channel calibrated bone-displacement ratios.

Coordinate convention for mmd_tools:
  yaw_deg      > 0 : character looks LEFT  (screen RIGHT) -> eyeLookOutLeft + eyeLookInRight
  yaw_deg      < 0 : character looks RIGHT (screen LEFT)  -> eyeLookInLeft  + eyeLookOutRight
  pitch_up_deg > 0 : character looks UP                   -> eyeLookUpLeft  + eyeLookUpRight
  pitch_up_deg < 0 : character looks DOWN                 -> eyeLookDownLeft + eyeLookDownRight
"""

from __future__ import annotations

import math
import struct
from collections import defaultdict
from typing import Any, Mapping

import numpy as np

MMD_EYE_BONE_MASTER = ("両目",)
MMD_EYE_BONE_LEFT = ("左目", "Eye_L", "eye.L", "Eye.L", "LeftEye", "J_Adj_L_FaceEye")
MMD_EYE_BONE_RIGHT = ("右目", "Eye_R", "eye.R", "Eye.R", "RightEye", "J_Adj_R_FaceEye")
ALL_EYE_BONE_NAMES: frozenset[str] = frozenset(MMD_EYE_BONE_MASTER + MMD_EYE_BONE_LEFT + MMD_EYE_BONE_RIGHT)


def _eval_vmd_bezier(t: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Evaluate MMD 1D cubic Bezier easing curve at normalized x=t in [0, 1]."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    if abs(x1 - y1) < 1e-4 and abs(x2 - y2) < 1e-4:
        return t
    lo, hi = 0.0, 1.0
    u = t
    for _ in range(10):
        inv = 1.0 - u
        bx = 3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u
        if bx < t:
            lo = u
        else:
            hi = u
        u = 0.5 * (lo + hi)
    inv = 1.0 - u
    return 3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two (x, y, z, w) unit quaternions."""
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        res = q0 + alpha * (q1 - q0)
        return res / (np.linalg.norm(res) + 1e-12)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.sin(theta_0 - theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return s0 * q0 + s1 * q1


def _mmd_quat_to_yaw_pitch_up_deg(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float]:
    """Convert MMD bone quaternion (x, y, z, w) to physical (yaw_left_deg, pitch_up_deg).

    MMD convention:
      pitch_mmd < 0 -> eyes look UP    -> pitch_up_deg > 0
      pitch_mmd > 0 -> eyes look DOWN  -> pitch_up_deg < 0
      yaw_mmd   > 0 -> eyes look LEFT  -> yaw_left_deg > 0 (character's left / screen right)
      yaw_mmd   < 0 -> eyes look RIGHT -> yaw_left_deg < 0 (character's right / screen left)
    """
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-8:
        return 0.0, 0.0
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n

    sinp = max(-1.0, min(1.0, 2.0 * (qw * qx + qy * qz)))
    pitch_mmd_deg = math.degrees(math.asin(sinp))
    siny = 2.0 * (qw * qy - qz * qx)
    cosy = 1.0 - 2.0 * (qx * qx + qy * qy)
    yaw_deg = math.degrees(math.atan2(siny, cosy))
    return yaw_deg, -pitch_mmd_deg


def _sample_vmd_bone_quats(
    keyframes: list[tuple[int, np.ndarray, tuple[float, float, float, float]]],
    frames: np.ndarray,
    frame_scale: float = 1.0,
) -> np.ndarray:
    """Evaluate bone quaternions (T x 4, xyzw) across `frames` using MMD Bezier + SLERP."""
    n = len(frames)
    out = np.zeros((n, 4), dtype=np.float64)
    out[:, 3] = 1.0
    if not keyframes:
        return out

    keyframes = sorted(keyframes, key=lambda item: item[0])
    kf_frames = np.array([k[0] * frame_scale for k in keyframes], dtype=np.float64)
    m = len(keyframes)

    idx = 0
    for i, fr in enumerate(frames):
        while idx + 1 < m and kf_frames[idx + 1] <= fr:
            idx += 1
        if fr <= kf_frames[0]:
            out[i] = keyframes[0][1]
        elif idx + 1 >= m:
            out[i] = keyframes[-1][1]
        else:
            f0, f1 = kf_frames[idx], kf_frames[idx + 1]
            span = max(f1 - f0, 1e-6)
            t = (fr - f0) / span
            x1, y1, x2, y2 = keyframes[idx + 1][2]
            alpha = _eval_vmd_bezier(t, x1, y1, x2, y2)
            out[i] = _slerp(keyframes[idx][1], keyframes[idx + 1][1], alpha)
    return out


def read_vmd_eye_angles(
    vmd_path: str,
    frames: np.ndarray,
    frame_scale: float = 1.0,
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Parse exact physical eye bone angles (yaw_left_deg, pitch_up_deg) from a VMD file."""
    with open(vmd_path, "rb") as f:
        data = f.read()

    pos = 0
    header = data[pos : pos + 30].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    pos += 30
    pos += 20 if "0002" in header else 10

    bone_count = struct.unpack_from("<I", data, pos)[0]
    pos += 4

    target_bones = {"両目", "左目", "右目"}
    tracks: dict[str, list[tuple[int, np.ndarray, tuple[float, float, float, float]]]] = defaultdict(list)

    for _ in range(bone_count):
        name = data[pos : pos + 15].split(b"\x00", 1)[0].decode("shift_jis", errors="replace")
        if name in target_bones:
            frame = struct.unpack_from("<I", data, pos + 15)[0]
            qx, qy, qz, qw = struct.unpack_from("<4f", data, pos + 31)
            interp = data[pos + 47 : pos + 111]
            rx1, ry1, rx2, ry2 = interp[3] / 127.0, interp[7] / 127.0, interp[11] / 127.0, interp[15] / 127.0
            q = np.array([qx, qy, qz, qw], dtype=np.float64)
            qn = np.linalg.norm(q)
            q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64) if qn < 1e-8 else (q / qn)
            tracks[name].append((frame, q, (rx1, ry1, rx2, ry2)))
        pos += 111

    n = len(frames)
    yaw_deg = np.zeros(n, dtype=np.float64)
    pitch_up_deg = np.zeros(n, dtype=np.float64)

    def _add_track(bname: str, weight: float = 1.0):
        if bname not in tracks or not tracks[bname]:
            return
        qs = _sample_vmd_bone_quats(tracks[bname], frames, frame_scale=frame_scale)
        for i in range(n):
            y_d, pu_d = _mmd_quat_to_yaw_pitch_up_deg(qs[i, 0], qs[i, 1], qs[i, 2], qs[i, 3])
            yaw_deg[i] += y_d * weight
            pitch_up_deg[i] += pu_d * weight

    _add_track("両目", 1.0)
    has_l = len(tracks.get("左目", [])) > 1
    has_r = len(tracks.get("右目", [])) > 1
    if has_l and has_r:
        _add_track("左目", 0.5)
        _add_track("右目", 0.5)
    elif has_l:
        _add_track("左目", 1.0)
    elif has_r:
        _add_track("右目", 1.0)

    if invert_x:
        yaw_deg = -yaw_deg
    if invert_y:
        pitch_up_deg = -pitch_up_deg

    stats = {
        "master_keys": len(tracks.get("両目", [])),
        "left_keys": len(tracks.get("左目", [])),
        "right_keys": len(tracks.get("右目", [])),
    }
    return yaw_deg, pitch_up_deg, stats


def _get_action_pose_fcurves(action: Any) -> list[Any]:
    """Return all object/pose F-Curves in a Blender Action (5.x Slotted Actions & legacy)."""
    if action is None:
        return []
    fcurves: list[Any] = []
    if hasattr(action, "layers") and hasattr(action, "slots"):
        for slot in action.slots:
            if getattr(slot, "target_id_type", "OBJECT") not in ("OBJECT", "UNSPECIFIED"):
                continue
            for layer in action.layers:
                for strip in layer.strips:
                    if hasattr(strip, "channelbag"):
                        cb = strip.channelbag(slot)
                        if cb is not None:
                            fcurves.extend(cb.fcurves)
        return fcurves
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return []


def read_armature_eye_angles(
    armature_obj: Any,
    action: Any,
    frames: np.ndarray,
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read exact physical eye bone angles (yaw_left_deg, pitch_up_deg) from a Blender Armature Action."""
    from mathutils import Euler, Quaternion, Vector

    n = len(frames)
    yaw_deg = np.zeros(n, dtype=np.float64)
    pitch_up_deg = np.zeros(n, dtype=np.float64)
    if armature_obj is None or action is None or n == 0:
        return yaw_deg, pitch_up_deg, {"bones_found": []}

    fcurves = _get_action_pose_fcurves(action)
    by_bone: dict[str, dict[tuple[str, int], Any]] = defaultdict(dict)
    for fc in fcurves:
        dp = fc.data_path
        if not dp.startswith('pose.bones["'):
            continue
        end_q = dp.find('"].')
        if end_q < 0:
            continue
        bname = dp[12:end_q]
        prop = dp[end_q + 3 :]
        if bname in ALL_EYE_BONE_NAMES and prop in ("rotation_quaternion", "rotation_euler"):
            by_bone[bname][(prop, fc.array_index)] = fc

    found = [b for b in (MMD_EYE_BONE_MASTER + MMD_EYE_BONE_LEFT + MMD_EYE_BONE_RIGHT) if b in by_bone]
    if not found:
        return yaw_deg, pitch_up_deg, {"bones_found": []}

    chosen = [b for b in MMD_EYE_BONE_MASTER if b in by_bone]
    if not chosen:
        chosen = [b for b in (MMD_EYE_BONE_LEFT + MMD_EYE_BONE_RIGHT) if b in by_bone][:2]

    forward_local = Vector((0.0, -1.0, 0.0))
    for bname in chosen:
        fmap = by_bone[bname]
        bone_rest = armature_obj.data.bones.get(bname)
        rest_mat = bone_rest.matrix_local.to_3x3() if bone_rest else None
        rest_inv = rest_mat.inverted() if rest_mat else None
        has_quat = any(p == "rotation_quaternion" for p, _ in fmap.keys())
        rot_order = armature_obj.pose.bones[bname].rotation_mode if bname in armature_obj.pose.bones else "XYZ"
        if rot_order in ("QUATERNION", "AXIS_ANGLE"):
            rot_order = "XYZ"

        w_scale = 1.0 / len(chosen)
        for i, fr in enumerate(frames):
            ff = float(fr)
            if has_quat:
                qw = fmap[("rotation_quaternion", 0)].evaluate(ff) if ("rotation_quaternion", 0) in fmap else 1.0
                qx = fmap[("rotation_quaternion", 1)].evaluate(ff) if ("rotation_quaternion", 1) in fmap else 0.0
                qy = fmap[("rotation_quaternion", 2)].evaluate(ff) if ("rotation_quaternion", 2) in fmap else 0.0
                qz = fmap[("rotation_quaternion", 3)].evaluate(ff) if ("rotation_quaternion", 3) in fmap else 0.0
                q_local = Quaternion((qw, qx, qy, qz)).normalized()
            else:
                ex = fmap[("rotation_euler", 0)].evaluate(ff) if ("rotation_euler", 0) in fmap else 0.0
                ey = fmap[("rotation_euler", 1)].evaluate(ff) if ("rotation_euler", 1) in fmap else 0.0
                ez = fmap[("rotation_euler", 2)].evaluate(ff) if ("rotation_euler", 2) in fmap else 0.0
                q_local = Euler((ex, ey, ez), rot_order).to_quaternion()

            if rest_mat is not None and rest_inv is not None:
                world_rot = rest_mat @ q_local.to_matrix() @ rest_inv
            else:
                world_rot = q_local.to_matrix()

            v = world_rot @ forward_local
            yaw = math.degrees(math.atan2(v.x, max(-v.y, 1e-5)))
            pitch_up = math.degrees(math.asin(max(-1.0, min(1.0, v.z))))
            yaw_deg[i] += yaw * w_scale
            pitch_up_deg[i] += pitch_up * w_scale

    if invert_x:
        yaw_deg = -yaw_deg
    if invert_y:
        pitch_up_deg = -pitch_up_deg

    return yaw_deg, pitch_up_deg, {"bones_found": chosen}


def angles_to_arkit_eye_look(
    yaw_left_deg: np.ndarray,
    pitch_up_deg: np.ndarray,
    deg_per_unit_map: Mapping[str, float] | None = None,
    fallback_max_yaw_deg: float = 10.0,
    gain: float = 1.0,
    paired_limits: bool = False,
    soft_limit: float = 0.,
) -> dict[str, np.ndarray]:
    """Convert physical eyeball angles (deg) to all 8 ARKit eyeLook* weights.

    When `deg_per_unit_map` comes from `calibrate_eye_bone_to_arkit`, `gain=1.0` produces
    exact 1:1 millimeter iris displacement matching the Armature's eye bones on every channel
    independently (even when eyeLookDownLeft vs eyeLookOutLeft have different mesh travel).
    """
    dpu = deg_per_unit_map or {}
    fb_yaw = max(float(fallback_max_yaw_deg), 1.0)
    fb_up = max(fb_yaw * 0.80, 1.0)
    fb_dn = max(fb_yaw * 0.65, 1.0)
    g = float(gain)

    pos_yaw = np.maximum(0.0, yaw_left_deg) * g
    neg_yaw = np.maximum(0.0, -yaw_left_deg) * g
    pos_pitch = np.maximum(0.0, pitch_up_deg) * g
    neg_pitch = np.maximum(0.0, -pitch_up_deg) * g

    if paired_limits:
        # Stop both eyes at the shorter travel, in degrees, before converting
        # to independent shape-key weights. Otherwise only one eye keeps moving.
        def limit(angle, first, second, fallback):
            reach = max(1.0, min(dpu.get(first, fallback), dpu.get(second, fallback)))
            hard = np.minimum(angle, reach)
            if soft_limit <= 0.:
                return hard
            # One shoulder in physical degrees for BOTH eyes. Leave the
            # central 80% exactly calibrated, approach the stop monotonically.
            width = .20 * reach
            excess = np.maximum(0., angle - (reach - width))
            soft = np.minimum(angle, reach - width) + width * excess / np.hypot(width, excess)
            return hard + min(1., soft_limit) * (soft - hard)

        pos_yaw = limit(pos_yaw, "eyeLookOutLeft", "eyeLookInRight", fb_yaw)
        neg_yaw = limit(neg_yaw, "eyeLookInLeft", "eyeLookOutRight", fb_yaw)
        pos_pitch = limit(pos_pitch, "eyeLookUpLeft", "eyeLookUpRight", fb_up)
        neg_pitch = limit(neg_pitch, "eyeLookDownLeft", "eyeLookDownRight", fb_dn)

    return {
        "eyeLookOutLeft": np.clip(pos_yaw / max(float(dpu.get("eyeLookOutLeft", fb_yaw)), 1.0), 0.0, 1.0),
        "eyeLookInRight": np.clip(pos_yaw / max(float(dpu.get("eyeLookInRight", fb_yaw)), 1.0), 0.0, 1.0),
        "eyeLookInLeft": np.clip(neg_yaw / max(float(dpu.get("eyeLookInLeft", fb_yaw)), 1.0), 0.0, 1.0),
        "eyeLookOutRight": np.clip(neg_yaw / max(float(dpu.get("eyeLookOutRight", fb_yaw)), 1.0), 0.0, 1.0),
        "eyeLookUpLeft": np.clip(pos_pitch / max(float(dpu.get("eyeLookUpLeft", fb_up)), 1.0), 0.0, 1.0),
        "eyeLookUpRight": np.clip(pos_pitch / max(float(dpu.get("eyeLookUpRight", fb_up)), 1.0), 0.0, 1.0),
        "eyeLookDownLeft": np.clip(neg_pitch / max(float(dpu.get("eyeLookDownLeft", fb_dn)), 1.0), 0.0, 1.0),
        "eyeLookDownRight": np.clip(neg_pitch / max(float(dpu.get("eyeLookDownRight", fb_dn)), 1.0), 0.0, 1.0),
    }


def read_vmd_eye_gaze(
    vmd_path: str,
    frames: np.ndarray,
    frame_scale: float = 1.0,
    max_yaw_deg: float = 10.0,
    max_pitch_up_deg: float = 8.0,
    max_pitch_down_deg: float = 6.5,
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Backward-compatible normalized [-1, 1] gaze reader wrapping `read_vmd_eye_angles`."""
    yaw_deg, pitch_up_deg, stats = read_vmd_eye_angles(
        vmd_path, frames, frame_scale=frame_scale, invert_x=invert_x, invert_y=invert_y
    )
    gx = np.clip(yaw_deg / max(max_yaw_deg, 1.0), -1.0, 1.0)
    gy = np.where(
        pitch_up_deg >= 0.0,
        np.clip(pitch_up_deg / max(max_pitch_up_deg, 1.0), 0.0, 1.0),
        -np.clip(-pitch_up_deg / max(max_pitch_down_deg, 1.0), 0.0, 1.0),
    )
    return gx, gy, stats


def read_armature_eye_gaze(
    armature_obj: Any,
    action: Any,
    frames: np.ndarray,
    max_yaw_deg: float = 10.0,
    max_pitch_up_deg: float = 8.0,
    max_pitch_down_deg: float = 6.5,
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Backward-compatible normalized [-1, 1] gaze reader wrapping `read_armature_eye_angles`."""
    yaw_deg, pitch_up_deg, stats = read_armature_eye_angles(
        armature_obj, action, frames, invert_x=invert_x, invert_y=invert_y
    )
    gx = np.clip(yaw_deg / max(max_yaw_deg, 1.0), -1.0, 1.0)
    gy = np.where(
        pitch_up_deg >= 0.0,
        np.clip(pitch_up_deg / max(max_pitch_up_deg, 1.0), 0.0, 1.0),
        -np.clip(-pitch_up_deg / max(max_pitch_down_deg, 1.0), 0.0, 1.0),
    )
    return gx, gy, stats

"""Blender 5.x Slotted Action I/O, curve sampling, RDP simplification, and A/B preview switching."""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np

from .constants import (
    ARKIT_52,
    MMD_LIP_OVERRIDE_KEYS,
    SEPARATOR_PREFIXES,
    STYLIZED_MOUTH_PASSTHROUGH,
    STYLIZED_PASSTHROUGH_DEFAULT,
)

_KEY_BLOCK_RE = re.compile(r'^key_blocks\[(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\]\.value$')


def extract_shapekey_name(data_path: str) -> str | None:
    """Parse shape key name from F-Curve data_path like 'key_blocks[\"あ\"].value'."""
    m = _KEY_BLOCK_RE.match(data_path)
    if not m:
        return None
    raw = m.group(1) if m.group(1) is not None else m.group(2)
    return raw.replace('\\"', '"').replace("\\'", "'")


def get_key_fcurves(action: Any) -> list[Any]:
    """Return all shape-key F-Curves in a Blender Action (supports Blender 5.x Slotted Actions & legacy)."""
    if action is None:
        return []

    fcurves: list[Any] = []
    if hasattr(action, "layers") and hasattr(action, "slots"):
        for slot in action.slots:
            if getattr(slot, "target_id_type", "KEY") not in ("KEY", "UNSPECIFIED"):
                continue
            for layer in action.layers:
                for strip in layer.strips:
                    if hasattr(strip, "channelbag"):
                        cb = strip.channelbag(slot)
                        if cb is not None:
                            fcurves.extend(cb.fcurves)
        return fcurves

    # Legacy Blender (< 4.4) fallback
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return []


def ensure_key_slot_and_channelbag(action: Any, key_id: Any) -> tuple[Any, Any]:
    """Ensure a KEY ActionSlot and its Channelbag exist on `action` (Blender 5.x)."""
    from bpy_extras import anim_utils

    slot = None
    for s in action.slots:
        if s.target_id_type == "KEY":
            slot = s
            break
    if slot is None:
        slot = action.slots.new(id_type="KEY", name=key_id.name)

    channelbag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    return slot, channelbag


def assign_key_action(mesh_obj: Any, action: Any, reset_values: bool = True) -> None:
    """Assign a shape-key Action (and its KEY slot in Blender 5.x) to `mesh_obj` cleanly."""
    sk = mesh_obj.data.shape_keys
    if sk is None:
        return

    if reset_values:
        for kb in sk.key_blocks:
            if kb.name != "Basis":
                kb.value = 0.0

    if sk.animation_data is None:
        sk.animation_data_create()

    sk.animation_data.action = action
    if action is not None and hasattr(sk.animation_data, "action_slot") and hasattr(action, "slots"):
        slot = None
        for s in action.slots:
            if s.target_id_type == "KEY":
                slot = s
                break
        if slot is None and len(action.slots) > 0:
            slot = action.slots[0]
        if slot is not None:
            sk.animation_data.action_slot = slot


def get_action_frame_range(actions: Iterable[Any], fallback: tuple[int, int] = (1, 250)) -> tuple[int, int]:
    """Compute inclusive integer frame span across one or more Actions."""
    mins: list[float] = []
    maxs: list[float] = []
    for act in actions:
        if act is None:
            continue
        fcs = get_key_fcurves(act)
        if not fcs:
            continue
        for fc in fcs:
            if len(fc.keyframe_points) > 0:
                mins.append(fc.keyframe_points[0].co.x)
                maxs.append(fc.keyframe_points[-1].co.x)
    if not mins:
        return fallback
    f_start = int(np.floor(min(mins)))
    f_end = int(np.ceil(max(maxs)))
    if f_end <= f_start:
        f_end = f_start + 1
    return f_start, f_end


def sample_mmd_actions(
    primary_action: Any,
    lip_override_action: Any | None,
    frame_start: int,
    frame_end: int,
    passthrough_stylized_fx: bool = True,
    passthrough_stylized_mouth: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Sample MMD curves and optional stylized pass-through curves on [frame_start, frame_end].

    Returns
    -------
    frames : np.ndarray
        1D float64 array of sampled frame numbers.
    mmd_curves : dict[str, np.ndarray]
        Curves intended as inputs to `solve_mmd_to_arkit`.
    passthrough_curves : dict[str, np.ndarray]
        Non-ARKit stylized FX curves preserved verbatim.
    """
    frames = np.arange(int(frame_start), int(frame_end) + 1, dtype=np.float64)
    n = len(frames)

    def _eval_action(act: Any) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if act is None:
            return out
        for fc in get_key_fcurves(act):
            sk_name = extract_shapekey_name(fc.data_path)
            if not sk_name or sk_name.startswith(SEPARATOR_PREFIXES):
                continue
            vals = np.fromiter((fc.evaluate(float(fr)) for fr in frames), dtype=np.float64, count=n)
            # Skip strictly flat-zero curves to keep solver fast & clean
            if np.max(np.abs(vals)) < 1e-6:
                continue
            out[sk_name] = vals
        return out

    primary_curves = _eval_action(primary_action)
    lip_curves = _eval_action(lip_override_action) if lip_override_action is not None else {}

    # Merge: when a separate lip VMD Action is supplied, replace lip keys cleanly
    merged: dict[str, np.ndarray] = {}
    for k, v in primary_curves.items():
        if lip_curves and k in MMD_LIP_OVERRIDE_KEYS:
            continue
        merged[k] = v
    for k, v in lip_curves.items():
        merged[k] = v

    passthrough_names: set[str] = set()
    if passthrough_stylized_fx:
        passthrough_names |= set(STYLIZED_PASSTHROUGH_DEFAULT)
    if passthrough_stylized_mouth:
        passthrough_names |= set(STYLIZED_MOUTH_PASSTHROUGH)

    mmd_curves: dict[str, np.ndarray] = {}
    passthrough_curves: dict[str, np.ndarray] = {}
    for k, v in merged.items():
        if k in passthrough_names:
            passthrough_curves[k] = v
            # If user explicitly wants cat-mouth etc. passed through directly, don't double-drive ARKit
            if k in STYLIZED_MOUTH_PASSTHROUGH:
                continue
        mmd_curves[k] = v

    return frames, mmd_curves, passthrough_curves


def simplify_curve_rdp(frames: np.ndarray, values: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Iterative Ramer-Douglas-Peucker simplification on (frame, value) polyline.

    Preserves endpoints and exact value excursions within `tolerance`.
    """
    n = len(frames)
    if n <= 2 or tolerance <= 0.0:
        return frames, values

    # Normalize frame axis only for distance? Actually vertical (value) error is what matters for animation curves!
    # Vertical distance from linear interpolation between endpoints directly bounds blendshape error.
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True

    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        t_seg = frames[s + 1 : e]
        v_seg = values[s + 1 : e]
        alpha = (t_seg - frames[s]) / max(frames[e] - frames[s], 1e-9)
        interp = values[s] + alpha * (values[e] - values[s])
        errs = np.abs(v_seg - interp)
        rel_idx = int(np.argmax(errs))
        if errs[rel_idx] > tolerance:
            split = s + 1 + rel_idx
            keep[split] = True
            stack.append((s, split))
            stack.append((split, e))

    return frames[keep], values[keep]


def write_arkit_action(
    bpy_module: Any,
    mesh_obj: Any,
    action_name: str,
    frames: np.ndarray,
    arkit_curves: dict[str, np.ndarray],
    passthrough_curves: dict[str, np.ndarray] | None = None,
    simplify_tolerance: float = 0.0,
    write_zero_channels: bool = False,
    interpolation: str = "LINEAR",
) -> tuple[Any, dict[str, int]]:
    """Bake ARKit (+ optional stylized pass-through) curves into a dedicated Blender 5.x KEY Action.

    Returns (action, stats_dict).
    """
    sk = mesh_obj.data.shape_keys
    if sk is None:
        raise ValueError(f"Mesh '{mesh_obj.name}' has no shape keys.")

    kbs = sk.key_blocks

    # Reuse existing Action with the exact target name if present, else create new
    action = bpy_module.data.actions.get(action_name)
    if action is None:
        action = bpy_module.data.actions.new(name=action_name)
    action.use_fake_user = True

    if hasattr(action, "layers") and hasattr(action, "slots"):
        _, channelbag = ensure_key_slot_and_channelbag(action, sk)
        fcurves = channelbag.fcurves
    else:
        fcurves = action.fcurves

    # Clear existing F-Curves in this target action
    while len(fcurves) > 0:
        fcurves.remove(fcurves[-1])

    all_curves: dict[str, np.ndarray] = {}
    for ak in ARKIT_52:
        if ak in arkit_curves:
            all_curves[ak] = arkit_curves[ak]
    if passthrough_curves:
        for pk, pv in passthrough_curves.items():
            if pk not in all_curves:
                all_curves[pk] = pv

    written_channels = 0
    total_keys = 0
    missing_keys = 0

    for key_name, vals in all_curves.items():
        if key_name not in kbs:
            missing_keys += 1
            continue

        arr = np.asarray(vals, dtype=np.float64)
        if not write_zero_channels and float(np.max(np.abs(arr))) < 1e-4:
            continue

        if simplify_tolerance > 0.0:
            kf_frames, kf_vals = simplify_curve_rdp(frames, arr, simplify_tolerance)
        else:
            kf_frames, kf_vals = frames, arr

        data_path = f'key_blocks["{key_name}"].value'
        fc = fcurves.new(data_path=data_path, index=0)
        count = len(kf_frames)
        fc.keyframe_points.add(count)

        coords = np.empty(count * 2, dtype=np.float64)
        coords[0::2] = kf_frames
        coords[1::2] = kf_vals
        fc.keyframe_points.foreach_set("co", coords)

        # Set interpolation mode
        if interpolation == "BEZIER":
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
        else:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

        fc.update()
        written_channels += 1
        total_keys += count

    stats = {
        "written_channels": written_channels,
        "total_keyframes": total_keys,
        "missing_shape_keys": missing_keys,
        "frame_count": len(frames),
    }
    return action, stats

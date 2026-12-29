"""Exporters for Unity (.anim YAML, FBX), Unreal Engine 5 (FBX, Curve JSON, LiveLink CSV)."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Mapping

import numpy as np

from .action_io import assign_key_action, extract_shapekey_name, get_action_frame_range, get_key_fcurves, simplify_curve_rdp
from .constants import ARKIT_52


def _compute_monotone_slopes(times: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Fritsch-Carlson monotone cubic slopes so Unity splines never overshoot [0, 100]."""
    n = len(times)
    slopes = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return slopes, slopes

    dt = np.diff(times)
    dv = np.diff(values)
    secants = np.where(dt > 1e-9, dv / np.maximum(dt, 1e-9), 0.0)

    if n == 2:
        slopes[0] = secants[0]
        slopes[1] = secants[0]
        return slopes, slopes

    slopes[0] = secants[0]
    slopes[-1] = secants[-1]
    for i in range(1, n - 1):
        s0, s1 = secants[i - 1], secants[i]
        if s0 * s1 <= 0.0:
            slopes[i] = 0.0
        else:
            # Harmonic mean weighted by interval length
            w1 = 2.0 * dt[i] + dt[i - 1]
            w2 = dt[i] + 2.0 * dt[i - 1]
            slopes[i] = (w1 + w2) / (w1 / s0 + w2 / s1)

    return slopes, slopes


def export_unity_anim_yaml(
    filepath: str,
    clip_name: str,
    mesh_hierarchy_path: str,
    frames: np.ndarray,
    curves: Mapping[str, np.ndarray],
    fps: float = 30.0,
    loop_time: bool = False,
    simplify_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Write a native Unity YAML AnimationClip (.anim) driving SkinnedMeshRenderer blendShapes.

    Uses serializedVersion: 6 for universal compatibility across Unity 2019–2022 LTS & Unity 6.
    Values in [0, 1] are automatically converted to Unity's [0, 100] BlendShape range.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    if len(frames) == 0:
        raise ValueError("Cannot export Unity .anim with 0 frames.")

    fps = max(float(fps), 1.0)
    f0 = float(frames[0])
    times_all = (frames - f0) / fps
    stop_time = float(times_all[-1]) if len(times_all) > 1 else (1.0 / fps)

    lines: list[str] = [
        "%YAML 1.1",
        "%TAG !u! tag:unity3d.com,2011:",
        "--- !u!74 &7400000",
        "AnimationClip:",
        "  m_ObjectHideFlags: 0",
        "  m_CorrespondingSourceObject: {fileID: 0}",
        "  m_PrefabInstance: {fileID: 0}",
        "  m_PrefabAsset: {fileID: 0}",
        f"  m_Name: {clip_name}",
        "  serializedVersion: 6",
        "  m_Legacy: 0",
        "  m_Compressed: 0",
        "  m_UseHighQualityCurve: 1",
        "  m_RotationCurves: []",
        "  m_CompressedRotationCurves: []",
        "  m_EulerCurves: []",
        "  m_PositionCurves: []",
        "  m_ScaleCurves: []",
    ]

    active_items: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, raw_vals in curves.items():
        vals = np.asarray(raw_vals, dtype=np.float64)
        if float(np.max(np.abs(vals))) < 1e-5:
            continue
        if simplify_tolerance > 0.0:
            kf_frames, kf_vals = simplify_curve_rdp(frames, vals, simplify_tolerance)
            kf_times = (kf_frames - f0) / fps
        else:
            kf_times = times_all
            kf_vals = vals
        active_items.append((name, kf_times, np.clip(kf_vals, 0.0, 1.0) * 100.0))

    total_keys = 0
    if not active_items:
        lines.append("  m_FloatCurves: []")
    else:
        lines.append("  m_FloatCurves:")
        for name, kf_times, kf_vals_100 in active_items:
            in_slopes, out_slopes = _compute_monotone_slopes(kf_times, kf_vals_100)
            lines.extend([
                "  - curve:",
                "      serializedVersion: 2",
                "      m_Curve:",
            ])
            for t, v, s_in, s_out in zip(kf_times, kf_vals_100, in_slopes, out_slopes):
                lines.extend([
                    "      - serializedVersion: 3",
                    f"        time: {t:.6f}",
                    f"        value: {v:.4f}",
                    f"        inSlope: {s_in:.4f}",
                    f"        outSlope: {s_out:.4f}",
                    "        tangentMode: 136",
                    "        weightedMode: 0",
                    "        inWeight: 0.33333334",
                    "        outWeight: 0.33333334",
                ])
                total_keys += 1
            lines.extend([
                "      m_PreInfinity: 2",
                "      m_PostInfinity: 2",
                "      m_RotationOrder: 4",
                f"    attribute: blendShape.{name}",
                f"    path: {mesh_hierarchy_path}",
                "    classID: 137",
                "    script: {fileID: 0}",
            ])

    lines.extend([
        "  m_PPtrCurves: []",
        f"  m_SampleRate: {fps:g}",
        "  m_WrapMode: 0",
        "  m_Bounds:",
        "    m_Center: {x: 0, y: 0, z: 0}",
        "    m_Extent: {x: 0, y: 0, z: 0}",
        "  m_ClipBindingConstant:",
        "    genericBindings: []",
        "    pptrCurveMapping: []",
        "  m_AnimationClipSettings:",
        "    serializedVersion: 2",
        "    m_AdditiveReferencePoseClip: {fileID: 0}",
        "    m_AdditiveReferencePoseTime: 0",
        "    m_StartTime: 0",
        f"    m_StopTime: {stop_time:.6f}",
        "    m_OrientationOffsetY: 0",
        "    m_Level: 0",
        "    m_CycleOffset: 0",
        "    m_HasAdditiveReferencePose: 0",
        f"    m_LoopTime: {1 if loop_time else 0}",
        "    m_LoopBlend: 0",
        "    m_LoopBlendOrientation: 0",
        "    m_LoopBlendPositionY: 0",
        "    m_LoopBlendPositionXZ: 0",
        "    m_KeepOriginalOrientation: 0",
        "    m_KeepOriginalPositionY: 1",
        "    m_KeepOriginalPositionXZ: 0",
        "    m_HeightFromFeet: 0",
        "    m_Mirror: 0",
        "  m_EditorCurves: []",
        "  m_EulerEditorCurves: []",
        "  m_HasGenericRootTransform: 0",
        "  m_HasMotionFloatCurves: 0",
        "  m_Events: []",
        "",
    ])

    with open(filepath, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    return {
        "filepath": filepath,
        "channels": len(active_items),
        "keyframes": total_keys,
        "duration_sec": round(stop_time, 4),
    }


def export_curves_json(
    filepath: str,
    clip_name: str,
    frames: np.ndarray,
    curves: Mapping[str, np.ndarray],
    fps: float = 30.0,
    simplify_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Export engine-agnostic JSON curves (directly consumable by UE Editor Python importer)."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    f0 = float(frames[0]) if len(frames) else 0.0
    fps = max(float(fps), 1.0)

    serialized_curves: dict[str, list[list[float]]] = {}
    total_keys = 0
    for name, raw_vals in curves.items():
        vals = np.asarray(raw_vals, dtype=np.float64)
        if float(np.max(np.abs(vals))) < 1e-5:
            continue
        if simplify_tolerance > 0.0:
            kf_f, kf_v = simplify_curve_rdp(frames, vals, simplify_tolerance)
        else:
            kf_f, kf_v = frames, vals
        times = (kf_f - f0) / fps
        serialized_curves[name] = [
            [round(float(t), 6), round(float(np.clip(v, 0.0, 1.0)), 5)]
            for t, v in zip(times, kf_v)
        ]
        total_keys += len(kf_f)

    payload = {
        "format": "mmd_to_arkit_curves_v1",
        "clip_name": clip_name,
        "fps": fps,
        "frame_start": int(frames[0]) if len(frames) else 0,
        "frame_end": int(frames[-1]) if len(frames) else 0,
        "frame_count": len(frames),
        "duration_sec": round(float((frames[-1] - f0) / fps), 6) if len(frames) > 1 else 0.0,
        "curves": serialized_curves,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return {
        "filepath": filepath,
        "channels": len(serialized_curves),
        "keyframes": total_keys,
    }


def _to_pascal_case(camel_name: str) -> str:
    return camel_name[0].upper() + camel_name[1:] if camel_name else camel_name


def _frame_to_timecode(frame_idx: int, fps: int) -> str:
    fps_i = max(int(round(fps)), 1)
    ff = frame_idx % fps_i
    total_sec = frame_idx // fps_i
    ss = total_sec % 60
    mm = (total_sec // 60) % 60
    hh = total_sec // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}.000"


def export_livelink_csv(
    filepath: str,
    frames: np.ndarray,
    curves: Mapping[str, np.ndarray],
    fps: float = 30.0,
) -> dict[str, Any]:
    """Export Unreal Engine LiveLink Face compatible CSV (52 ARKit PascalCase columns)."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    n = len(frames)
    headers = ["Timecode", "BlendshapeCount"] + [_to_pascal_case(k) for k in ARKIT_52]
    zeros = np.zeros(n, dtype=np.float64)
    cols = [np.clip(np.asarray(curves.get(k, zeros), dtype=np.float64), 0.0, 1.0) for k in ARKIT_52]

    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(n):
            tc = _frame_to_timecode(i, int(round(fps)))
            row = [tc, len(ARKIT_52)] + [f"{cols[c][i]:.5f}" for c in range(len(ARKIT_52))]
            writer.writerow(row)

    return {"filepath": filepath, "frames": n, "channels": len(ARKIT_52)}


def sample_action_for_export(
    action: Any,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sample all shape-key curves from a Blender Action for direct .anim / JSON / CSV export."""
    f_start, f_end = get_action_frame_range([action])
    if frame_start is not None:
        f_start = int(frame_start)
    if frame_end is not None:
        f_end = int(frame_end)

    frames = np.arange(f_start, f_end + 1, dtype=np.float64)
    n = len(frames)
    curves: dict[str, np.ndarray] = {}
    for fc in get_key_fcurves(action):
        name = extract_shapekey_name(fc.data_path)
        if not name:
            continue
        vals = np.fromiter((fc.evaluate(float(fr)) for fr in frames), dtype=np.float64, count=n)
        curves[name] = vals
    return frames, curves


def _find_parent_armature(mesh_obj: Any) -> Any | None:
    if mesh_obj.parent and mesh_obj.parent.type == "ARMATURE":
        return mesh_obj.parent
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE" and mod.object is not None:
            return mod.object
    return None


def export_engine_fbx(
    bpy_module: Any,
    context: Any,
    filepath: str,
    mesh_obj: Any,
    arkit_action: Any,
    engine: str = "UNREAL",
    include_armature_anim: bool = True,
    frame_start: int | None = None,
    frame_end: int | None = None,
    bake_simplify: float = 0.0,
) -> dict[str, Any]:
    """Export clean MorphTarget/BlendShape FBX for Unreal Engine 5 or Unity.

    Safeguards:
    - Forces `use_mesh_modifiers=False` so DataTransfer/Subsurf modifiers NEVER strip ShapeKeys.
    - Temporarily isolates Mesh (+ parent Armature), binds `arkit_action`, sets exact frame range,
      and restores every selection/action/frame property in `finally:`.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    scene = context.scene
    armature = _find_parent_armature(mesh_obj)

    # Save current editor state
    prev_selected = list(context.selected_objects)
    prev_active = context.view_layer.objects.active
    prev_fstart = scene.frame_start
    prev_fend = scene.frame_end
    prev_fcur = scene.frame_current

    sk = mesh_obj.data.shape_keys
    prev_sk_action = sk.animation_data.action if (sk and sk.animation_data) else None
    prev_sk_slot = (
        getattr(sk.animation_data, "action_slot", None)
        if (sk and sk.animation_data)
        else None
    )
    prev_arm_action = (
        armature.animation_data.action
        if (armature and armature.animation_data)
        else None
    )
    prev_arm_slot = (
        getattr(armature.animation_data, "action_slot", None)
        if (armature and armature.animation_data)
        else None
    )

    # Save modifier render visibility so DataTransfer cannot interfere
    f_s, f_e = get_action_frame_range([arkit_action], fallback=(prev_fstart, prev_fend))
    if frame_start is not None:
        f_s = int(frame_start)
    if frame_end is not None:
        f_e = int(frame_end)

    try:
        # Select only target mesh + parent armature
        for o in context.selected_objects:
            o.select_set(False)
        mesh_obj.select_set(True)
        if armature is not None:
            armature.select_set(True)
            context.view_layer.objects.active = armature
            if not include_armature_anim and armature.animation_data:
                armature.animation_data.action = None
        else:
            context.view_layer.objects.active = mesh_obj

        assign_key_action(mesh_obj, arkit_action, reset_values=True)
        scene.frame_start = f_s
        scene.frame_end = f_e
        scene.frame_set(f_s)

        is_unreal = engine.upper() == "UNREAL"
        bpy_module.ops.export_scene.fbx(
            filepath=filepath,
            use_selection=True,
            object_types={"ARMATURE", "MESH"},
            global_scale=1.0,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_ALL" if is_unreal else "FBX_SCALE_UNITS",
            use_space_transform=True,
            bake_space_transform=False,
            axis_forward="-Y" if is_unreal else "-Z",
            axis_up="Z" if is_unreal else "Y",
            use_mesh_modifiers=False,
            use_mesh_modifiers_render=False,
            mesh_smooth_type="FACE",
            use_tspace=False,
            add_leaf_bones=False,
            primary_bone_axis="Y",
            secondary_bone_axis="X",
            use_armature_deform_only=False,
            bake_anim=True,
            bake_anim_use_all_bones=bool(include_armature_anim),
            bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False,
            bake_anim_force_startend_keying=True,
            bake_anim_step=1.0,
            bake_anim_simplify_factor=float(bake_simplify),
            path_mode="AUTO",
        )
    finally:
        # Restore state cleanly
        scene.frame_start = prev_fstart
        scene.frame_end = prev_fend

        if sk and sk.animation_data:
            sk.animation_data.action = prev_sk_action
            if hasattr(sk.animation_data, "action_slot") and prev_sk_slot is not None:
                sk.animation_data.action_slot = prev_sk_slot
        if armature and armature.animation_data:
            armature.animation_data.action = prev_arm_action
            if hasattr(armature.animation_data, "action_slot") and prev_arm_slot is not None:
                armature.animation_data.action_slot = prev_arm_slot

        for o in context.selected_objects:
            o.select_set(False)
        for o in prev_selected:
            if o.name in bpy_module.data.objects:
                o.select_set(True)
        context.view_layer.objects.active = prev_active
        scene.frame_set(prev_fcur)

    return {
        "filepath": filepath,
        "engine": engine.upper(),
        "frame_range": [f_s, f_e],
        "include_armature_anim": include_armature_anim,
    }

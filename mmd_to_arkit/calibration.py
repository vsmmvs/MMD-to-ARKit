"""Geometry-based NNLS auto-calibration (mouth/face) AND exact 3D eye-bone-to-ARKit
iris displacement calibration.

1. Facial ShapeKey Calibration:
   Solves bounded regularized NNLS on ΔV_mmd vs ΔV_arkit so mouth/brow excursions match
   the character's exact geometry.
2. Eye-Bone-to-ARKit Distance Calibration (v0.3):
   Rotates the actual shared iris vertices (vertex group Eye_L/Eye_R ∩ ARKit eyeLook*)
   around the exact Armature eye-bone pivot by a test angle (10°), and solves per-channel
   `deg_per_unit` for all 8 ARKit eyeLook* keys so ARKit moves the pupils by the EXACT
   same millimeter distance as the eye bones (zero shrinking, zero overshoot, zero cross-eye).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .constants import (
    ARKIT_52,
    ARKIT_SET,
    CALIBRATION_MOUTH_GROUPS,
    CALIBRATION_UPPER_GROUPS,
    MMD_ALIASES,
    MMD_BROW_KEYS,
    MMD_EYE_KEYS,
    MMD_MOUTH_KEYS,
)

EYE_LOOK_KEYS: tuple[str, ...] = (
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
)

EYE_BONE_CANDIDATES_LEFT: tuple[str, ...] = (
    "Eye_L", "eye.L", "Eye.L", "左目", "LeftEye", "J_Adj_L_FaceEye", "eye_L",
)
EYE_BONE_CANDIDATES_RIGHT: tuple[str, ...] = (
    "Eye_R", "eye.R", "Eye.R", "右目", "RightEye", "J_Adj_R_FaceEye", "eye_R",
)


@dataclass
class MappingProfile:
    """Complete mapping configuration from MMD morphs & eye bones to ARKit 52 weights."""

    profile_name: str = "Default Anime Full-Face"
    jaw_open_scale: float = 0.72
    semantic_map: dict[str, dict[str, float]] = field(default_factory=dict)
    geometry_map: dict[str, dict[str, float]] = field(default_factory=dict)
    fit_r2: dict[str, float] = field(default_factory=dict)
    empty_mmd_keys: list[str] = field(default_factory=list)
    anime_clamps: dict[str, float] = field(default_factory=dict)
    # Per-channel eye-bone rotation degrees equal to 1.0 ARKit eyeLook* weight (exact 1:1 distance!)
    eye_bone_deg_per_unit: dict[str, float] = field(default_factory=dict)
    eye_calibration_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "jaw_open_scale": self.jaw_open_scale,
            "semantic_map": self.semantic_map,
            "geometry_map": self.geometry_map,
            "fit_r2": self.fit_r2,
            "empty_mmd_keys": self.empty_mmd_keys,
            "anime_clamps": self.anime_clamps,
            "eye_bone_deg_per_unit": self.eye_bone_deg_per_unit,
            "eye_calibration_info": self.eye_calibration_info,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MappingProfile":
        return cls(
            profile_name=str(data.get("profile_name", "Custom Profile")),
            jaw_open_scale=float(data.get("jaw_open_scale", 0.72)),
            semantic_map={
                k: {ak: float(v) for ak, v in mapping.items() if ak in ARKIT_SET}
                for k, mapping in data.get("semantic_map", {}).items()
            },
            geometry_map={
                k: {ak: float(v) for ak, v in mapping.items() if ak in ARKIT_SET}
                for k, mapping in data.get("geometry_map", {}).items()
            },
            fit_r2={k: float(v) for k, v in data.get("fit_r2", {}).items()},
            empty_mmd_keys=list(data.get("empty_mmd_keys", [])),
            anime_clamps={
                k: float(v)
                for k, v in data.get("anime_clamps", {}).items()
                if k in ARKIT_SET
            },
            eye_bone_deg_per_unit={
                k: float(v)
                for k, v in data.get("eye_bone_deg_per_unit", {}).items()
                if k in EYE_LOOK_KEYS
            },
            eye_calibration_info=dict(data.get("eye_calibration_info", {})),
        )

    def save_json(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "MappingProfile":
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def build_effective_map(
        self,
        geometry_blend: float = 0.35,
        min_r2_for_geometry: float = 0.85,
        include_mouth: bool = True,
        include_eyes: bool = True,
        include_brows: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Fuse semantic articulation recipes with high-confidence geometry fits."""
        geometry_blend = float(np.clip(geometry_blend, 0.0, 1.0))
        mouth_set = set(MMD_MOUTH_KEYS)
        eye_set = set(MMD_EYE_KEYS)
        brow_set = set(MMD_BROW_KEYS)

        all_keys = set(self.semantic_map.keys()) | set(self.geometry_map.keys())
        effective: dict[str, dict[str, float]] = {}

        jaw_ratio = float(np.clip(self.jaw_open_scale / 0.72, 0.55, 1.45))

        for mmd_key in all_keys:
            if mmd_key in mouth_set and not include_mouth:
                continue
            if mmd_key in eye_set and not include_eyes:
                continue
            if mmd_key in brow_set and not include_brows:
                continue

            sem = dict(self.semantic_map.get(mmd_key, {}))
            if "jawOpen" in sem and mmd_key in mouth_set:
                sem["jawOpen"] = min(1.0, sem["jawOpen"] * jaw_ratio)

            geo = self.geometry_map.get(mmd_key)
            r2 = self.fit_r2.get(mmd_key, 0.0)

            if geo and r2 >= min_r2_for_geometry and geometry_blend > 0.0:
                local_blend = geometry_blend if mmd_key in mouth_set else geometry_blend * 0.4
                merged_keys = set(sem.keys()) | set(geo.keys())
                merged: dict[str, float] = {}
                for ak in merged_keys:
                    val = (1.0 - local_blend) * sem.get(ak, 0.0) + local_blend * geo.get(ak, 0.0)
                    if val >= 0.015:
                        merged[ak] = float(min(val, 1.15))
                if merged:
                    effective[mmd_key] = merged
            elif sem:
                effective[mmd_key] = sem
            elif geo:
                effective[mmd_key] = dict(geo)

        return effective


def load_default_profile() -> MappingProfile:
    preset_path = os.path.join(os.path.dirname(__file__), "presets", "default_anime.json")
    return MappingProfile.load_json(preset_path)


def resolve_mmd_key_name(raw_name: str) -> str:
    """Resolve common MMD Japanese morph name variants to canonical key name."""
    return MMD_ALIASES.get(raw_name, raw_name)


def solve_bounded_nnls(
    basis_matrix: np.ndarray,
    target_vec: np.ndarray,
    w_max: float = 1.15,
    l2_reg: float = 1e-3,
    l1_reg: float = 5e-4,
    max_iters: int = 1200,
) -> tuple[np.ndarray, float, float]:
    """FISTA projected gradient solver for bounded sparse non-negative least squares."""
    y_energy = float(np.dot(target_vec, target_vec))
    k = basis_matrix.shape[1]
    if y_energy < 1e-12 or k == 0:
        return np.zeros(k, dtype=np.float64), 0.0, 0.0

    ata = basis_matrix.T @ basis_matrix
    aty = basis_matrix.T @ target_vec
    hess = ata + (l2_reg * y_energy) * np.eye(k, dtype=np.float64)
    lip = float(np.linalg.norm(hess, 2)) + 1e-12
    step = 1.0 / lip
    l1_scaled = l1_reg * y_energy

    w = np.zeros(k, dtype=np.float64)
    z = w.copy()
    t = 1.0
    for _ in range(max_iters):
        grad = hess @ z - aty + l1_scaled
        w_next = np.clip(z - step * grad, 0.0, w_max)
        if np.max(np.abs(w_next - w)) < 1e-6:
            w = w_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = w_next + ((t - 1.0) / t_next) * (w_next - w)
        w = w_next
        t = t_next

    pred = basis_matrix @ w
    err = target_vec - pred
    r2 = float(1.0 - np.dot(err, err) / y_energy)
    denom = float(np.linalg.norm(pred) * np.sqrt(y_energy)) + 1e-12
    cos_sim = float(np.dot(pred, target_vec) / denom)
    return w, r2, cos_sim


def solve_eye_channel_deg_per_unit(
    basis_coords: np.ndarray,
    arkit_delta: np.ndarray,
    bone_weights: np.ndarray,
    bone_pivot_local: np.ndarray,
    axis: str,
    angle_rad: float,
) -> tuple[float | None, dict[str, Any]]:
    """Pure-NumPy solver matching rigid-body bone iris shift to an ARKit eyeLook* shape key.

    Automatically isolates the shared visible iris vertices (driven by BOTH the eye bone
    and the ARKit eyeLook shape key) so hidden back-of-head eye-FX geometry cannot pollute
    the calibration, then solves the least-squares scalar projection:
        w = <ΔV_bone(θ), ΔV_arkit> / ||ΔV_arkit||^2
        deg_per_unit = |θ_deg| / w
    """
    ak_mags = np.linalg.norm(arkit_delta, axis=1)
    max_ak = float(ak_mags.max()) if len(ak_mags) else 0.0
    if max_ak < 1e-6:
        return None, {}

    shared_mask = (bone_weights > 0.20) & (ak_mags > max_ak * 0.20)
    if int(shared_mask.sum()) < 4:
        return None, {}

    rel = basis_coords[shared_mask] - bone_pivot_local
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    if axis == "X":
        rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    elif axis == "Y":
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    else:  # "Z"
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    rotated = (rel @ rot.T) + bone_pivot_local
    d_bone = (rotated - basis_coords[shared_mask]) * bone_weights[shared_mask, None]
    d_ak = arkit_delta[shared_mask]

    db = d_bone.reshape(-1)
    da = d_ak.reshape(-1)
    dot_ba = float(np.dot(db, da))
    # If bone rotation axis was opposite sign on an unusual rig, auto-align sign and note it
    flipped = False
    if dot_ba < 0.0:
        d_bone = -d_bone
        db = -db
        dot_ba = -dot_ba
        flipped = True

    denom = float(np.dot(da, da)) + 1e-12
    w_for_angle = dot_ba / denom
    if w_for_angle < 1e-4:
        return None, {}

    cos_sim = float(dot_ba / (np.linalg.norm(db) * np.linalg.norm(da) + 1e-12))
    deg_per_unit = float(np.clip(abs(math.degrees(angle_rad)) / w_for_angle, 2.0, 35.0))
    bone_shift_mm = float(np.linalg.norm(d_bone.mean(axis=0)) * 1000.0)
    ak_shift_mm = float(np.linalg.norm(d_ak.mean(axis=0)) * 1000.0)
    iris_radius_mm = float(np.linalg.norm(rel, axis=1).mean() * 1000.0)

    meta = {
        "shared_verts": int(shared_mask.sum()),
        "iris_radius_mm": round(iris_radius_mm, 2),
        "bone_test_shift_mm": round(bone_shift_mm, 3),
        "arkit_1.0_shift_mm": round(ak_shift_mm, 3),
        "deg_per_unit": round(deg_per_unit, 2),
        "cos_sim": round(cos_sim, 4),
        "sign_flipped": flipped,
    }
    return deg_per_unit, meta


def _find_armature_for_mesh(mesh_obj: Any) -> Any | None:
    if mesh_obj.parent and mesh_obj.parent.type == "ARMATURE":
        return mesh_obj.parent
    for mod in getattr(mesh_obj, "modifiers", ()):
        if mod.type == "ARMATURE" and mod.object is not None:
            return mod.object
    return None


def calibrate_eye_bone_to_arkit(
    mesh_obj: Any,
    armature_obj: Any | None = None,
    basis_coords: np.ndarray | None = None,
    key_deltas: dict[str, np.ndarray] | None = None,
    test_angle_deg: float = 10.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measure exact per-channel bone rotation degrees matching 1.0 ARKit eyeLook* shift."""
    arm = armature_obj if armature_obj is not None else _find_armature_for_mesh(mesh_obj)
    sk = getattr(mesh_obj.data, "shape_keys", None)
    if arm is None or sk is None or "Basis" not in sk.key_blocks:
        return {}, {}

    kbs = sk.key_blocks
    n_verts = len(mesh_obj.data.vertices)
    if n_verts == 0:
        return {}, {}

    if basis_coords is None:
        buf = np.empty(n_verts * 3, dtype=np.float64)
        kbs["Basis"].data.foreach_get("co", buf)
        basis_coords = buf.reshape(n_verts, 3)

    vgroups = {vg.name: vg.index for vg in mesh_obj.vertex_groups}
    bones = arm.data.bones

    def _find_bone_and_vg(candidates: tuple[str, ...]) -> tuple[Any | None, int | None]:
        for name in candidates:
            if name in bones and name in vgroups:
                return bones[name], vgroups[name]
        return None, None

    left_bone, left_vg = _find_bone_and_vg(EYE_BONE_CANDIDATES_LEFT)
    right_bone, right_vg = _find_bone_and_vg(EYE_BONE_CANDIDATES_RIGHT)
    if left_bone is None and right_bone is None:
        return {}, {}

    mesh_inv = mesh_obj.matrix_world.inverted()
    arm_world = arm.matrix_world
    th = math.radians(test_angle_deg)

    deg_per_unit_map: dict[str, float] = {}
    meta_map: dict[str, Any] = {"test_angle_deg": test_angle_deg, "channels": {}}

    for side, bone, vg_idx in (("Left", left_bone, left_vg), ("Right", right_bone, right_vg)):
        if bone is None or vg_idx is None:
            continue

        # Extract vertex weights for this eye bone
        weights = np.zeros(n_verts, dtype=np.float64)
        for v in mesh_obj.data.vertices:
            for g in v.groups:
                if g.group == vg_idx:
                    weights[v.index] = g.weight
                    break

        pivot_local = np.array(mesh_inv @ (arm_world @ bone.head_local), dtype=np.float64)
        dir_specs = (
            ("X", -th, f"eyeLookUp{side}"),
            ("X", +th, f"eyeLookDown{side}"),
            ("Z", +th, "eyeLookOutLeft" if side == "Left" else "eyeLookInRight"),
            ("Z", -th, "eyeLookInLeft" if side == "Left" else "eyeLookOutRight"),
        )

        for axis, ang, ak_key in dir_specs:
            if ak_key not in kbs:
                continue
            if key_deltas is not None and ak_key in key_deltas:
                d_ak = key_deltas[ak_key]
            else:
                buf = np.empty(n_verts * 3, dtype=np.float64)
                kbs[ak_key].data.foreach_get("co", buf)
                d_ak = buf.reshape(n_verts, 3) - basis_coords

            dpu, meta = solve_eye_channel_deg_per_unit(
                basis_coords=basis_coords,
                arkit_delta=d_ak,
                bone_weights=weights,
                bone_pivot_local=pivot_local,
                axis=axis,
                angle_rad=ang,
            )
            if dpu is not None:
                deg_per_unit_map[ak_key] = round(dpu, 3)
                meta_map["channels"][ak_key] = meta

    if deg_per_unit_map:
        meta_map["bones"] = {
            "left": left_bone.name if left_bone else None,
            "right": right_bone.name if right_bone else None,
        }
    return deg_per_unit_map, meta_map


def _fit_region(
    basis_coords: np.ndarray,
    key_deltas: dict[str, np.ndarray],
    arkit_groups: tuple[tuple[str, tuple[str, ...]], ...],
    mmd_keys: tuple[str, ...],
) -> tuple[dict[str, dict[str, float]], dict[str, float], list[str]]:
    """Solve NNLS fit for a facial region (mouth or upper face)."""
    active_groups: list[tuple[str, tuple[str, ...]]] = []
    cols: list[np.ndarray] = []

    for gname, members in arkit_groups:
        d_sum = np.zeros_like(basis_coords)
        present = False
        for m in members:
            if m in key_deltas:
                d_sum += key_deltas[m]
                present = True
        if present and np.linalg.norm(d_sum) > 1e-6:
            active_groups.append((gname, members))
            cols.append(d_sum.reshape(-1))

    if not cols:
        return {}, {}, []

    basis_mat = np.column_stack(cols)
    geo_map: dict[str, dict[str, float]] = {}
    r2_map: dict[str, float] = {}
    empty_keys: list[str] = []

    for mmd_name in mmd_keys:
        if mmd_name not in key_deltas:
            continue
        y = key_deltas[mmd_name].reshape(-1)
        if np.linalg.norm(y) < 1e-6:
            empty_keys.append(mmd_name)
            continue

        w, r2, _ = solve_bounded_nnls(basis_mat, y)
        r2_map[mmd_name] = round(r2, 4)

        expanded: dict[str, float] = {}
        for idx, (_, members) in enumerate(active_groups):
            if w[idx] >= 0.03:
                for m in members:
                    expanded[m] = round(float(expanded.get(m, 0.0) + w[idx]), 4)
        if expanded:
            geo_map[mmd_name] = expanded

    return geo_map, r2_map, empty_keys


def measure_expression_travel(deltas):
    """Robust travel relative to blink on the same rig, independent of scene units.

    Use several vertices to reject isolated mesh errors. The least mobile side
    never determines a separate angular gain for one eye.
    """
    result = {}
    for key in ('eyeBlink', 'eyeSquint', 'cheekSquint', 'eyeWide', 'browOuterUp',
                'eyeLookIn', 'eyeLookOut', 'eyeLookUp', 'eyeLookDown'):
        travel = []
        for side in ('Left', 'Right'):
            delta = deltas.get(key + side)
            if delta is None:
                break
            lengths = np.linalg.norm(delta, axis=1)
            count = min(12, len(lengths))
            if not count:
                break
            travel.append(float(np.median(np.partition(lengths, -count)[-count:])))
        if len(travel) == 2 and np.isfinite(travel).all() and min(travel) > 0.:
            result[key] = sum(travel) * .5
    if 'eyeBlink' not in result:
        return {}
    return {k: round(v / result['eyeBlink'], 6) for k, v in result.items()}


def calibrate_from_mesh(
    mesh_obj: Any,
    base_profile: MappingProfile | None = None,
    armature_obj: Any | None = None,
) -> MappingProfile:
    """Auto-calibrate both facial MMD->ARKit weights AND exact 3D eye-bone-to-ARKit distance scales."""
    profile = base_profile if base_profile is not None else load_default_profile()
    result = MappingProfile.from_dict(profile.to_dict())
    result.profile_name = f"{mesh_obj.name} Calibrated"

    sk = getattr(mesh_obj.data, "shape_keys", None)
    if not sk or not sk.key_blocks:
        return result

    kbs = sk.key_blocks
    n_verts = len(mesh_obj.data.vertices)
    if n_verts == 0 or "Basis" not in kbs:
        return result

    def _read_co(kb: Any) -> np.ndarray:
        buf = np.empty(n_verts * 3, dtype=np.float64)
        kb.data.foreach_get("co", buf)
        return buf.reshape(n_verts, 3)

    basis = _read_co(kbs["Basis"])

    needed_names = set(ARKIT_52) | set(MMD_MOUTH_KEYS) | set(MMD_EYE_KEYS) | set(MMD_BROW_KEYS)
    key_deltas: dict[str, np.ndarray] = {}
    for name in needed_names:
        if name in kbs:
            key_deltas[name] = _read_co(kbs[name]) - basis

    mouth_geo, mouth_r2, mouth_empty = _fit_region(
        basis, key_deltas, CALIBRATION_MOUTH_GROUPS, MMD_MOUTH_KEYS
    )
    upper_geo, upper_r2, upper_empty = _fit_region(
        basis, key_deltas, CALIBRATION_UPPER_GROUPS, MMD_EYE_KEYS + MMD_BROW_KEYS
    )

    result.geometry_map = {**mouth_geo, **upper_geo}
    result.fit_r2 = {**mouth_r2, **upper_r2}
    result.empty_mmd_keys = sorted(set(mouth_empty + upper_empty))

    if "あ" in mouth_geo and mouth_r2.get("あ", 0.0) >= 0.85 and "jawOpen" in mouth_geo["あ"]:
        result.jaw_open_scale = round(float(mouth_geo["あ"]["jawOpen"]), 4)

    # Calibrate exact per-channel bone-angle-to-ARKit eyeLook* iris displacement mapping!
    eye_dpu, eye_meta = calibrate_eye_bone_to_arkit(
        mesh_obj=mesh_obj,
        armature_obj=armature_obj,
        basis_coords=basis,
        key_deltas=key_deltas,
        test_angle_deg=10.0,
    )
    result.eye_bone_deg_per_unit = eye_dpu
    result.eye_calibration_info = eye_meta
    result.eye_calibration_info['expression_travel'] = measure_expression_travel(key_deltas)

    return result

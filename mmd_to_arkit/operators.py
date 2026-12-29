"""Blender Operators for calibrating, converting (with eye-bone gaze), A/B previewing, and exporting."""

from __future__ import annotations

import json
import os
import time

import bpy
from bpy.props import EnumProperty, StringProperty

from .action_io import (
    assign_key_action,
    get_action_frame_range,
    sample_mmd_actions,
    write_arkit_action,
)
from .calibration import MappingProfile, calibrate_from_mesh, load_default_profile
from .constants import ARKIT_SET
from .exporters import (
    export_curves_json,
    export_engine_fbx,
    export_livelink_csv,
    export_unity_anim_yaml,
    sample_action_for_export,
)
from .gaze import read_armature_eye_angles, read_vmd_eye_angles
from .solver import solve_mmd_to_arkit
from .vocal import load_score, load_direction
from .framing import sample_framing


def _count_arkit_keys(obj) -> int:
    if obj is None or obj.type != "MESH" or not obj.data or not obj.data.shape_keys:
        return 0
    kbs = obj.data.shape_keys.key_blocks
    return sum(1 for k in ARKIT_SET if k in kbs)


def _find_best_arkit_mesh(context) -> bpy.types.Object | None:
    active = context.active_object
    if _count_arkit_keys(active) >= 10:
        return active
    best_obj = None
    best_cnt = 0
    for obj in context.scene.objects:
        cnt = _count_arkit_keys(obj)
        if cnt > best_cnt:
            best_cnt = cnt
            best_obj = obj
    return best_obj if best_cnt >= 10 else None


def _resolve_target_mesh(context) -> bpy.types.Object | None:
    props = context.scene.mmd2arkit
    if props.target_mesh and props.target_mesh.type == "MESH" and props.target_mesh.data.shape_keys:
        return props.target_mesh
    best = _find_best_arkit_mesh(context)
    if best is not None:
        props.target_mesh = best
        return best
    active = context.active_object
    if active and active.type == "MESH" and active.data.shape_keys:
        props.target_mesh = active
        return active
    return None


def _find_armature(mesh_obj) -> bpy.types.Object | None:
    if mesh_obj.parent and mesh_obj.parent.type == "ARMATURE":
        return mesh_obj.parent
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE" and mod.object is not None:
            return mod.object
    return None


def _get_active_profile(props) -> MappingProfile:
    if props.calibrated_profile_json:
        try:
            return MappingProfile.from_dict(json.loads(props.calibrated_profile_json))
        except Exception:
            pass
    return load_default_profile()


def _sanitize_filename(name: str) -> str:
    bad = '<>:"/\\|?*'
    out = "".join("_" if c in bad else c for c in name).strip()
    return out or "arkit_facial"


class MMD2ARKIT_OT_auto_detect(bpy.types.Operator):
    """自动识别带 ARKit 形态键的头部网格和当前 MMD Action"""

    bl_idname = "mmd2arkit.auto_detect"
    bl_label = "自动识别网格与动作"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.mmd2arkit
        mesh = _find_best_arkit_mesh(context)
        if mesh is None:
            self.report({"WARNING"}, "场景中未找到包含 ARKit 形态键的网格对象")
            return {"CANCELLED"}
        props.target_mesh = mesh

        sk = mesh.data.shape_keys
        arkit_count = sum(1 for k in ARKIT_SET if k in sk.key_blocks)
        if sk.animation_data and sk.animation_data.action:
            act = sk.animation_data.action
            if act != props.output_action:
                props.source_action = act

        arm = _find_armature(mesh)
        if arm and arm.animation_data and arm.animation_data.action:
            props.gaze_armature_action = arm.animation_data.action

        if props.source_action:
            f_s, f_e = get_action_frame_range([props.source_action, props.lip_action])
            props.frame_start = f_s
            props.frame_end = f_e

        self.report({"INFO"}, f"已锁定网格 '{mesh.name}'（检测到 {arkit_count}/52 个 ARKit 形态键）")
        return {"FINISHED"}


class MMD2ARKIT_OT_calibrate(bpy.types.Operator):
    """基于当前网格的 MMD 与 ARKit 顶点位移自动标定专属映射参数"""

    bl_idname = "mmd2arkit.calibrate"
    bl_label = "自动标定角色形态键"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.mmd2arkit
        mesh = _resolve_target_mesh(context)
        if mesh is None:
            self.report({"ERROR"}, "请先选择包含形态键的目标头部网格")
            return {"CANCELLED"}

        t0 = time.perf_counter()
        arm = _find_armature(mesh)
        profile = calibrate_from_mesh(mesh, base_profile=load_default_profile(), armature_obj=arm)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        props.calibrated_profile_json = json.dumps(profile.to_dict(), ensure_ascii=False)
        high_r2 = sum(1 for v in profile.fit_r2.values() if v >= 0.85)
        empty_cnt = len(profile.empty_mmd_keys)
        props.calibration_summary = (
            f"已标定 {mesh.name}: jawScale={profile.jaw_open_scale:.3f}, "
            f"高拟合={high_r2}/{len(profile.fit_r2)}, 空键补全={empty_cnt}"
        )
        dpu = profile.eye_bone_deg_per_unit
        if dpu:
            out_d = 0.5 * (dpu.get("eyeLookOutLeft", 10.0) + dpu.get("eyeLookOutRight", 10.0))
            in_d = 0.5 * (dpu.get("eyeLookInLeft", 10.0) + dpu.get("eyeLookInRight", 10.0))
            up_d = 0.5 * (dpu.get("eyeLookUpLeft", 8.0) + dpu.get("eyeLookUpRight", 8.0))
            dn_d = 0.5 * (dpu.get("eyeLookDownLeft", 7.0) + dpu.get("eyeLookDownRight", 7.0))
            props.eye_calibration_summary = (
                f"眼骨1:1标定 {len(dpu)}/8轨: Out={out_d:.1f}° In={in_d:.1f}° Up={up_d:.1f}° Dn={dn_d:.1f}°"
            )
        else:
            props.eye_calibration_summary = "未检测到眼骨/权重组（使用兜底角度）"

        self.report({"INFO"}, f"标定完成 ({elapsed_ms:.0f} ms) | {props.calibration_summary} | {props.eye_calibration_summary}")
        return {"FINISHED"}


class MMD2ARKIT_OT_save_profile(bpy.types.Operator):
    """将当前标定 Profile 保存为 JSON 文件"""

    bl_idname = "mmd2arkit.save_profile"
    bl_label = "保存标定配置 (.json)"

    filepath: StringProperty(subtype="FILE_PATH", default="character_profile.json")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        mesh = _resolve_target_mesh(context)
        if mesh:
            self.filepath = f"{_sanitize_filename(mesh.name)}_mmd2arkit.json"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        props = context.scene.mmd2arkit
        profile = _get_active_profile(props)
        path = bpy.path.abspath(self.filepath)
        if not path.lower().endswith(".json"):
            path += ".json"
        profile.save_json(path)
        self.report({"INFO"}, f"已保存标定配置至: {path}")
        return {"FINISHED"}


class MMD2ARKIT_OT_load_profile(bpy.types.Operator):
    """加载已保存的角色标定 JSON 配置"""

    bl_idname = "mmd2arkit.load_profile"
    bl_label = "加载标定配置 (.json)"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        props = context.scene.mmd2arkit
        path = bpy.path.abspath(self.filepath)
        profile = MappingProfile.load_json(path)
        props.calibrated_profile_json = json.dumps(profile.to_dict(), ensure_ascii=False)
        props.calibration_summary = (
            f"已加载: {profile.profile_name} (jawScale={profile.jaw_open_scale:.3f})"
        )
        self.report({"INFO"}, f"已加载标定配置: {os.path.basename(path)}")
        return {"FINISHED"}


class MMD2ARKIT_OT_apply_preset(bpy.types.Operator):
    """应用快捷生动度风格预设"""

    bl_idname = "mmd2arkit.apply_preset"
    bl_label = "应用风格预设"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        items=[
            ("IDOL", "活力偶像", "真·面捕级歌唱活力：亮眼、语调挑眉、饱满嘴部收放对比与俏皮微嘴角"),
            ("DIALOGUE", "自然对话", "日常台词表现：清晰抿唇辅音、自然眼神扫视与柔和眉眼语调"),
            ("ANIME_CLEAN", "克制二次元", "偏稳重二次元风格，更强轮廓钳制、克制微歪嘴"),
            ("LIVELINK_RICH", "强面捕动态", "拉满 iPhone LiveLink 面捕级动态张力与非对称表现"),
        ]
    )

    def execute(self, context):
        p = context.scene.mmd2arkit
        if self.preset == "IDOL":
            p.performance_strength = 0.85
            p.capture_strength = 0.85
            p.dynamics_strength = 0.78
            p.mouth_contrast = 0.74
            p.bilabial_strength = 0.65
            p.coarticulation_strength = 0.52
            p.jaw_freq = 7.8
            p.lip_freq = 8.4
            p.eye_gaze_strength = 1.00
            p.eye_lid_gaze_tracking = 0.85
            p.eye_dynamics_strength = 0.88
            p.eye_vocal_coupling = 0.65
            p.eye_saccade_strength = 0.55
            p.prosody_brow_strength = 0.72
            p.emotion_coupling_strength = 0.82
            p.asymmetry_strength = 0.58
            p.micro_motion_strength = 0.48
            p.micro_expression_strength = 0.82
            p.anime_restraint = 0.68
        elif self.preset == "DIALOGUE":
            p.performance_strength = 0.7
            p.capture_strength = 0.95
            p.dynamics_strength = 0.76
            p.mouth_contrast = 0.62
            p.bilabial_strength = 0.75
            p.coarticulation_strength = 0.58
            p.jaw_freq = 7.2
            p.lip_freq = 7.8
            p.eye_gaze_strength = 1.00
            p.eye_lid_gaze_tracking = 0.82
            p.eye_dynamics_strength = 0.85
            p.eye_vocal_coupling = 0.45
            p.eye_saccade_strength = 0.60
            p.prosody_brow_strength = 0.62
            p.emotion_coupling_strength = 0.72
            p.asymmetry_strength = 0.52
            p.micro_motion_strength = 0.42
            p.micro_expression_strength = 0.76
            p.anime_restraint = 0.75
        elif self.preset == "ANIME_CLEAN":
            p.performance_strength = 0.4
            p.capture_strength = 0.45
            p.dynamics_strength = 0.72
            p.mouth_contrast = 0.45
            p.bilabial_strength = 0.50
            p.coarticulation_strength = 0.72
            p.eye_gaze_strength = 1.00
            p.eye_lid_gaze_tracking = 0.72
            p.eye_dynamics_strength = 0.78
            p.eye_vocal_coupling = 0.40
            p.eye_saccade_strength = 0.35
            p.prosody_brow_strength = 0.48
            p.emotion_coupling_strength = 0.65
            p.asymmetry_strength = 0.35
            p.micro_motion_strength = 0.25
            p.micro_expression_strength = 0.45
            p.anime_restraint = 0.88
        elif self.preset == "LIVELINK_RICH":
            p.performance_strength = 1.0
            p.capture_strength = 1.0
            p.dynamics_strength = 0.86
            p.mouth_contrast = 0.78
            p.bilabial_strength = 0.78
            p.coarticulation_strength = 0.85
            p.eye_gaze_strength = 1.15
            p.eye_lid_gaze_tracking = 0.92
            p.eye_dynamics_strength = 0.92
            p.eye_vocal_coupling = 0.78
            p.eye_saccade_strength = 0.70
            p.prosody_brow_strength = 0.85
            p.emotion_coupling_strength = 0.90
            p.asymmetry_strength = 0.70
            p.micro_motion_strength = 0.60
            p.micro_expression_strength = 0.95
            p.anime_restraint = 0.52

        self.report({"INFO"}, f"已应用预设: {self.preset}")
        return {"FINISHED"}


class MMD2ARKIT_OT_convert(bpy.types.Operator):
    """将 MMD 整脸/口型 Action (+ 眼骨视线) 升维烘焙为生动的 ARKit 52 动画曲线"""

    bl_idname = "mmd2arkit.convert"
    bl_label = "生成 / 更新 ARKit 整脸动画"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        t0 = time.perf_counter()
        props = context.scene.mmd2arkit
        mesh = _resolve_target_mesh(context)
        if mesh is None:
            self.report({"ERROR"}, "请先选择包含 ARKit 形态键的目标头部网格")
            return {"CANCELLED"}

        src = props.source_action
        if src is None:
            sk = mesh.data.shape_keys
            if sk.animation_data and sk.animation_data.action:
                src = sk.animation_data.action
                props.source_action = src

        lip = props.lip_action
        if src is None and lip is None:
            self.report({"ERROR"}, "请先选择主表情 Action 或口型覆盖 Action")
            return {"CANCELLED"}

        if props.auto_frame_range:
            f_start, f_end = get_action_frame_range(
                [src, lip],
                fallback=(context.scene.frame_start, context.scene.frame_end),
            )
            props.frame_start = f_start
            props.frame_end = f_end
        else:
            f_start = int(props.frame_start)
            f_end = int(max(props.frame_end, f_start + 1))

        fps = float(context.scene.render.fps) / max(float(context.scene.render.fps_base), 1e-6)
        profile = _get_active_profile(props)
        cfg = props.to_solver_config()

        frames, mmd_curves, passthrough_curves = sample_mmd_actions(
            primary_action=src,
            lip_override_action=lip,
            frame_start=f_start,
            frame_end=f_end,
            passthrough_stylized_fx=props.passthrough_stylized_fx,
            passthrough_stylized_mouth=props.passthrough_stylized_mouth,
        )

        if not mmd_curves and not passthrough_curves:
            self.report({"WARNING"}, "选定帧范围内未检测到非零 MMD 形态键曲线")
            return {"CANCELLED"}

        # Extract exact physical eye-bone angles (deg) -> mapped via per-channel bone-distance calibration
        gaze_angles_deg = None
        gaze_tag = "扫视"
        if props.include_eyes and props.gaze_source == "VMD_FILE" and props.gaze_vmd_path.strip():
            vmd_abs = bpy.path.abspath(props.gaze_vmd_path.strip())
            if os.path.isfile(vmd_abs):
                yaw_d, pitch_up_d, gstats = read_vmd_eye_angles(
                    vmd_abs,
                    frames,
                    frame_scale=1.0,
                    invert_x=props.gaze_invert_x,
                    invert_y=props.gaze_invert_y,
                )
                gaze_angles_deg = (yaw_d, pitch_up_d)
                cal_flag = "1:1等距" if (props.use_eye_bone_calibration and profile.eye_bone_deg_per_unit) else "兜底角"
                gaze_tag = f"VMD眼骨{gstats['master_keys']}f/{cal_flag}"
            else:
                self.report({"WARNING"}, f"未找到眼骨 VMD 文件: {vmd_abs}，回退至程序化眼神扫视")
        elif props.include_eyes and props.gaze_source == "ARMATURE":
            arm = _find_armature(mesh)
            arm_act = props.gaze_armature_action
            if arm_act is None and arm and arm.animation_data:
                arm_act = arm.animation_data.action
            if arm and arm_act:
                yaw_d, pitch_up_d, gstats = read_armature_eye_angles(
                    arm,
                    arm_act,
                    frames,
                    invert_x=props.gaze_invert_x,
                    invert_y=props.gaze_invert_y,
                )
                if gstats.get("bones_found"):
                    gaze_angles_deg = (yaw_d, pitch_up_d)
                    gaze_tag = f"骨架眼骨({','.join(gstats['bones_found'])})"

        vocal_score = direction = None
        if (props.vocal_path.strip() and cfg.vocal_strength > 0. and cfg.phrase_expression > 0.
                and cfg.include_eyes and cfg.include_mouth and cfg.natural_brow_gaze
                and min(cfg.eye_gaze_strength, cfg.performance_strength, cfg.capture_strength,
                        cfg.emotion_coupling_strength) > 0.):
            if (gaze_angles_deg is None or not any(abs(axis).max() > .001 for axis in gaze_angles_deg)
                    or len(frames) < max(5, round(.65 * fps))):
                self.report({"WARNING"}, "演唱联动需要有效眼骨视线及至少 0.65 秒动作，本次按原映射生成")
            else:
                try:
                    path = bpy.path.abspath(props.vocal_path.strip())
                    seconds = (frames - props.vocal_start) / fps
                    vocal_score = load_score(path, seconds)
                    if cfg.active_attention or cfg.phrase_character:
                        direction = load_direction(path, seconds)
                        if direction is not None:
                            gaze_tag += "/表演编排"
                except (ValueError, OSError) as exc:
                    self.report({"ERROR"}, f"无法读取人声或情绪文件，请检查格式和路径 {exc}")
                    return {"CANCELLED"}
                if vocal_score[0].max() == 0.:
                    self.report({"WARNING"}, "选定帧范围内无人声，请核对音频起始帧")
                else:
                    gaze_tag += "/演唱联动"

        framing = None
        if cfg.distance_strength > 0.:
            try:
                framing = sample_framing(context, _find_armature(mesh), frames)
                gaze_tag += "/景别自适应"
            except ValueError as exc:
                self.report({"WARNING"}, f"{exc}，本次跳过远近景自适应")

        arkit_curves = solve_mmd_to_arkit(
            framing=framing,
            vocal_score=vocal_score,
            direction=direction,
            mmd_curves=mmd_curves,
            fps=fps,
            profile=profile,
            config=cfg,
            gaze_angles_deg=gaze_angles_deg,
            write_eye_look_curves=props.write_eye_look_curves,
        )

        base_name = src.name if src else lip.name
        out_name = props.output_action_name.strip() or f"{base_name}_ARKit"

        out_action, stats = write_arkit_action(
            bpy_module=bpy,
            mesh_obj=mesh,
            action_name=out_name,
            frames=frames,
            arkit_curves=arkit_curves,
            passthrough_curves=passthrough_curves,
            simplify_tolerance=props.simplify_tolerance,
            write_zero_channels=props.write_zero_channels,
            interpolation=props.curve_interpolation,
        )

        props.output_action = out_action
        assign_key_action(mesh, out_action, reset_values=True)
        context.scene.frame_set(context.scene.frame_current, subframe=context.scene.frame_subframe)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pt_cnt = len(passthrough_curves)
        props.last_stats = (
            f"{out_action.name} | {stats['written_channels']} 轨"
            f"(透传{pt_cnt}/{gaze_tag}) | {stats['total_keyframes']} 帧点 | "
            f"{f_start}-{f_end}f | {elapsed_ms:.0f}ms"
        )
        self.report({"INFO"}, f"ARKit 动画生成成功: {props.last_stats}")
        return {"FINISHED"}


class MMD2ARKIT_OT_preview_switch(bpy.types.Operator):
    """一键在原始 MMD 动画与生成的 ARKit 动画之间切换预览"""

    bl_idname = "mmd2arkit.preview_switch"
    bl_label = "切换 A/B 预览"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(
        items=[
            ("MMD", "预览原 MMD", "切换到原始 MMD 表情 Action"),
            ("ARKIT", "预览生成 ARKit", "切换到烘焙生成的 ARKit Action"),
        ]
    )

    def execute(self, context):
        props = context.scene.mmd2arkit
        mesh = _resolve_target_mesh(context)
        if mesh is None:
            self.report({"ERROR"}, "未找到目标网格")
            return {"CANCELLED"}

        target = props.source_action if self.mode == "MMD" else props.output_action
        if target is None:
            self.report({"WARNING"}, f"尚未指定或生成 {'原 MMD' if self.mode == 'MMD' else 'ARKit'} Action")
            return {"CANCELLED"}

        assign_key_action(mesh, target, reset_values=True)
        context.scene.frame_set(context.scene.frame_current, subframe=context.scene.frame_subframe)
        self.report({"INFO"}, f"已切换至 {self.mode} 预览: {target.name}")
        return {"FINISHED"}


class MMD2ARKIT_OT_export(bpy.types.Operator):
    """将生成的 ARKit 动画导出为 Unity 或 Unreal Engine 资产"""

    bl_idname = "mmd2arkit.export"
    bl_label = "导出 ARKit 动画曲线"

    def execute(self, context):
        props = context.scene.mmd2arkit
        mesh = _resolve_target_mesh(context)
        if mesh is None:
            self.report({"ERROR"}, "请先选择目标头部网格")
            return {"CANCELLED"}

        action = props.output_action
        if action is None and mesh.data.shape_keys.animation_data:
            action = mesh.data.shape_keys.animation_data.action
        if action is None:
            self.report({"ERROR"}, "请先生成 ARKit 动画 Action")
            return {"CANCELLED"}

        out_dir = bpy.path.abspath(props.export_dir)
        if not out_dir or out_dir.startswith("//"):
            out_dir = os.path.join(os.path.expanduser("~"), "mmd2arkit_exports")
        os.makedirs(out_dir, exist_ok=True)

        prefix = _sanitize_filename(props.export_filename.strip() or action.name)
        scene_fps = float(context.scene.render.fps) / max(float(context.scene.render.fps_base), 1e-6)
        fps = props.export_fps if props.export_fps > 0.0 else scene_fps

        f_s = None if props.auto_frame_range else int(props.frame_start)
        f_e = None if props.auto_frame_range else int(props.frame_end)

        if props.export_target == "UNITY_ANIM":
            frames, curves = sample_action_for_export(action, f_s, f_e)
            mesh_path = props.unity_mesh_path.strip() or mesh.name
            filepath = os.path.join(out_dir, f"{prefix}.anim")
            res = export_unity_anim_yaml(
                filepath=filepath,
                clip_name=prefix,
                mesh_hierarchy_path=mesh_path,
                frames=frames,
                curves=curves,
                fps=fps,
                loop_time=props.export_loop,
                simplify_tolerance=props.simplify_tolerance,
            )
            self.report(
                {"INFO"},
                f"已导出 Unity .anim: {res['filepath']} ({res['channels']} 轨, {res['duration_sec']}s)",
            )
        elif props.export_target == "UNITY_FBX":
            filepath = os.path.join(out_dir, f"{prefix}_Unity.fbx")
            res = export_engine_fbx(
                bpy_module=bpy,
                context=context,
                filepath=filepath,
                mesh_obj=mesh,
                arkit_action=action,
                engine="UNITY",
                include_armature_anim=props.fbx_include_armature_anim,
                frame_start=f_s,
                frame_end=f_e,
            )
            self.report({"INFO"}, f"已导出 Unity FBX: {res['filepath']}")
        elif props.export_target == "UE_FBX":
            filepath = os.path.join(out_dir, f"{prefix}_UE5.fbx")
            res = export_engine_fbx(
                bpy_module=bpy,
                context=context,
                filepath=filepath,
                mesh_obj=mesh,
                arkit_action=action,
                engine="UNREAL",
                include_armature_anim=props.fbx_include_armature_anim,
                frame_start=f_s,
                frame_end=f_e,
            )
            self.report({"INFO"}, f"已导出 UE5 FBX: {res['filepath']}")
        elif props.export_target == "UE_JSON_CSV":
            frames, curves = sample_action_for_export(action, f_s, f_e)
            json_path = os.path.join(out_dir, f"{prefix}.json")
            csv_path = os.path.join(out_dir, f"{prefix}_livelink.csv")
            r_json = export_curves_json(
                filepath=json_path,
                clip_name=prefix,
                frames=frames,
                curves=curves,
                fps=fps,
                simplify_tolerance=props.simplify_tolerance,
            )
            export_livelink_csv(filepath=csv_path, frames=frames, curves=curves, fps=fps)
            self.report(
                {"INFO"},
                f"已导出 JSON + LiveLink CSV ({r_json['channels']} 轨) 至: {out_dir}",
            )

        return {"FINISHED"}


CLASSES = (
    MMD2ARKIT_OT_auto_detect,
    MMD2ARKIT_OT_calibrate,
    MMD2ARKIT_OT_save_profile,
    MMD2ARKIT_OT_load_profile,
    MMD2ARKIT_OT_apply_preset,
    MMD2ARKIT_OT_convert,
    MMD2ARKIT_OT_preview_switch,
    MMD2ARKIT_OT_export,
)

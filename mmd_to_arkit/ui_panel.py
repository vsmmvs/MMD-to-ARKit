"""3D Viewport N-Panel UI for MMD -> ARKit Facial Uplifter."""

from __future__ import annotations

import bpy


class MMD2ARKIT_PT_main(bpy.types.Panel):
    bl_label = "MMD → ARKit 整脸生动化"
    bl_idname = "MMD2ARKIT_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MMD→ARKit"

    def draw(self, context):
        layout = self.layout
        p = context.scene.mmd2arkit

        # 1. Target & Source Actions
        box = layout.box()
        row = box.row(align=True)
        row.label(text="1. 网格与输入动作", icon="MESH_DATA")
        row.operator("mmd2arkit.auto_detect", text="自动识别", icon="VIEWZOOM")

        box.prop(p, "target_mesh")
        box.prop(p, "source_action")
        box.prop(p, "lip_action")

        row = box.row(align=True)
        row.prop(p, "auto_frame_range")
        if not p.auto_frame_range:
            sub = box.row(align=True)
            sub.prop(p, "frame_start")
            sub.prop(p, "frame_end")

        # 1b. Eye Gaze Source (MMD 両目 Bone / Armature / Procedural)
        gbox = layout.box()
        gbox.label(text="眼珠视线来源（MMD 眼骨 → ARKit）", icon="HIDE_OFF")
        gbox.prop(p, "gaze_source", text="")
        if p.gaze_source == "VMD_FILE":
            gbox.prop(p, "gaze_vmd_path")
        elif p.gaze_source == "ARMATURE":
            gbox.prop(p, "gaze_armature_action")
        gbox.prop(p, "write_eye_look_curves")
        gbox.prop(p, "use_eye_bone_calibration")
        if p.gaze_source != "PROCEDURAL":
            if not p.use_eye_bone_calibration:
                gbox.prop(p, "gaze_max_yaw_deg")
            row = gbox.row(align=True)
            row.prop(p, "gaze_invert_x", toggle=True)
            row.prop(p, "gaze_invert_y", toggle=True)

        # 2. Calibration & Scope
        box = layout.box()
        box.label(text="2. 角色标定与映射范围", icon="MOD_DATA_TRANSFER")
        row = box.row(align=True)
        row.operator("mmd2arkit.calibrate", icon="EYEDROPPER")
        row.operator("mmd2arkit.save_profile", text="", icon="EXPORT")
        row.operator("mmd2arkit.load_profile", text="", icon="IMPORT")

        info_row = box.row()
        info_row.scale_y = 0.85
        info_row.label(text=p.calibration_summary, icon="INFO")
        eye_row = box.row()
        eye_row.scale_y = 0.85
        eye_row.label(text=p.eye_calibration_summary, icon="HIDE_OFF")
        box.prop(p, "geometry_blend", slider=True)

        row = box.row(align=True)
        row.prop(p, "include_mouth", toggle=True)
        row.prop(p, "include_eyes", toggle=True)
        row.prop(p, "include_brows", toggle=True)
        col = box.column(align=True)
        col.prop(p, "passthrough_stylized_fx")
        col.prop(p, "passthrough_stylized_mouth")

        # 3. Liveliness Presets & Sliders
        box = layout.box()
        box.label(text="3. 表情与时序", icon="FORCE_HARMONIC")
        row = box.row(align=True)
        op = row.operator("mmd2arkit.apply_preset", text="活力偶像")
        op.preset = "IDOL"
        op = row.operator("mmd2arkit.apply_preset", text="自然对话")
        op.preset = "DIALOGUE"
        row = box.row(align=True)
        op = row.operator("mmd2arkit.apply_preset", text="克制二次元")
        op.preset = "ANIME_CLEAN"
        op = row.operator("mmd2arkit.apply_preset", text="强面捕")
        op.preset = "LIVELINK_RICH"

        col = box.column(align=True)
        col.prop(p, "performance_strength", slider=True)
        row = col.row()
        row.enabled = p.performance_strength > 0.0
        row.prop(p, "capture_strength", slider=True)
        row = col.row()
        row.enabled = p.capture_strength > 0.0 and p.performance_strength > 0.0
        row.prop(p, "natural_brow_gaze")
        col.prop(p, "dynamics_strength", slider=True)
        col.prop(p, "mouth_contrast", slider=True)
        col.prop(p, "bilabial_strength", slider=True)
        col.prop(p, "coarticulation_strength", slider=True)
        col.separator(factor=0.4)
        col.prop(p, "eye_gaze_strength", slider=True)
        col.prop(p, "eye_lid_gaze_tracking", slider=True)
        row = col.row()
        row.enabled = (p.include_eyes and p.natural_brow_gaze and p.capture_strength > 0.0
                       and p.performance_strength > 0.0 and p.eye_dynamics_strength > 0.0
                       and p.eye_lid_gaze_tracking > 0.0 and p.eye_gaze_strength > 0.0)
        row.prop(p, "gaze_lid_link", slider=True)
        relax = col.row()
        relax.enabled = row.enabled and p.gaze_lid_link > 0.
        relax.prop(p, "fixation_relax", slider=True)
        response = col.row()
        response.enabled = relax.enabled and p.fixation_relax > 0.
        response.prop(p, "gaze_response", slider=True)
        attention = col.column(align=True)
        attention.enabled = relax.enabled
        attention.prop(p, "expression_fit", slider=True)
        attention.prop(p, "active_attention", slider=True)
        focus = col.row()
        focus.enabled = (relax.enabled and p.fixation_relax > 0. and p.include_mouth
                         and p.micro_expression_strength > 0.)
        focus.prop(p, "held_focus", slider=True)
        continuity = col.row()
        continuity.enabled = relax.enabled and p.fixation_relax > 0.
        continuity.prop(p, "stable_blink")
        col.prop(p, "eye_dynamics_strength", slider=True)
        col.prop(p, "eye_vocal_coupling", slider=True)
        col.prop(p, "eye_saccade_strength", slider=True)
        col.separator(factor=0.4)
        col.prop(p, "prosody_brow_strength", slider=True)
        col.prop(p, "emotion_coupling_strength", slider=True)
        emotion = col.row()
        emotion.enabled = (p.include_eyes and p.include_mouth and p.natural_brow_gaze
                           and p.performance_strength > 0. and p.capture_strength > 0.
                           and p.emotion_coupling_strength > 0. and p.eye_gaze_strength > 0.)
        emotion.prop(p, "phrase_expression", slider=True)
        song = col.column(align=True)
        song.enabled = emotion.enabled and p.phrase_expression > 0.
        song.prop(p, "phrase_detail", slider=True)
        song.prop(p, "vocal_path")
        if p.vocal_path.strip():
            song.prop(p, "vocal_start")
            song.prop(p, "vocal_strength", slider=True)
            acting = song.row()
            acting.enabled = p.vocal_strength > 0.
            acting.prop(p, "phrase_character", slider=True)
            singing = song.row()
            singing.enabled = p.vocal_strength > 0.
            singing.prop(p, "singing_detail", slider=True)
        col.prop(p, "adaptive_expression")
        if p.adaptive_expression:
            adaptive = col.column(align=True)
            adaptive.prop(p, "distance_strength", slider=True)
            accent = adaptive.row()
            accent.enabled = bool(p.vocal_path.strip() and song.enabled and p.vocal_strength > 0.
                                  and p.distance_strength > 0.)
            accent.prop(p, "distance_smile")
            if not context.scene.camera:
                adaptive.label(text="未设置场景相机，将跳过增强", icon="INFO")
            else:
                adaptive.label(text="镜头或舞蹈改动后请重新生成", icon="CAMERA_DATA")
        col.prop(p, "asymmetry_strength", slider=True)
        col.prop(p, "micro_motion_strength", slider=True)
        col.prop(p, "micro_expression_strength", slider=True)
        col.prop(p, "anime_restraint", slider=True)
        col.prop(p, "random_seed")

        # Advanced collapsible section
        adv_row = box.row()
        adv_row.prop(
            p,
            "show_advanced",
            icon="TRIA_DOWN" if p.show_advanced else "TRIA_RIGHT",
            emboss=False,
        )
        if p.show_advanced:
            acol = box.column(align=True)
            row = acol.row(align=True)
            row.prop(p, "jaw_freq")
            row.prop(p, "jaw_damping")
            row = acol.row(align=True)
            row.prop(p, "lip_freq")
            row.prop(p, "lip_damping")
            row = acol.row(align=True)
            row.prop(p, "brow_freq")
            row.prop(p, "eye_blink_rebound")
            acol.separator(factor=0.4)
            acol.prop(p, "simplify_tolerance")
            acol.prop(p, "curve_interpolation")
            acol.prop(p, "write_zero_channels")

        # 4. Bake & A/B Preview
        box = layout.box()
        box.label(text="4. 烘焙与 A/B 对比", icon="ACTION")
        box.prop(p, "output_action_name")

        big = box.row()
        big.scale_y = 1.4
        big.operator("mmd2arkit.convert", icon="PLAY")

        active_act = None
        if p.target_mesh and p.target_mesh.data.shape_keys and p.target_mesh.data.shape_keys.animation_data:
            active_act = p.target_mesh.data.shape_keys.animation_data.action

        ab = box.row(align=True)
        op_mmd = ab.operator(
            "mmd2arkit.preview_switch",
            text="预览原 MMD",
            depress=(active_act is not None and active_act == p.source_action),
        )
        op_mmd.mode = "MMD"
        op_ak = ab.operator(
            "mmd2arkit.preview_switch",
            text="预览 ARKit",
            depress=(active_act is not None and active_act == p.output_action),
        )
        op_ak.mode = "ARKIT"

        if p.last_stats:
            st = box.row()
            st.scale_y = 0.85
            st.label(text=p.last_stats, icon="CHECKMARK")

        # 5. Export to Unity / Unreal Engine
        box = layout.box()
        box.label(text="5. 导出至 Unity / UE", icon="EXPORT")
        box.prop(p, "export_target", text="")
        box.prop(p, "export_dir")
        box.prop(p, "export_filename")

        if p.export_target == "UNITY_ANIM":
            box.prop(p, "unity_mesh_path")
            row = box.row(align=True)
            row.prop(p, "export_fps")
            row.prop(p, "export_loop", toggle=True)
        elif p.export_target in ("UNITY_FBX", "UE_FBX"):
            box.prop(p, "fbx_include_armature_anim")
        elif p.export_target == "UE_JSON_CSV":
            box.prop(p, "export_fps")

        exp = box.row()
        exp.scale_y = 1.25
        exp.operator("mmd2arkit.export", icon="FILE_TICK")


CLASSES = (MMD2ARKIT_PT_main,)

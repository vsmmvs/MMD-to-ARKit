"""Blender PropertyGroups for MMD -> ARKit Facial Uplifter (v0.2)."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .solver import SolverConfig


def _poll_shapekey_mesh(self, obj):
    return obj is not None and obj.type == "MESH" and obj.data is not None and obj.data.shape_keys is not None


class MMD2ARKitSettings(bpy.types.PropertyGroup):
    # --- Target & Source Actions ---
    target_mesh: PointerProperty(
        name="目标头部网格",
        description="同时包含 MMD 与 ARKit 形态键的角色头部网格（如 Body）",
        type=bpy.types.Object,
        poll=_poll_shapekey_mesh,
    )
    source_action: PointerProperty(
        name="主表情 Action",
        description="mmd_tools 导入的 MMD 表情/口型 Action（保留原动作不被覆盖）",
        type=bpy.types.Action,
    )
    lip_action: PointerProperty(
        name="口型覆盖 Action (可选)",
        description="如果舞蹈表情与独立口型(如 ノン 口型 VMD)分开导入，可在此指定口型 Action，自动替换主 Action 的 あいうえお",
        type=bpy.types.Action,
    )
    output_action: PointerProperty(
        name="已生成 ARKit Action",
        description="最近一次烘焙生成的 ARKit 52 动画 Action",
        type=bpy.types.Action,
    )
    output_action_name: StringProperty(
        name="输出 Action 名",
        description="留空则自动命名为 <主表情Action>_ARKit",
        default="",
    )

    # --- Eye Gaze Source (MMD 両目 Bone / Armature Eye Bone / Procedural) ---
    gaze_source: EnumProperty(
        name="眼珠转动来源",
        description="MMD 舞蹈的眼珠转动默认储存在骨骼(両目/左目/右目)而非表情键中",
        items=[
            ("PROCEDURAL", "程序化自然眼神扫视", "无眼骨输入时自动生成带注视停顿的清晰眼神扫视"),
            ("VMD_FILE", "读取舞蹈 VMD 眼骨 (両目)", "直接从 MMD 舞蹈 .vmd 解析 両目/左目/右目 旋转（无需骨架同名）"),
            ("ARMATURE", "读取骨架 Action 眼骨", "从角色 Armature 的 Action 读取 両目/左目/右目/Eye_L/Eye_R 旋转"),
        ],
        default="PROCEDURAL",
    )
    gaze_vmd_path: StringProperty(
        name="舞蹈 VMD 路径",
        description="包含 両目 / 左目 / 右目 骨骼动画的 MMD .vmd 文件",
        subtype="FILE_PATH",
        default="",
    )
    gaze_armature_action: PointerProperty(
        name="骨架动作 Action",
        description="留空则自动读取父级 Armature 当前绑定的 Action",
        type=bpy.types.Action,
    )
    write_eye_look_curves: BoolProperty(
        name="写入 ARKit eyeLook 眼珠形态键",
        description="开启后驱动 eyeLookUp/Down/In/Out；若引擎里仍由眼骨转眼球可关闭此项（仅保留眼睑与眉毛跟随，防止双倍转眼）",
        default=True,
    )
    use_eye_bone_calibration: BoolProperty(
        name="按眼骨实测位移 1:1 映射 eyeLook",
        description="自动使用标定得到的 8 通道独立角度比例，让 ARKit 眼珠位移距离与骨骼转动保持一致（防变小/变大/斗鸡眼）",
        default=True,
    )
    gaze_max_yaw_deg: FloatProperty(
        name="兜底满值偏航角 (°)",
        description="仅当未标定眼骨位移时的兜底参考角（已标定时自动使用各方向精确角度）",
        default=10.0,
        min=3.0,
        max=35.0,
    )
    gaze_invert_x: BoolProperty(name="反转水平视线", default=False)
    gaze_invert_y: BoolProperty(name="反转垂直视线", default=False)

    # --- Frame Range ---
    auto_frame_range: BoolProperty(
        name="自动识别帧范围",
        description="自动按输入 Action 的首尾关键帧范围烘焙",
        default=True,
    )
    frame_start: IntProperty(name="起始帧", default=1, min=0)
    frame_end: IntProperty(name="结束帧", default=250, min=1)

    # --- Calibration ---
    calibrated_profile_json: StringProperty(name="标定缓存", default="")
    calibration_summary: StringProperty(name="标定状态", default="未标定（使用默认二次元预设）")
    eye_calibration_summary: StringProperty(name="眼骨位移标定状态", default="未标定眼骨位移（请点自动标定）")
    geometry_blend: FloatProperty(
        name="几何标定权重",
        description="0 = 纯二次元语义分解；1 = 尽量贴合本模型几何拟合结果（推荐 0.30~0.45）",
        default=0.35,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )

    # --- Mapping Scope ---
    include_mouth: BoolProperty(name="嘴部与下巴", default=True)
    include_eyes: BoolProperty(name="眼睛与眼神", default=True)
    include_brows: BoolProperty(name="眉毛表情", default=True)
    passthrough_stylized_fx: BoolProperty(
        name="透传二次元特效键",
        description="保留星目/はぁと/青ざめ/がーん/高光等 ARKit 无法表达的二次元特效键曲线",
        default=True,
    )
    passthrough_stylized_mouth: BoolProperty(
        name="透传猫嘴等风格口型 (ω/ω□)",
        description="开启后 ω 与 ω□ 直接保留原 MMD 网格曲线，不再转为 ARKit 近似",
        default=False,
    )

    # --- Liveliness Engine (v0.2) ---
    expression_fit: FloatProperty(
        name="角色眼周适配",
        description="按已标定的变形行程，让下睑分担弱脸颊的笑意。旧配置请先重新标定",
        default=0., min=0., max=1.,
    )
    active_attention: FloatProperty(
        name="主动注视",
        description="让双眼提前转向并带动眼睑，可读取演唱文件中的注视提示。保留眼骨时只调眼睑",
        default=0., min=0., max=1.,
    )
    phrase_character: FloatProperty(
        name="乐句性格",
        description="根据演唱提示区分俏皮、明亮、绽放和轻柔。没有分句标注时使用人声强弱和情绪",
        default=0., min=0., max=1.,
    )
    gaze_response: FloatProperty(
        name="视线落定与眼睑",
        description="在写入视线时柔化双眼行程末端。转视后下睑轻收再松开，持续闭眼时脸颊跟随发声。需要有效眼骨视线",
        default=0., min=0., max=1.,
    )
    phrase_detail: FloatProperty(
        name="乐句起落",
        description="稀疏重音前眉心先起，嘴角和脸颊稍后跟随。保留原强眉姿，左右时差受不对称强度控制",
        default=0., min=0., max=1.,
    )
    singing_detail: FloatProperty(
        name="演唱轻重与收尾",
        description="人声收尾时轻收下颌并保留脸颊余韵。开启景别自适应后，按剩余行程分配远景笑容增量",
        default=0., min=0., max=1.,
    )
    adaptive_expression: BoolProperty(
        name="远近景自适应表情", default=False,
        description="烘焙时逐帧读取场景相机和左右眼骨，远景加强表情，近景保持原幅度。更改机位后请重新生成",
    )
    distance_strength: FloatProperty(
        name="远景增强", default=1., min=0., max=1.,
        description="控制远景嘴角、脸颊和眉眼的额外幅度，不改变眼球视线。0 关闭",
    )
    distance_smile: BoolProperty(
        name="重音笑眼", default=True,
        description="在远景持续笑意和人声重音重合时允许短暂闭眼笑，避开原有眨眼和单眼动作",
    )
    vocal_path: StringProperty(
        name="人声与歌词",
        description="选择人声重音及歌词情绪 JSON，或 16 位 PCM 人声 WAV（只分析重音）。留空恢复 v0.13.0",
        subtype="FILE_PATH", default="",
    )
    vocal_start: FloatProperty(
        name="音频起始帧",
        description="歌曲 0 秒对应的场景帧，整曲与截取片段使用相同起点",
        default=1., precision=2,
    )
    vocal_strength: FloatProperty(
        name="演唱表现力",
        description="结合实际人声重音与手动歌词情绪提示调整眉心、眼周和嘴角。0 恢复 v0.13.0",
        default=1., min=0., max=1.,
    )
    phrase_expression: FloatProperty(
        name="乐句情绪联动",
        description="在有视线的乐句重音上协调眉心、嘴角和下眼皮，不改变眼珠位置。设为 0 恢复 v0.12.0",
        min=0.0,
        max=1.0,
        default=1.0,
    )
    stable_blink: BoolProperty(
        name="眨眼衔接",
        description="半眨眼时保持视线，缓和转视时自动收眼的左右落差。关闭并将乐句情绪联动调至 0 恢复 v0.11.0",
        default=True,
    )
    held_focus: FloatProperty(
        name="长注视对焦",
        description="有发音的稳定注视中，双眼向原目标内侧微调一次，眼睑轻收再放松。与乐句情绪联动均设为 0 并关闭眨眼衔接恢复 v0.10.0",
        default=1.0,
        min=0.0,
        max=1.0,
    )
    fixation_relax: FloatProperty(
        name="注视放松",
        description="减少自动瞪眼和回望幅度，稳定双眼注视，按原眨眼深浅调整睁眼速度。设为 0 恢复 v0.9.0",
        default=1.0,
        min=0.0,
        max=1.0,
    )
    gaze_lid_link: FloatProperty(
        name="眼球与眼皮联动",
        description="让转视更利落，上看时眼皮稍晚抬起，回落和重新注视时自然放松。设为 0 恢复 v0.8.0",
        default=1.0,
        min=0.0,
        max=1.0,
    )
    natural_brow_gaze: BoolProperty(
        name="自然眉眼",
        description="眉心跟随乐句，眉尾跟随持续视线。短眨眼保留注视，关闭可还原 v0.7.0",
        default=True,
    )
    capture_strength: FloatProperty(
        name="真人面捕参考",
        description="按真人朗读统计调整元音、嘴角、短眨眼和眉眼联动。0 使用 v0.6.0，受表演时序总控",
        default=0.85, min=0.0, max=1.0, subtype="FACTOR",
    )
    performance_strength: FloatProperty(
        name="表演时序",
        description="保留半睁眼的视线，按视线转移、睁眼和发音重音错开眉眼、嘴角和脸颊。0 恢复 v0.5.1 时序",
        default=0.85, min=0.0, max=1.0, subtype="FACTOR",
    )
    dynamics_strength: FloatProperty(
        name="分层弹簧动力学",
        description="节拍锁定的下巴/嘴唇/嘴角/眉毛分层弹性惯性",
        default=0.78,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    mouth_contrast: FloatProperty(
        name="口型张合对比与长音绽放",
        description="增强咬字张合清晰度，并在拖长音/重拍时充分绽放口型",
        default=0.72,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    bilabial_strength: FloatProperty(
        name="乐句起止抿唇闭口",
        description="仅在真正停顿换气（≥0.16s静音）后的起音与收尾触发一次自然抿唇，不在音节间抽搐",
        default=0.65,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    coarticulation_strength: FloatProperty(
        name="协同发音柔化度",
        description="越低口型越跟拍锐利；越高越柔和连贯（默认 0.55 兼顾清晰咬字与防鬼畜）",
        default=0.55,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    eye_gaze_strength: FloatProperty(
        name="眼珠位移倍率",
        description="1.0 使用标定行程，实际位移受闭眼和形态键上限影响；>1.0 适度夸大二次元眼珠动作",
        default=1.00,
        min=0.0,
        max=1.8,
    )
    eye_lid_gaze_tracking: FloatProperty(
        name="眼睑与眉毛视线跟随",
        description="向上看自动睁大与挑眉，向下看上眼睑自然下垂，大转眼带轻眨眼",
        default=0.95,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    eye_dynamics_strength: FloatProperty(
        name="眨眼惯性与回弹",
        description="快闭慢开眼睑包络、眨眼微回弹与眉眼协同",
        default=0.90,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    eye_vocal_coupling: FloatProperty(
        name="发声高潮眼神发亮",
        description="歌唱/重拍峰值时 eyeWide 眼神发亮与笑意下睑联动",
        default=0.90,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    eye_saccade_strength: FloatProperty(
        name="眼神自然扫视/微颤",
        description="未接眼骨时生成清晰自然扫视；已接眼骨时叠加细微活人注视微颤",
        default=0.65,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    prosody_brow_strength: FloatProperty(
        name="语调自动挑眉表演",
        description="VMD 没 K 眉毛时，按乐句起伏与重拍自动生成带高低眉差的活人眉眼表现",
        default=0.88,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    emotion_coupling_strength: FloatProperty(
        name="情绪×口型整脸耦合",
        description="读取 MMD 笑い/にこり/怒り/困る 等情绪动态调制笑肌、嘴角与眼神",
        default=0.80,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    asymmetry_strength: FloatProperty(
        name="活人微非对称与俏皮嘴角",
        description="自然左右高低眉、单侧笑角(Smirk)游走与眨眼微错位（保留单眼 Wink）",
        default=0.65,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    micro_motion_strength: FloatProperty(
        name="嘴部/下巴微歪动态",
        description="发声期间随笑角联动的轻微 mouthLeft/Right 与 jawLeft/Right 活人动态",
        default=0.45,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    micro_expression_strength: FloatProperty(
        name="真人微表情事件层",
        description="稀疏合成换气前兆、转眼轻眨、长时间侧看后回望、专注微眯下睑、句尾微嘟收口与俏皮轻皱鼻",
        default=0.78,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    anime_restraint: FloatProperty(
        name="二次元防油腻钳制",
        description="限制皱鼻/撅嘴/过度下巴前伸等写实通道上限，保持干净二次元脸型",
        default=0.68,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    random_seed: IntProperty(
        name="随机种子",
        description="固定种子保证每次烘焙的非对称微动完全可复现",
        default=42,
        min=0,
        max=999999,
    )

    # --- Advanced Dynamics & Bake Options ---
    show_advanced: BoolProperty(name="高级物理与烘焙设置", default=False)
    jaw_freq: FloatProperty(name="下巴响应速度 (Hz)", default=7.8, min=1.5, max=15.0)
    jaw_damping: FloatProperty(name="下巴阻尼", default=0.96, min=0.5, max=2.0)
    lip_freq: FloatProperty(name="唇形协同速度 (Hz)", default=8.4, min=1.5, max=15.0)
    lip_damping: FloatProperty(name="嘴唇阻尼", default=0.95, min=0.5, max=2.0)
    brow_freq: FloatProperty(name="眉毛从容速度 (Hz)", default=1.8, min=0.5, max=8.0)
    eye_blink_rebound: FloatProperty(name="眨眼回弹幅度", default=0.08, min=0.0, max=0.20)

    simplify_tolerance: FloatProperty(
        name="关键帧抽帧容差",
        description="0 = 逐帧精确烘焙（推荐导入引擎）；>0（如 0.002）自动精简冗余关键帧方便手修",
        default=0.0,
        min=0.0,
        max=0.05,
        precision=4,
    )
    write_zero_channels: BoolProperty(
        name="写入全 52 通道（含零曲线）",
        description="勾选后即使某通道全程为 0 也写入 F-Curve，适合严格 52 轨管线",
        default=False,
    )
    curve_interpolation: EnumProperty(
        name="曲线插值",
        items=[
            ("LINEAR", "线性 (逐帧烘焙推荐)", "逐帧采样最稳且文件小"),
            ("BEZIER", "平滑贝塞尔 (抽帧手修推荐)", "配合抽帧容差方便在曲线编辑器二创"),
        ],
        default="LINEAR",
    )

    # --- Runtime Status ---
    last_stats: StringProperty(name="上次烘焙统计", default="")

    # --- Export Settings ---
    export_target: EnumProperty(
        name="导出格式",
        items=[
            ("UNITY_ANIM", "Unity 原生 .anim (纯表情曲线推荐)", "直接生成 Unity AnimationClip YAML，无需重导 FBX"),
            ("UNITY_FBX", "Unity FBX (模型+骨骼+ARKit曲线)", "强制关闭 Apply Modifiers 导出含 BlendShape 动画的 FBX"),
            ("UE_FBX", "Unreal Engine 5 FBX (Morph Target)", "UE5 坐标系与无叶骨骼预设，导出 ARKit Morph Target 曲线"),
            ("UE_JSON_CSV", "UE / 通用 JSON + LiveLink CSV", "导出高精度 JSON（配 UE Python 脚本）与 LiveLink Face CSV"),
        ],
        default="UNITY_ANIM",
    )
    export_dir: StringProperty(name="导出目录", subtype="DIR_PATH", default="//arkit_exports/")
    export_filename: StringProperty(name="文件名前缀", description="留空则使用输出 Action 名称", default="")
    unity_mesh_path: StringProperty(
        name="Unity 网格路径",
        description="Unity Hierarchy 中相对 Animator 根节点的路径，留空自动使用网格对象名（如 Body）",
        default="",
    )
    export_fps: FloatProperty(name="导出帧率 (FPS)", default=30.0, min=0.0, max=120.0)
    export_loop: BoolProperty(name="Unity 循环播放 (Loop)", default=False)
    fbx_include_armature_anim: BoolProperty(
        name="FBX 同时导出骨骼舞蹈动画",
        description="关闭时仅导出面部 ARKit 动画与静止骨架",
        default=True,
    )

    def to_solver_config(self) -> SolverConfig:
        return SolverConfig(
            include_mouth=self.include_mouth,
            include_eyes=self.include_eyes,
            include_brows=self.include_brows,
            geometry_blend=self.geometry_blend,
            use_eye_bone_calibration=self.use_eye_bone_calibration,
            gaze_fallback_max_yaw_deg=self.gaze_max_yaw_deg,
            held_focus=self.held_focus,
            stable_blink=self.stable_blink,
            phrase_expression=self.phrase_expression,
            gaze_response=self.gaze_response,
            expression_fit=self.expression_fit,
            active_attention=self.active_attention,
            phrase_character=self.phrase_character,
            phrase_detail=self.phrase_detail,
            singing_detail=self.singing_detail,
            vocal_strength=self.vocal_strength,
            distance_strength=self.distance_strength if self.adaptive_expression else 0.,
            distance_smile=self.distance_smile,
            fixation_relax=self.fixation_relax,
            gaze_lid_link=self.gaze_lid_link,
            natural_brow_gaze=self.natural_brow_gaze,
            capture_strength=self.capture_strength,
            performance_strength=self.performance_strength,
            dynamics_strength=self.dynamics_strength,
            jaw_freq=self.jaw_freq,
            jaw_damping=self.jaw_damping,
            lip_freq=self.lip_freq,
            lip_damping=self.lip_damping,
            brow_freq=self.brow_freq,
            mouth_contrast=self.mouth_contrast,
            coarticulation_strength=self.coarticulation_strength,
            bilabial_strength=self.bilabial_strength,
            eye_dynamics_strength=self.eye_dynamics_strength,
            eye_blink_rebound=self.eye_blink_rebound,
            eye_gaze_strength=self.eye_gaze_strength,
            eye_lid_gaze_tracking=self.eye_lid_gaze_tracking,
            eye_saccade_strength=self.eye_saccade_strength,
            eye_vocal_coupling=self.eye_vocal_coupling,
            prosody_brow_strength=self.prosody_brow_strength,
            emotion_coupling_strength=self.emotion_coupling_strength,
            asymmetry_strength=self.asymmetry_strength,
            micro_motion_strength=self.micro_motion_strength,
            micro_expression_strength=self.micro_expression_strength,
            random_seed=self.random_seed,
            anime_restraint=self.anime_restraint,
        )

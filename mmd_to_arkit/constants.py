"""Standard ARKit 52 blendshape names, MMD morph catalogs, and channel groupings."""

from __future__ import annotations

# Apple ARKit 52 canonical blendshapes (camelCase, matching standard PerfectSync / LiveLink / Unity)
ARKIT_52: tuple[str, ...] = (
    # Brows (5)
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "browOuterUpLeft",
    "browOuterUpRight",
    # Eyes (14)
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    # Cheeks & Nose (5)
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    # Jaw (4)
    "jawOpen",
    "jawForward",
    "jawLeft",
    "jawRight",
    # Mouth (23)
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthRollUpper",
    "mouthRollLower",
    "mouthShrugUpper",
    "mouthShrugLower",
    "mouthClose",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    # Tongue (1)
    "tongueOut",
)

ARKIT_INDEX: dict[str, int] = {name: i for i, name in enumerate(ARKIT_52)}
ARKIT_SET: frozenset[str] = frozenset(ARKIT_52)

# ARKit Left/Right symmetric channel pairs for organic micro-asymmetry & phase offset
ARKIT_LR_PAIRS: tuple[tuple[str, str], ...] = (
    ("browDownLeft", "browDownRight"),
    ("browOuterUpLeft", "browOuterUpRight"),
    ("eyeLookUpLeft", "eyeLookUpRight"),
    ("eyeLookDownLeft", "eyeLookDownRight"),
    ("eyeLookInLeft", "eyeLookInRight"),
    ("eyeLookOutLeft", "eyeLookOutRight"),
    ("eyeBlinkLeft", "eyeBlinkRight"),
    ("eyeSquintLeft", "eyeSquintRight"),
    ("eyeWideLeft", "eyeWideRight"),
    ("cheekSquintLeft", "cheekSquintRight"),
    ("noseSneerLeft", "noseSneerRight"),
    ("mouthSmileLeft", "mouthSmileRight"),
    ("mouthFrownLeft", "mouthFrownRight"),
    ("mouthDimpleLeft", "mouthDimpleRight"),
    ("mouthUpperUpLeft", "mouthUpperUpRight"),
    ("mouthLowerDownLeft", "mouthLowerDownRight"),
    ("mouthPressLeft", "mouthPressRight"),
    ("mouthStretchLeft", "mouthStretchRight"),
)

# Functional ARKit dynamics groups
GROUP_JAW: tuple[str, ...] = ("jawOpen", "jawForward", "jawLeft", "jawRight")
GROUP_LIP_CORE: tuple[str, ...] = (
    "mouthFunnel",
    "mouthPucker",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthLeft",
    "mouthRight",
    "tongueOut",
)
GROUP_LIP_CORNER: tuple[str, ...] = (
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
)
GROUP_LIP_SEAL: tuple[str, ...] = (
    "mouthClose",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthRollUpper",
    "mouthRollLower",
    "mouthShrugUpper",
    "mouthShrugLower",
)
GROUP_EYE_BLINK: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
)
GROUP_EYE_LOOK: tuple[str, ...] = (
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
)
GROUP_BROW: tuple[str, ...] = (
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "browOuterUpLeft",
    "browOuterUpRight",
)

# MMD Lip-sync vowel & mouth keys (replaced when an optional Lip Override Action is provided)
MMD_LIP_OVERRIDE_KEYS: frozenset[str] = frozenset({
    "あ", "あ２", "あ2", "あ３", "あ４",
    "い", "い２", "い2",
    "う", "う２", "う2",
    "え", "え２", "え2",
    "お", "お２", "お2",
    "ワ", "▲", "∧", "□", "ω□",
})

# Standard MMD morph categories
MMD_MOUTH_KEYS: tuple[str, ...] = (
    "あ", "い", "う", "え", "お",
    "▲", "∧", "□", "ワ", "ω", "ω□",
    "にやり", "にやり２", "にっこり", "ぺろっ",
    "口角上げ", "口角下げ", "口横広げ",
)

MMD_EYE_KEYS: tuple[str, ...] = (
    "まばたき", "笑い", "ウィンク", "ウィンク右",
    "ウィンク２", "ｳｨﾝｸ２右", "ウィンク２右",
    "なごみ", "はぅ", "びっくり", "じと目", "ｷﾘｯ", "キリッ",
)

MMD_BROW_KEYS: tuple[str, ...] = (
    "真面目", "困る", "にこり", "怒り",
    "上", "下", "左上", "右上", "左下", "右下",
)

# Common MMD morph name aliases -> canonical MMD name used in semantic recipes
MMD_ALIASES: dict[str, str] = {
    "あ２": "あ",
    "あ2": "あ",
    "あ３": "あ",
    "あ４": "あ",
    "い２": "い",
    "い2": "い",
    "う２": "う",
    "う2": "う",
    "え２": "え",
    "え2": "え",
    "お２": "お",
    "お2": "お",
    "笑い2": "笑い",
    "笑い２": "笑い",
    "ｳｨﾝｸ": "ウィンク",
    "ｳｨﾝｸ右": "ウィンク右",
    "ウィンク2": "ウィンク２",
    "ｳｨﾝｸ2": "ウィンク２",
    "ｳｨﾝｸ２": "ウィンク２",
    "ウィンク2右": "ｳｨﾝｸ２右",
    "ウィンク２右": "ｳｨﾝｸ２右",
    "ｳｨﾝｸ2右": "ｳｨﾝｸ２右",
    "キリッ": "ｷﾘｯ",
    "ｷﾘｯ２": "ｷﾘｯ",
    "困る2": "困る",
    "困る２": "困る",
    "にやり2": "にやり２",
    "にやり3": "にやり２",
    "ω口": "ω□",
    "半目": "じと目",
}

# Stylized anime FX keys that ARKit cannot geometrically represent -> pass through untouched when enabled
STYLIZED_PASSTHROUGH_DEFAULT: frozenset[str] = frozenset({
    "はちゅ目",
    "星目",
    "はぁと",
    "瞳小",
    "光下",
    "恐ろしい子！",
    "ハイライト消",
    "がーん",
    "青ざめ",
    "highlight_down_Left",
    "highlight_down_Right",
    "highlight_rotate_Left",
    "highlight_rotate_Right",
    "highlight_scale_Left",
    "highlight_scale_Right",
    "guruguru",
    "cheek 1",
    "cheek 2",
    "cheek 3",
    "dark circle",
    "黑",
    "怒",
})

# Optional mouth-shape stylized pass-through keys (user can choose ARKit approximation vs pure anime mesh)
STYLIZED_MOUTH_PASSTHROUGH: frozenset[str] = frozenset({
    "ω",
    "ω□",
})

# ARKit mouth channels used in geometry calibration
CALIBRATION_MOUTH_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("jawOpen", ("jawOpen",)),
    ("jawForward", ("jawForward",)),
    ("mouthFunnel", ("mouthFunnel",)),
    ("mouthPucker", ("mouthPucker",)),
    ("mouthRollUpper", ("mouthRollUpper",)),
    ("mouthRollLower", ("mouthRollLower",)),
    ("mouthShrugUpper", ("mouthShrugUpper",)),
    ("mouthShrugLower", ("mouthShrugLower",)),
    ("mouthClose", ("mouthClose",)),
    ("mouthSmile", ("mouthSmileLeft", "mouthSmileRight")),
    ("mouthFrown", ("mouthFrownLeft", "mouthFrownRight")),
    ("mouthDimple", ("mouthDimpleLeft", "mouthDimpleRight")),
    ("mouthUpperUp", ("mouthUpperUpLeft", "mouthUpperUpRight")),
    ("mouthLowerDown", ("mouthLowerDownLeft", "mouthLowerDownRight")),
    ("mouthPress", ("mouthPressLeft", "mouthPressRight")),
    ("mouthStretch", ("mouthStretchLeft", "mouthStretchRight")),
    ("cheekPuff", ("cheekPuff",)),
    ("cheekSquint", ("cheekSquintLeft", "cheekSquintRight")),
    ("noseSneer", ("noseSneerLeft", "noseSneerRight")),
    ("tongueOut", ("tongueOut",)),
)

# ARKit upper-face channels used in eye/brow geometry calibration
CALIBRATION_UPPER_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("browInnerUp", ("browInnerUp",)),
    ("browDown", ("browDownLeft", "browDownRight")),
    ("browOuterUp", ("browOuterUpLeft", "browOuterUpRight")),
    ("eyeBlinkLeft", ("eyeBlinkLeft",)),
    ("eyeBlinkRight", ("eyeBlinkRight",)),
    ("eyeSquint", ("eyeSquintLeft", "eyeSquintRight")),
    ("eyeWide", ("eyeWideLeft", "eyeWideRight")),
    ("cheekSquint", ("cheekSquintLeft", "cheekSquintRight")),
)

# Separator/decorative key names to always ignore
SEPARATOR_PREFIXES: tuple[str, ...] = ("---", "===", "___")

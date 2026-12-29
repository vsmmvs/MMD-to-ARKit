"""Unreal Engine 5 Editor Python helper: import MMD->ARKit JSON curves into a UAnimSequence.

Usage inside Unreal Engine Python Console:
    import sys
    sys.path.append("/path/to/MMD-to-ARKit/tools")
    import ue_import_arkit_curves
    ue_import_arkit_curves.import_curves_to_anim_sequence(
        json_path="/path/to/face.json",
        anim_asset_path="/Game/Characters/Character/Anims/AS_Face",
        clear_existing_arkit=True,
    )
"""

from __future__ import annotations

import json


def import_curves_to_anim_sequence(
    json_path: str,
    anim_asset_path: str,
    clear_existing_arkit: bool = True,
) -> dict:
    """Inject ARKit float morph-target curves from JSON into an Unreal Engine 5 AnimSequence."""
    import unreal  # type: ignore

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    curves: dict[str, list[list[float]]] = data.get("curves", {})
    anim_seq = unreal.EditorAssetLibrary.load_asset(anim_asset_path)
    if anim_seq is None or not isinstance(anim_seq, unreal.AnimSequence):
        raise RuntimeError(f"AnimSequence not found at: {anim_asset_path}")

    controller = anim_seq.controller
    controller.open_bracket(unreal.Text("Import MMD->ARKit Facial Curves"))
    imported = 0
    try:
        for curve_name, points in curves.items():
            if not points:
                continue
            curve_id = unreal.AnimationCurveIdentifier(
                unreal.Name(curve_name),
                unreal.RawCurveTrackTypes.RCT_FLOAT,
            )
            if clear_existing_arkit and anim_seq.data_model.find_curve(curve_id):
                controller.remove_curve(curve_id)

            controller.add_curve(curve_id)
            keys = []
            for t, v in points:
                key = unreal.RichCurveKey()
                key.time = float(t)
                key.value = float(v)
                key.interp_mode = unreal.RichCurveInterpMode.RCIM_LINEAR
                keys.append(key)
            controller.set_curve_keys(curve_id, keys)
            imported += 1
    finally:
        controller.close_bracket()

    unreal.EditorAssetLibrary.save_loaded_asset(anim_seq)
    unreal.log(f"[MMD->ARKit] Imported {imported} ARKit curves into {anim_asset_path}")
    return {"asset": anim_asset_path, "curves_imported": imported}

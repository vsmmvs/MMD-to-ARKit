"""MMD to ARKit Facial Uplifter - Blender 5.x Add-on."""

from __future__ import annotations

bl_info = {
    "name": "MMD to ARKit Facial Uplifter",
    "author": "vsmmvs",
    "version": (0, 17, 0),
    "blender": (4, 4, 0),
    "location": "View3D > Sidebar (N) > MMD→ARKit",
    "description": "Convert stiff MMD facial & lip animations into lively 52-channel ARKit curves for Unity & Unreal Engine",
    "category": "Animation",
}

try:
    import bpy as _bpy
except ImportError:  # Allow pure-Python unit tests & external tooling to import submodules
    _bpy = None


def register():
    if _bpy is None:
        raise RuntimeError("Blender 'bpy' module is required to register the add-on.")
    from . import operators, properties, ui_panel

    classes = (
        properties.MMD2ARKitSettings,
        *operators.CLASSES,
        *ui_panel.CLASSES,
    )
    for cls in classes:
        _bpy.utils.register_class(cls)
    _bpy.types.Scene.mmd2arkit = _bpy.props.PointerProperty(type=properties.MMD2ARKitSettings)


def unregister():
    if _bpy is None:
        return
    from . import operators, properties, ui_panel

    classes = (
        properties.MMD2ARKitSettings,
        *operators.CLASSES,
        *ui_panel.CLASSES,
    )
    if hasattr(_bpy.types.Scene, "mmd2arkit"):
        del _bpy.types.Scene.mmd2arkit
    for cls in reversed(classes):
        _bpy.utils.unregister_class(cls)

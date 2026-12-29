"""Package mmd_to_arkit/ into a clean Blender 4.4+/5.x Extension ZIP archive."""

from __future__ import annotations

import os
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDON_DIR = os.path.join(REPO_ROOT, "mmd_to_arkit")
DIST_DIR = os.path.join(REPO_ROOT, "dist")


def _read_version() -> str:
    manifest = os.path.join(ADDON_DIR, "blender_manifest.toml")
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("version") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "0.2.0"


def build() -> str:
    os.makedirs(DIST_DIR, exist_ok=True)
    ver = _read_version()
    out_zip = os.path.join(DIST_DIR, f"mmd_to_arkit-v{ver}.zip")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(ADDON_DIR):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for fn in files:
                if fn.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, REPO_ROOT)
                zf.write(full, arc)
    print(f"Built extension archive: {out_zip}")
    return out_zip


if __name__ == "__main__":
    build()

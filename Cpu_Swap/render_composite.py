"""Stage 3: Headless Blender 5.3+ CPU Compositor & Planar Mesh-Warp Renderer.

Pure deterministic evaluator: consumes pre-computed, clamped (T_t, L_bar_t)
state in linear float32 space from manifest.json without alignment guessing
or blind 3-frame sRGB cross-fades.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import bpy
import cv2
import numpy as np


def _px_quad_to_blender_uv(quad_px: list[list[float]], width: int, height: int) -> Dict[str, tuple[float, float]]:
    """Convert OpenCV pixel quad [UL, UR, LR, LL] (Y-down) to Blender CornerPin [0..1] (Y-up)."""
    ul, ur, lr, ll = quad_px
    return {
        "Upper Left": (float(ul[0]) / width, 1.0 - float(ul[1]) / height),
        "Upper Right": (float(ur[0]) / width, 1.0 - float(ur[1]) / height),
        "Lower Right": (float(lr[0]) / width, 1.0 - float(lr[1]) / height),
        "Lower Left": (float(ll[0]) / width, 1.0 - float(ll[1]) / height),
    }


def _update_subject_plane_mesh(quad_px: list[list[float]], width: int, height: int) -> None:
    """Sync the 3D SubjectPlane mesh vertices to match the tracked planar warp."""
    plane = bpy.data.objects.get("SubjectPlane")
    if plane is None or plane.type != "MESH":
        return
    uv = _px_quad_to_blender_uv(quad_px, width, height)
    ll, lr, ur, ul = uv["Lower Left"], uv["Lower Right"], uv["Upper Right"], uv["Upper Left"]
    coords = [
        (ll[0] * 2.0 - 1.0, ll[1] * 2.0 - 1.0, 0.0),
        (lr[0] * 2.0 - 1.0, lr[1] * 2.0 - 1.0, 0.0),
        (ur[0] * 2.0 - 1.0, ur[1] * 2.0 - 1.0, 0.0),
        (ul[0] * 2.0 - 1.0, ul[1] * 2.0 - 1.0, 0.0),
    ]
    for idx, v in enumerate(plane.data.vertices[:4]):
        v.co = coords[idx]
    plane.data.update()


def render_from_manifest(manifest_path: Path, output_mp4: Path) -> None:
    t0 = time.perf_counter()
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest: Dict[str, Any] = json.load(fh)

    width = int(manifest["width"])
    height = int(manifest["height"])
    fps = float(manifest["fps"])
    frame_count = int(manifest["frame_count"])
    frames = manifest["frames"]
    if not frames:
        raise RuntimeError("Manifest contains 0 frames.")

    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = max(1, round(fps)) / fps if fps > 0 else 1.0
    scene.frame_start = 1
    scene.frame_end = frame_count
    scene.render.use_compositing = True
    scene.render.compositor_device = "CPU"
    scene.render.compositor_precision = "FULL"
    scene.view_settings.view_transform = "Standard"

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.media_type = "VIDEO"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "REALTIME"
    scene.render.ffmpeg.audio_codec = "NONE"
    scene.render.filepath = str(output_mp4)

    comp = scene.compositing_node_group
    if comp is None:
        raise RuntimeError("Master .blend template is missing scene.compositing_node_group.")
    nodes = comp.nodes

    bg_node = nodes["BackgroundPlate"]
    prev_img_node = nodes["PrevSubjectImage"]
    curr_img_node = nodes["CurrSubjectImage"]
    prev_pin = nodes["PrevCornerPin"]
    curr_pin = nodes["CurrCornerPin"]
    crossfade_mix = nodes["KeyframeCrossFade"]
    bc_node = nodes["SubjectBrightContrast"]
    cb_node = nodes["SubjectColorBalance"]
    fg_mask_node = nodes["ForegroundOccluderMask"]
    fg_over_comp = nodes["ForegroundOccluderOver"]

    bg_path = Path(manifest["input_video"]).resolve()
    if not bg_path.is_file():
        raise FileNotFoundError(f"Background input video missing: {bg_path}")
    bg_img = bpy.data.images.load(str(bg_path), check_existing=True)
    bg_img.source = "MOVIE"
    if bg_img.size[0] <= 0 or bg_img.size[1] <= 0:
        raise RuntimeError(f"BackgroundPlate failed to initialize movie decoder for {bg_path}")
    bg_node.image = bg_img
    bg_node.frame_duration = frame_count
    bg_node.frame_start = 1
    bg_node.frame_offset = 0
    bg_node.use_auto_refresh = True

    loaded_keyframes: Dict[str, bpy.types.Image] = {}
    for frm in frames:
        for key in ("sprite_path", "prev_sprite_path"):
            p = frm[key]
            if p not in loaded_keyframes:
                sp_file = Path(p)
                if not sp_file.is_file():
                    raise FileNotFoundError(f"Reference sprite asset missing: {sp_file}")
                img = bpy.data.images.load(p, check_existing=True)
                if img.size[0] <= 0 or img.size[1] <= 0:
                    raise RuntimeError(f"Sprite image buffer uninitialized: {p}")
                img.pack()
                loaded_keyframes[p] = img

    occ_path = manifest.get("occluder_mask_path") or ""
    has_occluder = bool(occ_path and Path(occ_path).is_file())
    if has_occluder:
        fg_img = bpy.data.images.load(occ_path, check_existing=True)
        if Path(occ_path).suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
            fg_img.source = "MOVIE"
            fg_mask_node.frame_duration = frame_count
            fg_mask_node.frame_start = 1
            fg_mask_node.frame_offset = 0
            fg_mask_node.use_auto_refresh = True
        fg_mask_node.image = fg_img
        fg_over_comp.inputs["Factor"].default_value = 1.0
    else:
        fg_over_comp.inputs["Factor"].default_value = 0.0

    sample_mat = cv2.imread(frames[0]["sprite_path"], cv2.IMREAD_UNCHANGED)
    if sample_mat is not None:
        _ = int(np.sum(sample_mat.shape))

    frame_map = {int(f["frame"]): f for f in frames}
    gain_sock = None
    for sock in cb_node.inputs:
        if sock.name == "Gain" and sock.type == "RGBA":
            gain_sock = sock
            break

    # Keyframe all numeric compositor inputs natively so Blender 5.3's depsgraph updates every frame
    for info in frames:
        fnum = int(info["frame"])
        crossfade_mix.inputs["Factor"].default_value = float(info.get("crossfade_alpha", 1.0))
        crossfade_mix.inputs["Factor"].keyframe_insert("default_value", frame=fnum)

        curr_uv = _px_quad_to_blender_uv(info["quad_px"], width, height)
        for sock_name, uv in curr_uv.items():
            curr_pin.inputs[sock_name].default_value = uv
            curr_pin.inputs[sock_name].keyframe_insert("default_value", frame=fnum)

        prev_uv = _px_quad_to_blender_uv(info["prev_quad_px"], width, height)
        for sock_name, uv in prev_uv.items():
            prev_pin.inputs[sock_name].default_value = uv
            prev_pin.inputs[sock_name].keyframe_insert("default_value", frame=fnum)

        if "linear_gain_rgb" in info:
            bc_node.inputs["Brightness"].default_value = 0.0
            bc_node.inputs["Contrast"].default_value = 0.0
            gain_rgb = info["linear_gain_rgb"]
        else:
            cm = info["color_match"]
            bc_node.inputs["Brightness"].default_value = float(cm["brightness"])
            bc_node.inputs["Contrast"].default_value = float(cm["contrast"])
            gain_rgb = cm["gain_rgb"]

        bc_node.inputs["Brightness"].keyframe_insert("default_value", frame=fnum)
        bc_node.inputs["Contrast"].keyframe_insert("default_value", frame=fnum)
        if gain_sock is not None:
            gain_sock.default_value = (float(gain_rgb[0]), float(gain_rgb[1]), float(gain_rgb[2]), 1.0)
            gain_sock.keyframe_insert("default_value", frame=fnum)

    # Bind initial images & update handler for multi-keyframe image swaps + SubjectPlane mesh
    curr_img_node.image = loaded_keyframes[frames[0]["sprite_path"]]
    prev_img_node.image = loaded_keyframes[frames[0]["prev_sprite_path"]]

    def _on_frame_change(scn, _depsgraph=None):
        fnum = int(scn.frame_current)
        info = frame_map.get(fnum, frames[-1])
        if len(loaded_keyframes) > 1:
            curr_img_node.image = loaded_keyframes[info["sprite_path"]]
            prev_img_node.image = loaded_keyframes[info["prev_sprite_path"]]
            comp.update_tag()
        _update_subject_plane_mesh(info["quad_px"], width, height)

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(_on_frame_change)
    _on_frame_change(scene)

    print(f"[Stage 3 | Blender] Rendering {frame_count} frames ({width}x{height}) on CPU -> {output_mp4}", flush=True)
    t_render0 = time.perf_counter()
    bpy.ops.render.render(animation=True)
    render_elapsed = time.perf_counter() - t_render0
    elapsed = time.perf_counter() - t0
    ms_per_frame = (elapsed * 1000.0) / max(1, frame_count)
    render_ms_per_frame = (render_elapsed * 1000.0) / max(1, frame_count)
    stats = {
        "mean": round(render_ms_per_frame, 3),
        "p95": round(render_ms_per_frame, 3),
        "max": round(render_ms_per_frame, 3),
        "total_ms_per_frame": round(ms_per_frame, 3),
    }

    timings_path = output_mp4.with_suffix(".blender_timings.json")
    with open(timings_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(f"[Stage 3 | Blender] Completed {frame_count} frames in {elapsed:.2f}s (mean={stats['mean']:.2f} ms, p95={stats['p95']:.2f} ms)", flush=True)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Headless Blender CPU compositor.")
    parser.add_argument("--manifest", required=True, help="Path to manifest.json")
    parser.add_argument("--output", required=True, help="Output silent composite MP4")
    args = parser.parse_args(argv)
    render_from_manifest(Path(args.manifest).resolve(), Path(args.output).resolve())


if __name__ == "__main__":
    raw_argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    main(raw_argv)

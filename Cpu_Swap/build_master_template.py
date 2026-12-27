"""Builds the pre-wired master Blender 5.3+ compositor template (.blend).

Run headlessly via:
    blender -b --python build_master_template.py -- --output templates/master_composite.blend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy


def _get_socket(sockets, name: str, socket_type: str | None = None):
    """Find a node socket by name and optional type."""
    for sock in sockets:
        if sock.name == name and (socket_type is None or sock.type == socket_type):
            return sock
    for sock in sockets:
        if sock.name == name:
            return sock
    raise KeyError(f"Socket {name!r} (type={socket_type}) not found in {[s.name for s in sockets]}")


def build_master_blend(output_path: Path, width: int = 1280, height: int = 720, fps: int = 24) -> None:
    """Create a clean scene with SubjectPlane mesh and a pre-wired CompositorNodeTree."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    scene.name = "MasterCompositeScene"
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.render.film_transparent = True
    scene.render.use_compositing = True
    scene.render.compositor_device = 'CPU'
    scene.render.compositor_precision = 'FULL'
    scene.view_settings.view_transform = 'Standard'

    # Configure default silent CPU video output settings
    scene.render.image_settings.media_type = "VIDEO"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "REALTIME"
    scene.render.ffmpeg.audio_codec = "NONE"

    # Orthographic camera + SubjectPlane mesh for planar/mesh warp representation
    cam_data = bpy.data.cameras.new("CompositeCamera")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 2.0
    cam_obj = bpy.data.objects.new("CompositeCamera", cam_data)
    cam_obj.location = (0.0, 0.0, 5.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    mesh = bpy.data.meshes.new("SubjectPlaneMesh")
    verts = [
        (-0.5, -0.5, 0.0),
        (0.5, -0.5, 0.0),
        (0.5, 0.5, 0.0),
        (-0.5, 0.5, 0.0),
    ]
    faces = [(0, 1, 2, 3)]
    mesh.from_pydata(verts, [], faces)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop_idx, uv in enumerate(uvs):
        uv_layer.data[loop_idx].uv = uv
    mesh.update()

    plane_obj = bpy.data.objects.new("SubjectPlane", mesh)
    scene.collection.objects.link(plane_obj)

    mat = bpy.data.materials.new("SubjectPlaneMaterial")
    mat.use_nodes = True
    plane_obj.data.materials.append(mat)

    # Pre-wired Blender 5.3+ CompositorNodeTree
    comp_tree = bpy.data.node_groups.new("MasterCompositor", "CompositorNodeTree")
    scene.compositing_node_group = comp_tree
    comp_tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    nodes = comp_tree.nodes
    links = comp_tree.links

    # 1. Background Plate
    bg_node = nodes.new("CompositorNodeImage")
    bg_node.name = "BackgroundPlate"
    bg_node.label = "Background Plate"
    bg_node.location = (-900, 300)

    # 2. Previous & Current Subject Keyframes + Planar Corner-Pin Warp
    prev_img_node = nodes.new("CompositorNodeImage")
    prev_img_node.name = "PrevSubjectImage"
    prev_img_node.label = "Previous Keyframe"
    prev_img_node.location = (-900, -100)

    curr_img_node = nodes.new("CompositorNodeImage")
    curr_img_node.name = "CurrSubjectImage"
    curr_img_node.label = "Current Keyframe"
    curr_img_node.location = (-900, -420)

    prev_pin = nodes.new("CompositorNodeCornerPin")
    prev_pin.name = "PrevCornerPin"
    prev_pin.label = "Previous Planar Warp"
    prev_pin.location = (-620, -100)

    curr_pin = nodes.new("CompositorNodeCornerPin")
    curr_pin.name = "CurrCornerPin"
    curr_pin.label = "Current Planar Warp"
    curr_pin.location = (-620, -420)

    # 3. 2-3 Frame Keyframe Transition Cross-Fade
    crossfade_mix = nodes.new("ShaderNodeMix")
    crossfade_mix.name = "KeyframeCrossFade"
    crossfade_mix.label = "Keyframe Cross-Fade"
    crossfade_mix.data_type = "RGBA"
    crossfade_mix.clamp_factor = True
    crossfade_mix.inputs["Factor"].default_value = 1.0
    crossfade_mix.location = (-360, -250)

    # 4. Classical Color-Matching Nodes (Bright/Contrast -> ColorBalance -> Hue/Sat)
    bc_node = nodes.new("CompositorNodeBrightContrast")
    bc_node.name = "SubjectBrightContrast"
    bc_node.label = "Color Match Bright/Contrast"
    bc_node.location = (-120, -250)

    cb_node = nodes.new("CompositorNodeColorBalance")
    cb_node.name = "SubjectColorBalance"
    cb_node.label = "Color Match Balance"
    cb_node.inputs["Factor"].default_value = 1.0
    cb_node.location = (120, -250)

    hs_node = nodes.new("CompositorNodeHueSat")
    hs_node.name = "SubjectHueSat"
    hs_node.label = "Color Match Hue/Sat"
    hs_node.location = (380, -250)

    # 5. Composite Subject Over Background Plate
    subj_over_bg = nodes.new("CompositorNodeAlphaOver")
    subj_over_bg.name = "SubjectOverBackground"
    subj_over_bg.label = "Subject Over Background"
    subj_over_bg.inputs["Factor"].default_value = 1.0
    subj_over_bg.location = (640, 120)

    # 6. Foreground Occluder Mask Branch
    fg_mask_node = nodes.new("CompositorNodeImage")
    fg_mask_node.name = "ForegroundOccluderMask"
    fg_mask_node.label = "Foreground Occluder Mask"
    fg_mask_node.location = (380, 420)

    fg_set_alpha = nodes.new("CompositorNodeSetAlpha")
    fg_set_alpha.name = "ForegroundApplyMask"
    fg_set_alpha.label = "Apply Occluder Mask"
    fg_set_alpha.location = (640, 420)

    fg_over_comp = nodes.new("CompositorNodeAlphaOver")
    fg_over_comp.name = "ForegroundOccluderOver"
    fg_over_comp.label = "Foreground Occluder Over"
    fg_over_comp.inputs["Factor"].default_value = 0.0
    fg_over_comp.location = (920, 220)

    # 7. Final Output
    group_out = nodes.new("NodeGroupOutput")
    group_out.name = "CompositeOutput"
    group_out.location = (1180, 220)

    # Wire node graph
    links.new(prev_img_node.outputs["Image"], prev_pin.inputs["Image"])
    links.new(curr_img_node.outputs["Image"], curr_pin.inputs["Image"])

    links.new(prev_pin.outputs["Image"], _get_socket(crossfade_mix.inputs, "A", "RGBA"))
    links.new(curr_pin.outputs["Image"], _get_socket(crossfade_mix.inputs, "B", "RGBA"))
    links.new(_get_socket(crossfade_mix.outputs, "Result", "RGBA"), bc_node.inputs["Image"])

    links.new(bc_node.outputs["Image"], cb_node.inputs["Image"])
    links.new(cb_node.outputs["Image"], hs_node.inputs["Image"])

    links.new(bg_node.outputs["Image"], subj_over_bg.inputs["Background"])
    links.new(hs_node.outputs["Image"], subj_over_bg.inputs["Foreground"])

    links.new(bg_node.outputs["Image"], fg_set_alpha.inputs["Image"])
    links.new(fg_mask_node.outputs["Image"], fg_set_alpha.inputs["Alpha"])

    links.new(subj_over_bg.outputs["Image"], fg_over_comp.inputs["Background"])
    links.new(fg_set_alpha.outputs["Image"], fg_over_comp.inputs["Foreground"])
    links.new(fg_over_comp.outputs["Image"], group_out.inputs["Image"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path))
    print(f"[build_master_template] Saved {output_path}")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Build master_composite.blend template.")
    parser.add_argument("--output", required=True, help="Output .blend path")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args(argv)
    build_master_blend(Path(args.output).resolve(), args.width, args.height, args.fps)


if __name__ == "__main__":
    raw_argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    main(raw_argv)

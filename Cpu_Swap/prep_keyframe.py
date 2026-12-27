"""Headless GIMP 3.2+ Python-Fu batch script for deterministic keyframe prep.

Can be invoked in two ways:
1. From Python (supervisor or CLI):
       python prep_keyframe.py --input raw.png --output prepped.png --width 512 --height 512 --brightness 0.05 --contrast 0.1
2. Inside GIMP 3 Python-Fu batch mode:
       gimp-console-3.2 -i --no-data --no-fonts --batch-interpreter=python-fu-eval -b "exec(open('prep_keyframe.py').read())" --quit
   (Reads parameters from CPU_SWAP_GIMP_JOB_JSON env var when run inside GIMP.)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional


def _run_inside_gimp() -> None:
    """Execute GIMP 3 Python-Fu non-destructive adjustment & export inside GIMP process."""
    import gi

    gi.require_version("Gimp", "3.0")
    gi.require_version("Gegl", "0.4")
    from gi.repository import Gimp, Gio  # type: ignore

    job_path = os.environ.get("CPU_SWAP_GIMP_JOB_JSON")
    if not job_path:
        raise RuntimeError("CPU_SWAP_GIMP_JOB_JSON environment variable is required inside GIMP.")

    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)

    in_path = str(Path(job["input_png"]).resolve())
    out_path = str(Path(job["output_png"]).resolve())
    target_w = int(job.get("target_width", 0))
    target_h = int(job.get("target_height", 0))
    brightness = float(job.get("brightness", 0.0))  # GIMP range [-0.5, 0.5]
    contrast = float(job.get("contrast", 0.0))      # GIMP range [-0.5, 0.5]
    cyan_red = float(job.get("cyan_red", 0.0))      # [-100, 100]
    magenta_green = float(job.get("magenta_green", 0.0))
    yellow_blue = float(job.get("yellow_blue", 0.0))
    persp_quad = job.get("perspective_quad")        # Optional 8 floats [x0,y0,x1,y1,x2,y2,x3,y3] in sprite coords

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    image = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path(in_path))
    if image is None:
        raise RuntimeError(f"GIMP failed to load image: {in_path}")

    try:
        layers = image.get_layers()
        if not layers:
            raise RuntimeError(f"No layers found in image: {in_path}")
        layer = layers[0]
        if not layer.has_alpha():
            layer.add_alpha()

        # Optional deterministic template scale alignment
        if target_w > 0 and target_h > 0:
            if image.get_width() != target_w or image.get_height() != target_h:
                image.scale(target_w, target_h)
                layer = image.get_layers()[0]

        # Optional perspective alignment in template coordinate space
        if persp_quad and len(persp_quad) == 8:
            x0, y0, x1, y1, x2, y2, x3, y3 = [float(v) for v in persp_quad]
            layer.transform_perspective(x0, y0, x1, y1, x2, y2, x3, y3)
            image.resize_to_layers()
            if target_w > 0 and target_h > 0:
                image.scale(target_w, target_h)
            layer = image.get_layers()[0]

        # Non-destructive GEGL filter stack when supported, merged cleanly for PNG export
        b_clamped = max(-0.5, min(0.5, brightness))
        c_clamped = max(-0.5, min(0.5, contrast))
        if abs(b_clamped) > 1e-4 or abs(c_clamped) > 1e-4:
            bc_filter = Gimp.DrawableFilter.new(layer, "gegl:brightness-contrast", "MatchBrightnessContrast")
            cfg = bc_filter.get_config()
            cfg.set_property("brightness", b_clamped)
            cfg.set_property("contrast", c_clamped)
            layer.append_filter(bc_filter)

        cr = max(-100.0, min(100.0, cyan_red))
        mg = max(-100.0, min(100.0, magenta_green))
        yb = max(-100.0, min(100.0, yellow_blue))
        if abs(cr) > 0.25 or abs(mg) > 0.25 or abs(yb) > 0.25:
            layer.color_balance(Gimp.TransferMode.MIDTONES, True, cr, mg, yb)

        layer.merge_filters()

        ok = Gimp.file_save(Gimp.RunMode.NONINTERACTIVE, image, Gio.File.new_for_path(out_path), None)
        if not ok:
            raise RuntimeError(f"GIMP file_save returned False for {out_path}")
        print(f"[prep_keyframe] Exported {out_path}")
    finally:
        image.delete()


def run_gimp_prep(
    input_png: str | Path,
    output_png: str | Path,
    target_width: int = 0,
    target_height: int = 0,
    brightness: float = 0.0,
    contrast: float = 0.0,
    cyan_red: float = 0.0,
    magenta_green: float = 0.0,
    yellow_blue: float = 0.0,
    perspective_quad: Optional[list[float]] = None,
    gimp_exe: Optional[str] = None,
) -> Path:
    """Invoke headless GIMP 3 Python-Fu batch preparation on a sprite PNG."""
    from pipeline_config import find_gimp, gimp_env

    gimp_bin = gimp_exe or find_gimp()
    out_path = Path(output_png).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    job_payload: Dict[str, object] = {
        "input_png": str(Path(input_png).resolve()),
        "output_png": str(out_path),
        "target_width": int(target_width),
        "target_height": int(target_height),
        "brightness": float(brightness),
        "contrast": float(contrast),
        "cyan_red": float(cyan_red),
        "magenta_green": float(magenta_green),
        "yellow_blue": float(yellow_blue),
        "perspective_quad": perspective_quad,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(job_payload, tmp)
        job_file = Path(tmp.name)

    try:
        env = gimp_env()
        env["CPU_SWAP_GIMP_JOB_JSON"] = str(job_file)
        script_path = Path(__file__).resolve().as_posix()
        batch_expr = f"import os; exec(compile(open({script_path!r}, encoding='utf-8').read(), {script_path!r}, 'exec'))"
        cmd = [
            gimp_bin,
            "-i",
            "--no-data",
            "--no-fonts",
            "--batch-interpreter=python-fu-eval",
            "-b",
            batch_expr,
            "--quit",
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"Headless GIMP 3 prep failed (code={proc.returncode}).\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return out_path
    finally:
        job_file.unlink(missing_ok=True)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Headless GIMP 3 keyframe batch preprocessor.")
    parser.add_argument("--input", required=True, help="Raw input sprite PNG")
    parser.add_argument("--output", required=True, help="Prepared output keyframe PNG")
    parser.add_argument("--width", type=int, default=0, help="Target template width (0=keep)")
    parser.add_argument("--height", type=int, default=0, help="Target template height (0=keep)")
    parser.add_argument("--brightness", type=float, default=0.0, help="Brightness offset [-0.5, 0.5]")
    parser.add_argument("--contrast", type=float, default=0.0, help="Contrast offset [-0.5, 0.5]")
    parser.add_argument("--cyan-red", type=float, default=0.0)
    parser.add_argument("--magenta-green", type=float, default=0.0)
    parser.add_argument("--yellow-blue", type=float, default=0.0)
    args = parser.parse_args()

    out = run_gimp_prep(
        input_png=args.input,
        output_png=args.output,
        target_width=args.width,
        target_height=args.height,
        brightness=args.brightness,
        contrast=args.contrast,
        cyan_red=args.cyan_red,
        magenta_green=args.magenta_green,
        yellow_blue=args.yellow_blue,
    )
    print(f"Prepared keyframe saved to {out}")


if os.environ.get("CPU_SWAP_GIMP_JOB_JSON"):
    # Running inside GIMP 3 python-fu-eval
    _run_inside_gimp()
elif __name__ == "__main__":
    _cli()

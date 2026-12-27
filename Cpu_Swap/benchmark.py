"""Minimal sample clip generator and CPU frame-time benchmark harness.

Generates deterministic synthetic test assets (textured moving subject video
with speech-like harmonic audio, 2 reference PNG sprites, and a target voice WAV)
and benchmarks every sequential stage on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import soundfile as sf

from pipeline_config import MASTER_BLEND_PATH, PROJECT_ROOT, RUNS_DIR, discover_tools, ensure_project_dirs
from supervisor import run_supervisor
from swap_voice import run_voice_swap


def _draw_textured_avatar(canvas: np.ndarray, cx: float, cy: float, angle_deg: float, scale: float, variant: int = 0) -> None:
    """Draw a high-contrast geometric textured sprite onto canvas for deterministic LK tracking."""
    size = 160
    sprite = np.zeros((size, size, 4), dtype=np.uint8)
    # Rounded torso/head silhouette with deterministic checkerboard & facial markers
    cv2.ellipse(sprite, (80, 96), (52, 56), 0, 0, 360, (60, 110, 190, 255) if variant == 0 else (180, 95, 70, 255), -1)
    cv2.circle(sprite, (80, 48), 34, (205, 180, 160, 255), -1)
    # Crisp corner markers for reliable optical flow
    for px, py in [(65, 42), (95, 42), (80, 58), (58, 92), (102, 92), (80, 120)]:
        cv2.circle(sprite, (px, py), 5, (30, 30, 35, 255), -1)
    cv2.rectangle(sprite, (64, 82), (96, 114), (240, 240, 245, 255), 2)
    cv2.line(sprite, (64, 82), (96, 114), (40, 40, 45, 255), 2)
    cv2.line(sprite, (96, 82), (64, 114), (40, 40, 45, 255), 2)

    M = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle_deg, scale)
    M[0, 2] += cx - size / 2.0
    M[1, 2] += cy - size / 2.0
    warped = cv2.warpAffine(sprite, M, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
    alpha = (warped[:, :, 3:4].astype(np.float32)) / 255.0
    canvas[:] = (warped[:, :, :3].astype(np.float32) * alpha + canvas.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def _synth_formant_voice(duration_sec: float, f0_hz: float, formant_scale: float, sr: int = 44100) -> np.ndarray:
    """Synthesize deterministic voiced harmonic speech-like bursts with pauses."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)

    # Pulse train approximation via summed harmonics shaped by Gaussian formant envelopes
    f1 = 500.0 * formant_scale
    f2 = 1500.0 * formant_scale
    f3 = 2500.0 * formant_scale
    # Gentle natural vibrato
    phase_f0 = 2.0 * math.pi * np.cumsum((f0_hz + 4.0 * np.sin(2.0 * math.pi * 4.5 * t)) / sr)
    for k in range(1, 24):
        fk = k * f0_hz
        gain = (
            math.exp(-0.5 * ((fk - f1) / 140.0) ** 2)
            + 0.7 * math.exp(-0.5 * ((fk - f2) / 220.0) ** 2)
            + 0.4 * math.exp(-0.5 * ((fk - f3) / 300.0) ** 2)
        )
        sig += gain * np.sin(k * phase_f0)

    # Cadence envelope: two syllables with a clean middle pause
    env = np.zeros(n, dtype=np.float64)
    for start_s, end_s in [(0.12, 0.78), (1.02, 1.78)]:
        i0, i1 = int(start_s * sr), min(n, int(end_s * sr))
        if i1 > i0:
            win = np.hanning(i1 - i0)
            env[i0:i1] = win
    out = (sig * env)
    peak = np.max(np.abs(out))
    if peak > 1e-6:
        out = out / peak * 0.65
    return out.astype(np.float32)


def generate_sample_assets(sample_dir: Path, width: int = 640, height: int = 360, fps: int = 24, n_frames: int = 48) -> Dict[str, Path]:
    """Generate deterministic sample input video, reference sprites, and target voice WAV."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    sprites_dir = sample_dir / "sprites"
    sprites_dir.mkdir(parents=True, exist_ok=True)

    # Reference Sprite 1 (front-ish tall) and Sprite 2 (angled wider)
    for name, w, h, color, angle in [
        ("sprite_01_front.png", 256, 256, (80, 170, 120, 255), 0.0),
        ("sprite_02_angled.png", 288, 224, (190, 130, 60, 255), 14.0),
    ]:
        sp = np.zeros((h, w, 4), dtype=np.uint8)
        cx, cy = w // 2, h // 2
        cv2.ellipse(sp, (cx, int(cy * 1.15)), (w // 4, h // 3), angle, 0, 360, color, -1)
        cv2.circle(sp, (cx, int(cy * 0.55)), min(w, h) // 6, (225, 200, 180, 255), -1)
        cv2.circle(sp, (cx - 18, int(cy * 0.50)), 6, (25, 25, 30, 255), -1)
        cv2.circle(sp, (cx + 18, int(cy * 0.50)), 6, (25, 25, 30, 255), -1)
        cv2.rectangle(sp, (cx - 26, int(cy * 0.95)), (cx + 26, int(cy * 1.35)), (245, 245, 250, 255), 3)
        cv2.imwrite(str(sprites_dir / name), sp)

    # Generate background + moving subject clip with a deliberate pose jump at frame 24
    raw_vid = sample_dir / "_raw_silent.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    bg_base = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        bg_base[y, :, 0] = int(35 + 30 * (y / height))
        bg_base[y, :, 1] = int(45 + 25 * (y / height))
        bg_base[y, :, 2] = 60
    for gx in range(40, width, 80):
        cv2.line(bg_base, (gx, 0), (gx, height), (55, 65, 80), 1)

    for i in range(n_frames):
        frame = bg_base.copy()
        if i < 24:
            cx = 210.0 + i * 4.5
            cy = 180.0 + 10.0 * math.sin(i * 0.2)
            ang = i * 0.6
            scl = 1.0
        else:
            # Discrete pose/position jump at frame 24 to exercise supervisory reset
            j = i - 24
            cx = 360.0 - j * 3.5
            cy = 165.0 + 12.0 * math.cos(j * 0.25)
            ang = -22.0 + j * 0.8
            scl = 1.25
        _draw_textured_avatar(frame, cx, cy, ang, scl, variant=0)
        writer.write(frame)
    writer.release()

    duration = n_frames / float(fps)
    src_wav = sample_dir / "_src_voice.wav"
    tgt_wav = sample_dir / "target_voice.wav"
    sf.write(str(src_wav), _synth_formant_voice(duration, f0_hz=135.0, formant_scale=1.0), 44100, subtype="PCM_16")
    sf.write(str(tgt_wav), _synth_formant_voice(duration, f0_hz=210.0, formant_scale=1.18), 44100, subtype="PCM_16")

    ffmpeg_bin = discover_tools()["ffmpeg"]
    sample_mp4 = sample_dir / "sample_input.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_vid),
            "-i",
            str(src_wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(sample_mp4),
        ],
        capture_output=True,
        check=True,
    )
    raw_vid.unlink(missing_ok=True)
    src_wav.unlink(missing_ok=True)

    return {
        "video": sample_mp4,
        "sprites_dir": sprites_dir,
        "target_wav": tgt_wav,
    }


def run_benchmark(skip_voice: bool = False, no_gimp: bool = False) -> Dict[str, object]:
    """Run full sequential pipeline on generated sample clip and report CPU frame timings."""
    ensure_project_dirs()
    tools = discover_tools()
    sample_dir = PROJECT_ROOT / "sample_data"
    assets = generate_sample_assets(sample_dir)

    run_dir = RUNS_DIR / "benchmark_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    silent_mp4 = run_dir / "silent_composite.mp4"
    final_mp4 = run_dir / "final_swapped.mp4"

    # Build master .blend template if not yet generated
    t_tpl = time.perf_counter()
    if not MASTER_BLEND_PATH.is_file():
        subprocess.run(
            [
                tools["blender"],
                "-b",
                "--python",
                str(PROJECT_ROOT / "build_master_template.py"),
                "--",
                "--output",
                str(MASTER_BLEND_PATH),
            ],
            check=True,
        )
    tpl_sec = time.perf_counter() - t_tpl

    # Stage 1 (+ Stage 2 GIMP prep)
    t_s1 = time.perf_counter()
    manifest_path = run_supervisor(
        input_video=assets["video"],
        sprite_dir=assets["sprites_dir"],
        run_dir=run_dir,
        reprojection_threshold=4.5,
        crossfade_frames=3,
        use_gimp_prep=not no_gimp,
    )
    s1_sec = time.perf_counter() - t_s1

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    n_frames = int(manifest["frame_count"])

    # Stage 3: Blender CPU compositor
    t_s3 = time.perf_counter()
    subprocess.run(
        [
            tools["blender"],
            "-b",
            str(MASTER_BLEND_PATH),
            "--python",
            str(PROJECT_ROOT / "render_composite.py"),
            "--",
            "--manifest",
            str(manifest_path),
            "--output",
            str(silent_mp4),
        ],
        check=True,
    )
    s3_sec = time.perf_counter() - t_s3

    # Stage 4: Voice DSP + FFmpeg mux
    t_s4 = time.perf_counter()
    run_voice_swap(
        original_video=assets["video"],
        silent_composite_video=silent_mp4,
        final_output_video=final_mp4,
        run_dir=run_dir,
        pitch_semitones=3.0,
        formant_ratio=1.15,
        target_voice_wav=assets["target_wav"],
        skip_voice_swap=skip_voice,
    )
    s4_sec = time.perf_counter() - t_s4

    total_sec = s1_sec + s3_sec + s4_sec
    report = {
        "frame_count": n_frames,
        "resolution": f"{manifest['width']}x{manifest['height']}",
        "reset_count": manifest["reset_count"],
        "use_gimp_prep": not no_gimp,
        "skip_voice_swap": skip_voice,
        "template_build_sec": round(tpl_sec, 3),
        "stage1_2_supervisor_gimp_sec": round(s1_sec, 3),
        "stage1_2_ms_per_frame": round((s1_sec * 1000.0) / max(1, n_frames), 2),
        "stage3_blender_cpu_sec": round(s3_sec, 3),
        "stage3_ms_per_frame": round((s3_sec * 1000.0) / max(1, n_frames), 2),
        "stage4_voice_mux_sec": round(s4_sec, 3),
        "stage4_ms_per_frame": round((s4_sec * 1000.0) / max(1, n_frames), 2),
        "total_pipeline_sec": round(total_sec, 3),
        "total_ms_per_frame": round((total_sec * 1000.0) / max(1, n_frames), 2),
        "effective_fps": round(n_frames / max(1e-6, total_sec), 2),
        "output_video": str(final_mp4),
    }
    report_path = run_dir / "benchmark_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\n=== CPU FRAME-TIME BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample clip and run CPU benchmark.")
    parser.add_argument("--skip-voice", action="store_true", help="Skip Stage 4 voice DSP")
    parser.add_argument("--no-gimp", action="store_true", help="Skip GIMP 3 batch prep")
    args = parser.parse_args()
    run_benchmark(skip_voice=args.skip_voice, no_gimp=args.no_gimp)


if __name__ == "__main__":
    main()

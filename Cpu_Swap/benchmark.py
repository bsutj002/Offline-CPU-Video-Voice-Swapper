"""Upgraded Complex Stress Test Generator & End-to-End CPU Benchmark Harness.

Generates:
  - sample_data/reference_sprite.png  (384x384 high-detail multi-frequency RGBA sprite w/ semi-transparent alpha)
  - sample_data/reference_image.png   (220x220 canonical crop of input subject)
  - sample_data/sample_input.mp4      (96 frames @ 24fps w/ self-occlusion, depth transitions, mutual occlusion,
                                       spatially non-uniform spotlight, sudden exposure/color-temp step, soft shadows,
                                       specular veil blending, and harmonic speech audio)
  - sample_data/occluder_mask.mp4     (animated foreground occluder alpha mask)
  - sample_data/target_voice.wav      (harmonic target voice reference)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import soundfile as sf

from pipeline_config import MASTER_BLEND_PATH, PROJECT_ROOT, RUNS_DIR, discover_tools, ensure_project_dirs
from supervisor import run_supervisor
from swap_voice import run_voice_swap


def _create_complex_reference_sprite(out_png: Path, size: int = 384) -> None:
    """Create a multi-frequency RGBA sprite with fine contours, varied albedos, and semi-transparent alpha."""
    canvas = np.zeros((size, size, 4), dtype=np.float32)
    cx, cy = size // 2, size // 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cy) / (size * 0.5)
    rad = np.sqrt(dx * dx + dy * dy)

    # 1. Semi-transparent feathered outer cloak/aura (alpha 35..175)
    aura_mask = np.clip((0.92 - rad) / 0.34, 0.0, 1.0)
    aura_alpha = (aura_mask ** 1.4) * 165.0
    aura_bgr = np.zeros((size, size, 3), dtype=np.float32)
    aura_bgr[:, :, 0] = 190.0 + 40.0 * np.sin(rad * 18.0)  # Cobalt/cyan shimmer
    aura_bgr[:, :, 1] = 120.0 + 35.0 * np.cos(xx * 0.09)
    aura_bgr[:, :, 2] = 45.0
    canvas[:, :, :3] = aura_bgr
    canvas[:, :, 3] = np.where(rad < 0.92, aura_alpha, 0.0)

    # 2. Opaque multi-albedo armor torso & layered pauldrons
    core = np.zeros((size, size, 4), dtype=np.uint8)
    # Deep cobalt base torso
    cv2.ellipse(core, (cx, int(size * 0.62)), (int(size * 0.27), int(size * 0.30)), 0, 0, 360, (155, 78, 32, 255), -1)
    # Asymmetric copper & gold shoulder pauldrons
    cv2.ellipse(core, (int(size * 0.29), int(size * 0.52)), (int(size * 0.11), int(size * 0.08)), -22, 0, 360, (48, 152, 215, 255), -1)
    cv2.ellipse(core, (int(size * 0.71), int(size * 0.52)), (int(size * 0.11), int(size * 0.08)), 22, 0, 360, (65, 185, 235, 255), -1)
    # Fine concentric filigree hatching on chest
    for r_ring in range(16, 76, 10):
        cv2.circle(core, (cx, int(size * 0.62)), r_ring, (220, 200, 145, 255), 1)
    for k in range(-4, 5):
        cv2.line(core, (cx + k * 14, int(size * 0.48)), (cx - k * 10, int(size * 0.78)), (32, 34, 40, 255), 2)
    # Diagonal heraldic sash + crest emblem
    cv2.line(core, (int(size * 0.33), int(size * 0.46)), (int(size * 0.67), int(size * 0.76)), (235, 230, 220, 255), 8)
    cv2.drawContours(
        core,
        [np.array([[cx, int(size * 0.53)], [cx + 22, int(size * 0.62)], [cx, int(size * 0.71)], [cx - 22, int(size * 0.62)]])],
        0,
        (40, 210, 245, 255),
        -1,
    )
    # Ivory/warm-shaded helmet & high-contrast visor
    cv2.ellipse(core, (cx, int(size * 0.30)), (int(size * 0.15), int(size * 0.17)), 0, 0, 360, (228, 224, 215, 255), -1)
    cv2.ellipse(core, (cx, int(size * 0.30)), (int(size * 0.15), int(size * 0.17)), 0, 0, 360, (35, 38, 45, 255), 2)
    # Crisp visor slit & fine sensor ticks
    cv2.rectangle(core, (cx - 38, int(size * 0.26)), (cx + 38, int(size * 0.32)), (30, 34, 44, 255), -1)
    for tx in range(-30, 31, 12):
        cv2.line(core, (cx + tx, int(size * 0.26)), (cx + tx, int(size * 0.32)), (95, 240, 255, 255), 2)

    # Composite opaque core over semi-transparent aura
    ca = core[:, :, 3:4].astype(np.float32) / 255.0
    canvas[:, :, :3] = core[:, :, :3].astype(np.float32) * ca + canvas[:, :, :3] * (1.0 - ca)
    canvas[:, :, 3] = np.clip(core[:, :, 3].astype(np.float32) + canvas[:, :, 3] * (1.0 - ca[:, :, 0]), 0.0, 255.0)

    # 3. Semi-transparent glowing visor energy halo (alpha ~150) extending past helmet rim
    halo = np.zeros((size, size, 4), dtype=np.uint8)
    cv2.ellipse(halo, (cx, int(size * 0.29)), (int(size * 0.21), int(size * 0.055)), -6, 0, 360, (255, 210, 90, 145), -1)
    ha = (halo[:, :, 3:4].astype(np.float32) / 255.0) * 0.65
    canvas[:, :, :3] = halo[:, :, :3].astype(np.float32) * ha + canvas[:, :, :3] * (1.0 - ha)
    canvas[:, :, 3] = np.maximum(canvas[:, :, 3], halo[:, :, 3].astype(np.float32))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), np.clip(canvas, 0, 255).astype(np.uint8))


def _render_input_subject(
    size: int = 220,
    self_occ_phase: float = 0.0,
    yaw_squash: float = 1.0,
) -> np.ndarray:
    """Render the high-detail input video subject (with optional articulated self-occluding arm/shield)."""
    subj = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    rx = max(20, int(48 * yaw_squash))
    # Jacket / torso with distinct geometric markers for LK & Lie-algebra tracking
    cv2.ellipse(subj, (cx, int(size * 0.62)), (rx, int(size * 0.28)), 0, 0, 360, (45, 95, 165, 255), -1)
    cv2.line(subj, (cx - rx + 8, int(size * 0.44)), (cx + rx - 8, int(size * 0.80)), (235, 195, 85, 255), 5)
    cv2.rectangle(subj, (cx - int(22 * yaw_squash), int(size * 0.50)), (cx + int(22 * yaw_squash), int(size * 0.72)), (230, 232, 238, 255), 2)
    for px, py in [
        (cx - int(16 * yaw_squash), int(size * 0.55)),
        (cx + int(16 * yaw_squash), int(size * 0.55)),
        (cx, int(size * 0.61)),
        (cx - int(16 * yaw_squash), int(size * 0.68)),
        (cx + int(16 * yaw_squash), int(size * 0.68)),
    ]:
        cv2.circle(subj, (px, py), 4, (28, 30, 35, 255), -1)

    # Head & facial features
    cv2.ellipse(subj, (cx, int(size * 0.28)), (max(16, int(30 * yaw_squash)), 30), 0, 0, 360, (200, 178, 158, 255), -1)
    cv2.circle(subj, (cx - int(11 * yaw_squash), int(size * 0.26)), 4, (25, 25, 30, 255), -1)
    cv2.circle(subj, (cx + int(11 * yaw_squash), int(size * 0.26)), 4, (25, 25, 30, 255), -1)
    cv2.line(subj, (cx - int(9 * yaw_squash), int(size * 0.34)), (cx + int(9 * yaw_squash), int(size * 0.34)), (80, 45, 45, 255), 3)

    # Self-occlusion: articulated forearm/shield swings across subject chest when self_occ_phase > 0
    if self_occ_phase > 0.01:
        arm_x = int(cx + 38 * (1.0 - 2.0 * self_occ_phase))
        arm_y = int(size * 0.58 - 12 * math.sin(self_occ_phase * math.pi))
        cv2.ellipse(subj, (arm_x, arm_y), (28, 16), -25.0 * self_occ_phase, 0, 360, (85, 130, 115, 255), -1)
        cv2.ellipse(subj, (arm_x, arm_y), (28, 16), -25.0 * self_occ_phase, 0, 360, (220, 225, 230, 255), 2)
    return subj


def _synth_formant_voice(duration_sec: float, f0_hz: float, formant_scale: float, sr: int = 44100) -> np.ndarray:
    """Synthesize deterministic voiced harmonic speech-like bursts with pauses."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    f1, f2, f3 = 500.0 * formant_scale, 1500.0 * formant_scale, 2500.0 * formant_scale
    phase_f0 = 2.0 * math.pi * np.cumsum((f0_hz + 4.0 * np.sin(2.0 * math.pi * 4.5 * t)) / sr)
    for k in range(1, 24):
        fk = k * f0_hz
        gain = (
            math.exp(-0.5 * ((fk - f1) / 140.0) ** 2)
            + 0.7 * math.exp(-0.5 * ((fk - f2) / 220.0) ** 2)
            + 0.4 * math.exp(-0.5 * ((fk - f3) / 300.0) ** 2)
        )
        sig += gain * np.sin(k * phase_f0)
    env = np.zeros(n, dtype=np.float64)
    for start_s, end_s in [(0.15, 1.35), (1.70, 3.65)]:
        i0, i1 = int(start_s * sr), min(n, int(end_s * sr))
        if i1 > i0:
            env[i0:i1] = np.hanning(i1 - i0)
    out = sig * env
    peak = np.max(np.abs(out))
    return (out / peak * 0.65).astype(np.float32) if peak > 1e-6 else out.astype(np.float32)


def generate_sample_assets(
    sample_dir: Path,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
    n_frames: int = 96,
) -> Dict[str, Path]:
    """Generate complex stress-test sample video, single RGBA sprite, reference image, occluder mask, and target WAV."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    ref_sprite_png = sample_dir / "reference_sprite.png"
    ref_image_png = sample_dir / "reference_image.png"
    _create_complex_reference_sprite(ref_sprite_png, size=384)

    canonical_subj = _render_input_subject(size=220, self_occ_phase=0.0, yaw_squash=1.0)
    cv2.imwrite(str(ref_image_png), canonical_subj)

    raw_vid = sample_dir / "_raw_silent.mp4"
    occ_mask_mp4 = sample_dir / "occluder_mask.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    w_msk = cv2.VideoWriter(str(occ_mask_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))

    # Multi-layer textured background room
    bg_base = np.zeros((height, width, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg_base[:, :, 0] = 42.0 + 28.0 * (yy / height)
    bg_base[:, :, 1] = 48.0 + 24.0 * (yy / height)
    bg_base[:, :, 2] = 58.0 + 18.0 * (xx / width)
    for gx in range(32, width, 64):
        cv2.line(bg_base, (gx, 0), (gx, height), (62, 70, 82), 1)
    for gy in range(32, height, 64):
        cv2.line(bg_base, (0, gy), (width, gy), (56, 62, 74), 1)

    for i in range(n_frames):
        u = i / float(n_frames - 1)
        frame = bg_base.copy()
        msk = np.zeros((height, width, 3), dtype=np.uint8)

        # Midground architectural pillar (BEHIND the subject — depth transition test)
        mid_x0, mid_x1 = 248, 286
        cv2.rectangle(frame, (mid_x0, 24), (mid_x1, height - 16), (88, 92, 118), -1)
        cv2.rectangle(frame, (mid_x0, 24), (mid_x1, height - 16), (125, 130, 155), 2)

        # Subject trajectory + gentle rotation + self-occlusion arm swing (frames 14..38)
        cx = 165.0 + i * 3.1
        cy = 182.0 + 10.0 * math.sin(i * 0.10)
        ang = 7.0 * math.sin(i * 0.08)
        self_occ = math.sin(math.pi * (i - 14) / 24.0) if 14 <= i <= 38 else 0.0
        yaw_sq = 1.0 - 0.16 * math.sin(u * math.pi)

        # Soft cast shadow beneath subject onto background/midground
        sh_cx, sh_cy = int(cx + 18), int(cy + 78)
        shadow_layer = np.zeros((height, width), dtype=np.float32)
        cv2.ellipse(shadow_layer, (sh_cx, sh_cy), (58, 18), 0, 0, 360, 0.45, -1)
        shadow_layer = cv2.GaussianBlur(shadow_layer, (0, 0), 9.0)
        frame *= (1.0 - shadow_layer[:, :, None])

        # Render tracked subject IN FRONT of midground pillar
        subj_rgba = _render_input_subject(size=220, self_occ_phase=self_occ, yaw_squash=yaw_sq)
        M = cv2.getRotationMatrix2D((110.0, 110.0), ang, 1.0)
        M[0, 2] += cx - 110.0
        M[1, 2] += cy - 110.0
        warped_s = cv2.warpAffine(subj_rgba, M, (width, height), flags=cv2.INTER_LINEAR)
        sa = warped_s[:, :, 3:4].astype(np.float32) / 255.0
        frame = warped_s[:, :, :3].astype(np.float32) * sa + frame * (1.0 - sa)

        # Foreground mutual occluder sweeping IN FRONT of subject & midground (frames 38..74)
        if 36 <= i <= 76:
            fg_x = int(530.0 - (i - 36) * 8.5)
            fg_w = 38
            fx0, fx1 = max(0, fg_x - fg_w // 2), min(width, fg_x + fg_w // 2)
            if fx1 > fx0:
                cv2.rectangle(frame, (fx0, 30), (fx1, height - 25), (42, 182, 218), -1)
                cv2.rectangle(frame, (fx0, 30), (fx1, height - 25), (20, 95, 130), 2)
                cv2.rectangle(msk, (fx0, 30), (fx1, height - 25), (255, 255, 255), -1)

        # Semi-transparent foreground mist/glass band with specular highlight (alpha edge blending)
        veil_x = int(120 + 380 * u)
        veil_dist = np.abs(xx - veil_x)
        veil_alpha = np.clip(1.0 - veil_dist / 52.0, 0.0, 1.0) * 0.28
        veil_col = np.array([210.0, 225.0, 240.0], dtype=np.float32)
        frame = veil_col * veil_alpha[:, :, None] + frame * (1.0 - veil_alpha[:, :, None])
        # Encode subtle semi-transparent veil into occluder mask too
        msk_f = np.maximum(msk.astype(np.float32), (veil_alpha * 255.0)[:, :, None])
        msk = np.clip(msk_f, 0, 255).astype(np.uint8)

        # Complex spatially non-uniform lighting: moving spotlight + sudden exposure/color-temp step at frame 48
        spot_x = 140.0 + 360.0 * u
        spot_y = 140.0 + 60.0 * math.cos(u * math.pi * 2.0)
        spot_r2 = ((xx - spot_x) ** 2 + (yy - spot_y) ** 2) / (190.0 ** 2)
        spatial_gain = 0.78 + 0.55 * np.exp(-spot_r2)

        if i < 48:
            # Cool dim exposure before frame 48
            temp_gain = np.array([1.15, 1.00, 0.82], dtype=np.float32) * 0.76
        else:
            # Sudden warm bright step at frame 48
            temp_gain = np.array([0.82, 1.02, 1.24], dtype=np.float32) * 1.28

        frame = np.clip(frame * spatial_gain[:, :, None] * temp_gain[None, None, :], 0, 255).astype(np.uint8)
        writer.write(frame)
        w_msk.write(msk)

    writer.release()
    w_msk.release()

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
            "-movflags",
            "+faststart",
            str(sample_mp4),
        ],
        capture_output=True,
        check=True,
    )
    raw_vid.unlink(missing_ok=True)
    src_wav.unlink(missing_ok=True)

    return {
        "input_video": sample_mp4,
        "reference_image": ref_image_png,
        "reference_sprite": ref_sprite_png,
        "occluder_mask": occ_mask_mp4,
        "target_voice": tgt_wav,
    }


def run_benchmark(skip_voice: bool = False, no_gimp: bool = False) -> Dict[str, object]:
    """Run full sequential pipeline on complex stress-test sample clip and report CPU frame timings."""
    ensure_project_dirs()
    tools = discover_tools()
    sample_dir = PROJECT_ROOT / "sample_data"
    assets = generate_sample_assets(sample_dir)

    run_dir = RUNS_DIR / "benchmark_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    silent_mp4 = run_dir / "silent_composite.mp4"
    final_mp4 = run_dir / "final_swapped.mp4"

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

    t_s1 = time.perf_counter()
    manifest_path = run_supervisor(
        input_video=assets["input_video"],
        reference_image=assets["reference_image"],
        reference_sprite=assets["reference_sprite"],
        run_dir=run_dir,
        reprojection_threshold=4.5,
        use_gimp_prep=not no_gimp,
        occluder_mask_path=assets["occluder_mask"],
        mode="local_gaussian",
    )
    s1_sec = time.perf_counter() - t_s1

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    n_frames = int(manifest["frame_count"])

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

    t_s4 = time.perf_counter()
    run_voice_swap(
        original_video=assets["input_video"],
        silent_composite_video=silent_mp4,
        final_output_video=final_mp4,
        run_dir=run_dir,
        pitch_semitones=3.0,
        formant_ratio=1.15,
        target_voice_wav=assets["target_voice"],
        skip_voice_swap=skip_voice,
    )
    s4_sec = time.perf_counter() - t_s4

    # Verify non-black video output
    cap = cv2.VideoCapture(str(final_mp4))
    lums = []
    for _ in range(n_frames):
        ok, frm = cap.read()
        if not ok:
            break
        lums.append(float(frm.mean()))
    cap.release()
    if not lums or float(np.mean(lums)) < 5.0:
        raise RuntimeError(f"Output video verification failed: black/empty output ({final_mp4})")

    total_sec = s1_sec + s3_sec + s4_sec
    report = {
        "frame_count": n_frames,
        "decoded_output_frames": len(lums),
        "output_mean_pixel_brightness": round(float(np.mean(lums)), 2),
        "output_min_frame_brightness": round(float(np.min(lums)), 2),
        "resolution": f"{manifest['width']}x{manifest['height']}",
        "mode": manifest["mode"],
        "reset_count": manifest["reset_count"],
        "clamp_count": manifest["clamp_count"],
        "use_gimp_prep": not no_gimp,
        "skip_voice_swap": skip_voice,
        "template_build_sec": round(tpl_sec, 3),
        "stage1_2_supervisor_gimp_sec": round(s1_sec, 3),
        "stage1_2_ms_per_frame": round((s1_sec * 1000.0) / max(1, n_frames), 2),
        "middleware_ms_stats": manifest["middleware_ms_stats"],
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
    print("\n=== COMPLEX STRESS BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate complex stress clip and run CPU benchmark.")
    parser.add_argument("--skip-voice", action="store_true", help="Skip Stage 4 voice DSP")
    parser.add_argument("--no-gimp", action="store_true", help="Skip GIMP 3 batch prep")
    args = parser.parse_args()
    run_benchmark(skip_voice=args.skip_voice, no_gimp=args.no_gimp)


if __name__ == "__main__":
    main()

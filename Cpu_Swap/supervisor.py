"""Stage 1 Kernel Dispatcher: OpenCV video reader + GIMP 3 initialization + Middleware driver.

Enforces the explicit single-file input contract:
  --input-video      : Input video path
  --reference-image  : Canonical reference image path (subject in input scene)
  --reference-sprite : Single RGBA .png reference sprite file (replacement overlay)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline.transport_middleware import FrameTelemetry, KernelTransportMiddleware, PhotometricMode
from prep_keyframe import PersistentGimpWorker, run_gimp_prep


def _log(msg: str, log_cb: Optional[Callable[[str], None]] = None) -> None:
    print(msg, flush=True)
    if log_cb is not None:
        log_cb(msg)


def _validate_single_sprite(sprite_path: Path) -> Path:
    """Validate that --reference-sprite points to a single RGBA .png file (not a directory)."""
    p = sprite_path.resolve()
    if p.is_dir():
        raise ValueError(f"--reference-sprite must be a single .png file, got directory: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"--reference-sprite file not found: {p}")
    if p.suffix.lower() != ".png":
        raise ValueError(f"--reference-sprite must have .png extension (got: {p.name})")
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise RuntimeError(f"Failed to decode --reference-sprite PNG: {p}")
    if img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"--reference-sprite must be a 4-channel RGBA .png (got shape {img.shape})")
    if int((img[:, :, 3] > 8).sum()) < 16:
        raise ValueError(f"--reference-sprite alpha channel is empty: {p}")
    return p


def _validate_reference_image(ref_image_path: Path) -> Path:
    """Validate that --reference-image points to a readable image file."""
    p = ref_image_path.resolve()
    if p.is_dir():
        raise ValueError(f"--reference-image must be an image file, got directory: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"--reference-image file not found: {p}")
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise RuntimeError(f"Failed to decode --reference-image: {p}")
    return p


def _prep_canonical_keyframe(
    raw_sprite: Path,
    out_path: Path,
    use_gimp_prep: bool,
    log_cb: Optional[Callable[[str], None]] = None,
    gimp_worker: Optional[PersistentGimpWorker] = None,
) -> Tuple[Path, float]:
    """Run GIMP 3.2 deterministically at initialization to produce canonical RGBA template PNG."""
    t0 = time.perf_counter()
    img = cv2.imread(str(raw_sprite), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to read canonical sprite: {raw_sprite}")
    th, tw = img.shape[:2]
    tw = min(512, max(128, tw))
    th = min(512, max(128, th))

    if use_gimp_prep:
        _log(f"[Stage 2 | GIMP 3] Deterministic template prep {raw_sprite.name} -> {out_path.name}", log_cb)
        run_gimp_prep(
            input_png=raw_sprite,
            output_png=out_path,
            target_width=tw,
            target_height=th,
            brightness=0.0,
            contrast=0.0,
            cyan_red=0.0,
            magenta_green=0.0,
            yellow_blue=0.0,
            worker=gimp_worker,
        )
    else:
        if img.shape[1] != tw or img.shape[0] != th:
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
    return out_path, (time.perf_counter() - t0) * 1000.0


def run_supervisor(
    input_video: str | Path,
    reference_image: str | Path,
    reference_sprite: str | Path,
    run_dir: str | Path,
    reprojection_threshold: float = 4.5,
    use_gimp_prep: bool = True,
    occluder_mask_path: Optional[str | Path] = None,
    mode: PhotometricMode = "local_gaussian",
    log_cb: Optional[Callable[[str], None]] = None,
    gimp_worker: Optional[PersistentGimpWorker] = None,
) -> Path:
    """Dispatch frames through KernelTransportMiddleware and emit manifest.json."""
    t_start = time.perf_counter()
    video_path = Path(input_video).resolve()
    ref_img_path = _validate_reference_image(Path(reference_image))
    ref_spr_path = _validate_single_sprite(Path(reference_sprite))

    out_dir = Path(run_dir).resolve()
    keyframes_dir = out_dir / "keyframes"
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    canonical_prepped, gimp_init_ms = _prep_canonical_keyframe(
        ref_spr_path,
        keyframes_dir / f"kf_0000_{ref_spr_path.stem}.png",
        use_gimp_prep=use_gimp_prep,
        log_cb=log_cb,
        gimp_worker=gimp_worker,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    _log(
        f"[Stage 1 | Dispatcher] Video: {video_path.name} ({width}x{height} @ {fps:.2f} fps, ~{total_reported} frames), "
        f"ref_img={ref_img_path.name}, sprite={ref_spr_path.name}, mode={mode}",
        log_cb,
    )

    ok, first_frame = cap.read()
    if not ok or first_frame is None or first_frame.size == 0:
        cap.release()
        raise RuntimeError("Input video has 0 readable frames.")

    middleware = KernelTransportMiddleware(
        ref_sprite_path=canonical_prepped,
        ref_image_path=ref_img_path,
        mode=mode,
        reproj_threshold_px=reprojection_threshold,
    )

    telemetry_list: List[FrameTelemetry] = [middleware.initialize(first_frame)]
    adm = middleware.admissibility_telemetry
    _log(
        f"[Q1 Shadow-Gate] fg_cc={adm.get('fg_components')} collar_px={adm.get('collar_mask_px')} "
        f"kappa_reg={adm.get('kappa_reg')} flat={adm.get('flat_patch_flag')} "
        f"shadow_reject={adm.get('shadow_reject')} ({adm.get('shadow_reject_reasons')})",
        log_cb,
    )
    frame_idx = 1
    opencv_decode_ms: List[float] = []
    while True:
        td0 = time.perf_counter()
        ok, frame_bgr = cap.read()
        td1 = time.perf_counter()
        if not ok:
            break
        opencv_decode_ms.append((td1 - td0) * 1000.0)
        frame_idx += 1
        tel = middleware.step(frame_idx, frame_bgr)
        telemetry_list.append(tel)
        if tel.is_reset or tel.clamped:
            _log(
                f"[Middleware | Frame {frame_idx}] clamped={tel.clamped} reset={tel.is_reset} "
                f"reproj={tel.reproj_px:.2f}px d_L={tel.d_L:.3f} ({tel.reset_reason})",
                log_cb,
            )

    cap.release()

    frames_manifest: List[Dict[str, Any]] = []
    reset_events: List[Dict[str, Any]] = []
    for tel in telemetry_list:
        if tel.is_reset:
            reset_events.append(
                {
                    "frame": tel.frame,
                    "reason": tel.reset_reason,
                    "sprite": ref_spr_path.name,
                    "prepped_path": str(canonical_prepped),
                    "reprojection_error": tel.reproj_px,
                }
            )
        frames_manifest.append(
            {
                "frame": tel.frame,
                "state": "KEYFRAME_RESET" if tel.is_reset else ("CLAMPED" if tel.clamped else "TRACKING"),
                "is_reset": tel.is_reset,
                "clamped": tel.clamped,
                "reset_reason": tel.reset_reason,
                "reprojection_error": tel.reproj_px,
                "anchor_residual_px": tel.anchor_residual_px,
                "inlier_ratio": tel.inlier_ratio,
                "d_L": tel.d_L,
                "stage_ms": tel.stage_ms,
                "mode": tel.mode,
                "sprite_name": ref_spr_path.name,
                "sprite_path": str(canonical_prepped),
                "prev_sprite_path": str(canonical_prepped),
                "crossfade_alpha": 1.0,
                "quad_px": tel.quad_px,
                "prev_quad_px": tel.quad_px,
                "transform_3x3": tel.T_t,
                "linear_gain_rgb": tel.L_bar_t,
                "color_match": {
                    "brightness": 0.0,
                    "contrast": 0.0,
                    "gain_rgb": tel.L_bar_t,
                },
            }
        )

    mw_ms = np.array([t.stage_ms for t in telemetry_list], dtype=np.float64)
    cv_ms = np.array(opencv_decode_ms if opencv_decode_ms else [0.0], dtype=np.float64)
    elapsed = time.perf_counter() - t_start
    frame_count = len(frames_manifest)

    occluder_str = ""
    if occluder_mask_path and Path(occluder_mask_path).is_file():
        occluder_str = str(Path(occluder_mask_path).resolve())

    manifest = {
        "version": 3,
        "mode": mode,
        "input_video": str(video_path),
        "reference_image": str(ref_img_path),
        "reference_sprite": str(ref_spr_path),
        "occluder_mask_path": occluder_str,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "reprojection_threshold": float(reprojection_threshold),
        "crossfade_frames": 1,
        "use_gimp_prep": bool(use_gimp_prep),
        "gimp_init_ms": round(gimp_init_ms, 2),
        "admissibility_telemetry": middleware.admissibility_telemetry,
        "middleware_ms_stats": {
            "mean": round(float(mw_ms.mean()), 3),
            "p95": round(float(np.percentile(mw_ms, 95)), 3),
            "max": round(float(mw_ms.max()), 3),
        },
        "opencv_decode_ms_stats": {
            "mean": round(float(cv_ms.mean()), 3),
            "p95": round(float(np.percentile(cv_ms, 95)), 3),
            "max": round(float(cv_ms.max()), 3),
        },
        "supervisor_elapsed_sec": round(elapsed, 4),
        "supervisor_ms_per_frame": round((elapsed * 1000.0) / max(1, frame_count), 3),
        "reset_count": len(reset_events),
        "clamp_count": sum(1 for t in telemetry_list if t.clamped),
        "reset_events": reset_events,
        "frames": frames_manifest,
    }

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    _log(
        f"[Stage 1 | Dispatcher] Done {frame_count} frames in {elapsed:.2f}s "
        f"(MW mean={manifest['middleware_ms_stats']['mean']:.2f} ms, p95={manifest['middleware_ms_stats']['p95']:.2f} ms, "
        f"resets={len(reset_events)}, clamps={manifest['clamp_count']}) -> {manifest_path}",
        log_cb,
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Middleware-backed CV Dispatcher.")
    parser.add_argument("--input-video", required=True, help="Input video file path")
    parser.add_argument("--reference-image", required=True, help="Canonical reference image path (subject in scene)")
    parser.add_argument("--reference-sprite", required=True, help="Single RGBA .png reference sprite file")
    parser.add_argument("--run-dir", required=True, help="Output working directory")
    parser.add_argument("--threshold", type=float, default=4.5, help="Reprojection residual threshold (px)")
    parser.add_argument("--no-gimp", action="store_true", help="Disable GIMP 3 batch prep")
    parser.add_argument("--occluder-mask", default="", help="Optional foreground occluder mask PNG/MP4")
    parser.add_argument("--mode", choices=["local_gaussian", "patch_zscore"], default="local_gaussian")
    args = parser.parse_args()

    run_supervisor(
        input_video=args.input_video,
        reference_image=args.reference_image,
        reference_sprite=args.reference_sprite,
        run_dir=args.run_dir,
        reprojection_threshold=args.threshold,
        use_gimp_prep=not args.no_gimp,
        occluder_mask_path=args.occluder_mask or None,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()

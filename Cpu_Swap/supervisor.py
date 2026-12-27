"""Stage 1 Kernel Dispatcher: OpenCV video reader + GIMP 3 initialization + Middleware driver.

All projective-radiometric transport math (quotient projection, Lie-algebra
Huber IRLS alignment, geodesic clamping, Kalman prediction, and canonical
pullback radiance transport) lives strictly in pipeline/transport_middleware.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline.transport_middleware import FrameTelemetry, KernelTransportMiddleware, PhotometricMode
from prep_keyframe import run_gimp_prep


def _log(msg: str, log_cb: Optional[Callable[[str], None]] = None) -> None:
    print(msg, flush=True)
    if log_cb is not None:
        log_cb(msg)


def _select_canonical_sprite(sprite_dir: Path) -> Path:
    """Select canonical reference sprite (prefers sprite_00_front.png, else first sorted)."""
    candidates = sorted(
        [p for p in sprite_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".webp", ".jpg", ".jpeg"}]
    )
    if not candidates:
        raise FileNotFoundError(f"No reference sprites found in {sprite_dir}")
    for c in candidates:
        if "front" in c.stem.lower() or "00" in c.stem:
            return c.resolve()
    return candidates[0].resolve()


def _detect_initial_roi_vs_bg(cap: cv2.VideoCapture, width: int, height: int) -> Tuple[int, int, int, int]:
    """Locate initial foreground subject ROI on frame 0 via temporal median background diff."""
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    indices = sorted({min(total - 1, int(i * (total - 1) / 11.0)) for i in range(12)})
    samples: List[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frm = cap.read()
        if ok:
            samples.append(cv2.GaussianBlur(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (5, 5), 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok0, frm0 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)

    default_roi = (int(width * 0.30), int(height * 0.20), int(width * 0.40), int(height * 0.60))
    if not ok0 or len(samples) < 3:
        return default_roi

    bg_med = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)
    g0 = cv2.GaussianBlur(cv2.cvtColor(frm0, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    diff = cv2.absdiff(g0, bg_med)
    _, mask = cv2.threshold(diff, 14, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return default_roi
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < (width * height * 0.004):
        return default_roi
    x, y, bw, bh = cv2.boundingRect(largest)
    if bw < 24 or bh < 24:
        return default_roi
    pad_x = max(4, int(bw * 0.06))
    pad_y = max(4, int(bh * 0.06))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + bw + pad_x)
    y1 = min(height, y + bh + pad_y)
    return (x0, y0, max(32, x1 - x0), max(32, y1 - y0))


def _prep_canonical_keyframe(
    raw_sprite: Path,
    out_path: Path,
    use_gimp_prep: bool,
    log_cb: Optional[Callable[[str], None]] = None,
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
        )
    else:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = np.concatenate([img, np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)], axis=2)
        if img.shape[1] != tw or img.shape[0] != th:
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
    return out_path, (time.perf_counter() - t0) * 1000.0


def run_supervisor(
    input_video: str | Path,
    sprite_dir: str | Path,
    run_dir: str | Path,
    reprojection_threshold: float = 4.5,
    crossfade_frames: int = 1,
    use_gimp_prep: bool = True,
    occluder_mask_path: Optional[str | Path] = None,
    mode: PhotometricMode = "local_gaussian",
    log_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Dispatch frames through KernelTransportMiddleware and emit manifest.json."""
    t_start = time.perf_counter()
    video_path = Path(input_video).resolve()
    sprites_path = Path(sprite_dir).resolve()
    out_dir = Path(run_dir).resolve()
    keyframes_dir = out_dir / "keyframes"
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    canonical_raw = _select_canonical_sprite(sprites_path)
    canonical_prepped, gimp_init_ms = _prep_canonical_keyframe(
        canonical_raw,
        keyframes_dir / f"kf_0000_{canonical_raw.stem}.png",
        use_gimp_prep=use_gimp_prep,
        log_cb=log_cb,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    _log(
        f"[Stage 1 | Dispatcher] Video: {video_path.name} ({width}x{height} @ {fps:.2f} fps, ~{total_reported} frames), mode={mode}",
        log_cb,
    )

    init_bbox = _detect_initial_roi_vs_bg(cap, width, height)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Input video has 0 readable frames.")

    middleware = KernelTransportMiddleware(
        ref_sprite_path=canonical_prepped,
        mode=mode,
        reproj_threshold_px=reprojection_threshold,
    )

    telemetry_list: List[FrameTelemetry] = [middleware.initialize(first_frame, init_bbox)]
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

    # Build Blender kernel manifest from lightweight telemetry structs
    frames_manifest: List[Dict[str, Any]] = []
    reset_events: List[Dict[str, Any]] = []
    for tel in telemetry_list:
        if tel.is_reset:
            reset_events.append(
                {
                    "frame": tel.frame,
                    "reason": tel.reset_reason,
                    "sprite": canonical_raw.name,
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
                "inlier_ratio": tel.inlier_ratio,
                "d_L": tel.d_L,
                "stage_ms": tel.stage_ms,
                "mode": tel.mode,
                "sprite_name": canonical_raw.name,
                "sprite_path": str(canonical_prepped),
                "prev_sprite_path": str(canonical_prepped),
                "crossfade_alpha": 1.0,  # Pure linear transport; no blind 3-frame sRGB cross-fade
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
        "version": 2,
        "mode": mode,
        "input_video": str(video_path),
        "sprite_dir": str(sprites_path),
        "occluder_mask_path": occluder_str,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "reprojection_threshold": float(reprojection_threshold),
        "crossfade_frames": 1,
        "use_gimp_prep": bool(use_gimp_prep),
        "gimp_init_ms": round(gimp_init_ms, 2),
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
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--sprites", required=True, help="Subject reference sprite folder")
    parser.add_argument("--run-dir", required=True, help="Output working directory")
    parser.add_argument("--threshold", type=float, default=4.5, help="Reprojection residual threshold (px)")
    parser.add_argument("--crossfade", type=int, default=1, help="Unused in middleware mode (kept for CLI compat)")
    parser.add_argument("--no-gimp", action="store_true", help="Disable GIMP 3 batch prep")
    parser.add_argument("--occluder-mask", default="", help="Optional foreground occluder mask PNG/MP4")
    parser.add_argument("--mode", choices=["local_gaussian", "patch_zscore"], default="local_gaussian")
    args = parser.parse_args()

    run_supervisor(
        input_video=args.video,
        sprite_dir=args.sprites,
        run_dir=args.run_dir,
        reprojection_threshold=args.threshold,
        crossfade_frames=args.crossfade,
        use_gimp_prep=not args.no_gimp,
        occluder_mask_path=args.occluder_mask or None,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()

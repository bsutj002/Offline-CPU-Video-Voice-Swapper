"""A/B Photometric Normalization Benchmark across all 4 isolated validation tests.

Runs Tests 1..4 under both:
  A) mode="local_gaussian" (Full Log-Luminance Whitening)
  B) mode="patch_zscore"   (Fast 128x128 Patch Z-Score)

Measures per-stage CPU latency (mean, p95, max), tracking stability (Test 2 & Test 4),
photometric accuracy (Test 3 + frame-49 boundary), and evaluates the 5% A/B decision criterion.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline_config import MASTER_BLEND_PATH, PROJECT_ROOT, RUNS_DIR, discover_tools, ensure_project_dirs
from validation_suite import VALIDATION_ROOT

AB_ROOT = RUNS_DIR / "ab_benchmark"


def _stats_from_list(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals if vals else [0.0], dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(arr.max()), 3),
    }


def _run_one_mode_on_test(
    test_id: int,
    mode: str,
    input_video: Path,
    sprites_dir: Path,
    skip_voice: bool,
    target_wav: Optional[Path] = None,
    occluder_mask: Optional[Path] = None,
) -> Dict[str, Any]:
    tools = discover_tools()
    run_dir = AB_ROOT / mode / f"test_{test_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    silent_mp4 = run_dir / "silent_composite.mp4"
    final_mp4 = run_dir / f"output_test{test_id}_{mode}.mp4"

    t_s1 = time.perf_counter()
    cmd1 = [
        sys.executable,
        str(PROJECT_ROOT / "supervisor.py"),
        "--input-video",
        str(input_video),
        "--reference-image",
        str(sprites_dir / "sprite_00_front.png"),
        "--reference-sprite",
        str(sprites_dir / "sprite_00_front.png"),
        "--run-dir",
        str(run_dir),
        "--threshold",
        "4.5",
        "--mode",
        mode,
    ]
    if occluder_mask is not None:
        cmd1.extend(["--occluder-mask", str(occluder_mask)])
    subprocess.run(cmd1, check=True, capture_output=True, text=True)
    s1_sec = time.perf_counter() - t_s1

    with open(manifest_path, "r", encoding="utf-8") as fh:
        man = json.load(fh)
    n_frames = max(1, int(man["frame_count"]))

    t_s3 = time.perf_counter()
    cmd3 = [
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
    ]
    subprocess.run(cmd3, check=True, capture_output=True, text=True)
    s3_sec = time.perf_counter() - t_s3

    timings_file = silent_mp4.with_suffix(".blender_timings.json")
    blender_stats = json.load(open(timings_file, "r", encoding="utf-8")) if timings_file.is_file() else {
        "mean": round(s3_sec * 1000.0 / n_frames, 3),
        "p95": round(s3_sec * 1000.0 / n_frames, 3),
        "max": round(s3_sec * 1000.0 / n_frames, 3),
    }

    t_s4 = time.perf_counter()
    cmd4 = [
        sys.executable,
        str(PROJECT_ROOT / "swap_voice.py"),
        "--original-video",
        str(input_video),
        "--silent-video",
        str(silent_mp4),
        "--output",
        str(final_mp4),
        "--run-dir",
        str(run_dir),
        "--pitch",
        "3.0",
        "--formant",
        "1.12",
    ]
    if target_wav is not None and target_wav.is_file():
        cmd4.extend(["--target-wav", str(target_wav)])
    if skip_voice:
        cmd4.append("--skip")
    subprocess.run(cmd4, check=True, capture_output=True, text=True)
    s4_sec = time.perf_counter() - t_s4

    return {
        "manifest": man,
        "output_video": str(final_mp4),
        "latency_ms": {
            "middleware": man["middleware_ms_stats"],
            "opencv_decode": man["opencv_decode_ms_stats"],
            "gimp_init_total_ms": man["gimp_init_ms"],
            "gimp_amortized_ms_per_frame": round(man["gimp_init_ms"] / n_frames, 3),
            "blender_cpu": blender_stats,
            "voice_dsp_ms_per_frame": round(s4_sec * 1000.0 / n_frames, 3),
            "total_pipeline_sec": round(s1_sec + s3_sec + s4_sec, 3),
        },
    }


def _reconstruct_test2_gt() -> List[Tuple[float, float]]:
    w, h, n_frames = 640, 360, 96
    pts = []
    for i in range(n_frames):
        u = i / float(n_frames - 1)
        amp = 2.0 + 34.0 * (u ** 2)
        shake_x = amp * math.sin(i * 1.85)
        shake_y = (amp * 0.65) * math.cos(i * 2.15)
        cx = float(np.clip(220.0 + i * 2.0 + shake_x, 90.0, w - 90.0))
        cy = float(np.clip(180.0 + shake_y, 90.0, h - 90.0))
        pts.append((cx, cy))
    return pts


def _reconstruct_test4_gt() -> Tuple[List[Tuple[float, float]], List[Tuple[int, int]]]:
    n_frames, w = 72, 640
    pts, occs = [], []
    for i in range(n_frames):
        cx = 210.0 + i * 2.5
        cy = 180.0
        ox = int(490.0 - i * 4.5)
        ow = 42
        ox0, ox1 = max(0, ox - ow // 2), min(w, ox + ow // 2)
        pts.append((cx, cy))
        occs.append((ox0, ox1))
    return pts, occs


def _eval_tracking_drift(frames: List[Dict[str, Any]], gt_centers: List[Tuple[float, float]]) -> Tuple[float, float]:
    drifts = []
    for f in frames:
        qc = np.array(f["quad_px"], dtype=np.float32).mean(axis=0)
        gx, gy = gt_centers[int(f["frame"]) - 1]
        drifts.append(math.hypot(float(qc[0]) - gx, float(qc[1]) - gy))
    return round(float(np.mean(drifts)), 2), round(float(np.max(drifts)), 2)


def _eval_test3_photometric(in_mp4: Path, out_mp4: Path, frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    cap_in = cv2.VideoCapture(str(in_mp4))
    cap_out = cv2.VideoCapture(str(out_mp4))
    w, h = 640, 360
    roi_deltas: List[float] = []
    out_lums: List[float] = []
    for f in frames:
        ok1, fin = cap_in.read()
        ok2, fout = cap_out.read()
        if not ok1 or not ok2:
            break
        q = np.array(f["quad_px"], dtype=np.int32)
        x0, y0 = max(0, int(q[:, 0].min())), max(0, int(q[:, 1].min()))
        x1, y1 = min(w, int(q[:, 0].max())), min(h, int(q[:, 1].max()))
        if x1 > x0 + 4 and y1 > y0 + 4:
            in_g = float(cv2.cvtColor(fin[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean())
            out_g = float(cv2.cvtColor(fout[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean())
            roi_deltas.append(abs(out_g - in_g))
            out_lums.append(out_g)
    cap_in.release()
    cap_out.release()

    # Isolate frame 49 step window (frames 48..51)
    idx49 = min(len(roi_deltas) - 1, 48)
    f49_mismatch = round(float(roi_deltas[idx49]), 2) if roi_deltas else 0.0
    f49_step = 0.0
    if len(out_lums) > 51:
        f49_step = round(max(abs(out_lums[k] - out_lums[k - 1]) for k in range(48, 52)), 2)
    return {
        "mean_roi_luminance_mismatch_luma255": round(float(np.mean(roi_deltas)), 2),
        "max_roi_luminance_mismatch_luma255": round(float(np.max(roi_deltas)), 2),
        "frame_49_luminance_mismatch_luma255": f49_mismatch,
        "frame_49_max_step_luma255": f49_step,
    }


def _eval_test4_occlusion(out_mp4: Path, occ_mask_mp4: Path, frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    cap_out = cv2.VideoCapture(str(out_mp4))
    cap_msk = cv2.VideoCapture(str(occ_mask_mp4))
    pillar_diffs: List[float] = []
    for f in frames:
        ok1, fo = cap_out.read()
        ok2, fm = cap_msk.read()
        if not ok1 or not ok2:
            break
        m = cv2.cvtColor(fm, cv2.COLOR_BGR2GRAY) > 200
        q = np.array(f["quad_px"], dtype=np.int32)
        y0, y1 = max(0, int(q[:, 1].min())), min(360, int(q[:, 1].max()))
        subj_band = np.zeros((360, 640), dtype=bool)
        subj_band[y0:y1, :] = True
        m_core = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        os_core = m_core & subj_band
        ob_core = m_core & (~subj_band)
        if np.any(os_core) and np.any(ob_core):
            pillar_diffs.append(float(np.linalg.norm(fo[os_core].mean(axis=0) - fo[ob_core].mean(axis=0))))
    cap_out.release()
    cap_msk.release()

    # Specifically inspect frame 41-42 occlusion window
    f41_42 = [f for f in frames if f["frame"] in (41, 42)]
    max_reproj_41_42 = max((f["reprojection_error"] for f in f41_42), default=0.0)
    return {
        "occluder_bleed_core_rgb_diff": round(float(np.mean(pillar_diffs)), 3) if pillar_diffs else 0.0,
        "frame_41_42_max_reproj_px": round(float(max_reproj_41_42), 3),
        "frame_41_42_resets": sum(1 for f in f41_42 if f["is_reset"]),
        "frame_41_42_clamps": sum(1 for f in f41_42 if f.get("clamped", False)),
    }


def main() -> None:
    ensure_project_dirs()
    AB_ROOT.mkdir(parents=True, exist_ok=True)

    tests_cfg = {
        1: {
            "video": VALIDATION_ROOT / "test1_telemetry" / "input_test1.mp4",
            "sprites": VALIDATION_ROOT / "test1_telemetry" / "sprites",
            "skip_voice": False,
            "target_wav": VALIDATION_ROOT / "test1_telemetry" / "target_voice.wav",
            "occluder_mask": None,
        },
        2: {
            "video": VALIDATION_ROOT / "test2_jerky_motion" / "input_test2.mp4",
            "sprites": VALIDATION_ROOT / "test2_jerky_motion" / "sprites",
            "skip_voice": True,
            "target_wav": None,
            "occluder_mask": None,
        },
        3: {
            "video": VALIDATION_ROOT / "test3_lighting_blending" / "input_test3.mp4",
            "sprites": VALIDATION_ROOT / "test3_lighting_blending" / "sprites",
            "skip_voice": True,
            "target_wav": None,
            "occluder_mask": None,
        },
        4: {
            "video": VALIDATION_ROOT / "test4_occlusions" / "input_test4.mp4",
            "sprites": VALIDATION_ROOT / "test4_occlusions" / "sprites",
            "skip_voice": True,
            "target_wav": None,
            "occluder_mask": VALIDATION_ROOT / "test4_occlusions" / "occluder_mask.mp4",
        },
    }

    gt2 = _reconstruct_test2_gt()
    gt4, _ = _reconstruct_test4_gt()

    results: Dict[str, Dict[str, Any]] = {"local_gaussian": {}, "patch_zscore": {}}

    for mode in ("local_gaussian", "patch_zscore"):
        for tid in (1, 2, 3, 4):
            cfg = tests_cfg[tid]
            print(f"\n>>> Running A/B Benchmark: mode={mode} | Test {tid} <<<", flush=True)
            out = _run_one_mode_on_test(
                tid,
                mode,
                cfg["video"],
                cfg["sprites"],
                cfg["skip_voice"],
                cfg["target_wav"],
                cfg["occluder_mask"],
            )
            man = out["manifest"]
            frms = man["frames"]
            non_init_resets = sum(1 for f in frms if f["is_reset"] and f["frame"] > 1)
            max_reproj = round(max(f["reprojection_error"] for f in frms), 3)
            entry: Dict[str, Any] = {
                "output_video": out["output_video"],
                "latency_ms": out["latency_ms"],
                "non_init_resets": non_init_resets,
                "clamp_count": man["clamp_count"],
                "max_reproj_px": max_reproj,
            }
            if tid == 2:
                m_drift, x_drift = _eval_tracking_drift(frms, gt2)
                entry["mean_drift_px"] = m_drift
                entry["max_drift_px"] = x_drift
            elif tid == 3:
                entry["photometric"] = _eval_test3_photometric(cfg["video"], Path(out["output_video"]), frms)
            elif tid == 4:
                m_drift, x_drift = _eval_tracking_drift(frms, gt4)
                entry["mean_drift_px"] = m_drift
                entry["max_drift_px"] = x_drift
                entry["occlusion"] = _eval_test4_occlusion(Path(out["output_video"]), cfg["occluder_mask"], frms)

            results[mode][f"test_{tid}"] = entry

    # Evaluate 5% Decision Criteria
    lg = results["local_gaussian"]
    pz = results["patch_zscore"]

    lg_mw_mean = float(np.mean([lg[f"test_{i}"]["latency_ms"]["middleware"]["mean"] for i in (1, 2, 3, 4)]))
    pz_mw_mean = float(np.mean([pz[f"test_{i}"]["latency_ms"]["middleware"]["mean"] for i in (1, 2, 3, 4)]))
    cpu_saved_ms = round(lg_mw_mean - pz_mw_mean, 3)

    lg_resets = sum(lg[f"test_{i}"]["non_init_resets"] for i in (2, 4))
    pz_resets = sum(pz[f"test_{i}"]["non_init_resets"] for i in (2, 4))

    lg_max_drift = max(lg["test_2"]["max_drift_px"], lg["test_4"]["max_drift_px"])
    pz_max_drift = max(pz["test_2"]["max_drift_px"], pz["test_4"]["max_drift_px"])
    drift_delta_pct = ((pz_max_drift - lg_max_drift) / max(1e-6, lg_max_drift)) * 100.0

    lg_f49 = lg["test_3"]["photometric"]["frame_49_luminance_mismatch_luma255"]
    pz_f49 = pz["test_3"]["photometric"]["frame_49_luminance_mismatch_luma255"]
    f49_delta_pct = ((pz_f49 - lg_f49) / max(1e-6, lg_f49)) * 100.0

    lg_t3_mean = lg["test_3"]["photometric"]["mean_roi_luminance_mismatch_luma255"]
    pz_t3_mean = pz["test_3"]["photometric"]["mean_roi_luminance_mismatch_luma255"]
    t3_delta_pct = ((pz_t3_mean - lg_t3_mean) / max(1e-6, lg_t3_mean)) * 100.0

    resets_ok = pz_resets <= max(lg_resets, int(math.floor(lg_resets * 1.05)))
    drift_ok = drift_delta_pct <= 5.0
    f49_ok = f49_delta_pct <= 5.0
    speed_ok = cpu_saved_ms > 0.5

    recommend_drop = bool(resets_ok and drift_ok and f49_ok and speed_ok)
    decision = {
        "local_gaussian_avg_middleware_ms": round(lg_mw_mean, 3),
        "patch_zscore_avg_middleware_ms": round(pz_mw_mean, 3),
        "middleware_ms_saved_per_frame": cpu_saved_ms,
        "resets_test2_4_local_gaussian": lg_resets,
        "resets_test2_4_patch_zscore": pz_resets,
        "max_drift_px_local_gaussian": lg_max_drift,
        "max_drift_px_patch_zscore": pz_max_drift,
        "max_drift_delta_pct": round(drift_delta_pct, 2),
        "frame49_mismatch_local_gaussian": lg_f49,
        "frame49_mismatch_patch_zscore": pz_f49,
        "frame49_mismatch_delta_pct": round(f49_delta_pct, 2),
        "test3_mean_mismatch_delta_pct": round(t3_delta_pct, 2),
        "criteria_passed": {
            "resets_within_5pct": resets_ok,
            "max_drift_within_5pct": drift_ok,
            "frame49_luminance_within_5pct": f49_ok,
            "saves_measurable_cpu_ms": speed_ok,
        },
        "recommendation": (
            "DROP local_gaussian in favor of patch_zscore"
            if recommend_drop
            else "KEEP local_gaussian as default (patch_zscore exceeded 5% accuracy/stability tolerance or lacked speedup)"
        ),
    }

    report = {"ab_results": results, "decision": decision}
    out_json = AB_ROOT / "ab_benchmark_report.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\n=== A/B BENCHMARK DECISION ===")
    print(json.dumps(decision, indent=2))
    print(f"Full report saved to {out_json}")


if __name__ == "__main__":
    main()

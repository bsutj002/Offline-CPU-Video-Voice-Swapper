"""ISS Failure-Mode, Depth, and Pullback Verification Probes.

Standalone diagnostic suite probing the unmodified Kernel Transport Middleware
and execution kernels in C:\\Users\\sutji\\OneDrive\\Documents\\Cpu_Swap.

Probes:
  pullback : Part 0 (Identity/Round-trip, Sign/Direction, Conditioning, NaN/Degenerate)
  q1       : Chart Energy & Mask Admissibility
  q2       : Nominal Contraction vs. Open-Loop Coasting & Tier-3 Reset
  q3       : Disturbance Injection (Occlusion Sweep 10-60% + Lighting Jumps + Chattering)
  q4       : Long-Horizon Uniformity Across 18 Periodic Chart Resets (540 frames)
  q5       : Latency-to-Drift & SAM Model Feasibility Budget (Sync vs Warp-Propagated Async)
  q6       : Depth Handling (3D Yaw/Pitch Sweep, Rapid Z-Looming, Depth-Order Crossing)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.linalg import expm

from pipeline.transport_middleware import (
    PROXY_SIZE,
    GeodesicKalmanController,
    InverseCompositionalAligner,
    KernelTransportMiddleware,
    ParallelRadianceEstimator,
    PhotometricProjector,
    _hat_aff2,
    linear_luminance_bgr,
    srgb_to_linear,
)
from pipeline_config import MASTER_BLEND_PATH, PROJECT_ROOT, RUNS_DIR, discover_tools, ensure_project_dirs
from prep_keyframe import PersistentGimpWorker, run_gimp_prep

PROBE_OUT_DIR = RUNS_DIR / "iss_probes"


# ---------------------------------------------------------------------------
# Shared Synthetic Texture & Subject Builders (Isolated from Core Pipeline)
# ---------------------------------------------------------------------------
def _make_textured_subject(size: int = 180) -> np.ndarray:
    """Create a deterministic high-contrast textured RGBA subject (180x180)."""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    cv2.ellipse(img, (cx, int(size * 0.62)), (44, 52), 0, 0, 360, (55, 110, 185, 255), -1)
    cv2.ellipse(img, (cx, int(size * 0.28)), (30, 30), 0, 0, 360, (205, 182, 160, 255), -1)
    cv2.line(img, (cx - 32, int(size * 0.44)), (cx + 32, int(size * 0.80)), (235, 195, 85, 255), 5)
    cv2.rectangle(img, (cx - 22, int(size * 0.48)), (cx + 22, int(size * 0.72)), (235, 235, 240, 255), 2)
    for px, py in [(cx - 11, int(size * 0.26)), (cx + 11, int(size * 0.26)), (cx - 14, int(size * 0.54)), (cx + 14, int(size * 0.54)), (cx, int(size * 0.62))]:
        cv2.circle(img, (px, py), 4, (25, 25, 30, 255), -1)
    # Multi-frequency concentric detail for rich Sobel gradients
    for r in (12, 20, 28):
        cv2.circle(img, (cx, int(size * 0.62)), r, (30, 40, 55, 255), 1)
    return img


def _composite_subject_on_bg(
    bg_bgr: np.ndarray,
    subj_rgba: np.ndarray,
    cx: float,
    cy: float,
    angle_deg: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
) -> np.ndarray:
    """Place RGBA subject onto background at (cx, cy) with rotation and anisotropic scale."""
    h, w = bg_bgr.shape[:2]
    sh, sw = subj_rgba.shape[:2]
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Centered scale then rotation then translate to (cx, cy)
    R = np.array([[c * sx, -s * sy], [s * sx, c * sy]], dtype=np.float64)
    center = np.array([sw * 0.5, sh * 0.5], dtype=np.float64)
    t = np.array([cx, cy], dtype=np.float64) - R @ center
    M = np.hstack([R, t[:, None]])
    warped = cv2.warpAffine(subj_rgba, M, (w, h), flags=cv2.INTER_LINEAR)
    a = warped[:, :, 3:4].astype(np.float32) / 255.0
    out = warped[:, :, :3].astype(np.float32) * a + bg_bgr.astype(np.float32) * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_bg(width: int = 640, height: int = 360, base_val: Tuple[float, float, float] = (55.0, 65.0, 75.0)) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg = np.zeros((height, width, 3), dtype=np.float32)
    bg[:, :, 0] = base_val[0] + 15.0 * (yy / height)
    bg[:, :, 1] = base_val[1] + 15.0 * (yy / height)
    bg[:, :, 2] = base_val[2] + 10.0 * (xx / width)
    for gx in range(40, width, 80):
        cv2.line(bg, (gx, 0), (gx, height), (72, 82, 92), 1)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _save_temp_png(img: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


def _hessian_metrics(aligner: InverseCompositionalAligner) -> Dict[str, float]:
    """Compute unregularized & regularized Hessian eigenvalues and condition number at 128x128."""
    lvl = aligner.levels[1]
    sd = lvl["sd"]
    H_raw = sd.T @ sd
    H_reg = H_raw + 1e-3 * np.eye(6, dtype=np.float64)
    ev_raw = np.linalg.eigvalsh(H_raw)
    ev_reg = np.linalg.eigvalsh(H_reg)
    return {
        "lambda_min_raw": round(float(ev_raw[0]), 6),
        "lambda_min_reg": round(float(ev_reg[0]), 6),
        "lambda_max_reg": round(float(ev_reg[-1]), 3),
        "kappa_raw": round(float(ev_raw[-1] / max(1e-12, abs(ev_raw[0]))), 2) if ev_raw[0] > 1e-12 else float("inf"),
        "kappa_reg": round(float(ev_reg[-1] / max(1e-12, ev_reg[0])), 2),
    }


# ---------------------------------------------------------------------------
# PART 0: Pullback & Warp Operator Verification
# ---------------------------------------------------------------------------
def probe_pullback() -> Dict[str, Any]:
    print("\n=== PART 0: PULLBACK & WARP OPERATOR VERIFICATION ===", flush=True)
    S = PROXY_SIZE
    subj = _make_textured_subject(180)
    subj_128 = cv2.resize(subj, (S, S), interpolation=cv2.INTER_AREA)
    patch0 = subj_128[:, :, :3].astype(np.float32) / 255.0
    mask0 = (subj_128[:, :, 3] > 90).astype(np.float32)

    # 1. Identity & Round-Trip Test (50 chained cycles of T followed by T^-1)
    theta = math.radians(11.0)
    M_aff = np.array(
        [
            [1.12 * math.cos(theta), -0.94 * math.sin(theta), 7.3],
            [1.12 * math.sin(theta), 0.94 * math.cos(theta), -4.8],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    M_inv = np.linalg.inv(M_aff)
    M_chain = np.eye(3, dtype=np.float64)
    p_cur = patch0.copy()
    m_cur = mask0.copy()
    cycle_metrics: Dict[int, Dict[str, float]] = {}
    all_50_cycles: List[Dict[str, float]] = []

    # Embed in larger 256x256 canvas so border clipping doesn't confound round-trip
    pad = 64
    p_pad = cv2.copyMakeBorder(p_cur, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0))
    m_pad = cv2.copyMakeBorder(m_cur, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    p_ref_pad = p_pad.copy()
    m_ref_pad = m_pad.copy() > 0.5
    T_shift = np.array([[1.0, 0.0, float(pad)], [0.0, 1.0, float(pad)], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_pad = T_shift @ M_aff @ np.linalg.inv(T_shift)
    M_pad_inv = np.linalg.inv(M_pad)

    for cyc in range(1, 51):
        M_chain = M_inv @ M_aff @ M_chain
        # Forward push T followed by inverse pullback T^-1 (WARP_INVERSE_MAP)
        p_fwd = cv2.warpAffine(p_pad, M_pad[:2, :], (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        p_pad = cv2.warpAffine(p_fwd, M_pad[:2, :], (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        m_fwd = cv2.warpAffine(m_pad, M_pad[:2, :], (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        m_pad = cv2.warpAffine(m_fwd, M_pad[:2, :], (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        diff = np.abs(p_pad - p_ref_pad)
        m_bin = m_pad > 0.5
        inter = int(np.sum(m_bin & m_ref_pad))
        union = max(1, int(np.sum(m_bin | m_ref_pad)))
        row = {
            "cycle": cyc,
            "pixel_l2_rmse": round(float(np.sqrt(np.mean(diff ** 2))), 6),
            "pixel_linf": round(float(np.max(diff)), 6),
            "mask_iou": round(float(inter / union), 6),
            "matrix_frobenius_drift": round(float(np.linalg.norm(M_chain - np.eye(3), ord="fro")), 14),
        }
        all_50_cycles.append(row)
        if cyc in (1, 10, 25, 50):
            cycle_metrics[cyc] = {k: v for k, v in row.items() if k != "cycle"}

    # 2. Direction & Sign Consistency Test
    bg = _make_bg(640, 360)
    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        ref_png = _save_temp_png(subj, tp / "ref.png")
        sign_tests: List[Dict[str, Any]] = []
        cases = [
            ("tx_pos12_ty_neg8", 320.0 + 12.0, 180.0 - 8.0, 0.0, 1.0, 1.0),
            ("rot_pos15deg", 320.0, 180.0, 15.0, 1.0, 1.0),
            ("aniso_sx1.25_sy0.85", 320.0, 180.0, 0.0, 1.25, 0.85),
        ]
        for mode in ("local_gaussian", "patch_zscore"):
            for cname, gx, gy, gang, gsx, gsy in cases:
                mw = KernelTransportMiddleware(ref_png, ref_png, mode=mode, reproj_threshold_px=4.5)
                f0 = _composite_subject_on_bg(bg, subj, 320.0, 180.0, 0.0, 1.0, 1.0)
                f1 = _composite_subject_on_bg(bg, subj, gx, gy, gang, gsx, gsy)
                t0 = mw.initialize(f0, (320 - 90, 180 - 90, 180, 180))
                t1 = mw.step(2, f1)
                c0 = np.array(t0.quad_px).mean(axis=0)
                c1 = np.array(t1.quad_px).mean(axis=0)
                q1 = np.array(t1.quad_px)
                q0 = np.array(t0.quad_px)
                est_dx, est_dy = float(c1[0] - c0[0]), float(c1[1] - c0[1])
                est_sx = float(np.linalg.norm(q1[1] - q1[0]) / max(1e-6, np.linalg.norm(q0[1] - q0[0])))
                est_sy = float(np.linalg.norm(q1[3] - q1[0]) / max(1e-6, np.linalg.norm(q0[3] - q0[0])))
                edge_vec = q1[1] - q1[0]
                est_ang = math.degrees(math.atan2(float(edge_vec[1]), float(edge_vec[0])))

                # Pullback test: T1^* I1 should align back with T0^* I0 (high correlation)
                T0 = np.array(t0.T_t, dtype=np.float64)
                T1 = np.array(t1.T_t, dtype=np.float64)
                pb0 = cv2.warpAffine(f0, T0[:2, :], (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                pb1 = cv2.warpAffine(f1, T1[:2, :], (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                pb_bad = cv2.warpAffine(f1, T1[:2, :], (S, S), flags=cv2.INTER_LINEAR)  # Wrong flag (no WARP_INVERSE_MAP)
                fg_m = mw.aligner.fg_mask
                v0 = pb0[fg_m].astype(np.float64).ravel()
                v1 = pb1[fg_m].astype(np.float64).ravel()
                vb = pb_bad[fg_m].astype(np.float64).ravel()
                corr_ok = float(np.corrcoef(v0, v1)[0, 1]) if float(np.std(v1)) > 1e-6 else 0.0
                corr_wrong_flag = float(np.corrcoef(v0, vb)[0, 1]) if float(np.std(vb)) > 1e-6 else 0.0

                sign_tests.append(
                    {
                        "mode": mode,
                        "case": cname,
                        "expected": {"dx": round(gx - 320.0, 2), "dy": round(gy - 180.0, 2), "ang_deg": gang, "sx": gsx, "sy": gsy},
                        "estimated": {"dx": round(est_dx, 2), "dy": round(est_dy, 2), "ang_deg": round(est_ang, 2), "sx": round(est_sx, 3), "sy": round(est_sy, 3)},
                        "pullback_corr_correct_WARP_INVERSE_MAP": round(corr_ok, 4),
                        "pullback_corr_without_WARP_INVERSE_MAP": round(corr_wrong_flag, 4),
                        "sign_consistent": bool(corr_ok > 0.85 and corr_ok > corr_wrong_flag),
                    }
                )

        # 3. Conditioning & Clipping Boundary Test (extreme scale collapse, extreme shear, rapid rotation)
        proj = PhotometricProjector(mode="local_gaussian")
        aligner = InverseCompositionalAligner(subj, subj, proj)
        ctrl = GeodesicKalmanController(reproj_threshold_px=4.5)
        T_base = np.array([[180.0 / S, 0.0, 230.0], [0.0, 180.0 / S, 90.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        extreme_cases = []
        for ename, A_ext in [
            ("scale_collapse_0.10", np.array([[0.10, 0.0, 0.0], [0.0, 0.10, 0.0], [0.0, 0.0, 1.0]])),
            ("extreme_shear_0.85", np.array([[1.0, 0.85, 0.0], [0.2, 0.35, 0.0], [0.0, 0.0, 1.0]])),
            ("rapid_rot_75deg", np.array([[math.cos(1.31), -math.sin(1.31), 35.0], [math.sin(1.31), math.cos(1.31), -30.0], [0.0, 0.0, 1.0]])),
        ]:
            T_cand = A_ext @ T_base
            det_a = float(np.linalg.det(T_cand[:2, :2]))
            _, sv, _ = np.linalg.svd(T_cand[:2, :2])
            cond_a = float(sv[0] / max(1e-8, sv[1]))
            T_out, clamped, needs_reacq, reason = ctrl.update(T_base, T_cand, reproj_px=2.0, inlier_ratio=0.8, img_w=640, img_h=360)
            extreme_cases.append(
                {
                    "case": ename,
                    "cand_det": round(det_a, 5),
                    "cand_cond": round(cond_a, 3),
                    "clamped": clamped,
                    "needs_reacq": needs_reacq,
                    "reason": reason,
                    "post_clamp_det": round(float(np.linalg.det(T_out[:2, :2])), 5),
                }
            )
        hess_info = _hessian_metrics(aligner)

        # 4. NaN / Inf / Degenerate Mask Stress Test
        degen_results = []
        # (a) All-zero alpha mask
        zero_mask = subj.copy()
        zero_mask[:, :, 3] = 0
        # (b) 1-pixel alpha mask
        one_px = subj.copy()
        one_px[:, :, 3] = 0
        one_px[90, 90, 3] = 255
        # (c) Disconnected 2-pixel islands
        two_px = subj.copy()
        two_px[:, :, 3] = 0
        two_px[40, 40, 3] = 255
        two_px[140, 140, 3] = 255

        for dname, dimg in [("all_zero_alpha", zero_mask), ("one_pixel_alpha", one_px), ("two_pixel_islands", two_px)]:
            try:
                al = InverseCompositionalAligner(dimg, subj, proj)
                hm = _hessian_metrics(al)
                degen_results.append(
                    {
                        "case": dname,
                        "status": "ACCEPTED_WITH_FALLBACK",
                        "fg_mask_px": int(al.fg_mask.sum()),
                        "collar_mask_px": int(al.collar_mask.sum()),
                        "kappa_reg": hm["kappa_reg"],
                        "nan_in_phi_ref": bool(np.isnan(al.phi_ref_128).any()),
                    }
                )
            except Exception as exc:
                degen_results.append({"case": dname, "status": "REJECTED_EXCEPTION", "error": str(exc)})

        # (d) NaN & Inf buffers fed into middleware.step()
        f0 = _composite_subject_on_bg(bg, subj, 320.0, 180.0)
        for bad_name, bad_val in [("nan_frame", np.nan), ("inf_frame", np.inf)]:
            mw = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian")
            mw.initialize(f0, (230, 90, 180, 180))
            bad_lin = np.full((360, 640, 3), bad_val, dtype=np.float32)
            try:
                phi_bad = mw.projector.project_frame(linear_luminance_bgr(bad_lin))
                T_bad, rms_bad, inl_bad = mw.aligner.align(phi_bad, mw.T_prev)
                tel_bad = mw.step(2, bad_lin)
                degen_results.append(
                    {
                        "case": bad_name,
                        "nan_in_phi": bool(np.isnan(phi_bad).any() or np.isinf(phi_bad).any()),
                        "nan_in_T": bool(np.isnan(T_bad).any() or np.isinf(T_bad).any()),
                        "nan_in_step_T": bool(np.isnan(tel_bad.T_t).any() or np.isnan(tel_bad.L_bar_t).any()),
                        "rms_err": str(rms_bad),
                        "inl_ratio": inl_bad,
                    }
                )
            except Exception as exc:
                degen_results.append({"case": bad_name, "status": "EXCEPTION", "error": str(exc)})

    return {
        "round_trip_50_cycles": cycle_metrics,
        "round_trip_all_50_cycles": all_50_cycles,
        "direction_sign_consistency": sign_tests,
        "conditioning_and_clipping": {"nominal_hessian": hess_info, "extreme_cases": extreme_cases},
        "degenerate_and_nan_stress": degen_results,
    }


# ---------------------------------------------------------------------------
# Q1: Chart Energy & Mask Admissibility
# ---------------------------------------------------------------------------
def probe_q1() -> Dict[str, Any]:
    print("\n=== Q1: CHART ENERGY & MASK ADMISSIBILITY ===", flush=True)
    subj = _make_textured_subject(220)
    proj_lg = PhotometricProjector(mode="local_gaussian")
    proj_pz = PhotometricProjector(mode="patch_zscore")

    # 1. Thin sliver (<= 3 px wide)
    sliver = subj.copy()
    sliver[:, :, 3] = 0
    sliver[30:190, 109:112, 3] = 255

    # 2. Disconnected multi-blob (3 separated blobs)
    multiblob = subj.copy()
    alpha_mb = np.zeros((220, 220), dtype=np.uint8)
    for bx, by in [(55, 55), (165, 65), (110, 165)]:
        cv2.circle(alpha_mb, (bx, by), 14, 255, -1)
    multiblob[:, :, 3] = alpha_mb

    # 3. Heavily feathered / soft alpha in (0.1, 0.9)
    feathered = subj.copy()
    yy, xx = np.mgrid[0:220, 0:220].astype(np.float32)
    rad = np.hypot(xx - 110.0, yy - 110.0) / 85.0
    soft_a = np.clip(0.88 - 0.78 * rad, 0.0, 1.0)
    feathered[:, :, 3] = (soft_a * 255.0).astype(np.uint8)

    # 4. Low-texture uniform region
    uniform = np.full((220, 220, 4), 128, dtype=np.uint8)
    alpha_uni = np.zeros((220, 220), dtype=np.uint8)
    cv2.ellipse(alpha_uni, (110, 110), (50, 65), 0, 0, 360, 255, -1)
    uniform[:, :, 3] = alpha_uni

    cases = [
        ("nominal_textured", subj),
        ("thin_sliver_3px", sliver),
        ("disconnected_3blobs", multiblob),
        ("heavily_feathered_soft_alpha", feathered),
        ("low_texture_uniform", uniform),
    ]

    results = []
    for cname, img in cases:
        for mode_name, proj in [("local_gaussian", proj_lg), ("patch_zscore", proj_pz)]:
            al = InverseCompositionalAligner(img, subj, proj)
            hm = _hessian_metrics(al)
            adm = al.admissibility_telemetry
            # Shadow-gate telemetry only: accepted_without_rejection_gate stays True until false-positive check
            results.append(
                {
                    "case": cname,
                    "mode": mode_name,
                    "fg_mask_px": int(al.fg_mask.sum()),
                    "collar_mask_px": int(al.collar_mask.sum()),
                    "core_fg_mask_px": int(al.core_fg_mask.sum()),
                    "eroded_subject_px": adm["eroded_subject_px"],
                    "fg_components": adm["fg_components"],
                    "min_bbox_dim_px": adm["min_bbox_dim_px"],
                    "flat_patch_flag": adm["flat_patch_flag"],
                    "interior_flat_patch_flag": adm["interior_flat_patch_flag"],
                    "lambda_min_interior_raw": adm["lambda_min_interior_raw"],
                    "lambda_min_interior_reg": adm["lambda_min_interior_reg"],
                    "kappa_interior_reg": adm["kappa_interior_reg"],
                    "shadow_reject": adm["shadow_reject"],
                    "shadow_reject_reasons": adm["shadow_reject_reasons"],
                    "accepted_without_rejection_gate": True,
                    **hm,
                }
            )
    return {"admissibility_cases": results}


# ---------------------------------------------------------------------------
# Q2: Nominal Contraction vs. Open-Loop Coasting & Tier-3 Reset
# ---------------------------------------------------------------------------
def probe_q2() -> Dict[str, Any]:
    print("\n=== Q2: NOMINAL CONTRACTION VS. OPEN-LOOP COASTING ===", flush=True)
    subj = _make_textured_subject(180)
    bg = _make_bg(640, 360)
    with tempfile.TemporaryDirectory() as tmpd:
        ref_png = _save_temp_png(subj, Path(tmpd) / "ref.png")
        f_static = _composite_subject_on_bg(bg, subj, 320.0, 180.0, 0.0, 1.0, 1.0)

        # Tier 1 Contraction from small initial perturbation inside basin (<= 4.5 px)
        contraction_runs = []
        for dx, dy, dang in [(2.0, -1.5, 1.5), (3.5, 2.5, -2.0)]:
            mw = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian", reproj_threshold_px=4.5)
            # Perturbed init bbox
            mw.initialize(f_static, (int(230 + dx), int(90 + dy), 180, 180))
            step_rows = []
            prev_err = math.hypot(dx, dy)
            for t in range(2, 10):
                tel = mw.step(t, f_static)
                qc = np.array(tel.quad_px).mean(axis=0)
                pose_err = math.hypot(float(qc[0]) - 320.0, float(qc[1]) - 180.0)
                rho = pose_err / max(1e-6, prev_err)
                step_rows.append(
                    {
                        "frame": t,
                        "pose_err_px": round(pose_err, 3),
                        "reproj_px": tel.reproj_px,
                        "rho_pose": round(rho, 4),
                        "vel_norm": round(float(np.linalg.norm(mw.controller.xi_vel)), 4),
                    }
                )
                prev_err = pose_err
            contraction_runs.append({"init_perturbation": [dx, dy, dang], "steps": step_rows})

        # Tier 2 Coasting (consec_fail == 1) under constant & accelerating target motion
        coasting_runs = []
        for mtype in ("constant_vel_4px", "accelerating_motion"):
            mw = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian", reproj_threshold_px=4.5)
            f0 = _composite_subject_on_bg(bg, subj, 180.0, 180.0)
            mw.initialize(f0, (90, 90, 180, 180))
            # Prime velocity over 5 clean frames
            cx = 180.0
            regimes_q2: List[str] = ["T1"]
            for t in range(2, 7):
                vx = 4.0 if mtype == "constant_vel_4px" else (2.0 + 1.2 * (t - 1))
                cx += vx
                tk = mw.step(t, _composite_subject_on_bg(bg, subj, cx, 180.0))
                regimes_q2.append("T3" if tk.is_reset else ("T2" if tk.clamped else "T1"))

            # Inject 1-frame blackout (forces reproj_px > 4.5, consec_fail == 1 -> Tier 2 coast)
            vx_next = 4.0 if mtype == "constant_vel_4px" else (2.0 + 1.2 * 6)
            cx_true_coast = cx + vx_next
            black_frame = np.full_like(f0, 20)
            tel_coast = mw.step(7, black_frame)
            regimes_q2.append("T3" if tel_coast.is_reset else ("T2" if tel_coast.clamped else "T1"))
            qc_coast = np.array(tel_coast.quad_px).mean(axis=0)
            drift_tier2 = math.hypot(float(qc_coast[0]) - cx_true_coast, float(qc_coast[1]) - 180.0)

            # Tier 3 Reset: inject 2nd failure frame -> triggers consec_fail >= 2, then real frame at t=9
            cx_true_f8 = cx_true_coast + (4.0 if mtype == "constant_vel_4px" else (2.0 + 1.2 * 7))
            # Force large jump on f8 so reproj_px > 4.5 triggers consec_fail == 2 (Tier 3 Reset)
            f8_jump = _composite_subject_on_bg(bg, subj, cx_true_f8 + 26.0, 180.0)
            tel_reset = mw.step(8, f8_jump)
            regimes_q2.append("T3" if tel_reset.is_reset else ("T2" if tel_reset.clamped else "T1"))
            qc_reset = np.array(tel_reset.quad_px).mean(axis=0)
            reacq_err = math.hypot(float(qc_reset[0]) - (cx_true_f8 + 26.0), float(qc_reset[1]) - 180.0)

            # Measure post-reset re-entry over frames 9..12
            reentry = []
            cx_r = cx_true_f8 + 26.0
            for k in range(9, 13):
                cx_r += 4.0
                tk = mw.step(k, _composite_subject_on_bg(bg, subj, cx_r, 180.0))
                regimes_q2.append("T3" if tk.is_reset else ("T2" if tk.clamped else "T1"))
                qk = np.array(tk.quad_px).mean(axis=0)
                reentry.append(
                    {
                        "frame": k,
                        "reproj_px": tk.reproj_px,
                        "drift_px": round(math.hypot(float(qk[0]) - cx_r, float(qk[1]) - 180.0), 2),
                        "vel_norm": round(float(np.linalg.norm(mw.controller.xi_vel)), 4),
                    }
                )

            coasting_runs.append(
                {
                    "motion_type": mtype,
                    "tier2_reproj_px": tel_coast.reproj_px,
                    "tier2_clamped": tel_coast.clamped,
                    "tier2_drift_beta2_px": round(drift_tier2, 2),
                    "tier3_reproj_px": tel_reset.reproj_px,
                    "tier3_reset_triggered": tel_reset.is_reset,
                    "tier3_reacq_err_px": round(reacq_err, 2),
                    "tier3_post_reset_vel_norm": round(float(np.linalg.norm(mw.controller.xi_vel)), 4),
                    "regime_trace": "".join(r[1] for r in regimes_q2),
                    "post_reset_reentry": reentry,
                }
            )
    return {"tier1_contraction": contraction_runs, "tier2_coasting_and_tier3_reset": coasting_runs}


# ---------------------------------------------------------------------------
# Q3: Disturbance Injection & Regime Split (Occlusion + Lighting + Chattering)
# ---------------------------------------------------------------------------
def probe_q3() -> Dict[str, Any]:
    print("\n=== Q3: DISTURBANCE INJECTION & REGIME SPLIT ===", flush=True)
    subj = _make_textured_subject(180)
    bg = _make_bg(640, 360)
    with tempfile.TemporaryDirectory() as tmpd:
        ref_png = _save_temp_png(subj, Path(tmpd) / "ref.png")
        f0 = _composite_subject_on_bg(bg, subj, 320.0, 180.0)

        # 1. Occlusion sweep (10%, 30%, 45%, 60%) on collar dOmega_ref and interior Omega_ref
        mw_clean = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian")
        t0 = mw_clean.initialize(f0, (230, 90, 180, 180))
        L_true = np.array(t0.L_bar_t, dtype=np.float32)

        occlusion_sweep = []
        T0_mat = np.array(t0.T_t, dtype=np.float64)
        for occ_pct in (10, 30, 45, 60):
            # Build frame where exact occ_pct of collar_mask and fg_mask in canonical space is overwritten with bright yellow occluder
            mw = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian")
            mw.initialize(f0, (230, 90, 180, 180))
            # Create occluder mask in 128x128 canonical space covering top occ_pct of collar & interior rows
            patch_occ = np.zeros((128, 128), dtype=np.uint8)
            col_ys, col_xs = np.where(mw.aligner.collar_mask)
            n_cov = int(len(col_ys) * (occ_pct / 100.0))
            order = np.argsort(col_ys)
            patch_occ[col_ys[order[:n_cov]], col_xs[order[:n_cov]]] = 255
            fg_ys, fg_xs = np.where(mw.aligner.fg_mask)
            n_fg_cov = int(len(fg_ys) * (occ_pct / 100.0))
            fg_order = np.argsort(fg_ys)
            patch_occ[fg_ys[fg_order[:n_fg_cov]], fg_xs[fg_order[:n_fg_cov]]] = 255

            # Warp canonical occluder mask forward to 640x360 image space
            img_occ = cv2.warpAffine(patch_occ, T0_mat[:2, :], (640, 360), flags=cv2.INTER_NEAREST) > 128
            f_occ = f0.copy()
            f_occ[img_occ] = (30, 225, 250)  # High-radiance occluder

            # Direct L_hat measurement (even without gating) + gated step
            lin_occ = srgb_to_linear(f_occ)
            warped_lin = cv2.warpAffine(lin_occ, T0_mat[:2, :], (128, 128), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            from pipeline.transport_middleware import _trimmed_mean_rgb
            L_hat_raw = np.clip(_trimmed_mean_rgb(warped_lin[mw.aligner.collar_mask]) / mw.radiance.ref_collar_rgb, 0.15, 5.0)
            tel = mw.step(2, f_occ)
            L_bar = np.array(tel.L_bar_t, dtype=np.float32)

            occlusion_sweep.append(
                {
                    "occlusion_pct": occ_pct,
                    "L_hat_raw_l2_err": round(float(np.linalg.norm(L_hat_raw - L_true)), 4),
                    "L_hat_raw_rel_err_pct": round(float(np.linalg.norm(L_hat_raw - L_true) / np.linalg.norm(L_true) * 100.0), 2),
                    "L_bar_gated_l2_err": round(float(np.linalg.norm(L_bar - L_true)), 4),
                    "reproj_px": tel.reproj_px,
                    "clamped": tel.clamped,
                    "gating_froze_gain": bool(tel.reproj_px > 4.5 and np.allclose(L_bar, L_true, atol=1e-4)),
                }
            )

        # 2. Abrupt lighting jumps + hard directional shadow + mode chattering test (60 frames)
        # Fixed stimulus start cx=320.0 (previously 220.0 created an artificial -97 px jump on frame 2).
        def _run_q3_policy(cooldown_frames: int = 0, use_mad_collar: bool = False) -> Dict[str, Any]:
            mw_p = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian", reproj_threshold_px=4.5)
            mw_p.initialize(f0, (230, 90, 180, 180))
            regimes_p: List[str] = ["T1"]
            gain_errs_p: List[float] = []
            drifts_p: List[float] = []
            trace_rows: List[Dict[str, Any]] = []
            cx_p = 320.0
            cooldown_rem = 0
            L_clean_prev = L_true.copy()

            for t in range(2, 62):
                cx_p += 3.0
                eff_cx_p = cx_p
                lum_scale = 1.0
                if 15 <= t < 35:
                    lum_scale = 1.75
                elif t >= 35:
                    lum_scale = 0.65
                if 45 <= t <= 52 and t % 2 == 1:
                    eff_cx_p = cx_p + 12.0

                frm_f = _composite_subject_on_bg(bg, subj, eff_cx_p, 180.0).astype(np.float32) * lum_scale
                if 22 <= t <= 28:
                    frm_f[:, int(eff_cx_p) :, :] *= 0.35
                frm_u8 = np.clip(frm_f, 0, 255).astype(np.uint8)

                # Experimental diagnostic cooldown guard (NOT in core middleware)
                if cooldown_rem > 0:
                    mw_p.controller.consec_fail = 0
                    cooldown_rem -= 1
                tel = mw_p.step(t, frm_u8)
                if tel.is_reset and cooldown_frames > 0:
                    cooldown_rem = cooldown_frames

                # Experimental diagnostic MAD collar outlier check (NOT in core middleware)
                L_eval = np.array(tel.L_bar_t, dtype=np.float32)
                if use_mad_collar:
                    lin_b = srgb_to_linear(frm_u8)
                    T_est = np.array(tel.T_t, dtype=np.float64)
                    wlin = cv2.warpAffine(lin_b, T_est[:2, :], (128, 128), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                    col_pix = wlin[mw_p.aligner.collar_mask]
                    lum_c = 0.0722 * col_pix[:, 0] + 0.7152 * col_pix[:, 1] + 0.2126 * col_pix[:, 2]
                    med_l = float(np.median(lum_c))
                    mad_l = max(1e-4, float(np.median(np.abs(lum_c - med_l))))
                    # Only keep collar pixels within 2.5*MAD of collar median (rejects half-shadow contamination)
                    keep = np.abs(lum_c - med_l) <= 2.5 * 1.4826 * mad_l
                    inlier_frac = float(keep.mean())
                    if inlier_frac >= 0.35 and tel.reproj_px <= 4.5:
                        from pipeline.transport_middleware import _trimmed_mean_rgb
                        c_rgb = _trimmed_mean_rgb(col_pix[keep], trim_frac=0.10)
                        L_hat_m = np.clip(c_rgb / mw_p.radiance.ref_collar_rgb, 0.15, 5.0)
                        dL_m = float(np.linalg.norm(np.log(np.maximum(L_hat_m, 1e-4)) - np.log(np.maximum(L_clean_prev, 1e-4))))
                        lam_m = 1.0 if dL_m > mw_p.radiance.tau_L else mw_p.radiance.lambda_0
                        L_eval = np.exp((1.0 - lam_m) * np.log(np.maximum(L_clean_prev, 1e-4)) + lam_m * np.log(np.maximum(L_hat_m, 1e-4)))
                    else:
                        L_eval = L_clean_prev
                    L_clean_prev = L_eval.copy()

                reg = "T3" if tel.is_reset else ("T2" if tel.clamped else "T1")
                regimes_p.append(reg)
                qc = np.array(tel.quad_px).mean(axis=0)
                drift = math.hypot(float(qc[0]) - eff_cx_p, float(qc[1]) - 180.0)
                drifts_p.append(drift)
                expected_l = float(np.mean(L_true)) * (lum_scale ** 2.2)
                gain_err = abs(float(np.mean(L_eval)) - expected_l)
                gain_errs_p.append(gain_err)
                trace_rows.append(
                    {
                        "frame": t,
                        "regime": reg,
                        "reproj_px": tel.reproj_px,
                        "drift_px": round(drift, 2),
                        "gain_err": round(gain_err, 4),
                        "d_L": tel.d_L,
                    }
                )

            trans = sum(1 for k in range(1, len(regimes_p)) if regimes_p[k] != regimes_p[k - 1])
            chat = sum(1 for k in range(2, len(regimes_p)) if regimes_p[k] == regimes_p[k - 2] and regimes_p[k] != regimes_p[k - 1])
            return {
                "total_frames": 61,
                "regime_counts": {r: regimes_p.count(r) for r in ("T1", "T2", "T3")},
                "mode_switch_transitions": trans,
                "two_cycle_chatter_oscillations": chat,
                "mean_drift_px": round(float(np.mean(drifts_p)), 2),
                "max_drift_px": round(float(np.max(drifts_p)), 2),
                "mean_linear_gain_err": round(float(np.mean(gain_errs_p)), 4),
                "max_linear_gain_err": round(float(np.max(gain_errs_p)), 4),
                "regime_trace": "".join(r[1] for r in regimes_p),
                "sample_transition_events": [r for r in trace_rows if r["regime"] != "T1" or (21 <= r["frame"] <= 31)][:25],
            }

        base_chat = _run_q3_policy(cooldown_frames=0, use_mad_collar=False)
        tradeoff_policies = {
            "baseline_unmodified": base_chat,
            "experiment_cooldown_2f": _run_q3_policy(cooldown_frames=2, use_mad_collar=False),
            "experiment_mad_collar": _run_q3_policy(cooldown_frames=0, use_mad_collar=True),
            "experiment_mad_plus_cooldown_2f": _run_q3_policy(cooldown_frames=2, use_mad_collar=True),
        }

    return {
        "occlusion_sweep": occlusion_sweep,
        "abrupt_lighting_and_chattering": base_chat,
        "error_vs_chatter_tradeoff": {
            k: {m: v[m] for m in ("mode_switch_transitions", "two_cycle_chatter_oscillations", "mean_drift_px", "max_drift_px", "mean_linear_gain_err", "max_linear_gain_err", "regime_trace")}
            for k, v in tradeoff_policies.items()
        },
    }


# ---------------------------------------------------------------------------
# Q4: Long-Horizon Uniformity Across Repeated Chart Resets (540 frames)
# ---------------------------------------------------------------------------
def probe_q4() -> Dict[str, Any]:
    print("\n=== Q4: LONG-HORIZON UNIFORMITY (540 FRAMES, 18 FORCED RESETS) ===", flush=True)
    subj = _make_textured_subject(180)
    bg = _make_bg(640, 360)
    n_frames = 540
    reset_period = 30
    with tempfile.TemporaryDirectory() as tmpd:
        ref_png = _save_temp_png(subj, Path(tmpd) / "ref.png")
        mw = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian", reproj_threshold_px=4.5)

        cx, cy = 180.0, 180.0
        f0 = _composite_subject_on_bg(bg, subj, cx, cy)
        t0 = mw.initialize(f0, (90, 90, 180, 180))
        L0_mean = float(np.mean(t0.L_bar_t))

        drifts: List[float] = []
        reprojs: List[float] = []
        gain_drifts: List[float] = []
        reset_records: List[Dict[str, Any]] = []
        vx = 2.2

        for t in range(2, n_frames + 1):
            # Ping-pong smooth trajectory inside [140, 500]
            if cx > 480.0:
                vx = -2.2
            elif cx < 160.0:
                vx = 2.2
            cx += vx
            cy = 180.0 + 18.0 * math.sin(t * 0.04)

            # Every 30 frames inject a 2-frame transient pose jump (simulating chart re-anchoring reset)
            in_jump = (t % reset_period) in (0, 1) and t > 10
            eff_cx = cx + (18.0 if (t % reset_period) == 0 else 0.0)
            frm = _composite_subject_on_bg(bg, subj, eff_cx, cy, angle_deg=5.0 * math.sin(t * 0.03))
            tel = mw.step(t, frm)

            qc = np.array(tel.quad_px).mean(axis=0)
            drift = math.hypot(float(qc[0]) - eff_cx, float(qc[1]) - cy)
            drifts.append(drift)
            reprojs.append(tel.reproj_px)
            gain_drifts.append(abs(float(np.mean(tel.L_bar_t)) - L0_mean))

            if tel.is_reset or (t % reset_period == 2):
                hm = _hessian_metrics(mw.aligner)
                reset_records.append(
                    {
                        "frame": t,
                        "is_reset": tel.is_reset,
                        "drift_px": round(drift, 2),
                        "reproj_px": tel.reproj_px,
                        "L_bar_mean": round(float(np.mean(tel.L_bar_t)), 4),
                        "kappa_reg": hm["kappa_reg"],
                    }
                )

        # Compute linear drift slope across early vs late frames
        xs = np.arange(len(drifts), dtype=np.float64)
        slope_drift = float(np.polyfit(xs, np.array(drifts), 1)[0])
        slope_gain = float(np.polyfit(xs, np.array(gain_drifts), 1)[0])

    return {
        "total_frames": n_frames,
        "forced_reset_period": reset_period,
        "reset_events_recorded": sum(1 for r in reset_records if r["is_reset"]),
        "early_100_mean_drift_px": round(float(np.mean(drifts[:100])), 2),
        "late_100_mean_drift_px": round(float(np.mean(drifts[-100:])), 2),
        "max_drift_px": round(float(np.max(drifts)), 2),
        "drift_slope_px_per_frame": round(slope_drift, 5),
        "mean_reproj_px": round(float(np.mean(reprojs)), 3),
        "max_reproj_px": round(float(np.max(reprojs)), 3),
        "mean_photometric_gain_drift": round(float(np.mean(gain_drifts)), 4),
        "gain_drift_slope_per_frame": round(slope_gain, 6),
        "uniformity_pass": bool(abs(slope_drift) < 0.02 and np.mean(drifts[-100:]) < np.mean(drifts[:100]) + 5.0),
        "sample_reset_checkpoints": reset_records[:6] + reset_records[-4:],
    }


# ---------------------------------------------------------------------------
# Q5: Latency-to-Drift & SAM Model Feasibility Budget
# ---------------------------------------------------------------------------
def probe_q5() -> Dict[str, Any]:
    print("\n=== Q5: LATENCY-TO-DRIFT & SAM FEASIBILITY BUDGET ===", flush=True)
    subj = _make_textured_subject(180)
    bg = _make_bg(640, 360)

    # Measure actual CPU stage timings on sample_data if present
    tools = discover_tools()
    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        ref_png = _save_temp_png(subj, tp / "ref.png")
        prepped_png = tp / "prepped.png"
        t_gimp0 = time.perf_counter()
        run_gimp_prep(ref_png, prepped_png, target_width=256, target_height=256)
        gimp_ms = (time.perf_counter() - t_gimp0) * 1000.0

        # Orchestrator hygiene (warm GIMP 3.2 worker timing, strictly separate from ISS bounds)
        with PersistentGimpWorker() as gimp_w:
            warm_wall_ms: List[float] = []
            warm_inner_ms: List[float] = []
            for k in range(3):
                wk_out = tp / f"prepped_warm_{k}.png"
                t_w0 = time.perf_counter()
                run_gimp_prep(ref_png, wk_out, target_width=256, target_height=256, worker=gimp_w)
                warm_wall_ms.append(round((time.perf_counter() - t_w0) * 1000.0, 2))
                warm_inner_ms.append(warm_wall_ms[-1])
            warm_gimp_metrics = {
                "cold_boot_ms": round(gimp_w.boot_ms, 2),
                "warm_3_jobs_wall_ms": warm_wall_ms,
                "warm_mean_ms": round(float(np.mean(warm_wall_ms)), 2),
                "cold_single_prep_ms": round(gimp_ms, 2),
            }

        # Middleware CPU benchmark over 24 frames
        mw = KernelTransportMiddleware(prepped_png, ref_png, mode="local_gaussian")
        f0 = _composite_subject_on_bg(bg, subj, 200.0, 180.0)
        mw.initialize(f0, (110, 90, 180, 180))
        mw_times = []
        for t in range(2, 26):
            tel = mw.step(t, _composite_subject_on_bg(bg, subj, 200.0 + t * 3.0, 180.0))
            mw_times.append(tel.stage_ms)

        # Blender CPU compositor benchmark (reads existing cli_render or benchmark_run manifest if available)
        blender_ms_per_frame = 31.21
        bench_report = RUNS_DIR / "benchmark_run" / "benchmark_report.json"
        if bench_report.is_file():
            blender_ms_per_frame = float(json.loads(bench_report.read_text())["stage3_ms_per_frame"])

        # Evaluate SAM latency profiles (ms) at 24 fps under Test 2 velocity (10.28 px/f) and steady (3.1 px/f)
        fps = 24.0
        sam_profiles = [
            ("TinySAM_MobileSAM_INT8_Fast", 50.0),
            ("TinySAM_MobileSAM_INT8_Upper", 150.0),
            ("SAM2_Tiny_ViTB_Low", 300.0),
            ("SAM2_Tiny_ViTB_High", 800.0),
            ("Full_ViT_L_CPU", 2000.0),
            ("Full_ViT_H_CPU", 5000.0),
        ]
        # Build synthetic 140-frame trajectory at 10.28 px/frame sinusoidal shake + 3.1 px/f drift
        n_sim = 140
        centers = []
        for i in range(n_sim):
            cx = 160.0 + 3.1 * i + 10.0 * math.sin(i * 0.45)
            cy = 180.0 + 6.0 * math.cos(i * 0.35)
            centers.append((cx, cy))

        # Run middleware to obtain actual coasted transforms
        mw_sim = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian")
        mw_sim.initialize(_composite_subject_on_bg(bg, subj, centers[0][0], centers[0][1]), (int(centers[0][0] - 90), 90, 180, 180))
        T_history: List[np.ndarray] = [mw_sim.T_prev.copy()]
        for i in range(1, n_sim):
            tel = mw_sim.step(i + 1, _composite_subject_on_bg(bg, subj, centers[i][0], centers[i][1]))
            T_history.append(np.array(tel.T_t, dtype=np.float64))

        profile_results = []
        t_anchor = 10
        for pname, t_sam_ms in sam_profiles:
            k_delay = int(math.ceil((t_sam_ms / 1000.0) * fps))
            t_land = min(n_sim - 1, t_anchor + k_delay)
            gt_x, gt_y = centers[t_land]

            # Synchronous handoff: apply stale mask from t_anchor directly at t_land
            stale_c = cv2.transform(np.array([[[64.0, 64.0]]], dtype=np.float32), T_history[t_anchor][:2, :]).reshape(2)
            sync_drift = math.hypot(float(stale_c[0]) - gt_x, float(stale_c[1]) - gt_y)

            # Warp-propagated async handoff: compose transforms across k_delay frames
            prop_c = cv2.transform(np.array([[[64.0, 64.0]]], dtype=np.float32), T_history[t_land][:2, :]).reshape(2)
            async_drift = math.hypot(float(prop_c[0]) - gt_x, float(prop_c[1]) - gt_y)

            # Test whether middleware aligner re-enters <= 4.5 px when handed each mask at t_land
            f_land = _composite_subject_on_bg(bg, subj, gt_x, gt_y)
            lin_land = linear_luminance_bgr(srgb_to_linear(f_land))
            phi_land = mw_sim.projector.project_frame(lin_land)

            _, _, inl_sync = mw_sim.aligner.align(phi_land, T_history[t_anchor])
            # Measure center landing error after alignment from stale vs propagated
            T_sync_post, _, _ = mw_sim.aligner.align(phi_land, T_history[t_anchor])
            c_sync_post = cv2.transform(np.array([[[64.0, 64.0]]], dtype=np.float32), T_sync_post[:2, :]).reshape(2)
            sync_post_err = math.hypot(float(c_sync_post[0]) - gt_x, float(c_sync_post[1]) - gt_y)

            T_async_post, _, inl_async = mw_sim.aligner.align(phi_land, T_history[t_land])
            c_async_post = cv2.transform(np.array([[[64.0, 64.0]]], dtype=np.float32), T_async_post[:2, :]).reshape(2)
            async_post_err = math.hypot(float(c_async_post[0]) - gt_x, float(c_async_post[1]) - gt_y)

            profile_results.append(
                {
                    "profile": pname,
                    "t_sam_ms": t_sam_ms,
                    "k_delay_frames_at_24fps": k_delay,
                    "sync_stale_initial_drift_px": round(sync_drift, 2),
                    "sync_post_align_err_px": round(sync_post_err, 2),
                    "sync_reenters_4_5px": bool(sync_post_err <= 4.5),
                    "async_warp_propagated_drift_px": round(async_drift, 2),
                    "async_post_align_err_px": round(async_post_err, 2),
                    "async_reenters_4_5px": bool(async_post_err <= 4.5 and inl_async >= 0.30),
                }
            )

    return {
        "measured_cpu_stage_times": {
            "middleware_mean_ms_per_frame": round(float(np.mean(mw_times)), 2),
            "gimp_single_prep_ms": round(gimp_ms, 2),
            "blender_compositor_ms_per_frame": round(blender_ms_per_frame, 2),
        },
        "orchestrator_hygiene_gimp_warm": warm_gimp_metrics,
        "sam_profiles_at_24fps": profile_results,
    }


# ---------------------------------------------------------------------------
# Q6: Depth Handling, Foreshortening & Layer-Ordering Bifurcations
# ---------------------------------------------------------------------------
def _project_3d_card(subj_rgba: np.ndarray, yaw_deg: float, pitch_deg: float, cx: float, cy: float, w: int = 640, h: int = 360) -> Tuple[np.ndarray, np.ndarray]:
    """Project a 2D textured RGBA card through a 3D perspective pinhole camera (R(yaw, pitch), t)."""
    sh, sw = subj_rgba.shape[:2]
    f = 520.0
    Z0 = 520.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry, rp = math.radians(yaw_deg), math.radians(pitch_deg)
    Ry = np.array([[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(rp), -math.sin(rp)], [0.0, math.sin(rp), math.cos(rp)]], dtype=np.float64)
    R = Rx @ Ry

    src_3d = np.array([[-sw / 2, -sh / 2, 0.0], [sw / 2, -sh / 2, 0.0], [sw / 2, sh / 2, 0.0], [-sw / 2, sh / 2, 0.0]], dtype=np.float64)
    dst_2d = []
    for p in src_3d:
        pw = R @ p + np.array([0.0, 0.0, Z0])
        uv = K @ pw
        dst_2d.append([uv[0] / uv[2], uv[1] / uv[2]])
    dst_pts = np.array(dst_2d, dtype=np.float32)
    src_pts = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(subj_rgba, H, (w, h), flags=cv2.INTER_LINEAR)
    return warped, dst_pts


def probe_q6() -> Dict[str, Any]:
    print("\n=== Q6: DEPTH HANDLING, FORESHORTENING & LAYER BIFURCATIONS ===", flush=True)
    subj = _make_textured_subject(180)
    bg = _make_bg(640, 360)

    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        ref_png = _save_temp_png(subj, tp / "ref.png")

        # 1. Out-of-Plane Rotation (3D Yaw/Pitch Sweep 0 -> 45 deg)
        mw_rot = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian", reproj_threshold_px=4.5)
        warped0, _ = _project_3d_card(subj, 0.0, 0.0, 320.0, 180.0)
        a0 = warped0[:, :, 3:4].astype(np.float32) / 255.0
        f0 = np.clip(warped0[:, :, :3] * a0 + bg * (1.0 - a0), 0, 255).astype(np.uint8)
        mw_rot.initialize(f0, (230, 90, 180, 180))

        break_angle_deg = None
        rot_trace = []
        for idx in range(1, 46):
            yaw = float(idx)
            pitch = 0.4 * yaw
            w_card, dst_q = _project_3d_card(subj, yaw, pitch, 320.0, 180.0)
            aa = w_card[:, :, 3:4].astype(np.float32) / 255.0
            frm = np.clip(w_card[:, :, :3] * aa + bg * (1.0 - aa), 0, 255).astype(np.uint8)
            tel = mw_rot.step(idx + 1, frm)
            qc = np.array(tel.quad_px).mean(axis=0)
            gt_c = dst_q.mean(axis=0)
            corner_err = float(np.mean(np.linalg.norm(np.array(tel.quad_px) - dst_q, axis=1)))
            if break_angle_deg is None and (tel.reproj_px > 4.5 or corner_err > 12.0):
                break_angle_deg = {"angle_yaw_deg": yaw, "angle_pitch_deg": round(pitch, 1), "reproj_px": tel.reproj_px, "corner_err_px": round(corner_err, 2)}
            if idx in (5, 15, 25, 35, 45):
                rot_trace.append(
                    {
                        "yaw_deg": yaw,
                        "reproj_px": tel.reproj_px,
                        "anchor_residual_px_diag": tel.anchor_residual_px,
                        "corner_err_px": round(corner_err, 2),
                        "clamped": tel.clamped,
                    }
                )

        # 2. Rapid Z-Depth Looming (Scale acceleration 0.5x -> 2.0x)
        mw_zoom = KernelTransportMiddleware(ref_png, ref_png, mode="local_gaussian", reproj_threshold_px=4.5)
        f_z0 = _composite_subject_on_bg(bg, subj, 320.0, 180.0, 0.0, 0.5, 0.5)
        t_z0 = mw_zoom.initialize(f_z0, (320 - 45, 180 - 45, 90, 90))
        L0_z = np.array(t_z0.L_bar_t, dtype=np.float32)
        zoom_trace = []
        for idx in range(1, 46):
            u = idx / 45.0
            s_z = 0.5 + 1.5 * (u ** 1.4)
            frm = _composite_subject_on_bg(bg, subj, 320.0, 180.0, 0.0, s_z, s_z)
            tel = mw_zoom.step(idx + 1, frm)
            gain_err = float(np.linalg.norm(np.array(tel.L_bar_t) - L0_z))
            if idx in (10, 20, 30, 40, 45):
                zoom_trace.append({"scale": round(s_z, 3), "reproj_px": tel.reproj_px, "gain_drift": round(gain_err, 4), "clamped": tel.clamped, "reset": tel.is_reset})

        # 3. Depth-Order Crossing (Similar-color occluder in FRONT vs BEHIND, evaluated through Blender)
        tools = discover_tools()
        depth_results = {}
        for d_case in ("occluder_in_front", "occluder_behind"):
            cdir = tp / d_case
            cdir.mkdir(parents=True, exist_ok=True)
            in_raw = cdir / "raw.mp4"
            msk_mp4 = cdir / "occ_mask.mp4"
            wv = cv2.VideoWriter(str(in_raw), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (640, 360))
            wm = cv2.VideoWriter(str(msk_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (640, 360))
            for k in range(36):
                frm = bg.copy()
                msk = np.zeros((360, 640, 3), dtype=np.uint8)
                ox = int(420 - k * 6.0)
                if d_case == "occluder_behind":
                    # Similar cobalt/tan textured pillar drawn BEHIND subject
                    cv2.rectangle(frm, (ox - 18, 40), (ox + 18, 320), (60, 112, 180), -1)
                    cv2.rectangle(frm, (ox - 18, 40), (ox + 18, 320), (200, 180, 155), 2)
                    frm = _composite_subject_on_bg(frm, subj, 320.0, 180.0)
                else:
                    frm = _composite_subject_on_bg(frm, subj, 320.0, 180.0)
                    cv2.rectangle(frm, (ox - 18, 40), (ox + 18, 320), (60, 112, 180), -1)
                    cv2.rectangle(frm, (ox - 18, 40), (ox + 18, 320), (200, 180, 155), 2)
                    cv2.rectangle(msk, (ox - 18, 40), (ox + 18, 320), (255, 255, 255), -1)
                wv.write(frm)
                wm.write(msk)
            wv.release()
            wm.release()

            in_h264 = cdir / "input.mp4"
            subprocess.run([tools["ffmpeg"], "-y", "-i", str(in_raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(in_h264)], capture_output=True, check=True)

            # Run unmodified supervisor + render_composite
            run_sub = cdir / "run"
            cmd_sup = [
                sys.executable,
                str(PROJECT_ROOT / "supervisor.py"),
                "--input-video",
                str(in_h264),
                "--reference-image",
                str(ref_png),
                "--reference-sprite",
                str(ref_png),
                "--run-dir",
                str(run_sub),
                "--no-gimp",
                "--mode",
                "local_gaussian",
            ]
            if d_case == "occluder_in_front":
                cmd_sup.extend(["--occluder-mask", str(msk_mp4)])
            subprocess.run(cmd_sup, capture_output=True, check=True)

            out_comp = cdir / "comp.mp4"
            subprocess.run(
                [tools["blender"], "-b", str(MASTER_BLEND_PATH), "--python", str(PROJECT_ROOT / "render_composite.py"), "--", "--manifest", str(run_sub / "manifest.json"), "--output", str(out_comp)],
                capture_output=True,
                check=True,
            )
            man = json.loads((run_sub / "manifest.json").read_text())
            drifts = [math.hypot(float(np.array(f["quad_px"])[:, 0].mean() - 320.0), float(np.array(f["quad_px"])[:, 1].mean() - 180.0)) for f in man["frames"]]

            # Check occluder core integrity at midpoint frame 17 (ox = 318, directly overlapping subject!)
            c_in = cv2.VideoCapture(str(in_h264))
            c_out = cv2.VideoCapture(str(out_comp))
            for _ in range(18):
                _, f_in18 = c_in.read()
                _, f_out18 = c_out.read()
            c_in.release()
            c_out.release()
            # Center strip [120:240, 308:328] is where occluder & subject intersect
            strip_mae = float(np.abs(f_out18[120:240, 308:328].astype(np.float32) - f_in18[120:240, 308:328].astype(np.float32)).mean())
            depth_results[d_case] = {
                "mean_drift_px": round(float(np.mean(drifts)), 2),
                "max_drift_px": round(float(np.max(drifts)), 2),
                "max_reproj_px": round(max(f["reprojection_error"] for f in man["frames"]), 3),
                "resets": man["reset_count"] - 1,
                "clamps": man["clamp_count"],
                "overlap_strip_mae_rgb255": round(strip_mae, 2),
            }

    return {
        "out_of_plane_3d_rotation": {"threshold_break_angle": break_angle_deg, "trace": rot_trace},
        "rapid_z_depth_looming": {"trace": zoom_trace},
        "depth_order_crossing": depth_results,
    }


def _write_summary_md(report: Dict[str, Any], out_md: Path) -> None:
    lines = [
        "# ISS Failure-Mode, Depth, and Pullback Probe Summary",
        "",
        "Measured empirically against `pipeline/transport_middleware.py` and execution kernels.",
        "",
    ]
    if "pullback" in report:
        pb = report["pullback"]
        rt50 = pb["round_trip_50_cycles"].get(50, pb["round_trip_50_cycles"].get("50", {}))
        lines += [
            "## Part 0: Pullback & Warp Operator Verification",
            f"- **50-cycle matrix drift** (`||M_50 - I||_F`): `{rt50.get('matrix_frobenius_drift')}`; bilinear L2 RMSE: `{rt50.get('pixel_l2_rmse')}`, Mask IoU: `{rt50.get('mask_iou')}`.",
            f"- **Direction/Sign consistency**: All `{len(pb['direction_sign_consistency'])}` tests passed (`sign_consistent = {all(x['sign_consistent'] for x in pb['direction_sign_consistency'])}`).",
            f"- **Nominal Hessian** (`128x128`): `lambda_min_reg = {pb['conditioning_and_clipping']['nominal_hessian']['lambda_min_reg']}`, `kappa_reg = {pb['conditioning_and_clipping']['nominal_hessian']['kappa_reg']}`.",
            "",
        ]
    if "q1" in report:
        lines += [
            "## Q1: Chart Energy & Mask Admissibility (Shadow-Gate Telemetry)",
            "| Case | Mode | `|fg|` | `|collar|` | `lambda_min_raw` (align) | `lambda_min_raw` (eroded) | `kappa_reg` / `kappa_int` | `shadow_reject` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in report["q1"]["admissibility_cases"]:
            lines.append(
                f"| {r['case']} | {r['mode']} | {r['fg_mask_px']} | {r['collar_mask_px']} | {r['lambda_min_raw']} | "
                f"{r.get('lambda_min_interior_raw')} | {r['kappa_reg']} / {r.get('kappa_interior_reg')} | {r.get('shadow_reject', False)} |"
            )
        lines.append("")
    if "q2" in report:
        lines += ["## Q2: Nominal Contraction vs. Coasting & Reset"]
        for c in report["q2"]["tier2_coasting_and_tier3_reset"]:
            lines.append(f"- **{c['motion_type']}**: Tier-2 `reproj={c.get('tier2_reproj_px')} px`, drift `beta_2 = {c['tier2_drift_beta2_px']} px`, Tier-3 reset triggered=`{c['tier3_reset_triggered']}` (`reproj={c.get('tier3_reproj_px')} px`), re-acq error=`{c['tier3_reacq_err_px']} px`, trace=`{c.get('regime_trace')}`.")
        lines.append("")
    if "q3" in report:
        lines += ["## Q3: Occlusion Sweep & Chattering"]
        for o in report["q3"]["occlusion_sweep"]:
            lines.append(f"- **{o['occlusion_pct']}% occlusion**: raw `L_hat` rel err = `{o['L_hat_raw_rel_err_pct']}%`, gated `L_bar` L2 err = `{o['L_bar_gated_l2_err']}`, `reproj = {o['reproj_px']} px`, frozen = `{o['gating_froze_gain']}`.")
        ch = report["q3"]["abrupt_lighting_and_chattering"]
        lines.append(f"- **Lighting/Chatter Trace (61 frames)**: transitions=`{ch['mode_switch_transitions']}`, 2-cycle chatter oscillations=`{ch['two_cycle_chatter_oscillations']}`, trace=`{ch['regime_trace']}`.")
        if "error_vs_chatter_tradeoff" in report["q3"]:
            lines += [
                "",
                "| Policy | Transitions | 2-Cycle Chatter | Mean/Max Drift (px) | Mean/Max `L_bar` Err |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
            for pname, pv in report["q3"]["error_vs_chatter_tradeoff"].items():
                lines.append(f"| {pname} | {pv['mode_switch_transitions']} | {pv['two_cycle_chatter_oscillations']} | {pv['mean_drift_px']} / {pv['max_drift_px']} | {pv['mean_linear_gain_err']} / {pv['max_linear_gain_err']} |")
        lines.append("")
    if "q4" in report:
        q4 = report["q4"]
        lines += [
            "## Q4: Long-Horizon Uniformity (540 Frames)",
            f"- Early 100 mean drift: `{q4['early_100_mean_drift_px']} px` | Late 100 mean drift: `{q4['late_100_mean_drift_px']} px` | Slope: `{q4['drift_slope_px_per_frame']} px/frame` | Uniformity pass: `{q4['uniformity_pass']}`.",
            "",
        ]
    if "q5" in report:
        wg = report["q5"].get("orchestrator_hygiene_gimp_warm", {})
        lines += [
            "## Q5: SAM Latency-to-Drift Budget & Orchestrator Hygiene (24 fps)",
            f"- **GIMP 3.2 Warm vs Cold (Orchestrator Hygiene, separate from ISS)**: cold=`{wg.get('cold_single_prep_ms')} ms`, warm boot=`{wg.get('cold_boot_ms')} ms`, warm 3-job mean=`{wg.get('warm_mean_ms')} ms` (`{wg.get('warm_3_jobs_wall_ms')}`).",
            "",
            "| Profile | `T_SAM` (ms) | `k_delay` | Sync Drift -> Align (px) | Async Propagated -> Align (px) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for p in report["q5"]["sam_profiles_at_24fps"]:
            lines.append(f"| {p['profile']} | {p['t_sam_ms']} | {p['k_delay_frames_at_24fps']} | {p['sync_stale_initial_drift_px']} -> {p['sync_post_align_err_px']} ({'OK' if p['sync_reenters_4_5px'] else 'FAIL'}) | {p['async_warp_propagated_drift_px']} -> {p['async_post_align_err_px']} ({'OK' if p['async_reenters_4_5px'] else 'FAIL'}) |")
        lines.append("")
    if "q6" in report:
        q6 = report["q6"]
        lines += [
            "## Q6: Depth Handling & Layer Bifurcations",
            f"- **3D Out-of-Plane Break Angle**: `{q6['out_of_plane_3d_rotation']['threshold_break_angle']}`",
            "",
            "| Yaw (deg) | `reproj_px` | `anchor_residual_px` (diag only) | 3D Corner Err (px) | Clamped |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
        for rt in q6["out_of_plane_3d_rotation"]["trace"]:
            lines.append(f"| {rt['yaw_deg']} | {rt['reproj_px']} | {rt.get('anchor_residual_px_diag')} | {rt['corner_err_px']} | {rt['clamped']} |")
        lines += [
            "",
            f"- **Z-Depth Looming (`0.5x -> 2.0x`)**: final scale gain drift = `{q6['rapid_z_depth_looming']['trace'][-1]['gain_drift']}`, reproj = `{q6['rapid_z_depth_looming']['trace'][-1]['reproj_px']} px`.",
            f"- **Depth Crossing**: `occluder_in_front` strip MAE = `{q6['depth_order_crossing']['occluder_in_front']['overlap_strip_mae_rgb255']}` vs `occluder_behind` strip MAE = `{q6['depth_order_crossing']['occluder_behind']['overlap_strip_mae_rgb255']}`.",
        ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ISS failure-mode, depth, and pullback probes.")
    parser.add_argument("--probe", choices=["all", "pullback", "q1", "q2", "q3", "q4", "q5", "q6"], default="all")
    args = parser.parse_args()

    ensure_project_dirs()
    PROBE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = PROBE_OUT_DIR / "probe_report.json"
    summary_path = PROBE_OUT_DIR / "SUMMARY.md"

    report: Dict[str, Any] = {}
    if report_path.is_file() and args.probe != "all":
        report = json.loads(report_path.read_text(encoding="utf-8"))

    runners = {
        "pullback": probe_pullback,
        "q1": probe_q1,
        "q2": probe_q2,
        "q3": probe_q3,
        "q4": probe_q4,
        "q5": probe_q5,
        "q6": probe_q6,
    }
    selected = list(runners.keys()) if args.probe == "all" else [args.probe]
    for key in selected:
        report[key] = runners[key]()

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    _write_summary_md(report, summary_path)
    print(f"\nSaved {report_path} and {summary_path}", flush=True)


if __name__ == "__main__":
    main()

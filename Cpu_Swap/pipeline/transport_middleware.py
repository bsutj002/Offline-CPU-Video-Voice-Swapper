"""Deterministic Projective-Radiometric Kernel Transport Middleware.

Sits strictly between the orchestrator/UI layer and the deterministic execution
kernels (OpenCV, GIMP 3.2, Blender CPU):
  - Photometric Quotient Projector (mode="local_gaussian" | "patch_zscore")
  - Inverse-Compositional Lie-Algebra Aligner (xi in aff(2), Huber IRLS)
  - Geodesic Step Clamper & Damped-Velocity Kalman Predictor
  - Canonical Pullback & Adaptive Parallel Radiance Transport on L
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
from scipy.linalg import expm

PhotometricMode = Literal["local_gaussian", "patch_zscore"]

PROXY_SIZE = 128


def srgb_to_linear(img_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB BGR/BGRA [0..255] to float32 linear radiance [0..1]."""
    u = img_u8.astype(np.float32) / 255.0
    low = u <= 0.04045
    lin = np.empty_like(u, dtype=np.float32)
    lin[low] = u[low] / 12.92
    lin[~low] = np.power((u[~low] + 0.055) / 1.055, 2.4)
    return lin


def linear_luminance_bgr(lin_bgr: np.ndarray) -> np.ndarray:
    """Compute Rec.709 linear luminance from linear BGR float32 array."""
    return (0.0722 * lin_bgr[:, :, 0] + 0.7152 * lin_bgr[:, :, 1] + 0.2126 * lin_bgr[:, :, 2]).astype(np.float32)


def _trimmed_mean_rgb(pixels_bgr: np.ndarray, trim_frac: float = 0.15) -> np.ndarray:
    """Compute per-channel trimmed mean in RGB order (float32)."""
    if len(pixels_bgr) == 0:
        return np.array([0.2, 0.2, 0.2], dtype=np.float32)
    if len(pixels_bgr) < 10:
        rgb = pixels_bgr[:, ::-1].mean(axis=0)
        return np.maximum(rgb, 1e-4).astype(np.float32)
    lo = int(len(pixels_bgr) * trim_frac)
    hi = max(lo + 1, int(len(pixels_bgr) * (1.0 - trim_frac)))
    out = np.empty(3, dtype=np.float32)
    for c_idx, bgr_c in enumerate((2, 1, 0)):
        vals = np.sort(pixels_bgr[:, bgr_c])
        out[c_idx] = float(vals[lo:hi].mean())
    return np.maximum(out, 1e-4).astype(np.float32)


def _hat_aff2(xi: np.ndarray) -> np.ndarray:
    """Map 6-vector xi = [tx, ty, a11, a12, a21, a22] into 3x3 se/aff(2) Lie algebra."""
    return np.array(
        [
            [xi[2], xi[3], xi[0]],
            [xi[4], xi[5], xi[1]],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )


def _log_aff2_approx(M_step: np.ndarray) -> np.ndarray:
    """Extract first-order Lie-algebra parameters from a near-identity 3x3 affine step."""
    A = M_step[:2, :2] - np.eye(2, dtype=np.float64)
    return np.array(
        [M_step[0, 2], M_step[1, 2], A[0, 0], A[0, 1], A[1, 0], A[1, 1]],
        dtype=np.float64,
    )


@dataclass
class FrameTelemetry:
    """Lightweight per-frame telemetry contract returned to the orchestrator."""

    frame: int
    T_t: List[List[float]]
    L_bar_t: List[float]
    reproj_px: float
    d_L: float
    stage_ms: float
    mode: str
    is_reset: bool
    reset_reason: str
    clamped: bool
    inlier_ratio: float
    quad_px: List[List[float]]
    anchor_residual_px: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PhotometricProjector:
    """Configurable A/B Photometric Quotient Projector."""

    def __init__(self, mode: PhotometricMode = "local_gaussian", sigma: float = 11.0, eps: float = 1e-3) -> None:
        if mode not in ("local_gaussian", "patch_zscore"):
            raise ValueError(f"Unsupported photometric mode: {mode}")
        self.mode: PhotometricMode = mode
        self.sigma = float(sigma)
        self.eps = float(eps)

    def project_frame(self, lin_lum: np.ndarray) -> np.ndarray:
        """Project full frame if local_gaussian; return linear luminance directly for patch_zscore."""
        if not np.isfinite(lin_lum).all():
            lin_lum = np.nan_to_num(lin_lum, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        if self.mode == "local_gaussian":
            log_i = np.log(np.maximum(lin_lum, 0.0) + self.eps)
            mean_i = cv2.GaussianBlur(log_i, (0, 0), sigmaX=self.sigma, sigmaY=self.sigma)
            diff = log_i - mean_i
            var_i = cv2.GaussianBlur(diff * diff, (0, 0), sigmaX=self.sigma, sigmaY=self.sigma)
            return (diff / np.sqrt(var_i + self.eps)).astype(np.float32)
        return lin_lum

    def normalize_patch(self, patch: np.ndarray) -> np.ndarray:
        """Normalize warped 128x128 proxy patch according to active mode."""
        if not np.isfinite(patch).all():
            patch = np.nan_to_num(patch, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        if self.mode == "patch_zscore":
            mu = float(patch.mean())
            sd = float(patch.std())
            return ((patch - mu) / (sd + self.eps)).astype(np.float32)
        return patch


class InverseCompositionalAligner:
    """Robust Inverse-Compositional Lie-Algebra Aligner on aff(2) with Huber IRLS."""

    def __init__(
        self,
        ref_align_bgra: np.ndarray,
        ref_sprite_bgra: np.ndarray,
        projector: PhotometricProjector,
        proxy_size: int = PROXY_SIZE,
    ) -> None:
        self.S = int(proxy_size)
        self.projector = projector

        def _to_bgra(img: np.ndarray) -> np.ndarray:
            if img.ndim == 2:
                return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
            if img.shape[2] == 3:
                a = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
                return np.concatenate([img, a], axis=2)
            return img

        has_explicit_alpha = ref_align_bgra.ndim == 3 and ref_align_bgra.shape[2] == 4
        ref_align_bgra = _to_bgra(ref_align_bgra)
        ref_sprite_bgra = _to_bgra(ref_sprite_bgra)

        align_proxy = cv2.resize(ref_align_bgra, (self.S, self.S), interpolation=cv2.INTER_AREA)
        align_alpha = align_proxy[:, :, 3].astype(np.float32) / 255.0
        align_lin_bgr = srgb_to_linear(align_proxy[:, :, :3])
        align_lin_lum = linear_luminance_bgr(align_lin_bgr)

        sprite_proxy = cv2.resize(ref_sprite_bgra, (self.S, self.S), interpolation=cv2.INTER_AREA)
        sprite_alpha = sprite_proxy[:, :, 3].astype(np.float32) / 255.0
        sprite_lin_bgr = srgb_to_linear(sprite_proxy[:, :, :3])

        # Build canonical interior mask (Omega_ref) from reference image + background collar (dOmega_ref)
        raw_fg_bin = (align_alpha > 0.35).astype(np.uint8)
        raw_fg_px = int(raw_fg_bin.sum())
        if raw_fg_px < 64:
            raise ValueError(
                f"Degenerate or empty foreground mask in reference image: raw_fg_px={raw_fg_px} (< 64 px at {self.S}x{self.S})."
            )

        num_labels, _, cc_stats, _ = cv2.connectedComponentsWithStats(raw_fg_bin, connectivity=8)
        fg_components = max(0, int(num_labels) - 1)
        min_bbox_dim = 0
        if fg_components > 0:
            ws = cc_stats[1:, cv2.CC_STAT_WIDTH]
            hs = cc_stats[1:, cv2.CC_STAT_HEIGHT]
            min_bbox_dim = int(min(np.min(ws), np.min(hs)))

        fg_bin = raw_fg_bin.copy()
        opaque_crop_fallback = False
        if not has_explicit_alpha and raw_fg_px >= int(0.95 * self.S * self.S):
            # 3-channel RGB crop without alpha: reserve an 8-px outer border as background collar
            opaque_crop_fallback = True
            fg_bin[:] = 0
            fg_bin[8 : self.S - 8, 8 : self.S - 8] = 1
        self.fg_mask = fg_bin.astype(bool)

        dil = cv2.dilate(fg_bin, np.ones((19, 19), np.uint8)) > 0
        ero5 = cv2.erode(fg_bin, np.ones((5, 5), np.uint8)) > 0
        ero7 = cv2.erode(fg_bin, np.ones((7, 7), np.uint8)) > 0
        self.collar_mask = dil & (~(fg_bin > 0))
        if int(self.collar_mask.sum()) < 24:
            self.collar_mask = ~self.fg_mask
        self.core_fg_mask = ero5 if int(ero5.sum()) >= 32 else self.fg_mask
        self.eroded_subject_mask = ero7 if int(ero7.sum()) >= 32 else self.core_fg_mask

        # Reference sprite intrinsic linear RGB mean (for radiance ratio calibration)
        sp_fg = sprite_alpha > 0.35
        if int(sp_fg.sum()) < 32:
            sp_fg = np.ones((self.S, self.S), dtype=bool)
        self.ref_fg_rgb_mean = _trimmed_mean_rgb(sprite_lin_bgr[sp_fg])

        # Compute canonical projected template Phi(I_ref) from explicit reference image
        if projector.mode == "local_gaussian":
            fg_med = float(np.median(align_lin_lum[self.fg_mask]))
            bg_fill = max(0.01, min(0.08, fg_med * 0.25))
            padded = np.where(self.fg_mask, align_lin_lum, bg_fill).astype(np.float32)
            phi_ref = projector.project_frame(padded)
        else:
            phi_ref = projector.normalize_patch(align_lin_lum)

        self.phi_ref_128 = phi_ref.astype(np.float32)

        # Precompute gradients & Gauss-Newton steepest descent in normalized coords [-1, 1]^2
        # Plus coarse 64x64 level for large-displacement capture
        self.levels = []
        for lvl_size in (self.S // 2, self.S):
            if lvl_size == self.S:
                tmpl = self.phi_ref_128
                msk = self.fg_mask
            else:
                tmpl = cv2.resize(self.phi_ref_128, (lvl_size, lvl_size), interpolation=cv2.INTER_AREA)
                if projector.mode == "local_gaussian":
                    tmpl = cv2.GaussianBlur(tmpl, (0, 0), sigmaX=1.6, sigmaY=1.6)
                msk = cv2.resize(self.fg_mask.astype(np.uint8), (lvl_size, lvl_size), interpolation=cv2.INTER_NEAREST) > 0

            # Keep alignment inside foreground + 1-pixel rim so background clutter stays outside Omega_ref
            align_msk = cv2.dilate(msk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            gx = cv2.Sobel(tmpl, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            gy = cv2.Sobel(tmpl, cv2.CV_32F, 0, 1, ksize=3) / 8.0

            # Coordinate grid normalized to [-1, 1] with pixel-to-norm scale
            half = (lvl_size - 1) * 0.5
            ys, xs = np.mgrid[0:lvl_size, 0:lvl_size].astype(np.float32)
            xn = (xs - half) / half
            yn = (ys - half) / half

            # Gradient wrt normalized coordinates: dI/dxn = gx * half
            gxn = (gx * half)[align_msk]
            gyn = (gy * half)[align_msk]
            xv = xn[align_msk]
            yv = yn[align_msk]

            # Steepest descent SD (N x 6) for xi = [tx, ty, a11, a12, a21, a22]
            sd = np.stack(
                [
                    gxn,
                    gyn,
                    gxn * xv,
                    gxn * yv,
                    gyn * xv,
                    gyn * yv,
                ],
                axis=1,
            ).astype(np.float64)

            # Normalization transform N: pixel <-> normalized [-1, 1]
            N_pix_to_norm = np.array([[1.0 / half, 0.0, -1.0], [0.0, 1.0 / half, -1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            N_norm_to_pix = np.array([[half, 0.0, half], [0.0, half, half], [0.0, 0.0, 1.0]], dtype=np.float64)

            self.levels.append(
                {
                    "size": lvl_size,
                    "tmpl_vec": tmpl[align_msk].astype(np.float64),
                    "align_mask": align_msk,
                    "sd": sd,
                    "N_pix_to_norm": N_pix_to_norm,
                    "N_norm_to_pix": N_norm_to_pix,
                }
            )

        # Q1 Shadow-Gate Telemetry: compute mask & Hessian admissibility on BOTH dilated align_msk and strictly interior eroded_subject_msk
        fine_lvl = self.levels[-1]
        sd_fine = fine_lvl["sd"]
        H_raw = sd_fine.T @ sd_fine
        H_reg = H_raw + 1e-3 * np.eye(6, dtype=np.float64)
        ev_raw = np.linalg.eigvalsh(H_raw)
        ev_reg = np.linalg.eigvalsh(H_reg)
        lmin_raw = float(ev_raw[0])
        lmin_reg = float(ev_reg[0])
        lmax_reg = float(ev_reg[-1])
        kappa_raw = float(ev_raw[-1] / lmin_raw) if lmin_raw > 1e-12 else float("inf")
        kappa_reg = float(lmax_reg / max(1e-12, lmin_reg))

        # Strictly interior slice of sd_fine (excludes subject silhouette edge)
        int_in_align = self.eroded_subject_mask[fine_lvl["align_mask"]]
        sd_int = sd_fine[int_in_align]
        if len(sd_int) > 0:
            H_int_raw = sd_int.T @ sd_int
            H_int_reg = H_int_raw + 1e-3 * np.eye(6, dtype=np.float64)
            ev_int_raw = np.linalg.eigvalsh(H_int_raw)
            ev_int_reg = np.linalg.eigvalsh(H_int_reg)
            lmin_int_raw = float(ev_int_raw[0])
            lmin_int_reg = float(ev_int_reg[0])
            kappa_int_raw = float(ev_int_raw[-1] / lmin_int_raw) if lmin_int_raw > 1e-12 else float("inf")
            kappa_int_reg = float(ev_int_reg[-1] / max(1e-12, lmin_int_reg))
        else:
            lmin_int_raw, lmin_int_reg, kappa_int_raw, kappa_int_reg = 0.0, 1e-3, float("inf"), 1.0

        flat_patch = bool(lmin_raw < 100.0 or not np.isfinite(kappa_raw))
        interior_flat_patch = bool(lmin_int_raw < 100.0 or not np.isfinite(kappa_int_raw))
        collar_px = int(self.collar_mask.sum())

        shadow_reasons: List[str] = []
        if raw_fg_px < 64:
            shadow_reasons.append(f"raw_fg_empty({raw_fg_px}px)")
        if opaque_crop_fallback:
            shadow_reasons.append("no_alpha_rect_crop_border_collar")
        if min_bbox_dim <= 4:
            shadow_reasons.append(f"thin_sliver_or_tiny(min_dim={min_bbox_dim}px)")
        if fg_components > 1:
            shadow_reasons.append(f"multi_component({fg_components})")
        if collar_px < 24:
            shadow_reasons.append(f"collar_empty({collar_px}px)")
        if kappa_reg > 10000.0:
            shadow_reasons.append(f"ill_conditioned_hessian(kappa={kappa_reg:.1f})")
        if flat_patch:
            shadow_reasons.append(f"flat_patch(lambda_min_raw={lmin_raw:.2f})")
        if interior_flat_patch:
            shadow_reasons.append(f"interior_flat_patch(lambda_min_int_raw={lmin_int_raw:.2f})")

        self.admissibility_telemetry: Dict[str, Any] = {
            "mode": projector.mode,
            "raw_fg_px": raw_fg_px,
            "fg_mask_px": int(self.fg_mask.sum()),
            "collar_mask_px": collar_px,
            "core_fg_mask_px": int(self.core_fg_mask.sum()),
            "eroded_subject_px": int(self.eroded_subject_mask.sum()),
            "fg_components": fg_components,
            "min_bbox_dim_px": min_bbox_dim,
            "lambda_min_raw": round(lmin_raw, 6),
            "lambda_min_reg": round(lmin_reg, 6),
            "kappa_raw": round(kappa_raw, 2) if np.isfinite(kappa_raw) else float("inf"),
            "kappa_reg": round(kappa_reg, 2),
            "lambda_min_interior_raw": round(lmin_int_raw, 6),
            "lambda_min_interior_reg": round(lmin_int_reg, 6),
            "kappa_interior_raw": round(kappa_int_raw, 2) if np.isfinite(kappa_int_raw) else float("inf"),
            "kappa_interior_reg": round(kappa_int_reg, 2),
            "flat_patch_flag": flat_patch,
            "interior_flat_patch_flag": interior_flat_patch,
            "shadow_reject": bool(len(shadow_reasons) > 0),
            "shadow_reject_reasons": shadow_reasons,
        }

    def _run_level_irls(
        self,
        phi_frame: np.ndarray,
        T_128_to_img: np.ndarray,
        lvl: Dict[str, Any],
        max_iters: int,
    ) -> Tuple[np.ndarray, float, float]:
        """Run Huber IRLS inverse-compositional updates at a pyramid level."""
        sz = lvl["size"]
        scale_128_to_lvl = np.array(
            [[self.S / float(sz), 0.0, 0.0], [0.0, self.S / float(sz), 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        T_lvl = T_128_to_img @ scale_128_to_lvl

        sd = lvl["sd"]
        tmpl_vec = lvl["tmpl_vec"]
        mask = lvl["align_mask"]
        N_n2p = lvl["N_norm_to_pix"]
        N_p2n = lvl["N_pix_to_norm"]

        huber_inlier_ratio = 1.0
        rms_err = 0.0
        reg = 1e-3 * np.eye(6, dtype=np.float64)

        for _ in range(max_iters):
            warped = cv2.warpAffine(
                phi_frame,
                T_lvl[:2, :],
                (sz, sz),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            if self.projector.mode == "patch_zscore":
                warped = self.projector.normalize_patch(warped)

            err_vec = warped[mask].astype(np.float64) - tmpl_vec
            abs_e = np.abs(err_vec)
            mad = float(np.median(abs_e))
            delta = max(0.18, 1.345 * 1.4826 * mad)

            # Huber weights (rejects foreground occluders and specular spikes)
            weights = np.where(abs_e <= delta, 1.0, delta / np.maximum(abs_e, 1e-6))
            huber_inlier_ratio = float(np.mean(abs_e <= delta * 1.5))
            rms_err = float(np.sqrt(np.mean((weights * err_vec) ** 2)))

            sd_w = sd * weights[:, None]
            H = sd_w.T @ sd + reg
            b = sd_w.T @ err_vec
            try:
                d_xi = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break

            # Clamp single Gauss-Newton step in normalized Lie algebra for stability
            d_xi[:2] = np.clip(d_xi[:2], -0.25, 0.25)
            d_xi[2:] = np.clip(d_xi[2:], -0.15, 0.15)

            dM_norm = expm(-_hat_aff2(d_xi))
            dM_lvl = N_n2p @ dM_norm @ N_p2n
            T_lvl = T_lvl @ dM_lvl

            if float(np.linalg.norm(d_xi)) < 2e-4:
                break

        scale_lvl_to_128 = np.array(
            [[float(sz) / self.S, 0.0, 0.0], [0.0, float(sz) / self.S, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return T_lvl @ scale_lvl_to_128, rms_err, huber_inlier_ratio

    def align(
        self,
        phi_frame: np.ndarray,
        T_init_128_to_img: np.ndarray,
        T_alt_128_to_img: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, float]:
        """Coarse-to-fine Huber IRLS alignment; optionally compares T_init vs Kalman T_alt."""
        if phi_frame is None or phi_frame.size == 0 or not np.isfinite(phi_frame).all():
            return T_init_128_to_img.copy(), 1e9, 0.0
        candidates = [T_init_128_to_img]
        if T_alt_128_to_img is not None:
            candidates.append(T_alt_128_to_img)

        best_T = T_init_128_to_img
        best_rms = 1e9
        best_inl = 0.0

        for cand in candidates:
            phi_coarse = (
                cv2.GaussianBlur(phi_frame, (0, 0), sigmaX=2.2, sigmaY=2.2)
                if self.projector.mode == "local_gaussian"
                else phi_frame
            )
            T_coarse, _, _ = self._run_level_irls(phi_coarse, cand, self.levels[0], max_iters=10)
            T_fine, rms, inl = self._run_level_irls(phi_frame, T_coarse, self.levels[1], max_iters=10)
            if rms < best_rms:
                best_T, best_rms, best_inl = T_fine, rms, inl
        return best_T, best_rms, best_inl


class GeodesicKalmanController:
    """Two-tier Geodesic Step Clamper & Damped-Velocity Kalman Predictor on aff(2)."""

    def __init__(self, reproj_threshold_px: float = 4.5, max_fail_frames: int = 2, search_radius_px: int = 56) -> None:
        self.reproj_threshold_px = float(reproj_threshold_px)
        self.max_fail_frames = int(max_fail_frames)
        self.search_radius_px = int(search_radius_px)
        self.xi_vel = np.zeros(6, dtype=np.float64)
        self.consec_fail = 0
        self.xi_max = np.array([28.0, 28.0, 0.25, 0.25, 0.25, 0.25], dtype=np.float64)

    def predict(self, T_prev: np.ndarray) -> np.ndarray:
        """Predict next transform using damped constant-velocity Lie-algebra state."""
        damped = 0.65 * self.xi_vel
        damped = np.clip(damped, -self.xi_max, self.xi_max)
        M_pred = expm(_hat_aff2(damped))
        return M_pred @ T_prev

    def update(
        self,
        T_prev: np.ndarray,
        T_cand: np.ndarray,
        reproj_px: float,
        inlier_ratio: float,
        img_w: int,
        img_h: int,
    ) -> Tuple[np.ndarray, bool, bool, str]:
        """Apply strict two-tier geodesic step clamping & bounded re-acquisition gate.

        Returns (T_t, clamped, needs_bounded_reacq, reason).
        """
        A = T_cand[:2, :2]
        det_a = float(np.linalg.det(A))
        _, svals, _ = np.linalg.svd(A)
        cond = float(svals[0] / max(1e-6, svals[1]))
        cx = float(T_cand[0, 0] * 64.0 + T_cand[0, 1] * 64.0 + T_cand[0, 2])
        cy = float(T_cand[1, 0] * 64.0 + T_cand[1, 1] * 64.0 + T_cand[1, 2])
        geom_ok = (
            det_a > 0.04
            and det_a < 25.0
            and cond <= 4.0
            and 8.0 <= cx <= img_w - 8.0
            and 8.0 <= cy <= img_h - 8.0
        )

        if reproj_px <= self.reproj_threshold_px and inlier_ratio >= 0.30 and geom_ok:
            # Tier 1: Accept Lie-algebra update & update Kalman velocity
            try:
                M_step = T_cand @ np.linalg.inv(T_prev)
                xi_obs = _log_aff2_approx(M_step)
                self.xi_vel = 0.55 * self.xi_vel + 0.45 * np.clip(xi_obs, -self.xi_max, self.xi_max)
            except np.linalg.LinAlgError:
                self.xi_vel *= 0.5
            self.consec_fail = 0
            return T_cand, False, False, ""

        # Tier 2: Geodesic step clamping via Kalman prediction
        self.consec_fail += 1
        xi_clamped = np.clip(0.5 * self.xi_vel, -self.xi_max, self.xi_max)
        T_clamped = expm(_hat_aff2(xi_clamped)) @ T_prev
        self.xi_vel *= 0.4
        reason = f"reproj={reproj_px:.2f}px,inl={inlier_ratio:.2f}"
        if not geom_ok:
            reason += ",geom_clamp"
        needs_reacq = self.consec_fail >= self.max_fail_frames
        return T_clamped, True, needs_reacq, reason


class ParallelRadianceEstimator:
    """Canonical Pullback & Adaptive Parallel Transport on Linear Radiance Space L."""

    def __init__(self, aligner: InverseCompositionalAligner, tau_L: float = 0.32, lambda_0: float = 0.28) -> None:
        self.aligner = aligner
        self.tau_L = float(tau_L)
        self.lambda_0 = float(lambda_0)
        self.ref_collar_rgb: Optional[np.ndarray] = None
        self.L_hat_prev: Optional[np.ndarray] = None
        self.L_bar_prev: Optional[np.ndarray] = None

    def initialize(self, lin_bgr_0: np.ndarray, T_0: np.ndarray) -> Tuple[np.ndarray, float]:
        """Calibrate canonical reference collar against frame 0 linear radiance."""
        warped_lin = cv2.warpAffine(
            lin_bgr_0,
            T_0[:2, :],
            (self.aligner.S, self.aligner.S),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        subj_rgb_0 = _trimmed_mean_rgb(warped_lin[self.aligner.core_fg_mask])
        collar_rgb_0 = _trimmed_mean_rgb(warped_lin[self.aligner.collar_mask])

        # Base albedo ratio maps canonical sprite interior radiance to frame 0 subject radiance
        L_0 = np.clip(subj_rgb_0 / self.aligner.ref_fg_rgb_mean, 0.20, 4.50).astype(np.float32)
        # Store effective reference collar radiance so subsequent frames only sample background collar!
        self.ref_collar_rgb = np.maximum(collar_rgb_0 / L_0, 1e-4).astype(np.float32)
        self.L_hat_prev = L_0.copy()
        self.L_bar_prev = L_0.copy()
        return L_0.copy(), 0.0

    def step(self, lin_bgr_t: np.ndarray, T_t: np.ndarray, reproj_px: float, reproj_thresh: float = 4.5) -> Tuple[np.ndarray, float]:
        """Pull back linear radiance onto Omega_ref collar and transport L_bar_t."""
        assert self.ref_collar_rgb is not None and self.L_hat_prev is not None and self.L_bar_prev is not None
        warped_lin = cv2.warpAffine(
            lin_bgr_t,
            T_t[:2, :],
            (self.aligner.S, self.aligner.S),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        collar_rgb_t = _trimmed_mean_rgb(warped_lin[self.aligner.collar_mask])
        L_hat_t = np.clip(collar_rgb_t / self.ref_collar_rgb, 0.15, 5.00).astype(np.float32)

        log_curr = np.log(np.maximum(L_hat_t, 1e-4))
        log_prev = np.log(np.maximum(self.L_hat_prev, 1e-4))
        d_L = float(np.linalg.norm(log_curr - log_prev))

        if reproj_px > reproj_thresh:
            lam = 0.0  # Freeze gain during bad warp
        elif d_L > self.tau_L:
            lam = 1.0  # Instant snap on sudden global illumination jump
        else:
            lam = self.lambda_0

        log_bar = (1.0 - lam) * np.log(np.maximum(self.L_bar_prev, 1e-4)) + lam * log_curr
        L_bar_t = np.clip(np.exp(log_bar), 0.15, 5.00).astype(np.float32)

        self.L_hat_prev = L_hat_t
        self.L_bar_prev = L_bar_t
        return L_bar_t, d_L


class KernelTransportMiddleware:
    """Standalone Middleware Layer between Orchestrator and Execution Kernels."""

    def __init__(
        self,
        ref_sprite_path: Path,
        ref_image_path: Path,
        mode: PhotometricMode = "local_gaussian",
        reproj_threshold_px: float = 4.5,
        sigma: float = 11.0,
    ) -> None:
        self.mode: PhotometricMode = mode
        self.reproj_threshold_px = float(reproj_threshold_px)

        sp_path = Path(ref_sprite_path)
        if not sp_path.is_file() or sp_path.suffix.lower() != ".png":
            raise ValueError(f"--reference-sprite must be a single .png file (got: {sp_path})")
        ref_sprite_bgra = cv2.imread(str(sp_path), cv2.IMREAD_UNCHANGED)
        if ref_sprite_bgra is None or ref_sprite_bgra.size == 0:
            raise FileNotFoundError(f"Canonical reference sprite unreadable: {sp_path}")
        if ref_sprite_bgra.ndim != 3 or ref_sprite_bgra.shape[2] != 4:
            raise ValueError(f"Reference sprite must be a 4-channel RGBA .png (got shape {ref_sprite_bgra.shape})")
        if int((ref_sprite_bgra[:, :, 3] > 8).sum()) < 16:
            raise ValueError(f"Reference sprite has an empty alpha channel: {sp_path}")

        img_path = Path(ref_image_path)
        if not img_path.is_file():
            raise FileNotFoundError(f"--reference-image file not found: {img_path}")
        ref_align_img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if ref_align_img is None or ref_align_img.size == 0:
            raise FileNotFoundError(f"Canonical reference image unreadable: {img_path}")
        self.ref_align_raw = ref_align_img

        self.projector = PhotometricProjector(mode=mode, sigma=sigma)
        self.aligner = InverseCompositionalAligner(
            ref_align_bgra=ref_align_img,
            ref_sprite_bgra=ref_sprite_bgra,
            projector=self.projector,
            proxy_size=PROXY_SIZE,
        )
        self.controller = GeodesicKalmanController(reproj_threshold_px=reproj_threshold_px, max_fail_frames=2)
        self.radiance = ParallelRadianceEstimator(self.aligner)

        self.T_prev: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.pts_prev: Optional[np.ndarray] = None
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.canonical_corners = np.array(
            [[0.0, 0.0], [float(PROXY_SIZE), 0.0], [float(PROXY_SIZE), float(PROXY_SIZE)], [0.0, float(PROXY_SIZE)]],
            dtype=np.float32,
        )

    def _quad_from_T(self, T_mat: np.ndarray) -> np.ndarray:
        return cv2.transform(self.canonical_corners.reshape(-1, 1, 2), T_mat[:2, :]).reshape(4, 2)

    def _seed_lk_points(self, gray: np.ndarray, T_mat: np.ndarray) -> Optional[np.ndarray]:
        h, w = gray.shape[:2]
        quad = self._quad_from_T(T_mat)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.01, minDistance=5, mask=mask)
        return pts

    def _measure_reprojection_px(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        T_prev: np.ndarray,
        T_cand: np.ndarray,
    ) -> Tuple[float, Optional[np.ndarray]]:
        """Measure pixel reprojection residual r_t (px) between T_cand and physical LK flow.

        Returns a strict missing-correspondence sentinel (> reproj_threshold_px) when
        features are absent or flow drops out so consec_fail is never silently wiped.
        """
        missing_sentinel = float(self.reproj_threshold_px) + 5.4
        if self.pts_prev is None or len(self.pts_prev) < 6:
            self.pts_prev = self._seed_lk_points(prev_gray, T_prev)
        if self.pts_prev is None or len(self.pts_prev) < 6:
            return missing_sentinel, None

        pts_next, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, self.pts_prev, None, **self.lk_params)
        pts_back, st_b, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pts_next, None, **self.lk_params)
        if pts_next is None or pts_back is None:
            return missing_sentinel, None

        fb = np.linalg.norm((self.pts_prev - pts_back).reshape(-1, 2), axis=1)
        ok = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb < 2.5)
        if int(ok.sum()) < 4:
            return missing_sentinel, None

        p0 = self.pts_prev.reshape(-1, 2)[ok]
        p1_flow = pts_next.reshape(-1, 2)[ok]
        try:
            M_step = T_cand @ np.linalg.inv(T_prev)
        except np.linalg.LinAlgError:
            return 99.0, None

        p1_pred = cv2.transform(p0.reshape(-1, 1, 2), M_step[:2, :]).reshape(-1, 2)
        errs = np.linalg.norm(p1_flow - p1_pred, axis=1)
        # Use Huber-trimmed RMS (75th percentile trimmed) so foreground occluder points don't skew physical warp residual
        sorted_e = np.sort(errs)
        keep_n = max(4, int(len(sorted_e) * 0.70))
        reproj_px = float(np.sqrt(np.mean(sorted_e[:keep_n] ** 2)))
        return reproj_px, p1_flow.reshape(-1, 1, 2).astype(np.float32)

    def _bounded_local_reacquire(
        self,
        phi_frame: np.ndarray,
        T_center: np.ndarray,
        radius_px: int,
    ) -> np.ndarray:
        """Bounded local template search within search_radius_px (hard CPU budget cap)."""
        fh, fw = phi_frame.shape[:2]
        quad = self._quad_from_T(T_center)
        x0, y0 = float(quad[:, 0].min()), float(quad[:, 1].min())
        x1, y1 = float(quad[:, 0].max()), float(quad[:, 1].max())
        bw, bh = max(24, int(round(x1 - x0))), max(24, int(round(y1 - y0)))

        sx0 = max(0, int(round(x0)) - radius_px)
        sy0 = max(0, int(round(y0)) - radius_px)
        sx1 = min(fw, int(round(x1)) + radius_px)
        sy1 = min(fh, int(round(y1)) + radius_px)
        if (sx1 - sx0) <= bw + 4 or (sy1 - sy0) <= bh + 4:
            return T_center

        tmpl_scaled = cv2.resize(self.aligner.phi_ref_128, (bw, bh), interpolation=cv2.INTER_AREA)
        fg_mask_u8 = cv2.resize((self.aligner.fg_mask.astype(np.uint8) * 255), (bw, bh), interpolation=cv2.INTER_NEAREST)
        patch_win = phi_frame[sy0:sy1, sx0:sx1]
        res = cv2.matchTemplate(patch_win, tmpl_scaled, cv2.TM_CCOEFF_NORMED, mask=fg_mask_u8)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if not np.isfinite(max_val) or max_val < 0.15:
            return T_center

        nx = float(sx0 + max_loc[0])
        ny = float(sy0 + max_loc[1])
        T_new = np.array(
            [
                [bw / float(PROXY_SIZE), 0.0, nx],
                [0.0, bh / float(PROXY_SIZE), ny],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return T_new

    def _to_flow_u8(self, frame_bgr: np.ndarray, phi_frame: np.ndarray) -> np.ndarray:
        """Convert photometric quotient field (or contrast-normalized gray) to uint8 for illumination-invariant LK flow."""
        if self.mode == "local_gaussian":
            # Map [-3, +3] whitened field linearly to [0, 255] so LK is invariant to exposure/color-temp steps
            scaled = np.clip((phi_frame + 3.0) * (255.0 / 6.0), 0.0, 255.0)
            return scaled.astype(np.uint8)
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mu, sd = float(g.mean()), max(1.0, float(g.std()))
        return np.clip((g - mu) / sd * 48.0 + 128.0, 0.0, 255.0).astype(np.uint8)

    def locate_initial_roi(self, frame_bgr_0: np.ndarray) -> Tuple[int, int, int, int]:
        """Locate canonical subject ROI on frame 0 using explicit --reference-image."""
        fh, fw = frame_bgr_0.shape[:2]
        rh, rw = self.ref_align_raw.shape[:2]
        default_roi = (int(fw * 0.30), int(fh * 0.20), int(fw * 0.40), int(fh * 0.60))

        # If reference image is a cropped subject template, run multi-scale photometric matching
        if rw < fw * 0.85 and rh < fh * 0.85:
            lin_f0 = linear_luminance_bgr(srgb_to_linear(frame_bgr_0))
            phi_f0 = self.projector.project_frame(lin_f0)
            best_score = -1e9
            best_box = default_roi
            for s in (0.75, 0.90, 1.00, 1.15, 1.30):
                tw = max(24, int(round(rw * s)))
                th = max(24, int(round(rh * s)))
                if tw >= fw - 4 or th >= fh - 4:
                    continue
                tmpl = cv2.resize(self.aligner.phi_ref_128, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(phi_f0, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = max_val
                    best_box = (int(max_loc[0]), int(max_loc[1]), tw, th)
            if best_score > 0.15:
                return best_box

        # Full-frame reference image fallback: extract active foreground bbox from ref_align_raw alpha or diff
        if self.ref_align_raw.ndim == 3 and self.ref_align_raw.shape[2] == 4:
            ys, xs = np.where(self.ref_align_raw[:, :, 3] > 32)
            if len(xs) > 32 and len(ys) > 32:
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                return (x0, y0, max(32, x1 - x0), max(32, y1 - y0))
        return default_roi

    def initialize(self, frame_bgr_0: np.ndarray, init_bbox: Optional[Tuple[int, int, int, int]] = None) -> FrameTelemetry:
        """Initialize middleware state on frame 1 using explicit reference image localization."""
        if frame_bgr_0 is None or frame_bgr_0.size == 0:
            raise ValueError("Input video frame 0 is empty.")
        if float(frame_bgr_0.mean()) < 0.5:
            raise ValueError("Input video frame 0 appears to be completely black (mean < 0.5).")
        t0 = time.perf_counter()
        if init_bbox is None:
            init_bbox = self.locate_initial_roi(frame_bgr_0)
        x, y, bw, bh = init_bbox
        T_0 = np.array(
            [
                [bw / float(PROXY_SIZE), 0.0, float(x)],
                [0.0, bh / float(PROXY_SIZE), float(y)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        lin_bgr = srgb_to_linear(frame_bgr_0)
        lin_lum = linear_luminance_bgr(lin_bgr)
        phi_0 = self.projector.project_frame(lin_lum)
        T_0_refined, _, inl_ratio = self.aligner.align(phi_0, T_0)

        # Keep T_0_refined if sane, else fall back to init_bbox
        det = float(np.linalg.det(T_0_refined[:2, :2]))
        if det <= 0.05 or det >= 20.0:
            T_0_refined = T_0

        L_0, d_L = self.radiance.initialize(lin_bgr, T_0_refined)
        gray_0 = self._to_flow_u8(frame_bgr_0, phi_0)
        self.T_prev = T_0_refined.copy()
        self.prev_gray = gray_0
        self.pts_prev = self._seed_lk_points(gray_0, T_0_refined)
        self.T_anchor = T_0_refined.copy()
        self.admissibility_telemetry = self.aligner.admissibility_telemetry

        ms = (time.perf_counter() - t0) * 1000.0
        return FrameTelemetry(
            frame=1,
            T_t=T_0_refined.tolist(),
            L_bar_t=[round(float(v), 6) for v in L_0],
            reproj_px=0.0,
            d_L=round(d_L, 6),
            stage_ms=round(ms, 3),
            mode=self.mode,
            is_reset=True,
            reset_reason="INITIAL_CANONICAL_LOCK",
            clamped=False,
            inlier_ratio=round(inl_ratio, 4),
            quad_px=self._quad_from_T(T_0_refined).tolist(),
            anchor_residual_px=0.0,
        )

    def step(self, frame_idx: int, frame_bgr: np.ndarray) -> FrameTelemetry:
        """Process frame t through quotient projection, Lie alignment, clamping, and radiance transport."""
        assert self.T_prev is not None and self.prev_gray is not None
        t0 = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]

        if not np.isfinite(frame_bgr).all():
            frame_bgr = np.nan_to_num(frame_bgr, nan=0.0, posinf=255.0, neginf=0.0).astype(np.uint8)

        lin_bgr = srgb_to_linear(frame_bgr)
        lin_lum = linear_luminance_bgr(lin_bgr)
        phi_t = self.projector.project_frame(lin_lum)

        T_pred = self.controller.predict(self.T_prev)
        T_cand, _, inl_ratio = self.aligner.align(phi_t, self.T_prev, T_alt_128_to_img=T_pred)

        curr_gray = self._to_flow_u8(frame_bgr, phi_t)
        reproj_px, next_pts = self._measure_reprojection_px(self.prev_gray, curr_gray, self.T_prev, T_cand)

        T_t, clamped, needs_reacq, reason = self.controller.update(
            self.T_prev, T_cand, reproj_px, inl_ratio, fw, fh
        )

        is_reset = False
        if needs_reacq:
            T_reacq = self._bounded_local_reacquire(phi_t, T_t, self.controller.search_radius_px)
            T_aligned, _, inl_reacq = self.aligner.align(phi_t, T_reacq)
            # Enforce geodesic matrix validity so degenerate IRLS never propagates
            A_r = T_aligned[:2, :2]
            det_r = float(np.linalg.det(A_r))
            _, sv_r, _ = np.linalg.svd(A_r)
            cond_r = float(sv_r[0] / max(1e-6, sv_r[1]))
            cx_r = float(T_aligned[0, 0] * 64.0 + T_aligned[0, 1] * 64.0 + T_aligned[0, 2])
            cy_r = float(T_aligned[1, 0] * 64.0 + T_aligned[1, 1] * 64.0 + T_aligned[1, 2])
            if 0.12 < det_r < 8.0 and cond_r <= 3.5 and 8.0 <= cx_r <= fw - 8.0 and 8.0 <= cy_r <= fh - 8.0:
                T_t = T_aligned
                inl_ratio = inl_reacq
            else:
                T_t = T_reacq
            self.controller.consec_fail = 0
            self.controller.xi_vel[:] = 0.0
            is_reset = True
            reason = f"BOUNDED_REACQ({reason})"

        L_bar_t, d_L = self.radiance.step(lin_bgr, T_t, reproj_px, self.reproj_threshold_px)

        # Chart-staleness diagnostic ONLY (r_{t <- m}): photometric RMS vs canonical template
        warped_diag = cv2.warpAffine(
            phi_t,
            T_t[:2, :],
            (PROXY_SIZE, PROXY_SIZE),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if self.mode == "patch_zscore":
            warped_diag = self.projector.normalize_patch(warped_diag)
        anchor_res_diag = float(np.sqrt(np.mean((warped_diag[self.aligner.fg_mask] - self.aligner.phi_ref_128[self.aligner.fg_mask]) ** 2)))

        self.T_prev = T_t.copy()
        self.prev_gray = curr_gray
        if next_pts is not None and len(next_pts) >= 16 and not is_reset:
            self.pts_prev = next_pts
        else:
            self.pts_prev = self._seed_lk_points(curr_gray, T_t)

        ms = (time.perf_counter() - t0) * 1000.0
        return FrameTelemetry(
            frame=int(frame_idx),
            T_t=T_t.tolist(),
            L_bar_t=[round(float(v), 6) for v in L_bar_t],
            reproj_px=round(reproj_px, 4),
            d_L=round(d_L, 6),
            stage_ms=round(ms, 3),
            mode=self.mode,
            is_reset=is_reset,
            reset_reason=reason if (clamped or is_reset) else "",
            clamped=clamped,
            inlier_ratio=round(inl_ratio, 4),
            quad_px=self._quad_from_T(T_t).tolist(),
            anchor_residual_px=round(anchor_res_diag, 4),
        )

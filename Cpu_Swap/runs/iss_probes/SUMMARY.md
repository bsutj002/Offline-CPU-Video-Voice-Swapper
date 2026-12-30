# ISS Failure-Mode, Depth, and Pullback Probe Summary

Measured empirically against `pipeline/transport_middleware.py` and execution kernels.

## Part 0: Pullback & Warp Operator Verification
- **50-cycle matrix drift** (`||M_50 - I||_F`): `1e-14`; bilinear L2 RMSE: `0.048867`, Mask IoU: `0.984939`.
- **Direction/Sign consistency**: All `6` tests passed (`sign_consistent = True`).
- **Nominal Hessian** (`128x128`): `lambda_min_reg = 92946.276585`, `kappa_reg = 47.61`.

## Q1: Chart Energy & Mask Admissibility (Shadow-Gate Telemetry)
| Case | Mode | `|fg|` | `|collar|` | `lambda_min_raw` (align) | `lambda_min_raw` (eroded) | `kappa_reg` / `kappa_int` | `shadow_reject` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| nominal_textured | local_gaussian | 3467 | 3047 | 62922.676988 | 16895.248406 | 57.65 / 109.54 | False |
| nominal_textured | patch_zscore | 3467 | 3047 | 65864.714435 | 32782.925431 | 71.27 / 102.01 | False |
| thin_sliver_3px | local_gaussian | 186 | 2052 | 108.539607 | 43.718243 | 51667.93 / 62724.63 | True |
| thin_sliver_3px | patch_zscore | 186 | 2052 | 13.860293 | 0.679797 | 45955.87 / 447945.06 | True |
| disconnected_3blobs | local_gaussian | 644 | 2790 | 181572.58069 | 63.313568 | 6.5 / 340.58 | True |
| disconnected_3blobs | patch_zscore | 644 | 2790 | 15.436324 | 0.103718 | 72980.53 / 1497623.19 | True |
| heavily_feathered_soft_alpha | local_gaussian | 3509 | 2736 | 71528.360879 | 24567.618316 | 38.95 / 53.04 | False |
| heavily_feathered_soft_alpha | patch_zscore | 3509 | 2736 | 48086.45774 | 40050.718527 | 85.12 / 86.32 | False |
| low_texture_uniform | local_gaussian | 3543 | 2772 | 20969.160389 | 2.195034 | 115.0 / 15708.51 | True |
| low_texture_uniform | patch_zscore | 3543 | 2772 | 0.0 | 0.0 | 1.0 / 1.0 | True |

## Q2: Nominal Contraction vs. Coasting & Reset
- **constant_vel_4px**: Tier-2 `reproj=9.9 px`, drift `beta_2 = 1.9 px`, Tier-3 reset triggered=`True` (`reproj=9.9 px`), re-acq error=`0.33 px`, trace=`111111231111`.
- **accelerating_motion**: Tier-2 `reproj=9.9 px`, drift `beta_2 = 5.72 px`, Tier-3 reset triggered=`True` (`reproj=9.9 px`), re-acq error=`0.32 px`, trace=`111111231111`.

## Q3: Occlusion Sweep & Chattering
- **10% occlusion**: raw `L_hat` rel err = `1.37%`, gated `L_bar` L2 err = `0.007`, `reproj = 0.0249 px`, frozen = `False`.
- **30% occlusion**: raw `L_hat` rel err = `184.1%`, gated `L_bar` L2 err = `0.771`, `reproj = 2.5249 px`, frozen = `False`.
- **45% occlusion**: raw `L_hat` rel err = `310.84%`, gated `L_bar` L2 err = `2.5571`, `reproj = 3.3323 px`, frozen = `False`.
- **60% occlusion**: raw `L_hat` rel err = `311.5%`, gated `L_bar` L2 err = `0.0`, `reproj = 5.5219 px`, frozen = `True`.
- **Lighting/Chatter Trace (61 frames)**: transitions=`0`, 2-cycle chatter oscillations=`0`, trace=`1111111111111111111111111111111111111111111111111111111111111`.

| Policy | Transitions | 2-Cycle Chatter | Mean/Max Drift (px) | Mean/Max `L_bar` Err |
| :--- | :---: | :---: | :---: | :---: |
| baseline_unmodified | 0 | 0 | 0.32 / 0.34 | 0.276 / 1.7601 |
| experiment_cooldown_2f | 0 | 0 | 0.32 / 0.34 | 0.276 / 1.7601 |
| experiment_mad_collar | 0 | 0 | 0.32 / 0.34 | 0.4428 / 3.1773 |
| experiment_mad_plus_cooldown_2f | 0 | 0 | 0.32 / 0.34 | 0.4428 / 3.1773 |

## Q4: Long-Horizon Uniformity (540 Frames)
- Early 100 mean drift: `0.29 px` | Late 100 mean drift: `0.29 px` | Slope: `0.0 px/frame` | Uniformity pass: `True`.

## Q5: SAM Latency-to-Drift Budget & Orchestrator Hygiene (24 fps)
- **GIMP 3.2 Warm vs Cold (Orchestrator Hygiene, separate from ISS)**: cold=`5890.92 ms`, warm boot=`3414.75 ms`, warm 3-job mean=`688.92 ms` (`[784.53, 642.86, 639.36]`).

| Profile | `T_SAM` (ms) | `k_delay` | Sync Drift -> Align (px) | Async Propagated -> Align (px) |
| :--- | :---: | :---: | :---: | :---: |
| TinySAM_MobileSAM_INT8_Fast | 50.0 | 2 | 8.43 -> 0.29 (OK) | 0.29 -> 0.29 (OK) |
| TinySAM_MobileSAM_INT8_Upper | 150.0 | 4 | 23.1 -> 0.29 (OK) | 0.29 -> 0.29 (OK) |
| SAM2_Tiny_ViTB_Low | 300.0 | 8 | 45.54 -> 45.86 (FAIL) | 0.3 -> 0.3 (OK) |
| SAM2_Tiny_ViTB_High | 800.0 | 20 | 79.66 -> 76.45 (FAIL) | 0.29 -> 0.29 (OK) |
| Full_ViT_L_CPU | 2000.0 | 48 | 166.73 -> 167.34 (FAIL) | 0.32 -> 0.32 (OK) |
| Full_ViT_H_CPU | 5000.0 | 120 | 390.91 -> 391.59 (FAIL) | 0.27 -> 0.27 (OK) |

## Q6: Depth Handling & Layer Bifurcations
- **3D Out-of-Plane Break Angle**: `None`

| Yaw (deg) | `reproj_px` | `anchor_residual_px` (diag only) | 3D Corner Err (px) | Clamped |
| :---: | :---: | :---: | :---: | :---: |
| 5.0 | 0.0352 | 0.3101 | 1.68 | False |
| 15.0 | 0.0388 | 0.3876 | 5.23 | False |
| 25.0 | 0.0718 | 0.5026 | 8.23 | False |
| 35.0 | 0.0753 | 0.5571 | 10.38 | False |
| 45.0 | 0.0773 | 0.6163 | 11.53 | False |

- **Z-Depth Looming (`0.5x -> 2.0x`)**: final scale gain drift = `0.0103`, reproj = `0.081 px`.
- **Depth Crossing**: `occluder_in_front` strip MAE = `0.75` vs `occluder_behind` strip MAE = `26.89`.

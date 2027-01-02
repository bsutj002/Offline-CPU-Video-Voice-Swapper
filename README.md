# Offline CPU Video Voice Swapper

A deterministic, CPU-first VFX and voice-swapping pipeline built entirely on open-source tools—combining **OpenCV**, **GIMP 3.2**, **Blender**, and **PyWorld** under a custom GUI orchestrator, with **zero neural network dependencies**.

Instead of relying on heavy learned models to bridge spatial motion and scene lighting, this pipeline uses a lightweight **Kernel Transport Middleware** layer that decouples geometry and photometry into independent state spaces before handing pre-clamped, linear-space transforms to GIMP and Blender.

## Problem Formulation

- **Configuration Manifold:** $\mathcal{M} = \mathrm{Aff}(2) \times \mathbb{R}_+^3$, lifted across SAM/mask resets to chart-indexed states $\mathcal{C}_m$ over admissible sprite/collar domains under occlusion-gated, quasi-planar operation.
- **Local Parameterization / Error State:** Lie-algebraic / log-chart pose error on $\mathfrak{Aff}(2)$ paired with velocity and photometric log-gain residuals (distinct from the Willems surrogate state $z$ used in TC1–TC6).
- **Topological & Sensor Limits:** Local validity only—degenerate near $\det(A) \to 0$ or empty/low-support masks, unobservable under out-of-plane 3D yaw beyond the quasi-planar envelope, and exposed to photometric leakage when collar occlusion exceeds the trim/gate threshold.

Core Stack
Stage 1 (Tracking & Quotient Projection): OpenCV + NumPy/SciPy inverse-compositional alignment on illumination-whitened frames.

Stage 2 (2D Compositing & Color Transport): Persistent GIMP 3.2 daemon evaluating clamped warps and linear RGB radiance gains.

Stage 3 (3D Scene & EXR Compositing): Blender CPU batch evaluator operating in FULL float32 precision.

Stage 4 (Audio / Voice DSP): PyWorld vocoder synthesis and final audio-video muxing.

Orchestrator: Custom GUI controller managing frame telemetry, worker health, and bounded execution budgets.

### Key Design Principles

Analytical Transport Over Learned Latent Spaces: Runs completely on CPU without GPU requirements, model weights, or training data. Replaces black-box neural trackers and relighting networks with explicit projective-radiometric operators—using local log-luminance whitening ($\Psi$) for illumination-invariant feature alignment on $\mathfrak{g}$, paired with inverse-warp radiance pullback ($T_t^* I_t^{\text{lin}}$) in linear EXR space. Because the physics are solved analytically in closed form on low-DOF proxy ROIs, the pipeline runs deterministically on CPU with zero GPU requirements, model weights, or training data.

Real-Time Geometric–Photometric Management: Continuously balances structural tracking against scene illumination shifts using illumination whitening to stabilize motion estimates while pulling back linear radiance through the active warp so sudden lighting steps and tracking recoveries stay synchronized without destabilizing each other.

Bounded Worst-Case Latency: Replaces unbounded full-frame re-detection with geodesic step clamping and persistent kernel daemons, preventing tail-latency spikes from destabilizing multi-minute renders.

### Benchmark Highlights (CPU)

Validated across four stress suites (quantization precision, jerky motion, sudden illumination steps, and foreground occlusions):

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **EXR Quantization** | `512 / 512` levels | Lossless float32 readback in `[0, 0.02]` |
| **Middleware Latency** | `~44.7 ms/f` mean (`66.5 ms` max) | Eliminated `760 ms/f` jitter spikes |
| **Illumination Step Error** | `2.36 / 255` (`0.75` transition step) | Linear pullback radiance transport across `25.45` step |
| **Occlusion Spike Recovery** | `5.03 px` max reproj (`0` resets) | Down from `668.52 px` via Huber M-estimator gating |
| **Blender CPU / Voice DSP** | `~11 ms/f` / `~5–10 ms/f` | Steady-state batch evaluation |
```[cite: 1]

---

## Architecture

```text
[GUI Orchestrator]  <── Lightweight JSON / Telemetry Contract ──>
        │
[Kernel Transport Middleware]
  ├─ Photometric Quotient Projector (Local Log-Luminance Whitening)
  ├─ Inverse-Compositional Lie-Algebra Aligner (Huber IRLS on SE(2)/SL(3))
  ├─ Geodesic Step Clamper & Kalman Predictor (Bounded Latency Recovery)
  └─ Canonical Pullback Radiance Estimator (Linear EXR Gain Transport)
        │
[Execution Kernels: OpenCV │ GIMP 3.2 │ Blender CPU │ PyWorld]

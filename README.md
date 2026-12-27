# Offline CPU Video Voice Swapper

A deterministic, CPU-first VFX and voice-swapping pipeline built entirely on open-source tools—combining **OpenCV**, **GIMP 3.2**, **Blender**, and **PyWorld** under a custom GUI orchestrator, with **zero neural network dependencies**.

Instead of relying on heavy learned models to bridge spatial motion and scene lighting, `geodesic-vfx` uses a lightweight **Kernel Transport Middleware** layer that decouples geometry and photometry into independent state spaces before handing pre-clamped, linear-space transforms to GIMP and Blender.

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

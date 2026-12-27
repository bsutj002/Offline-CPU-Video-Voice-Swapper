# CPU-Only Non-Generative Subject & Voice Swap Pipeline Architecture

## Design Principles
- **100% Deterministic & CPU-Only**: No generative AI, diffusion models, neural vocoders, or AI inpainting at any stage.
- **Strictly Sequential Execution**: Only one heavy process runs at a time (`supervisor.py` -> `prep_keyframe.py` -> `render_composite.py` -> `swap_voice.py`) to prevent CPU thrashing and keep memory bounded.
- **Hybrid Supervisory Controller**: Continuous planar tracking runs while frame-to-frame motion remains near-isomorphic; discrete keyframe resets fire only when reprojection error or geometric distortion exceeds the configured threshold.

## Directory Layout
```text
Cpu_Swap/
├── ARCHITECTURE.md            # System specification and data contracts
├── pipeline_config.py         # Tool discovery (Blender, GIMP 3, FFmpeg) & shared config
├── supervisor.py              # Stage 1: OpenCV feature tracking, optical flow, manifest emitter
├── prep_keyframe.py           # Stage 2: Headless GIMP 3 Python-Fu sprite normalization & matching
├── build_master_template.py   # Builds templates/master_composite.blend with pre-wired compositor
├── render_composite.py        # Stage 3: Headless Blender 5.3 CPU compositor & cross-fade renderer
├── swap_voice.py              # Stage 4: Classical source-filter DSP (f0 + formant) & FFmpeg mux
├── app.py                     # Stage 5: Unified NiceGUI dashboard
├── benchmark.py               # Synthetic sample generator & CPU frame-time benchmark harness
├── templates/
│   └── master_composite.blend # Pre-wired Blender compositor template
└── runs/                      # Per-run working directories, manifests, prepped keyframes, outputs
```

## Stage-by-Stage Data Flow

1. **Stage 1 — Supervisory CV Controller (`supervisor.py`)**
   - Reads the input video frame-by-frame on CPU (`cv2.VideoCapture`).
   - Tracks planar motion using ORB/AKAZE descriptors + Lucas-Kanade sparse optical flow (`cv2.calcOpticalFlowPyrLK`) and RANSAC affine/homography fitting (`cv2.estimateAffinePartial2D` / `cv2.findHomography`).
   - Computes per-frame **reprojection residual error** (RMS pixel error on inlier points) and checks isomorphism (scale/determinant bounds and condition number).
   - **Continuous regime** (`residual <= threshold` and near-isomorphic): appends the 3x3 transform matrix and target quad corners to `manifest.json`.
   - **Discrete reset event** (`residual > threshold` or non-isomorphic change): selects the best-matching sprite from the subject reference folder (matching pose angle/aspect/edge profile), invokes headless GIMP 3 (`prep_keyframe.py`) if batch prep is enabled for that keyframe, updates the active sprite pointer and 2-3 frame cross-fade window in `manifest.json`, and resets tracking features.
   - Emits a background plate copy/proxy metadata and optional foreground occluder mask path for Blender.

2. **Stage 2 — Headless GIMP 3 Batch Prep (`prep_keyframe.py`)**
   - Invoked headlessly via `gimp-console-3.2.exe -i --no-data --no-fonts --batch-interpreter=python-fu-eval`.
   - Loads a raw reference sprite PNG (`Gimp.file_load`).
   - Applies non-destructive GEGL/drawable adjustments (`Gimp.DrawableFilter` / `brightness_contrast`, `color_balance`, `levels`, `transform_scale` / `transform_perspective`) to match target template dimensions and scene luminance/color balance.
   - Exports a clean RGBA keyframe PNG (`Gimp.file_save`) ready for Blender's compositor.

3. **Stage 3 — Headless Blender Compositor (`render_composite.py`)**
   - Loads `templates/master_composite.blend` containing a pre-wired `CompositorNodeTree`:
     - **Background Plate** (`CompositorNodeImage` / movie sequence)
     - **Current & Previous Subject Planes** (`CompositorNodeImage` -> `CompositorNodeCornerPin` planar warp + 3D `SubjectPlane` mesh warp sync)
     - **Keyframe Cross-Fade** (`Mix` / `AlphaOver` node animated over 2-3 frames at discrete reset boundaries)
     - **Color-Matching Nodes** (`CompositorNodeBrightContrast` + `CompositorNodeColorBalance` + `CompositorNodeHueSat`)
     - **Foreground Occluder Mask** (`CompositorNodeImage` mask driving final `CompositorNodeAlphaOver`)
   - Reads `manifest.json`, keys per-frame corner-pin coordinates, texture swaps, cross-fade factors, and color-match parameters, and renders silent composite output on CPU (`FFMPEG` H.264/MP4 or PNG sequence -> FFmpeg).

4. **Stage 4 — Classical Source-Filter Voice DSP (`swap_voice.py`)**
   - Runs strictly **after** Blender exits.
   - Extracts audio from the original input video via FFmpeg (`pcm_s16le` WAV).
   - Uses `praat-parselmouth` (deterministic PSOLA + Burg LPC spectral envelope / formant shifting) to transform fundamental frequency (`f0` pitch shift) and vocal-tract formants (`formant_ratio`), or auto-estimates target pitch/formant ratios from an optional reference WAV.
   - **1.000x Duration Lock**: Resamples/trims/pads to exact original sample count so cadence, pauses, and lip-sync stay locked 1:1.
   - Muxes the transformed audio onto Blender's silent composite video using FFmpeg (`-c:v copy -c:a aac -shortest`).

5. **Stage 5 — Unified NiceGUI Dashboard (`app.py`)**
   - Local web UI (`nicegui`) with:
     - Local file/folder pickers for input video, reference sprite folder, and optional target voice WAV
     - Controls for reprojection error threshold, cross-fade frames, pitch shift (semitones), formant shift ratio, and **Skip Voice Swap** toggle
     - Single **"Run Swap Pipeline"** button
     - Live streaming console log across all sequential stages
     - Side-by-side HTML5 video players (`<video>`) comparing original and final swapped outputs

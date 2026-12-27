# CPU-Only Non-Generative Subject & Voice Swap Pipeline

Deterministic, CPU-only subject & voice swapping built on OpenCV, Kernel Transport Middleware (`pipeline/transport_middleware.py`), headless GIMP 3.2, headless Blender 5.3+ (32-bit float CPU compositor), Praat source-filter DSP (`praat-parselmouth`), FFmpeg, and a NiceGUI orchestrator. See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the design specification.

## Quick Start (PowerShell)

Run all commands from the project root (`C:\Users\sutji\OneDrive\Documents\Cpu_Swap`).

### 1. Activate Python Environment & Verify `blender` and `gimp-console-3.2` Paths

> Note: Dependencies (`opencv-python`, `numpy`, `nicegui`, `praat-parselmouth`, `soundfile`, `scipy`) are installed in Python `3.12.10` (`C:\Users\sutji\AppData\Local\Programs\Python\Python312\python.exe`). If you later create a `.venv`, the guard below activates it automatically.

```powershell
cd "C:\Users\sutji\OneDrive\Documents\Cpu_Swap"
if (Test-Path ".\.venv\Scripts\Activate.ps1") { .\.venv\Scripts\Activate.ps1 }
python -c "import sys; print('Python:', sys.executable, sys.version)"

$blender = python -c "from pipeline_config import find_blender; print(find_blender())"
$gimp    = python -c "from pipeline_config import find_gimp; print(find_gimp())"
$ffmpeg  = python -c "from pipeline_config import find_ffmpeg; print(find_ffmpeg())"

Write-Host "Blender : $blender"
Write-Host "GIMP 3  : $gimp"
Write-Host "FFmpeg  : $ffmpeg"

& $blender --version | Select-Object -First 1
$env:GIMP3_DIRECTORY = "$PWD\.gimp3_profile"
$env:XDG_CONFIG_HOME = "$PWD\.gimp3_profile\xdg_cfg"
$env:XDG_DATA_HOME   = "$PWD\.gimp3_profile\xdg_data"
& $gimp --version
```

### 2. Launch the GUI Orchestrator

```powershell
cd "C:\Users\sutji\OneDrive\Documents\Cpu_Swap"
python app.py
```

Then open `http://127.0.0.1:8080` in your browser. The GUI exposes single-file pickers for **Input Video**, **Reference Image**, **Reference Sprite (`.png`)**, optional **Foreground Occluder Mask**, and optional **Target Voice (`.wav`)**.

### 3. Run the Benchmark Test Suite (Tests 1–4) from CLI

```powershell
cd "C:\Users\sutji\OneDrive\Documents\Cpu_Swap"

# Run the upgraded complex stress test + sample generator (optional: --skip-voice, --no-gimp):
python benchmark.py

# Run all 4 isolated validation tests sequentially (Tests 1-4):
python validation_suite.py

# Or run a single isolated test (1=Telemetry, 2=Jerky Motion, 3=Lighting, 4=Occlusions):
python validation_suite.py --test 1

# Run the A/B Photometric Normalization Benchmark (local_gaussian vs patch_zscore across Tests 1-4):
python ab_benchmark.py
```

### 4. Run a Headless End-to-End Render on an Input Video + Reference Image + Single Sprite + Audio File

```powershell
cd "C:\Users\sutji\OneDrive\Documents\Cpu_Swap"

$video     = ".\sample_data\sample_input.mp4"
$refImage  = ".\sample_data\reference_image.png"
$refSprite = ".\sample_data\reference_sprite.png"
$occluder  = ".\sample_data\occluder_mask.mp4"
$targetWav = ".\sample_data\target_voice.wav"
$runDir    = ".\runs\cli_render"
$manifest  = "$runDir\manifest.json"
$silentMp4 = "$runDir\silent_composite.mp4"
$finalMp4  = "$runDir\final_swapped.mp4"
$blender   = python -c "from pipeline_config import find_blender; print(find_blender())"

# (Once, if templates\master_composite.blend does not exist)
if (-not (Test-Path ".\templates\master_composite.blend")) {
    & $blender -b --python .\build_master_template.py -- --output .\templates\master_composite.blend
}

# Stage 1 & 2: Kernel Transport Middleware + GIMP 3 canonical single-sprite prep
python .\supervisor.py `
    --input-video $video `
    --reference-image $refImage `
    --reference-sprite $refSprite `
    --run-dir $runDir `
    --threshold 4.5 `
    --occluder-mask $occluder `
    --mode local_gaussian

# Stage 3: Headless Blender 5.3 CPU 32-bit float compositor
& $blender -b .\templates\master_composite.blend --python .\render_composite.py -- `
    --manifest $manifest `
    --output $silentMp4

# Stage 4: Sequential classical source-filter voice DSP (1.000x duration lock) + FFmpeg mux
python .\swap_voice.py `
    --original-video $video `
    --silent-video $silentMp4 `
    --output $finalMp4 `
    --run-dir $runDir `
    --target-voice $targetWav `
    --pitch 3.0 `
    --formant 1.12
```

#### Available CLI Flags Reference

- **`supervisor.py`** (Stage 1 & 2 dispatcher):
  - `--input-video INPUT_VIDEO` *(required)*: Input video file path.
  - `--reference-image REFERENCE_IMAGE` *(required)*: Canonical reference image path (subject in input scene).
  - `--reference-sprite REFERENCE_SPRITE` *(required)*: Single RGBA `.png` reference sprite file (directories rejected).
  - `--run-dir RUN_DIR` *(required)*: Output working directory (`manifest.json` + `keyframes/`).
  - `--threshold THRESHOLD` *(default `4.5`)*: Reprojection residual threshold in pixels (`r_t`).
  - `--no-gimp`: Disable headless GIMP 3 batch prep (uses OpenCV RGBA copy fallback).
  - `--occluder-mask OCCLUDER_MASK`: Optional foreground occluder mask `.png` or `.mp4`.
  - `--mode {local_gaussian,patch_zscore}` *(default `local_gaussian`)*: Photometric quotient projector mode.
- **`render_composite.py`** (Stage 3 headless Blender script, after `--`):
  - `--manifest MANIFEST` *(required)*: Path to `manifest.json`.
  - `--output OUTPUT` *(required)*: Output silent composite MP4 path.
- **`swap_voice.py`** (Stage 4 voice DSP & FFmpeg muxer):
  - `--original-video ORIGINAL_VIDEO` *(required)*: Original input video containing source audio.
  - `--silent-video SILENT_VIDEO` *(required)*: Silent composite MP4 from Stage 3.
  - `--output OUTPUT` *(required)*: Final muxed output MP4 path.
  - `--run-dir RUN_DIR` *(required)*: Working directory for intermediate WAV files.
  - `--target-voice TARGET_WAV` *(alias `--target-wav`)*: Optional target voice reference `.wav` for automatic pitch/formant ratio estimation.
  - `--pitch PITCH` *(default `0.0`)*: Pitch shift in semitones (overridden if `--target-voice` is provided).
  - `--formant FORMANT` *(default `1.0`)*: Formant shift ratio, e.g. `1.12` (overridden if `--target-voice` is provided).
  - `--skip`: Bypass voice DSP and finalize silent MP4 (`-an -movflags +faststart`).
- **`build_master_template.py`** (Template builder, after `--`):
  - `--output OUTPUT` *(required)*, `--width WIDTH` (`1280`), `--height HEIGHT` (`720`), `--fps FPS` (`24`).
- **`prep_keyframe.py`** (Standalone GIMP 3 keyframe prep):
  - `--input INPUT` *(required)*, `--output OUTPUT` *(required)*, `--width WIDTH` (`0`), `--height HEIGHT` (`0`), `--brightness` (`0.0`), `--contrast` (`0.0`), `--cyan-red` (`0.0`), `--magenta-green` (`0.0`), `--yellow-blue` (`0.0`).
- **`validation_suite.py`**: `--test {1,2,3,4}` (omit to run all 4 tests).
- **`benchmark.py`**: `--skip-voice`, `--no-gimp`.

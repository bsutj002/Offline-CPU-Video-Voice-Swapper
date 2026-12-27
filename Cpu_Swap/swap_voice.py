"""Stage 4: Sequential Classical Source-Filter Voice DSP & FFmpeg Muxer.

Runs strictly AFTER Blender exits. Uses deterministic Praat PSOLA + Burg LPC
formant shifting (via praat-parselmouth) with strict 1.000x duration locking,
and muxes the transformed audio onto Blender's silent composite video.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import parselmouth
from parselmouth.praat import call
import soundfile as sf

from pipeline_config import find_ffmpeg, find_ffprobe


def _log(msg: str, log_cb: Optional[Callable[[str], None]] = None) -> None:
    print(msg, flush=True)
    if log_cb is not None:
        log_cb(msg)


def _has_audio_stream(video_path: Path, ffprobe_bin: str) -> bool:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return bool(res.stdout.strip())


def _measure_pitch_and_formants(wav_path: Path) -> Tuple[Optional[float], Optional[float]]:
    """Measure median fundamental frequency (Hz) and mean F1..F3 formant frequency (Hz)."""
    snd = parselmouth.Sound(str(wav_path))
    pitch = call(snd, "To Pitch", 0.0, 65.0, 600.0)
    f0_vals = pitch.selected_array["frequency"]
    voiced = f0_vals[f0_vals > 0.0]
    med_f0 = float(np.median(voiced)) if len(voiced) >= 3 else None

    formant = call(snd, "To Formant (burg)", 0.0, 5.0, 5500.0, 0.025, 50.0)
    n_frames = call(formant, "Get number of frames")
    f_vals = []
    for i in range(1, min(int(n_frames), 400) + 1):
        t = call(formant, "Get time from frame number", i)
        for fi in (1, 2, 3):
            val = call(formant, "Get value at time", fi, t, "Hertz", "Linear")
            if val is not None and not math.isnan(val) and val > 50.0:
                f_vals.append(float(val))
    med_formant = float(np.median(f_vals)) if len(f_vals) >= 6 else None
    return med_f0, med_formant


def _lock_duration_1x(samples: np.ndarray, target_len: int) -> np.ndarray:
    """Strictly lock output audio sample count to 1.000x original length."""
    if len(samples) == target_len:
        return samples
    if len(samples) == 0:
        return np.zeros(target_len, dtype=np.float32)
    if abs(len(samples) - target_len) <= 4:
        if len(samples) > target_len:
            return samples[:target_len]
        pad = np.zeros(target_len - len(samples), dtype=samples.dtype)
        return np.concatenate([samples, pad])
    src_idx = np.linspace(0.0, len(samples) - 1, num=target_len, dtype=np.float64)
    return np.interp(src_idx, np.arange(len(samples), dtype=np.float64), samples).astype(np.float32)


def transform_voice_source_filter(
    input_wav: Path,
    output_wav: Path,
    pitch_semitones: float = 0.0,
    formant_ratio: float = 1.0,
    target_voice_wav: Optional[Path] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, float]:
    """Apply deterministic Praat PSOLA + LPC source-filter pitch/formant shifting."""
    audio, sr = sf.read(str(input_wav), always_2d=False)
    if audio.ndim == 2:
        mono = audio.mean(axis=1).astype(np.float32)
    else:
        mono = audio.astype(np.float32)

    orig_len = len(mono)
    mono_wav = output_wav.with_name(output_wav.stem + "_mono_tmp.wav")
    sf.write(str(mono_wav), mono, sr, subtype="PCM_16")

    try:
        src_f0, src_fmt = _measure_pitch_and_formants(mono_wav)

        # Auto-derive pitch & formant shift if reference WAV is given
        eff_semitones = float(pitch_semitones)
        eff_formant_ratio = float(formant_ratio)
        if target_voice_wav and target_voice_wav.is_file():
            ref_f0, ref_fmt = _measure_pitch_and_formants(target_voice_wav)
            if src_f0 and ref_f0 and src_f0 > 0 and ref_f0 > 0:
                eff_semitones = float(np.clip(12.0 * math.log2(ref_f0 / src_f0), -12.0, 12.0))
            if src_fmt and ref_fmt and src_fmt > 0 and ref_fmt > 0:
                eff_formant_ratio = float(np.clip(ref_fmt / src_fmt, 0.72, 1.38))
            _log(
                f"[Stage 4 | DSP] Matched reference WAV -> pitch={eff_semitones:+.2f} st, "
                f"formant_ratio={eff_formant_ratio:.3f}",
                log_cb,
            )

        pitch_factor = 2.0 ** (eff_semitones / 12.0)
        snd = parselmouth.Sound(str(mono_wav))

        if src_f0 is None:
            # Unvoiced / pure noise / silent track: keep 1.000x intact
            _log("[Stage 4 | DSP] No voiced f0 detected; preserving 1.000x audio track.", log_cb)
            processed = mono
        else:
            new_pitch_median = float(np.clip(src_f0 * pitch_factor, 55.0, 580.0))
            transformed = call(
                snd,
                "Change gender",
                65.0,
                600.0,
                float(np.clip(eff_formant_ratio, 0.65, 1.50)),
                new_pitch_median,
                1.0,
                1.0,  # Strictly 1.000x duration factor
            )
            processed = transformed.values[0].astype(np.float32)

        locked = _lock_duration_1x(processed, orig_len)
        peak = float(np.max(np.abs(locked))) if len(locked) else 0.0
        if peak > 0.98:
            locked = locked * (0.98 / peak)

        sf.write(str(output_wav), locked, sr, subtype="PCM_16")
        return {
            "sample_rate": float(sr),
            "original_samples": float(orig_len),
            "output_samples": float(len(locked)),
            "duration_ratio": float(len(locked) / max(1, orig_len)),
            "applied_pitch_semitones": eff_semitones,
            "applied_formant_ratio": eff_formant_ratio,
        }
    finally:
        mono_wav.unlink(missing_ok=True)


def run_voice_swap(
    original_video: str | Path,
    silent_composite_video: str | Path,
    final_output_video: str | Path,
    run_dir: str | Path,
    pitch_semitones: float = 0.0,
    formant_ratio: float = 1.0,
    target_voice_wav: Optional[str | Path] = None,
    skip_voice_swap: bool = False,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Extract audio, run classical DSP voice swap (unless skipped), and mux onto composite."""
    t0 = time.perf_counter()
    ffmpeg_bin = find_ffmpeg()
    ffprobe_bin = find_ffprobe()

    orig_vid = Path(original_video).resolve()
    comp_vid = Path(silent_composite_video).resolve()
    out_vid = Path(final_output_video).resolve()
    work_dir = Path(run_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_vid.parent.mkdir(parents=True, exist_ok=True)

    has_audio = _has_audio_stream(orig_vid, ffprobe_bin)

    if skip_voice_swap or not has_audio:
        reason = "Skip Voice Swap toggle enabled" if skip_voice_swap else "Input video has no audio track"
        _log(f"[Stage 4 | Voice DSP] Bypassing voice DSP ({reason}); finalizing MP4.", log_cb)
        if skip_voice_swap and has_audio:
            # Copy composite video + original audio cleanly if skipped? Wait:
            # On purely visual test runs, user may want silent or original muxed; keeping silent faststart copy is clean & fast.
            cmd = [ffmpeg_bin, "-y", "-i", str(comp_vid), "-c:v", "copy", "-an", "-movflags", "+faststart", str(out_vid)]
        else:
            cmd = [ffmpeg_bin, "-y", "-i", str(comp_vid), "-c:v", "copy", "-an", "-movflags", "+faststart", str(out_vid)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg finalize failed:\n{proc.stderr}")
        return out_vid

    extracted_wav = work_dir / "extracted_audio.wav"
    swapped_wav = work_dir / "swapped_audio.wav"

    _log("[Stage 4 | FFmpeg] Extracting PCM audio from original video...", log_cb)
    ext_cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(orig_vid),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "1",
        str(extracted_wav),
    ]
    ext_proc = subprocess.run(ext_cmd, capture_output=True, text=True, check=False)
    if ext_proc.returncode != 0 or not extracted_wav.is_file():
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{ext_proc.stderr}")

    ref_wav = Path(target_voice_wav).resolve() if target_voice_wav and Path(target_voice_wav).is_file() else None
    metrics = transform_voice_source_filter(
        input_wav=extracted_wav,
        output_wav=swapped_wav,
        pitch_semitones=pitch_semitones,
        formant_ratio=formant_ratio,
        target_voice_wav=ref_wav,
        log_cb=log_cb,
    )
    _log(
        f"[Stage 4 | DSP] Duration lock={metrics['duration_ratio']:.6f}x "
        f"({int(metrics['output_samples'])}/{int(metrics['original_samples'])} samples)",
        log_cb,
    )

    _log("[Stage 4 | FFmpeg] Muxing transformed audio onto Blender composite video...", log_cb)
    mux_cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(comp_vid),
        "-i",
        str(swapped_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_vid),
    ]
    mux_proc = subprocess.run(mux_cmd, capture_output=True, text=True, check=False)
    if mux_proc.returncode != 0 or not out_vid.is_file():
        raise RuntimeError(f"FFmpeg mux failed:\n{mux_proc.stderr}")

    elapsed = time.perf_counter() - t0
    _log(f"[Stage 4 | Voice DSP] Completed in {elapsed:.2f}s -> {out_vid}", log_cb)
    return out_vid


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Classical source-filter voice swap & mux.")
    parser.add_argument("--original-video", required=True)
    parser.add_argument("--silent-video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--pitch", type=float, default=0.0, help="Pitch shift in semitones")
    parser.add_argument("--formant", type=float, default=1.0, help="Formant shift ratio (e.g. 1.15)")
    parser.add_argument("--target-voice", "--target-wav", dest="target_wav", default="", help="Optional target voice reference WAV")
    parser.add_argument("--skip", action="store_true", help="Skip voice DSP step")
    args = parser.parse_args()

    run_voice_swap(
        original_video=args.original_video,
        silent_composite_video=args.silent_video,
        final_output_video=args.output,
        run_dir=args.run_dir,
        pitch_semitones=args.pitch,
        formant_ratio=args.formant,
        target_voice_wav=args.target_wav or None,
        skip_voice_swap=args.skip,
    )


if __name__ == "__main__":
    main()

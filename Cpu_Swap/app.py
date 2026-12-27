"""Stage 5: Unified NiceGUI Orchestrator for CPU-Only Subject & Voice Swap.

Orchestrator contract: receives lightweight telemetry (T_t, L_bar_t, reproj_px,
d_L, stage_ms, mode) and dispatches frame jobs. Performs zero image math,
threshold tuning, or tracking recovery.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set

from nicegui import app as ng_app, ui

from pipeline_config import MASTER_BLEND_PATH, PROJECT_ROOT, RUNS_DIR, discover_tools, ensure_project_dirs, find_ffmpeg, find_ffprobe

ensure_project_dirs()
PREVIEW_PROXY_CACHE: Dict[str, Path] = {}


def _ensure_browser_playable_mp4(path: Path) -> Path:
    """Transcode non-H.264/yuv420p inputs to a cached browser-playable MP4 preview without altering pipeline input."""
    resolved = path.resolve()
    key = f"{resolved}:{resolved.stat().st_mtime_ns}"
    if key in PREVIEW_PROXY_CACHE and PREVIEW_PROXY_CACHE[key].is_file():
        return PREVIEW_PROXY_CACHE[key]
    try:
        probe = subprocess.check_output(
            [
                find_ffprobe(),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt",
                "-of",
                "json",
                str(resolved),
            ],
            text=True,
        )
        streams = json.loads(probe).get("streams", [])
        if streams:
            codec = streams[0].get("codec_name", "")
            pix_fmt = streams[0].get("pix_fmt", "")
            if codec == "h264" and pix_fmt == "yuv420p" and resolved.suffix.lower() == ".mp4":
                return resolved
        proxy_dir = RUNS_DIR / "_preview_cache"
        proxy_dir.mkdir(parents=True, exist_ok=True)
        proxy_mp4 = proxy_dir / f"{uuid.uuid5(uuid.NAMESPACE_URL, key).hex}.mp4"
        if not proxy_mp4.is_file():
            subprocess.run(
                [
                    find_ffmpeg(),
                    "-y",
                    "-i",
                    str(resolved),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "ultrafast",
                    "-c:a",
                    "aac",
                    "-movflags",
                    "+faststart",
                    str(proxy_mp4),
                ],
                capture_output=True,
                check=True,
            )
        PREVIEW_PROXY_CACHE[key] = proxy_mp4
        return proxy_mp4
    except Exception:
        return resolved


def _register_media(path: Path) -> str:
    playable = _ensure_browser_playable_mp4(path).resolve()
    media_url = ng_app.add_media_file(local_file=playable)
    return f"{media_url}?t={playable.stat().st_mtime_ns}"


class LocalPathPicker(ui.dialog):
    """Modal local filesystem picker supporting both file and folder selection."""

    def __init__(
        self,
        start_path: Path,
        select_dirs: bool = False,
        extensions: Optional[Set[str]] = None,
        on_select: Optional[Callable[[Path], None]] = None,
    ) -> None:
        super().__init__()
        self.select_dirs = select_dirs
        self.extensions = {e.lower() for e in extensions} if extensions else None
        self.on_select = on_select
        self.current_dir = start_path if start_path.is_dir() else start_path.parent
        if not self.current_dir.exists():
            self.current_dir = PROJECT_ROOT

        with self, ui.card().classes("w-[640px] max-w-[95vw] bg-slate-900 text-slate-100"):
            ui.label("Select Folder" if select_dirs else "Select File").classes("text-lg font-semibold")
            self.path_label = ui.label(str(self.current_dir)).classes("text-xs text-slate-400 break-all")

            with ui.row().classes("w-full items-center gap-2"):
                ui.button("Up", icon="arrow_upward", on_click=self._go_up).props("dense outline")
                ui.button("Project", icon="home", on_click=lambda: self._cd(PROJECT_ROOT)).props("dense outline")
                if select_dirs:
                    ui.button("Choose This Folder", icon="check", color="positive", on_click=self._pick_current_dir).props("dense")

            self.list_container = ui.column().classes("w-full max-h-80 overflow-y-auto border border-slate-700 rounded p-2 gap-1")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=self.close).props("flat")

        self._refresh()

    def _go_up(self) -> None:
        parent = self.current_dir.parent
        if parent != self.current_dir:
            self._cd(parent)

    def _cd(self, new_dir: Path) -> None:
        if new_dir.is_dir():
            self.current_dir = new_dir.resolve()
            self.path_label.set_text(str(self.current_dir))
            self._refresh()

    def _pick_current_dir(self) -> None:
        if self.on_select:
            self.on_select(self.current_dir)
        self.close()

    def _pick_file(self, file_path: Path) -> None:
        if self.on_select:
            self.on_select(file_path)
        self.close()

    def _refresh(self) -> None:
        self.list_container.clear()
        try:
            entries = sorted(self.current_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            with self.list_container:
                ui.label("Permission denied.").classes("text-red-400 text-sm")
            return

        with self.list_container:
            for item in entries:
                if item.is_dir():
                    ui.button(
                        item.name,
                        icon="folder",
                        on_click=lambda p=item: self._cd(p),
                    ).props("flat align=left no-caps").classes("w-full justify-start text-amber-300")
                elif not self.select_dirs:
                    if self.extensions and item.suffix.lower() not in self.extensions:
                        continue
                    ui.button(
                        item.name,
                        icon="insert_drive_file",
                        on_click=lambda p=item: self._pick_file(p),
                    ).props("flat align=left no-caps").classes("w-full justify-start text-slate-200")


async def _stream_subprocess(cmd: List[str], log_widget: ui.log, env: Optional[Dict[str, str]] = None) -> int:
    """Execute a subprocess asynchronously and stream stdout/stderr lines into NiceGUI log."""
    proc_env = env or os.environ.copy()
    proc_env["PYTHONUNBUFFERED"] = "1"
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=proc_env,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.stdout is not None
    while True:
        raw = await proc.stdout.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").rstrip()
        if line:
            log_widget.push(line)
    return await proc.wait()


@ui.page("/")
def build_ui() -> None:
    ui.dark_mode().enable()
    sample_dir = PROJECT_ROOT / "sample_data"
    default_video = str(sample_dir / "sample_input.mp4") if (sample_dir / "sample_input.mp4").is_file() else ""
    default_ref_image = str(sample_dir / "reference_image.png") if (sample_dir / "reference_image.png").is_file() else ""
    default_sprite = str(sample_dir / "reference_sprite.png") if (sample_dir / "reference_sprite.png").is_file() else ""
    default_wav = str(sample_dir / "target_voice.wav") if (sample_dir / "target_voice.wav").is_file() else ""
    default_occ = str(sample_dir / "occluder_mask.mp4") if (sample_dir / "occluder_mask.mp4").is_file() else ""

    state = {"running": False}

    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-4"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label("CPU-Only Hybrid Subject & Voice Swap Pipeline").classes("text-2xl font-bold text-slate-100")
                ui.label(
                    "Orchestrator <-> Kernel Transport Middleware (Lie-Algebra + Radiance Pullback) <-> OpenCV | GIMP 3.2 | Blender CPU | Praat DSP"
                ).classes("text-xs text-slate-400")
            status_badge = ui.badge("IDLE", color="slate").classes("text-sm px-3 py-1")

        try:
            tools = discover_tools()
            tool_text = f"Blender: {Path(tools['blender']).parent.name} | GIMP 3: {Path(tools['gimp']).name} | FFmpeg: Ready"
            tool_color = "text-emerald-400"
        except Exception as exc:
            tools = {}
            tool_text = f"Tool warning: {exc}"
            tool_color = "text-amber-400"
        ui.label(tool_text).classes(f"text-xs {tool_color}")

        with ui.grid(columns=2).classes("w-full gap-4"):
            with ui.card().classes("bg-slate-900 border border-slate-800 p-4 gap-3"):
                ui.label("1. Local Inputs").classes("text-base font-semibold text-cyan-300")

                with ui.row().classes("w-full items-center gap-2"):
                    video_input = ui.input("Input Video (.mp4/.mov/.avi)", value=default_video).classes("flex-grow")
                    ui.button(
                        "Browse",
                        icon="video_file",
                        on_click=lambda: LocalPathPicker(
                            Path(video_input.value or str(PROJECT_ROOT)),
                            select_dirs=False,
                            extensions={".mp4", ".mov", ".avi", ".mkv", ".webm"},
                            on_select=lambda p: video_input.set_value(str(p)),
                        ).open(),
                    ).props("outline dense")

                with ui.row().classes("w-full items-center gap-2"):
                    ref_image_input = ui.input("Reference Image (canonical subject frame)", value=default_ref_image).classes("flex-grow")
                    ui.button(
                        "Browse",
                        icon="image",
                        on_click=lambda: LocalPathPicker(
                            Path(ref_image_input.value or str(PROJECT_ROOT)),
                            select_dirs=False,
                            extensions={".png", ".jpg", ".jpeg", ".webp"},
                            on_select=lambda p: ref_image_input.set_value(str(p)),
                        ).open(),
                    ).props("outline dense")

                with ui.row().classes("w-full items-center gap-2"):
                    sprite_input = ui.input("Reference Sprite (.png with alpha)", value=default_sprite).classes("flex-grow")
                    ui.button(
                        "Browse",
                        icon="layers",
                        on_click=lambda: LocalPathPicker(
                            Path(sprite_input.value or str(PROJECT_ROOT)),
                            select_dirs=False,
                            extensions={".png"},
                            on_select=lambda p: sprite_input.set_value(str(p)),
                        ).open(),
                    ).props("outline dense")

                with ui.row().classes("w-full items-center gap-2"):
                    occ_input = ui.input("Optional Foreground Occluder Mask (.png/.mp4)", value=default_occ).classes("flex-grow")
                    ui.button(
                        "Browse",
                        icon="visibility",
                        on_click=lambda: LocalPathPicker(
                            Path(occ_input.value or str(PROJECT_ROOT)),
                            select_dirs=False,
                            extensions={".png", ".mp4", ".mov", ".avi"},
                            on_select=lambda p: occ_input.set_value(str(p)),
                        ).open(),
                    ).props("outline dense")

                with ui.row().classes("w-full items-center gap-2"):
                    voice_input = ui.input("Optional Target Voice Reference (.wav)", value=default_wav).classes("flex-grow")
                    ui.button(
                        "Browse",
                        icon="graphic_eq",
                        on_click=lambda: LocalPathPicker(
                            Path(voice_input.value or str(PROJECT_ROOT)),
                            select_dirs=False,
                            extensions={".wav"},
                            on_select=lambda p: voice_input.set_value(str(p)),
                        ).open(),
                    ).props("outline dense")

            with ui.card().classes("bg-slate-900 border border-slate-800 p-4 gap-3"):
                ui.label("2. Transport Middleware & DSP Parameters").classes("text-base font-semibold text-cyan-300")

                mode_select = ui.select(
                    options={"local_gaussian": "local_gaussian (Full Log-Lum Whitening)", "patch_zscore": "patch_zscore (Fast 128x128 Patch Z-Score)"},
                    value="local_gaussian",
                    label="Photometric Quotient Mode",
                ).classes("w-full")

                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Reprojection Error Threshold (px)").classes("text-sm")
                    thresh_val = ui.label("4.5 px").classes("text-xs font-mono text-cyan-300")
                thresh_slider = ui.slider(min=1.0, max=15.0, step=0.5, value=4.5).on(
                    "update:model-value", lambda e: thresh_val.set_text(f"{e.args:.1f} px")
                )

                with ui.row().classes("w-full items-center gap-6"):
                    gimp_switch = ui.switch("Enable GIMP 3 Batch Prep", value=True)
                    skip_voice_switch = ui.switch("Skip Voice Swap (Visual Test Run)", value=False)

                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Pitch Shift (semitones, ignored if ref WAV used)").classes("text-sm")
                    pitch_val = ui.label("+3.0 st").classes("text-xs font-mono text-cyan-300")
                pitch_slider = ui.slider(min=-12.0, max=12.0, step=0.5, value=3.0).on(
                    "update:model-value", lambda e: pitch_val.set_text(f"{e.args:+.1f} st")
                )

                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Formant Shift Ratio (ignored if ref WAV used)").classes("text-sm")
                    fmt_val = ui.label("1.12x").classes("text-xs font-mono text-cyan-300")
                fmt_slider = ui.slider(min=0.70, max=1.40, step=0.02, value=1.12).on(
                    "update:model-value", lambda e: fmt_val.set_text(f"{e.args:.2f}x")
                )

                def _toggle_voice_controls(e) -> None:
                    disabled = bool(e.value)
                    pitch_slider.set_enabled(not disabled)
                    fmt_slider.set_enabled(not disabled)

                skip_voice_switch.on_value_change(_toggle_voice_controls)

        with ui.row().classes("w-full items-center gap-4"):
            run_btn = ui.button("Run Swap Pipeline", icon="play_arrow", color="primary").classes("px-6 py-2 text-base font-semibold")
            metrics_label = ui.label("Ready.").classes("text-sm text-slate-300")

        with ui.grid(columns=2).classes("w-full gap-4"):
            with ui.card().classes("bg-slate-900 border border-slate-800 p-3"):
                ui.label("Original Input Video").classes("text-sm font-semibold text-slate-300 mb-1")
                orig_video_container = ui.column().classes("w-full")
                with orig_video_container:
                    if default_video and Path(default_video).is_file():
                        ui.video(_register_media(Path(default_video))).classes("w-full rounded max-h-80")
                    else:
                        ui.label("Select an input video and run the pipeline to preview.").classes("text-xs text-slate-500")

            with ui.card().classes("bg-slate-900 border border-slate-800 p-3"):
                ui.label("Final Swapped Composite Output").classes("text-sm font-semibold text-emerald-300 mb-1")
                out_video_container = ui.column().classes("w-full")
                with out_video_container:
                    ui.label("Output preview will appear here after rendering.").classes("text-xs text-slate-500")

        with ui.card().classes("w-full bg-slate-950 border border-slate-800 p-3"):
            ui.label("Sequential Pipeline Console Log").classes("text-sm font-semibold text-slate-300 mb-1")
            log_view = ui.log(max_lines=500).classes("w-full h-64 font-mono text-xs bg-black text-emerald-300 p-2 rounded")

        async def run_pipeline_clicked() -> None:
            if state["running"]:
                ui.notify("Pipeline is already running.", type="warning")
                return

            vid_path = Path(video_input.value.strip())
            ref_img_path = Path(ref_image_input.value.strip())
            spr_path = Path(sprite_input.value.strip())
            occ_str = occ_input.value.strip()
            wav_str = voice_input.value.strip()

            if not vid_path.is_file():
                ui.notify("Please select a valid input video file.", type="negative")
                return
            if not ref_img_path.is_file():
                ui.notify("Please select a valid reference image file.", type="negative")
                return
            if not spr_path.is_file() or spr_path.suffix.lower() != ".png":
                ui.notify("Reference Sprite must be a single .png file (not a folder).", type="negative")
                return

            state["running"] = True
            run_btn.disable()
            log_view.clear()
            status_badge.set_text("RUNNING")
            status_badge.props("color=amber")

            orig_video_container.clear()
            with orig_video_container:
                ui.video(_register_media(vid_path)).classes("w-full rounded max-h-80")

            run_id = time.strftime("run_%Y%m%d_%H%M%S")
            run_dir = RUNS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = run_dir / "manifest.json"
            silent_mp4 = run_dir / "silent_composite.mp4"
            final_mp4 = run_dir / "final_swapped.mp4"

            t_total = time.perf_counter()
            try:
                resolved = discover_tools()
                blender_bin = resolved["blender"]

                if not MASTER_BLEND_PATH.is_file():
                    log_view.push("[Setup] Building master_composite.blend template via headless Blender...")
                    rc = await _stream_subprocess(
                        [
                            blender_bin,
                            "-b",
                            "--python",
                            str(PROJECT_ROOT / "build_master_template.py"),
                            "--",
                            "--output",
                            str(MASTER_BLEND_PATH),
                        ],
                        log_view,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Master template build failed (exit {rc}).")

                status_badge.set_text("STAGE 1-2: MIDDLEWARE + GIMP")
                log_view.push(f"=== Stage 1 & 2: Kernel Transport Middleware (mode={mode_select.value}) + GIMP 3 ===")
                cmd_stage1 = [
                    sys.executable,
                    str(PROJECT_ROOT / "supervisor.py"),
                    "--input-video",
                    str(vid_path),
                    "--reference-image",
                    str(ref_img_path),
                    "--reference-sprite",
                    str(spr_path),
                    "--run-dir",
                    str(run_dir),
                    "--threshold",
                    str(float(thresh_slider.value)),
                    "--mode",
                    str(mode_select.value),
                ]
                if occ_str and Path(occ_str).is_file():
                    cmd_stage1.extend(["--occluder-mask", occ_str])
                if not gimp_switch.value:
                    cmd_stage1.append("--no-gimp")

                rc1 = await _stream_subprocess(cmd_stage1, log_view)
                if rc1 != 0 or not manifest_path.is_file():
                    raise RuntimeError(f"Stage 1 supervisor failed (exit {rc1}).")

                status_badge.set_text("STAGE 3: BLENDER CPU")
                log_view.push("=== Stage 3: Headless Blender 5.3 CPU Compositor ===")
                cmd_stage3 = [
                    blender_bin,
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
                rc3 = await _stream_subprocess(cmd_stage3, log_view)
                if rc3 != 0 or not silent_mp4.is_file():
                    raise RuntimeError(f"Stage 3 Blender render failed (exit {rc3}).")

                status_badge.set_text("STAGE 4: VOICE DSP")
                log_view.push("=== Stage 4: Classical Source-Filter Voice DSP & FFmpeg Mux ===")
                cmd_stage4 = [
                    sys.executable,
                    str(PROJECT_ROOT / "swap_voice.py"),
                    "--original-video",
                    str(vid_path),
                    "--silent-video",
                    str(silent_mp4),
                    "--output",
                    str(final_mp4),
                    "--run-dir",
                    str(run_dir),
                    "--pitch",
                    str(float(pitch_slider.value)),
                    "--formant",
                    str(float(fmt_slider.value)),
                ]
                if wav_str and Path(wav_str).is_file():
                    cmd_stage4.extend(["--target-voice", wav_str])
                if skip_voice_switch.value:
                    cmd_stage4.append("--skip")

                rc4 = await _stream_subprocess(cmd_stage4, log_view)
                if rc4 != 0 or not final_mp4.is_file():
                    raise RuntimeError(f"Stage 4 voice swap / mux failed (exit {rc4}).")

                total_elapsed = time.perf_counter() - t_total
                with open(manifest_path, "r", encoding="utf-8") as fh:
                    man = json.load(fh)
                mw_stats = man.get("middleware_ms_stats", {})
                metrics_label.set_text(
                    f"Done in {total_elapsed:.2f}s | Mode: {man.get('mode')} | "
                    f"MW mean={mw_stats.get('mean', 0):.2f}ms p95={mw_stats.get('p95', 0):.2f}ms | "
                    f"Resets: {man.get('reset_count', 0)} Clamps: {man.get('clamp_count', 0)}"
                )
                status_badge.set_text("COMPLETE")
                status_badge.props("color=positive")

                out_video_container.clear()
                with out_video_container:
                    ui.video(_register_media(final_mp4)).classes("w-full rounded max-h-80")
                ui.notify("Swap pipeline finished successfully!", type="positive")
            except Exception as exc:
                status_badge.set_text("ERROR")
                status_badge.props("color=negative")
                log_view.push(f"[ERROR] {exc}")
                metrics_label.set_text(f"Failed: {exc}")
                ui.notify(f"Pipeline error: {exc}", type="negative")
            finally:
                state["running"] = False
                run_btn.enable()

        run_btn.on_click(run_pipeline_clicked)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CPU Subject & Voice Swap Dashboard", host="127.0.0.1", port=8080, reload=False, show=False)

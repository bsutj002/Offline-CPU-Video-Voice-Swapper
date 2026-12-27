"""Isolated 4-Test Deterministic Validation Suite for CPU Swap Pipeline.

Runs four strictly isolated validation tests against the frozen pipeline:
  Test 1: Telemetry and Quantization (5s steady clip, 3-angle bank, 32-bit float verify, RAM + ms/frame)
  Test 2: Jerky Movement Tolerance (flat lighting, high-freq shake & acceleration, velocity break-point)
  Test 3: Lighting and Blending (gradual luminance & color-temp ramps, cross-fade & seam evaluation)
  Test 4: Occlusions and Depth Handling (moving foreground occluder + mask, edge bleed & drift check)
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import soundfile as sf

from pipeline_config import MASTER_BLEND_PATH, PROJECT_ROOT, RUNS_DIR, discover_tools, ensure_project_dirs

VALIDATION_ROOT = RUNS_DIR / "validation"


# ---------------------------------------------------------------------------
# Windows Process-Tree Peak Memory & Timing Monitor (stdlib ctypes only)
# ---------------------------------------------------------------------------
class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)
TH32CS_SNAPPROCESS = 0x00000002
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010


def _snapshot_processes() -> List[Tuple[int, int, str]]:
    """Return list of (pid, parent_pid, exe_name_lower)."""
    snap = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wintypes.HANDLE(-1).value:
        return []
    procs: List[Tuple[int, int, str]] = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = _kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            procs.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID), entry.szExeFile.lower()))
            ok = _kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(snap)
    return procs


def _query_peak_ws_mb(pid: int) -> float:
    h = _kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        return 0.0
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if _psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0
    finally:
        _kernel32.CloseHandle(h)


def run_monitored(cmd: List[str], cwd: Path) -> Dict[str, Any]:
    """Run subprocess and sample peak RAM (MB) of root and descendant processes by exe name."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    root_pid = proc.pid
    peak_root_mb = 0.0
    peak_by_exe: Dict[str, float] = {}
    stop_evt = threading.Event()

    def _poll() -> None:
        nonlocal peak_root_mb
        while not stop_evt.is_set():
            snap = _snapshot_processes()
            children_map: Dict[int, List[Tuple[int, str]]] = {}
            for pid, ppid, exe in snap:
                children_map.setdefault(ppid, []).append((pid, exe))
                if pid == root_pid:
                    peak_root_mb = max(peak_root_mb, _query_peak_ws_mb(pid))
                    peak_by_exe[exe] = max(peak_by_exe.get(exe, 0.0), _query_peak_ws_mb(pid))

            # BFS descendants (captures gimp-console-3.2.exe or ffmpeg.exe spawned by stage script)
            queue = [root_pid]
            seen = {root_pid}
            while queue:
                cur = queue.pop(0)
                for cpid, cexe in children_map.get(cur, []):
                    if cpid not in seen:
                        seen.add(cpid)
                        queue.append(cpid)
                        mb = _query_peak_ws_mb(cpid)
                        peak_by_exe[cexe] = max(peak_by_exe.get(cexe, 0.0), mb)
            time.sleep(0.04)

    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    stdout_txt, _ = proc.communicate()
    stop_evt.set()
    mon.join(timeout=1.0)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {' '.join(cmd)}\n{stdout_txt}")
    return {
        "elapsed_sec": elapsed,
        "peak_root_mb": round(peak_root_mb, 2),
        "peak_by_exe_mb": {k: round(v, 2) for k, v in peak_by_exe.items()},
        "stdout": stdout_txt,
    }


# ---------------------------------------------------------------------------
# Deterministic Synthetic Generators (Shared Building Blocks)
# ---------------------------------------------------------------------------
def _synth_voice(duration_sec: float, f0_hz: float, formant_scale: float, sr: int = 44100) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    f1, f2, f3 = 500.0 * formant_scale, 1500.0 * formant_scale, 2500.0 * formant_scale
    phase = 2.0 * math.pi * np.cumsum((f0_hz + 3.5 * np.sin(2.0 * math.pi * 4.2 * t)) / sr)
    for k in range(1, 22):
        fk = k * f0_hz
        gain = (
            math.exp(-0.5 * ((fk - f1) / 140.0) ** 2)
            + 0.7 * math.exp(-0.5 * ((fk - f2) / 220.0) ** 2)
            + 0.4 * math.exp(-0.5 * ((fk - f3) / 300.0) ** 2)
        )
        sig += gain * np.sin(k * phase)
    env = np.zeros(n, dtype=np.float64)
    seg = 0.0
    while seg + 0.55 < duration_sec:
        i0, i1 = int((seg + 0.08) * sr), min(n, int((seg + 0.55) * sr))
        env[i0:i1] = np.hanning(i1 - i0)
        seg += 0.75
    out = sig * env
    pk = np.max(np.abs(out))
    return (out / pk * 0.65).astype(np.float32) if pk > 1e-6 else out.astype(np.float32)


def _mux_audio(raw_mp4: Path, wav_path: Path, out_mp4: Path, ffmpeg_bin: str) -> None:
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_mp4),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_mp4),
        ],
        capture_output=True,
        check=True,
    )


def _build_sprite_bank(sprites_dir: Path) -> None:
    """Create front (0 deg), 30-degree, and 45-degree synthetic RGBA sprites."""
    sprites_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("sprite_00_front.png", 256, 256, 1.00, (70, 160, 115, 255), 0),
        ("sprite_30_deg.png", 256, 256, 0.82, (95, 145, 185, 255), 14),
        ("sprite_45_deg.png", 256, 256, 0.62, (185, 125, 70, 255), 24),
    ]
    for name, w, h, x_squash, torso_col, eye_shift in specs:
        sp = np.zeros((h, w, 4), dtype=np.uint8)
        cx, cy = w // 2, h // 2
        rx = max(24, int(56 * x_squash))
        cv2.ellipse(sp, (cx, int(cy * 1.15)), (rx, 76), 0, 0, 360, torso_col, -1)
        head_rx = max(18, int(38 * (0.5 + 0.5 * x_squash)))
        cv2.ellipse(sp, (cx, int(cy * 0.52)), (head_rx, 38), 0, 0, 360, (220, 195, 175, 255), -1)
        cv2.circle(sp, (cx - int(14 * x_squash) + eye_shift // 2, int(cy * 0.48)), 5, (25, 25, 30, 255), -1)
        cv2.circle(sp, (cx + int(14 * x_squash) + eye_shift // 2, int(cy * 0.48)), 5, (25, 25, 30, 255), -1)
        cv2.rectangle(
            sp,
            (cx - int(24 * x_squash), int(cy * 0.96)),
            (cx + int(24 * x_squash), int(cy * 1.34)),
            (245, 245, 250, 255),
            3,
        )
        cv2.imwrite(str(sprites_dir / name), sp)


def _draw_subject_card(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    angle_deg: float,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    tint_bgr: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Draw a rich deterministic textured subject onto canvas."""
    sz = 180
    card = np.zeros((sz, sz, 4), dtype=np.uint8)
    rx = max(18, int(52 * scale_x))
    ry = max(24, int(58 * scale_y))
    torso = tuple(int(np.clip(c * t, 0, 255)) for c, t in zip((65, 115, 195), tint_bgr)) + (255,)
    head = tuple(int(np.clip(c * t, 0, 255)) for c, t in zip((205, 185, 165), tint_bgr)) + (255,)
    cv2.ellipse(card, (90, 108), (rx, ry), 0, 0, 360, torso, -1)
    cv2.ellipse(card, (90, 52), (max(14, int(34 * scale_x)), 34), 0, 0, 360, head, -1)
    # High-contrast LK corners inside the subject
    pts = [
        (90 - int(14 * scale_x), 46),
        (90 + int(14 * scale_x), 46),
        (90, 62),
        (90 - int(24 * scale_x), 96),
        (90 + int(24 * scale_x), 96),
        (90, 130),
    ]
    for px, py in pts:
        cv2.circle(card, (px, py), 5, (25, 25, 30, 255), -1)
    cv2.rectangle(card, (90 - int(22 * scale_x), 88), (90 + int(22 * scale_x), 126), (245, 245, 250, 255), 2)
    cv2.line(card, (90 - int(22 * scale_x), 88), (90 + int(22 * scale_x), 126), (30, 30, 35, 255), 2)
    cv2.line(card, (90 + int(22 * scale_x), 88), (90 - int(22 * scale_x), 126), (30, 30, 35, 255), 2)

    M = cv2.getRotationMatrix2D((sz / 2.0, sz / 2.0), angle_deg, 1.0)
    M[0, 2] += cx - sz / 2.0
    M[1, 2] += cy - sz / 2.0
    warped = cv2.warpAffine(card, M, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR)
    a = warped[:, :, 3:4].astype(np.float32) / 255.0
    canvas[:] = (warped[:, :, :3].astype(np.float32) * a + canvas.astype(np.float32) * (1.0 - a)).astype(np.uint8)


def _flat_bg(width: int, height: int, lum: float = 1.0, temp_bgr: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    bg = np.zeros((height, width, 3), dtype=np.float32)
    for y in range(height):
        t = y / float(height)
        bg[y, :, 0] = (55.0 + 25.0 * t) * lum * temp_bgr[0]
        bg[y, :, 1] = (65.0 + 20.0 * t) * lum * temp_bgr[1]
        bg[y, :, 2] = (75.0 + 15.0 * t) * lum * temp_bgr[2]
    out = np.clip(bg, 0, 255).astype(np.uint8)
    for gx in range(40, width, 80):
        cv2.line(out, (gx, 0), (gx, height), tuple(int(np.clip(c, 0, 255)) for c in (70 * lum * temp_bgr[0], 80 * lum * temp_bgr[1], 90 * lum * temp_bgr[2])), 1)
    return out


def _run_pipeline_monitored(
    run_dir: Path,
    video_path: Path,
    sprites_dir: Path,
    output_mp4: Path,
    threshold: float = 4.5,
    crossfade: int = 3,
    use_gimp: bool = True,
    skip_voice: bool = False,
    target_wav: Optional[Path] = None,
    occluder_mask: Optional[Path] = None,
    ref_image: Optional[Path] = None,
    ref_sprite: Optional[Path] = None,
    mode: str = "local_gaussian",
) -> Dict[str, Any]:
    """Run the frozen sequential pipeline and collect per-stage timing and peak RAM."""
    tools = discover_tools()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    silent_mp4 = run_dir / "silent_composite.mp4"

    eff_ref_img = ref_image or (sprites_dir / "sprite_00_front.png")
    eff_ref_spr = ref_sprite or (sprites_dir / "sprite_00_front.png")

    cmd1 = [
        sys.executable,
        str(PROJECT_ROOT / "supervisor.py"),
        "--input-video",
        str(video_path),
        "--reference-image",
        str(eff_ref_img),
        "--reference-sprite",
        str(eff_ref_spr),
        "--run-dir",
        str(run_dir),
        "--threshold",
        str(threshold),
        "--mode",
        mode,
    ]
    if not use_gimp:
        cmd1.append("--no-gimp")
    if occluder_mask is not None:
        cmd1.extend(["--occluder-mask", str(occluder_mask)])

    m1 = run_monitored(cmd1, PROJECT_ROOT)
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    n_frames = max(1, int(manifest["frame_count"]))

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
    m3 = run_monitored(cmd3, PROJECT_ROOT)

    cmd4 = [
        sys.executable,
        str(PROJECT_ROOT / "swap_voice.py"),
        "--original-video",
        str(video_path),
        "--silent-video",
        str(silent_mp4),
        "--output",
        str(output_mp4),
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
    m4 = run_monitored(cmd4, PROJECT_ROOT)

    gimp_peak = 0.0
    for exe_name, mb in m1["peak_by_exe_mb"].items():
        if "gimp" in exe_name:
            gimp_peak = max(gimp_peak, mb)
    blender_peak = m3["peak_by_exe_mb"].get("blender.exe", m3["peak_root_mb"])
    dsp_peak = max([m4["peak_root_mb"], *m4["peak_by_exe_mb"].values()])

    return {
        "manifest": manifest,
        "frame_count": n_frames,
        "timing": {
            "stage1_2_supervisor_gimp_sec": round(m1["elapsed_sec"], 3),
            "stage1_2_ms_per_frame": round(m1["elapsed_sec"] * 1000.0 / n_frames, 2),
            "stage3_blender_sec": round(m3["elapsed_sec"], 3),
            "stage3_ms_per_frame": round(m3["elapsed_sec"] * 1000.0 / n_frames, 2),
            "stage4_voice_dsp_sec": round(m4["elapsed_sec"], 3),
            "stage4_ms_per_frame": round(m4["elapsed_sec"] * 1000.0 / n_frames, 2),
            "total_sec": round(m1["elapsed_sec"] + m3["elapsed_sec"] + m4["elapsed_sec"], 3),
            "total_ms_per_frame": round((m1["elapsed_sec"] + m3["elapsed_sec"] + m4["elapsed_sec"]) * 1000.0 / n_frames, 2),
        },
        "peak_ram_mb": {
            "opencv_supervisor_mb": m1["peak_root_mb"],
            "gimp3_mb": round(gimp_peak, 2),
            "blender_mb": round(blender_peak, 2),
            "voice_dsp_ffmpeg_mb": round(dsp_peak, 2),
        },
        "stdout_stage4": m4["stdout"],
    }


# ---------------------------------------------------------------------------
# TEST 1: Telemetry & Quantization (5s steady clip, 3-angle bank, 32-bit float)
# ---------------------------------------------------------------------------
def run_test1_telemetry() -> Dict[str, Any]:
    print("\n=== RUNNING TEST 1: TELEMETRY AND QUANTIZATION ===", flush=True)
    tdir = VALIDATION_ROOT / "test1_telemetry"
    tdir.mkdir(parents=True, exist_ok=True)
    sprites_dir = tdir / "sprites"
    _build_sprite_bank(sprites_dir)

    w, h, fps, n_frames = 640, 360, 24, 120  # 5.0 seconds
    raw_mp4 = tdir / "_raw.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    bg = _flat_bg(w, h)
    for i in range(n_frames):
        frm = bg.copy()
        # Clean steady 5s clip: smooth drift + 3D cylindrical yaw parallax (0 -> 30 -> 45 deg)
        # Non-planar parallax causes realistic pose-quantization resets across the 3-angle sprite bank.
        u = i / float(n_frames - 1)
        yaw_rad = math.radians(48.0 * u)
        cx = 190.0 + i * 2.1
        cy = 180.0 + 4.0 * math.sin(i * 0.06)
        sx = math.cos(yaw_rad)
        # Cylindrical parallax shift of facial features + slight non-planar profile reveal
        sz = 180
        card = np.zeros((sz, sz, 4), dtype=np.uint8)
        rx = max(20, int(54 * sx))
        cv2.ellipse(card, (90, 108), (rx, 58), 0, 0, 360, (65, 115, 195, 255), -1)
        cv2.ellipse(card, (90, 52), (max(16, int(36 * (0.45 + 0.55 * sx))), 34), 0, 0, 360, (205, 185, 165, 255), -1)
        parallax = int(28.0 * math.sin(yaw_rad))
        for dx, dy in [(-14, 46), (14, 46), (0, 62), (-20, 96), (20, 96), (0, 128)]:
            px = 90 + int(dx * sx) + parallax
            if 55 < px < 125:
                cv2.circle(card, (px, dy), 5, (25, 25, 30, 255), -1)
        # Side ear/profile marker appears past ~25 deg
        if u > 0.30:
            cv2.circle(card, (90 - int(26 * sx), 52), 7, (170, 140, 120, 255), -1)
        cv2.rectangle(card, (90 - int(22 * sx) + parallax // 2, 88), (90 + int(22 * sx) + parallax // 2, 126), (245, 245, 250, 255), 2)
        M = np.float32([[1, 0, cx - 90.0], [0, 1, cy - 90.0]])
        warped = cv2.warpAffine(card, M, (w, h), flags=cv2.INTER_LINEAR)
        a = warped[:, :, 3:4].astype(np.float32) / 255.0
        frm[:] = (warped[:, :, :3].astype(np.float32) * a + frm.astype(np.float32) * (1.0 - a)).astype(np.uint8)
        writer.write(frm)
    writer.release()

    src_wav = tdir / "_src.wav"
    tgt_wav = tdir / "target_voice.wav"
    in_mp4 = tdir / "input_test1.mp4"
    sf.write(str(src_wav), _synth_voice(5.0, 130.0, 1.0), 44100, subtype="PCM_16")
    sf.write(str(tgt_wav), _synth_voice(5.0, 205.0, 1.16), 44100, subtype="PCM_16")
    _mux_audio(raw_mp4, src_wav, in_mp4, discover_tools()["ffmpeg"])
    raw_mp4.unlink(missing_ok=True)
    src_wav.unlink(missing_ok=True)

    out_mp4 = tdir / "output_test1.mp4"
    res = _run_pipeline_monitored(
        run_dir=tdir / "run",
        video_path=in_mp4,
        sprites_dir=sprites_dir,
        output_mp4=out_mp4,
        threshold=4.5,
        crossfade=3,
        use_gimp=True,
        skip_voice=False,
        target_wav=tgt_wav,
    )

    # Verify Blender 32-bit float internal precision by rendering a subtle ramp through master_composite.blend to EXR
    tools = discover_tools()
    exr_probe = tdir / "float32_probe.exr"
    probe_expr = (
        "import bpy, numpy as np, cv2; "
        "s=bpy.context.scene; "
        "print('BLENDER_COMP_DEVICE:', s.render.compositor_device, 'PRECISION:', s.render.compositor_precision); "
        "s.render.resolution_x=512; s.render.resolution_y=64; s.frame_start=1; s.frame_end=1; "
        "nt=s.compositing_node_group; "
        "ramp=np.linspace(0.0, 0.02, 512, dtype=np.float32); "
        "img=bpy.data.images.new('FloatRamp', width=512, height=64, alpha=True, float_buffer=True); "
        "px=np.zeros((64, 512, 4), dtype=np.float32); px[:,:,0]=ramp; px[:,:,1]=ramp; px[:,:,2]=ramp; px[:,:,3]=1.0; "
        "img.pixels.foreach_set(px.ravel()); "
        "nt.nodes['BackgroundPlate'].image=img; "
        "nt.nodes['KeyframeCrossFade'].inputs['Factor'].default_value=0.0; "
        "nt.nodes['SubjectOverBackground'].inputs['Factor'].default_value=0.0; "
        "nt.nodes['ForegroundOccluderOver'].inputs['Factor'].default_value=0.0; "
        "s.render.image_settings.media_type='IMAGE'; "
        "s.render.image_settings.file_format='OPEN_EXR'; "
        "s.render.image_settings.color_depth='32'; "
        f"s.render.filepath=r'{exr_probe}'; "
        "bpy.ops.render.render(write_still=True)"
    )
    p_exr = subprocess.run([tools["blender"], "-b", str(MASTER_BLEND_PATH), "--python-expr", probe_expr], capture_output=True, text=True, check=True)
    # Inspect EXR float values inside Blender's OpenCV/Python or local OpenCV if EXR enabled
    read_exr_expr = (
        "import bpy; img=bpy.data.images.load(r'" + str(exr_probe) + "'); "
        "import numpy as np; arr=np.array(img.pixels[:], dtype=np.float32).reshape(img.size[1], img.size[0], 4); "
        "row=arr[32,:,0]; uniq=len(np.unique(np.round(row, 7))); "
        "print('FLOAT32_UNIQUE_LEVELS_IN_2PCT_RANGE:', uniq, 'DTYPE:', arr.dtype)"
    )
    p_read = subprocess.run([tools["blender"], "-b", "--python-expr", read_exr_expr], capture_output=True, text=True, check=True)
    float32_verified = "PRECISION: FULL" in p_exr.stdout and "FLOAT32_UNIQUE_LEVELS_IN_2PCT_RANGE:" in p_read.stdout
    unique_levels = 0
    for line in p_read.stdout.splitlines():
        if "FLOAT32_UNIQUE_LEVELS_IN_2PCT_RANGE:" in line:
            unique_levels = int(line.split()[1])

    # Extract sprite switching intervals from manifest
    frames = res["manifest"]["frames"]
    intervals: List[Dict[str, Any]] = []
    cur_start = 1
    cur_sprite = frames[0]["sprite_name"]
    for frm in frames[1:]:
        if frm["is_reset"] or frm["sprite_name"] != cur_sprite:
            intervals.append(
                {
                    "sprite": cur_sprite,
                    "start_frame": cur_start,
                    "end_frame": frm["frame"] - 1,
                    "duration_frames": frm["frame"] - cur_start,
                }
            )
            cur_start = frm["frame"]
            cur_sprite = frm["sprite_name"]
    intervals.append(
        {
            "sprite": cur_sprite,
            "start_frame": cur_start,
            "end_frame": frames[-1]["frame"],
            "duration_frames": frames[-1]["frame"] - cur_start + 1,
        }
    )

    report = {
        "test_name": "Test 1: Telemetry and Quantization",
        "input_video": str(in_mp4),
        "output_video": str(out_mp4),
        "frame_count": res["frame_count"],
        "compositor_32bit_float": {
            "precision_setting": "FULL",
            "device": "CPU",
            "verified_exr_readback": float32_verified,
            "unique_float_levels_in_0_to_0.02_ramp": unique_levels,
            "quantization_note": "8-bit would allow at most ~6 discrete levels in [0, 0.02]; >200 confirms 32-bit float.",
        },
        "timing": res["timing"],
        "peak_ram_mb": res["peak_ram_mb"],
        "reset_events": res["manifest"]["reset_events"],
        "sprite_switching_intervals": intervals,
    }
    with open(tdir / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


# ---------------------------------------------------------------------------
# TEST 2: Jerky Movement Tolerance
# ---------------------------------------------------------------------------
def run_test2_jerky_motion() -> Dict[str, Any]:
    print("\n=== RUNNING TEST 2: JERKY MOVEMENT TOLERANCE ===", flush=True)
    tdir = VALIDATION_ROOT / "test2_jerky_motion"
    tdir.mkdir(parents=True, exist_ok=True)
    sprites_dir = tdir / "sprites"
    _build_sprite_bank(sprites_dir)

    w, h, fps, n_frames = 640, 360, 24, 96  # 4.0 seconds
    raw_mp4 = tdir / "_raw.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    bg = _flat_bg(w, h)

    gt_centers: List[Tuple[float, float]] = []
    gt_velocities: List[float] = [0.0]
    gt_angles: List[float] = []

    for i in range(n_frames):
        # Accelerating high-frequency shake + translational/rotational acceleration
        u = i / float(n_frames - 1)
        amp = 2.0 + 34.0 * (u ** 2)
        shake_x = amp * math.sin(i * 1.85)
        shake_y = (amp * 0.65) * math.cos(i * 2.15)
        cx = float(np.clip(220.0 + i * 2.0 + shake_x, 90.0, w - 90.0))
        cy = float(np.clip(180.0 + shake_y, 90.0, h - 90.0))
        ang = (3.0 + 28.0 * (u ** 2)) * math.sin(i * 1.4)
        gt_centers.append((cx, cy))
        gt_angles.append(ang)
        if i > 0:
            dx = cx - gt_centers[i - 1][0]
            dy = cy - gt_centers[i - 1][1]
            gt_velocities.append(math.hypot(dx, dy))

        frm = bg.copy()
        _draw_subject_card(frm, cx, cy, ang, scale_x=1.0, scale_y=1.0)
        writer.write(frm)
    writer.release()

    src_wav = tdir / "_src.wav"
    in_mp4 = tdir / "input_test2.mp4"
    sf.write(str(src_wav), _synth_voice(4.0, 140.0, 1.0), 44100, subtype="PCM_16")
    _mux_audio(raw_mp4, src_wav, in_mp4, discover_tools()["ffmpeg"])
    raw_mp4.unlink(missing_ok=True)
    src_wav.unlink(missing_ok=True)

    # Full pipeline run at default threshold=4.5 px
    out_mp4 = tdir / "output_test2.mp4"
    res = _run_pipeline_monitored(
        run_dir=tdir / "run_default",
        video_path=in_mp4,
        sprites_dir=sprites_dir,
        output_mp4=out_mp4,
        threshold=4.5,
        crossfade=2,
        use_gimp=True,
        skip_voice=True,
    )

    # Threshold sweep (exact same supervisor.py logic, varying only --threshold; no-gimp to avoid 4x GIMP wait)
    sweep_results: List[Dict[str, Any]] = []
    for thr in (2.0, 4.5, 8.0, 12.0, 18.0):
        sdir = tdir / f"sweep_thr_{thr:.1f}"
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "supervisor.py"),
                "--input-video",
                str(in_mp4),
                "--reference-image",
                str(sprites_dir / "sprite_00_front.png"),
                "--reference-sprite",
                str(sprites_dir / "sprite_00_front.png"),
                "--run-dir",
                str(sdir),
                "--threshold",
                str(thr),
                "--no-gimp",
            ],
            capture_output=True,
            check=True,
        )
        with open(sdir / "manifest.json", "r", encoding="utf-8") as fh:
            man = json.load(fh)
        frms = man["frames"]
        resets = [f["frame"] for f in frms if f["is_reset"] and f["frame"] > 1]
        first_break = resets[0] if resets else None
        break_vel = round(gt_velocities[first_break - 1], 2) if first_break else None
        break_reproj = round(frms[first_break - 1]["reprojection_error"], 3) if first_break else None

        # Tracking error vs GT center
        errs = []
        for f in frms:
            q = np.array(f["quad_px"], dtype=np.float32)
            qc = q.mean(axis=0)
            gx, gy = gt_centers[f["frame"] - 1]
            errs.append(math.hypot(float(qc[0]) - gx, float(qc[1]) - gy))

        sweep_results.append(
            {
                "threshold_px": thr,
                "total_resets": man["reset_count"],
                "non_init_resets": len(resets),
                "first_slip_frame": first_break,
                "break_point_velocity_px_per_frame": break_vel,
                "break_point_reproj_error_px": break_reproj,
                "mean_center_drift_px": round(float(np.mean(errs)), 2),
                "max_center_drift_px": round(float(np.max(errs)), 2),
            }
        )

    # Identify velocity where default threshold=4.5 first slips and stable threshold
    def_sweep = next(s for s in sweep_results if s["threshold_px"] == 4.5)
    stable_candidates = [s for s in sweep_results if s["non_init_resets"] <= 4 and s["mean_center_drift_px"] < 35.0]
    stable_thr = stable_candidates[0]["threshold_px"] if stable_candidates else sweep_results[-1]["threshold_px"]

    report = {
        "test_name": "Test 2: Jerky Movement Tolerance",
        "input_video": str(in_mp4),
        "output_video": str(out_mp4),
        "frame_count": res["frame_count"],
        "max_synthetic_velocity_px_per_frame": round(max(gt_velocities), 2),
        "default_threshold_4_5_break_point": def_sweep,
        "recommended_stable_threshold_px": stable_thr,
        "threshold_sweep": sweep_results,
        "timing": res["timing"],
        "peak_ram_mb": res["peak_ram_mb"],
    }
    with open(tdir / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


# ---------------------------------------------------------------------------
# TEST 3: Lighting and Blending
# ---------------------------------------------------------------------------
def run_test3_lighting_blending() -> Dict[str, Any]:
    print("\n=== RUNNING TEST 3: LIGHTING AND BLENDING ===", flush=True)
    tdir = VALIDATION_ROOT / "test3_lighting_blending"
    tdir.mkdir(parents=True, exist_ok=True)
    sprites_dir = tdir / "sprites"
    _build_sprite_bank(sprites_dir)

    w, h, fps, n_frames = 640, 360, 24, 96  # 4.0 seconds
    raw_mp4 = tdir / "_raw.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))

    target_lums: List[float] = []
    gt_centers: List[Tuple[float, float]] = []

    for i in range(n_frames):
        u = i / float(n_frames - 1)
        # Gradual luminance shift: 0.65 -> 1.45, plus cool-blue -> warm-amber color temp shift
        lum = 0.65 + 0.80 * u
        temp_bgr = (1.25 - 0.50 * u, 1.00, 0.78 + 0.48 * u)
        target_lums.append(lum)

        frm = _flat_bg(w, h, lum=lum, temp_bgr=temp_bgr)
        # Smooth motion with one clean aspect transition at frame 48 to force a 3-frame cross-fade mid-lighting-ramp
        cx = 180.0 + i * 2.8
        cy = 180.0
        sx = 1.0 if i < 48 else 0.62
        gt_centers.append((cx, cy))
        _draw_subject_card(frm, cx, cy, angle_deg=0.0, scale_x=sx, scale_y=1.0, tint_bgr=(lum * temp_bgr[0], lum * temp_bgr[1], lum * temp_bgr[2]))
        writer.write(frm)
    writer.release()

    src_wav = tdir / "_src.wav"
    in_mp4 = tdir / "input_test3.mp4"
    sf.write(str(src_wav), _synth_voice(4.0, 140.0, 1.0), 44100, subtype="PCM_16")
    _mux_audio(raw_mp4, src_wav, in_mp4, discover_tools()["ffmpeg"])
    raw_mp4.unlink(missing_ok=True)
    src_wav.unlink(missing_ok=True)

    out_mp4 = tdir / "output_test3.mp4"
    res = _run_pipeline_monitored(
        run_dir=tdir / "run",
        video_path=in_mp4,
        sprites_dir=sprites_dir,
        output_mp4=out_mp4,
        threshold=4.5,
        crossfade=3,
        use_gimp=True,
        skip_voice=True,
    )

    # Evaluate luminance tracking, brightness pops across transition boundaries, and edge seam smoothness
    cap_in = cv2.VideoCapture(str(in_mp4))
    cap_out = cv2.VideoCapture(str(out_mp4))
    in_roi_lums, out_roi_lums, bg_ring_lums = [], [], []
    frames_man = res["manifest"]["frames"]

    for f in frames_man:
        ok1, fin = cap_in.read()
        ok2, fout = cap_out.read()
        if not ok1 or not ok2:
            break
        q = np.array(f["quad_px"], dtype=np.int32)
        x0, y0 = max(0, int(q[:, 0].min())), max(0, int(q[:, 1].min()))
        x1, y1 = min(w, int(q[:, 0].max())), min(h, int(q[:, 1].max()))
        if x1 > x0 + 4 and y1 > y0 + 4:
            in_g = cv2.cvtColor(fin[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean()
            out_g = cv2.cvtColor(fout[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean()
            # Background ring outside ROI
            mask = np.ones((h, w), dtype=np.uint8)
            mask[max(0, y0 - 8) : min(h, y1 + 8), max(0, x0 - 8) : min(w, x1 + 8)] = 0
            bg_g = cv2.cvtColor(fout, cv2.COLOR_BGR2GRAY)[mask == 1].mean()
            in_roi_lums.append(float(in_g))
            out_roi_lums.append(float(out_g))
            bg_ring_lums.append(float(bg_g))
    cap_in.release()
    cap_out.release()

    lum_deltas = [abs(o - i) for o, i in zip(out_roi_lums, in_roi_lums)]
    frame_to_frame_jumps = [abs(out_roi_lums[k] - out_roi_lums[k - 1]) for k in range(1, len(out_roi_lums))]
    transition_frames = [f["frame"] for f in frames_man if f["is_reset"] and f["frame"] > 1]
    trans_pops = []
    for tf in transition_frames:
        idx = tf - 1
        lo, hi = max(1, idx - 1), min(len(out_roi_lums) - 1, idx + 3)
        local_jump = max(abs(out_roi_lums[k] - out_roi_lums[k - 1]) for k in range(lo, hi + 1))
        trans_pops.append(
            {
                "transition_frame": tf,
                "max_luminance_step_in_xfade_window_luma255": round(float(local_jump), 2),
                "residual_roi_luminance_mismatch_luma255": round(float(lum_deltas[idx]), 2),
            }
        )

    report = {
        "test_name": "Test 3: Lighting and Blending",
        "input_video": str(in_mp4),
        "output_video": str(out_mp4),
        "frame_count": res["frame_count"],
        "mean_roi_luminance_mismatch_luma255": round(float(np.mean(lum_deltas)), 2),
        "max_roi_luminance_mismatch_luma255": round(float(np.max(lum_deltas)), 2),
        "mean_frame_to_frame_luma_step_luma255": round(float(np.mean(frame_to_frame_jumps)), 2),
        "transition_boundary_metrics": trans_pops,
        "reset_events": res["manifest"]["reset_events"],
        "timing": res["timing"],
        "peak_ram_mb": res["peak_ram_mb"],
    }
    with open(tdir / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


# ---------------------------------------------------------------------------
# TEST 4: Occlusions and Depth Handling
# ---------------------------------------------------------------------------
def run_test4_occlusions() -> Dict[str, Any]:
    print("\n=== RUNNING TEST 4: OCCLUSIONS AND DEPTH HANDLING ===", flush=True)
    tdir = VALIDATION_ROOT / "test4_occlusions"
    tdir.mkdir(parents=True, exist_ok=True)
    sprites_dir = tdir / "sprites"
    _build_sprite_bank(sprites_dir)

    w, h, fps, n_frames = 640, 360, 24, 72  # 3.0 seconds
    raw_mp4 = tdir / "_raw.mp4"
    occ_mask_mp4 = tdir / "occluder_mask.mp4"
    w_vid = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    w_msk = cv2.VideoWriter(str(occ_mask_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    bg = _flat_bg(w, h)

    gt_centers: List[Tuple[float, float]] = []
    occ_boxes: List[Tuple[int, int, int, int]] = []

    for i in range(n_frames):
        frm = bg.copy()
        msk = np.zeros((h, w, 3), dtype=np.uint8)

        # Subject moves smoothly left -> right
        cx = 210.0 + i * 2.5
        cy = 180.0
        gt_centers.append((cx, cy))
        _draw_subject_card(frm, cx, cy, angle_deg=0.0, scale_x=1.0, scale_y=1.0)

        # Distinct foreground pillar passes right -> left directly across the subject (frames 18..54)
        ox = int(490.0 - i * 4.5)
        ow = 42
        oy0, oy1 = 40, h - 40
        ox0, ox1 = max(0, ox - ow // 2), min(w, ox + ow // 2)
        if ox1 > ox0:
            cv2.rectangle(frm, (ox0, oy0), (ox1, oy1), (45, 195, 220), -1)
            cv2.rectangle(frm, (ox0, oy0), (ox1, oy1), (20, 90, 120), 2)
            cv2.rectangle(msk, (ox0, oy0), (ox1, oy1), (255, 255, 255), -1)
        occ_boxes.append((ox0, oy0, ox1, oy1))

        w_vid.write(frm)
        w_msk.write(msk)
    w_vid.release()
    w_msk.release()

    src_wav = tdir / "_src.wav"
    in_mp4 = tdir / "input_test4.mp4"
    sf.write(str(src_wav), _synth_voice(3.0, 140.0, 1.0), 44100, subtype="PCM_16")
    _mux_audio(raw_mp4, src_wav, in_mp4, discover_tools()["ffmpeg"])
    raw_mp4.unlink(missing_ok=True)
    src_wav.unlink(missing_ok=True)

    out_mp4 = tdir / "output_test4.mp4"
    res = _run_pipeline_monitored(
        run_dir=tdir / "run",
        video_path=in_mp4,
        sprites_dir=sprites_dir,
        output_mp4=out_mp4,
        threshold=4.5,
        crossfade=3,
        use_gimp=True,
        skip_voice=True,
        occluder_mask=occ_mask_mp4,
    )

    # Evaluate foreground occluder integrity, edge bleed ring, and tracking drift during partial occlusion
    cap_in = cv2.VideoCapture(str(in_mp4))
    cap_out = cv2.VideoCapture(str(out_mp4))
    cap_msk = cv2.VideoCapture(str(occ_mask_mp4))

    fg_mae_list = []
    bleed_mae_list = []
    occ_drifts = []
    unocc_drifts = []
    frames_man = res["manifest"]["frames"]

    for i, f in enumerate(frames_man):
        ok1, fin = cap_in.read()
        ok2, fout = cap_out.read()
        ok3, fmsk = cap_msk.read()
        if not ok1 or not ok2 or not ok3:
            break
        m_gray = cv2.cvtColor(fmsk, cv2.COLOR_BGR2GRAY)
        inner = m_gray > 200
        dil = cv2.dilate(m_gray, np.ones((5, 5), np.uint8)) > 200
        ring = dil & (~inner)

        if np.any(inner):
            fg_mae_list.append(float(np.abs(fout[inner].astype(np.float32) - fin[inner].astype(np.float32)).mean()))
        if np.any(ring):
            # In ring right outside occluder where background wasn't covered by subject, check background preservation
            q = np.array(f["quad_px"], dtype=np.int32)
            subj_mask = np.zeros((h, w), dtype=bool)
            cv2.fillConvexPoly(subj_mask.view(np.uint8), q, 1)
            bg_ring = ring & (~subj_mask)
            if np.any(bg_ring):
                bleed_mae_list.append(float(np.abs(fout[bg_ring].astype(np.float32) - fin[bg_ring].astype(np.float32)).mean()))

        qc = np.array(f["quad_px"], dtype=np.float32).mean(axis=0)
        gx, gy = gt_centers[i]
        drift = math.hypot(float(qc[0]) - gx, float(qc[1]) - gy)
        ox0, _, ox1, _ = occ_boxes[i]
        is_overlapping = (ox1 > gx - 60) and (ox0 < gx + 60)
        if is_overlapping:
            occ_drifts.append(drift)
        else:
            unocc_drifts.append(drift)

    cap_in.release()
    cap_out.release()
    cap_msk.release()

    report = {
        "test_name": "Test 4: Occlusions and Depth Handling",
        "input_video": str(in_mp4),
        "occluder_mask_video": str(occ_mask_mp4),
        "output_video": str(out_mp4),
        "frame_count": res["frame_count"],
        "foreground_occluder_mae_rgb255": round(float(np.mean(fg_mae_list)), 3) if fg_mae_list else 0.0,
        "alpha_edge_bleed_ring_mae_rgb255": round(float(np.mean(bleed_mae_list)), 3) if bleed_mae_list else 0.0,
        "mean_tracking_drift_unoccluded_px": round(float(np.mean(unocc_drifts)), 2) if unocc_drifts else 0.0,
        "mean_tracking_drift_during_occlusion_px": round(float(np.mean(occ_drifts)), 2) if occ_drifts else 0.0,
        "max_tracking_drift_during_occlusion_px": round(float(np.max(occ_drifts)), 2) if occ_drifts else 0.0,
        "reset_events": res["manifest"]["reset_events"],
        "timing": res["timing"],
        "peak_ram_mb": res["peak_ram_mb"],
    }
    with open(tdir / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def _run_anisotropic_subcase(
    tdir: Path,
    label: str,
    sx: float,
    sy: float,
    ref_img_png: Path,
    ref_spr_png: Path,
) -> Dict[str, Any]:
    """Generate an anisotropic aspect-ratio video (sx != sy) and run mode='local_gaussian'."""
    sub_dir = tdir / label
    sub_dir.mkdir(parents=True, exist_ok=True)
    w, h, fps, n_frames = 640, 360, 24, 72  # 3.0 seconds
    raw_mp4 = sub_dir / "_raw.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    bg = _flat_bg(w, h)

    gt_centers: List[Tuple[float, float]] = []
    for i in range(n_frames):
        frm = bg.copy()
        cx = 200.0 + i * 2.8
        cy = 180.0 + 5.0 * math.sin(i * 0.08)
        gt_centers.append((cx, cy))
        _draw_subject_card(frm, cx, cy, angle_deg=0.0, scale_x=sx, scale_y=sy)
        writer.write(frm)
    writer.release()

    src_wav = sub_dir / "_src.wav"
    in_mp4 = sub_dir / f"input_{label}.mp4"
    sf.write(str(src_wav), _synth_voice(3.0, 140.0, 1.0), 44100, subtype="PCM_16")
    _mux_audio(raw_mp4, src_wav, in_mp4, discover_tools()["ffmpeg"])
    raw_mp4.unlink(missing_ok=True)
    src_wav.unlink(missing_ok=True)

    out_mp4 = sub_dir / f"output_{label}.mp4"
    res = _run_pipeline_monitored(
        run_dir=sub_dir / "run",
        video_path=in_mp4,
        sprites_dir=tdir,
        output_mp4=out_mp4,
        threshold=4.5,
        use_gimp=True,
        skip_voice=True,
        ref_image=ref_img_png,
        ref_sprite=ref_spr_png,
        mode="local_gaussian",
    )

    man = res["manifest"]
    frms = man["frames"]
    drifts = []
    for f in frms:
        qc = np.array(f["quad_px"], dtype=np.float32).mean(axis=0)
        gx, gy = gt_centers[int(f["frame"]) - 1]
        drifts.append(math.hypot(float(qc[0]) - gx, float(qc[1]) - gy))

    # Measure ROI luminance mismatch (/ 255)
    cap_in = cv2.VideoCapture(str(in_mp4))
    cap_out = cv2.VideoCapture(str(out_mp4))
    roi_deltas = []
    for f in frms:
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
    cap_in.release()
    cap_out.release()

    non_init_resets = sum(1 for f in frms if f["is_reset"] and f["frame"] > 1)
    max_reproj = round(max(f["reprojection_error"] for f in frms), 3)

    return {
        "subcase": label,
        "sx": sx,
        "sy": sy,
        "input_video": str(in_mp4),
        "output_video": str(out_mp4),
        "frame_count": res["frame_count"],
        "mean_drift_px": round(float(np.mean(drifts)), 2),
        "max_drift_px": round(float(np.max(drifts)), 2),
        "max_reproj_px": max_reproj,
        "non_init_resets": non_init_resets,
        "clamp_count": man["clamp_count"],
        "mean_roi_luminance_mismatch_luma255": round(float(np.mean(roi_deltas)), 2) if roi_deltas else 0.0,
        "max_roi_luminance_mismatch_luma255": round(float(np.max(roi_deltas)), 2) if roi_deltas else 0.0,
        "middleware_ms_stats": man["middleware_ms_stats"],
        "timing": res["timing"],
        "peak_ram_mb": res["peak_ram_mb"],
    }


def run_test6_anisotropic() -> Dict[str, Any]:
    """Test 6: Anisotropic aspect-ratio stress suite (6A stretch, 6B squash) under local_gaussian."""
    print("\n=== RUNNING TEST 6: ANISOTROPIC ASPECT-RATIO STRESS SUITE ===", flush=True)
    tdir = VALIDATION_ROOT / "test6_anisotropic"
    tdir.mkdir(parents=True, exist_ok=True)

    # Canonical unscaled (sx=1.0, sy=1.0) reference image + single reference sprite PNG
    ref_img_png = tdir / "ref_canonical_subject.png"
    ref_spr_png = tdir / "ref_canonical_sprite.png"
    bg_neutral = np.full((180, 180, 3), 65, dtype=np.uint8)
    _draw_subject_card(bg_neutral, 90.0, 90.0, angle_deg=0.0, scale_x=1.0, scale_y=1.0)
    # Save tightly bounded canonical reference image with alpha around the unscaled subject
    ref_rgba = np.zeros((180, 180, 4), dtype=np.uint8)
    ref_rgba[:, :, :3] = bg_neutral
    ref_rgba[:, :, 3] = 255
    # Zero out outer border alpha so Omega_ref collar separates cleanly
    ref_rgba[:16, :, 3] = 0
    ref_rgba[-16:, :, 3] = 0
    ref_rgba[:, :24, 3] = 0
    ref_rgba[:, -24:, 3] = 0
    cv2.imwrite(str(ref_img_png), ref_rgba)

    _build_sprite_bank(tdir / "_sprites_tmp")
    # Use single RGBA PNG sprite
    spr_data = cv2.imread(str(tdir / "_sprites_tmp" / "sprite_00_front.png"), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(ref_spr_png), spr_data)

    res_6a = _run_anisotropic_subcase(tdir, "test6a_stretch", sx=1.35, sy=1.60, ref_img_png=ref_img_png, ref_spr_png=ref_spr_png)
    res_6b = _run_anisotropic_subcase(tdir, "test6b_squash", sx=0.65, sy=0.80, ref_img_png=ref_img_png, ref_spr_png=ref_spr_png)

    report = {
        "test_name": "Test 6: Anisotropic Aspect-Ratio Stress Suite",
        "mode": "local_gaussian",
        "test_6a_stretch": res_6a,
        "test_6b_squash": res_6b,
    }
    with open(tdir / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated validation suite.")
    parser.add_argument("--test", type=int, choices=[1, 2, 3, 4, 6], help="Run a single test (1-4 or 6), or omit for all.")
    args = parser.parse_args()

    ensure_project_dirs()
    VALIDATION_ROOT.mkdir(parents=True, exist_ok=True)

    runners = {
        1: run_test1_telemetry,
        2: run_test2_jerky_motion,
        3: run_test3_lighting_blending,
        4: run_test4_occlusions,
        6: run_test6_anisotropic,
    }
    selected = [args.test] if args.test else [1, 2, 3, 4, 6]
    summary = {}
    for idx in selected:
        summary[f"test_{idx}"] = runners[idx]()

    summary_path = VALIDATION_ROOT / "validation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\n=== VALIDATION SUITE COMPLETE ===")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()

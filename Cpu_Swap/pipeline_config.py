"""Deterministic tool discovery and shared paths/utilities for CPU Swap Pipeline."""

from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"
RUNS_DIR = PROJECT_ROOT / "runs"
MASTER_BLEND_PATH = TEMPLATES_DIR / "master_composite.blend"
GIMP_PROFILE_DIR = PROJECT_ROOT / ".gimp3_profile"


def ensure_project_dirs() -> None:
    """Create standard workspace directories if missing."""
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    GIMP_PROFILE_DIR.mkdir(parents=True, exist_ok=True)


def find_blender() -> str:
    """Locate Blender 5.x executable without relying solely on shell PATH."""
    env_override = os.environ.get("CPU_SWAP_BLENDER")
    if env_override and Path(env_override).is_file():
        return env_override

    which_hit = shutil.which("blender")
    if which_hit:
        return which_hit

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        *sorted(glob.glob(os.path.join(local_app, "Programs", "Blender Foundation", "blender-*", "blender.exe")), reverse=True),
        *sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe"), reverse=True),
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("Blender executable not found. Set CPU_SWAP_BLENDER or install Blender.")


def find_gimp() -> str:
    """Locate GIMP 3 console executable for headless Python-Fu batch execution."""
    env_override = os.environ.get("CPU_SWAP_GIMP")
    if env_override and Path(env_override).is_file():
        return env_override

    for name in ("gimp-console-3.2", "gimp-console-3", "gimp-console"):
        which_hit = shutil.which(name)
        if which_hit:
            return which_hit

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        os.path.join(local_app, "Programs", "GIMP 3", "bin", "gimp-console-3.2.exe"),
        os.path.join(local_app, "Programs", "GIMP 3", "bin", "gimp-console-3.exe"),
        r"C:\Program Files\GIMP 3\bin\gimp-console-3.2.exe",
        r"C:\Program Files\GIMP 3\bin\gimp-console-3.exe",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("GIMP 3 console executable not found. Set CPU_SWAP_GIMP or install GIMP 3.")


def find_ffmpeg() -> str:
    """Locate FFmpeg executable."""
    env_override = os.environ.get("CPU_SWAP_FFMPEG")
    if env_override and Path(env_override).is_file():
        return env_override

    which_hit = shutil.which("ffmpeg")
    if which_hit:
        return which_hit

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        *sorted(glob.glob(os.path.join(local_app, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin", "ffmpeg.exe")), reverse=True),
        *sorted(glob.glob(os.path.join(local_app, "Microsoft", "WinGet", "Links", "ffmpeg.exe")), reverse=True),
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("FFmpeg executable not found. Set CPU_SWAP_FFMPEG or install FFmpeg.")


def find_ffprobe() -> str:
    """Locate FFprobe executable alongside FFmpeg or on PATH."""
    which_hit = shutil.which("ffprobe")
    if which_hit:
        return which_hit
    ffmpeg_path = Path(find_ffmpeg())
    sibling = ffmpeg_path.with_name("ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe")
    if sibling.is_file():
        return str(sibling)
    raise FileNotFoundError("FFprobe executable not found.")


def gimp_env() -> Dict[str, str]:
    """Build an isolated environment dict so GIMP 3 runs cleanly without user-dir issues."""
    ensure_project_dirs()
    env = os.environ.copy()
    xdg_cfg = PROJECT_ROOT / ".gimp3_profile" / "xdg_cfg"
    xdg_data = PROJECT_ROOT / ".gimp3_profile" / "xdg_data"
    xdg_cfg.mkdir(parents=True, exist_ok=True)
    xdg_data.mkdir(parents=True, exist_ok=True)
    env["GIMP3_DIRECTORY"] = str(GIMP_PROFILE_DIR)
    env["XDG_CONFIG_HOME"] = str(xdg_cfg)
    env["XDG_DATA_HOME"] = str(xdg_data)
    return env


def discover_tools() -> Dict[str, str]:
    """Return resolved paths for all required external binaries."""
    return {
        "blender": find_blender(),
        "gimp": find_gimp(),
        "ffmpeg": find_ffmpeg(),
        "ffprobe": find_ffprobe(),
    }

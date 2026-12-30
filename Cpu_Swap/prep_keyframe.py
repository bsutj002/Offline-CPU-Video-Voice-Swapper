"""Headless GIMP 3.2+ Python-Fu batch script for deterministic keyframe prep.

Can be invoked in two ways:
1. From Python (supervisor or CLI):
       python prep_keyframe.py --input raw.png --output prepped.png --width 512 --height 512 --brightness 0.05 --contrast 0.1
2. Inside GIMP 3 Python-Fu batch mode:
       gimp-console-3.2 -i --no-data --no-fonts --batch-interpreter=python-fu-eval -b "exec(open('prep_keyframe.py').read())" --quit
   (Reads parameters from CPU_SWAP_GIMP_JOB_JSON env var when run inside GIMP.)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, Optional


def _process_rss_mb(proc: Optional[subprocess.Popen[str]]) -> float:
    """Read Windows WorkingSetSize (RSS) in MB for a running child process without external deps."""
    if proc is None or proc.poll() is not None:
        return 0.0
    if os.name != "nt":
        return 0.0

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = int(proc._handle)  # type: ignore[attr-defined]
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(handle), ctypes.byref(pmc), pmc.cb)
        if ok:
            return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def _execute_gimp_job(job: Dict[str, object], Gimp, Gio) -> None:
    """Execute one GIMP 3 non-destructive prep job using an active Gimp/Gio context."""
    in_path = str(Path(str(job["input_png"])).resolve())
    out_path = str(Path(str(job["output_png"])).resolve())
    target_w = int(job.get("target_width", 0))
    target_h = int(job.get("target_height", 0))
    brightness = float(job.get("brightness", 0.0))  # GIMP range [-0.5, 0.5]
    contrast = float(job.get("contrast", 0.0))      # GIMP range [-0.5, 0.5]
    cyan_red = float(job.get("cyan_red", 0.0))      # [-100, 100]
    magenta_green = float(job.get("magenta_green", 0.0))
    yellow_blue = float(job.get("yellow_blue", 0.0))
    persp_quad = job.get("perspective_quad")        # Optional 8 floats [x0,y0,x1,y1,x2,y2,x3,y3] in sprite coords

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    image = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path(in_path))
    if image is None:
        raise RuntimeError(f"GIMP failed to load image: {in_path}")

    try:
        layers = image.get_layers()
        if not layers:
            raise RuntimeError(f"No layers found in image: {in_path}")
        layer = layers[0]
        if not layer.has_alpha():
            layer.add_alpha()

        # Optional deterministic template scale alignment
        if target_w > 0 and target_h > 0:
            if image.get_width() != target_w or image.get_height() != target_h:
                image.scale(target_w, target_h)
                layer = image.get_layers()[0]

        # Optional perspective alignment in template coordinate space
        if persp_quad and len(persp_quad) == 8:
            x0, y0, x1, y1, x2, y2, x3, y3 = [float(v) for v in persp_quad]
            layer.transform_perspective(x0, y0, x1, y1, x2, y2, x3, y3)
            image.resize_to_layers()
            if target_w > 0 and target_h > 0:
                image.scale(target_w, target_h)
            layer = image.get_layers()[0]

        # Non-destructive GEGL filter stack when supported, merged cleanly for PNG export
        b_clamped = max(-0.5, min(0.5, brightness))
        c_clamped = max(-0.5, min(0.5, contrast))
        if abs(b_clamped) > 1e-4 or abs(c_clamped) > 1e-4:
            bc_filter = Gimp.DrawableFilter.new(layer, "gegl:brightness-contrast", "MatchBrightnessContrast")
            cfg = bc_filter.get_config()
            cfg.set_property("brightness", b_clamped)
            cfg.set_property("contrast", c_clamped)
            layer.append_filter(bc_filter)

        cr = max(-100.0, min(100.0, cyan_red))
        mg = max(-100.0, min(100.0, magenta_green))
        yb = max(-100.0, min(100.0, yellow_blue))
        if abs(cr) > 0.25 or abs(mg) > 0.25 or abs(yb) > 0.25:
            layer.color_balance(Gimp.TransferMode.MIDTONES, True, cr, mg, yb)

        layer.merge_filters()

        ok = Gimp.file_save(Gimp.RunMode.NONINTERACTIVE, image, Gio.File.new_for_path(out_path), None)
        if not ok:
            raise RuntimeError(f"GIMP file_save returned False for {out_path}")
        print(f"[prep_keyframe] Exported {out_path}")
    finally:
        image.delete()


def _run_inside_gimp() -> None:
    """Execute single-shot GIMP 3 Python-Fu adjustment & export inside GIMP process."""
    import gi

    gi.require_version("Gimp", "3.0")
    gi.require_version("Gegl", "0.4")
    from gi.repository import Gimp, Gio  # type: ignore

    job_path = os.environ.get("CPU_SWAP_GIMP_JOB_JSON")
    if not job_path:
        raise RuntimeError("CPU_SWAP_GIMP_JOB_JSON environment variable is required inside GIMP.")

    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)
    _execute_gimp_job(job, Gimp, Gio)


def _run_worker_inside_gimp() -> None:
    """Persistent warm GIMP 3 worker loop eliminating cold-start latency across prep jobs."""
    import gi

    gi.require_version("Gimp", "3.0")
    gi.require_version("Gegl", "0.4")
    from gi.repository import Gimp, Gio  # type: ignore

    wdir = Path(os.environ["CPU_SWAP_GIMP_WORKER_DIR"])
    req_path = wdir / "req.json"
    ack_path = wdir / "ack.json"
    ack_tmp = wdir / "ack.tmp"
    stop_path = wdir / "stop.flag"
    ready_path = wdir / "ready.flag"
    ready_path.write_text("1", encoding="utf-8")

    while not stop_path.exists():
        if req_path.exists():
            try:
                job = json.loads(req_path.read_text(encoding="utf-8"))
                req_path.unlink(missing_ok=True)
                t0 = time.perf_counter()
                _execute_gimp_job(job, Gimp, Gio)
                payload = {"ok": True, "inner_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            except Exception as exc:
                req_path.unlink(missing_ok=True)
                payload = {"ok": False, "error": str(exc)}
            ack_tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(ack_tmp, ack_path)
        time.sleep(0.005)


class PersistentGimpWorker:
    """Keeps a warm headless GIMP 3.2 process alive with optional policy-gated recycling."""

    def __init__(
        self,
        gimp_exe: Optional[str] = None,
        boot_timeout_s: float = 60.0,
        max_jobs: int = 0,
        max_rss_mb: float = 0.0,
        recycle_on_failure: bool = True,
    ) -> None:
        self.gimp_exe = gimp_exe
        self.boot_timeout_s = float(boot_timeout_s)
        self.max_jobs = int(max_jobs)
        self.max_rss_mb = float(max_rss_mb)
        self.recycle_on_failure = bool(recycle_on_failure)
        self._wdir: Optional[Path] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self.boot_ms: float = 0.0
        self.total_boot_ms: float = 0.0
        self.jobs_since_boot: int = 0
        self.total_jobs: int = 0
        self.recycle_count: int = 0
        self.active_profile_key: Optional[str] = None
        self.last_rss_mb: float = 0.0
        self.recycle_events: list[str] = []

    def start(self) -> float:
        """Boot the persistent headless GIMP worker and return cold boot time in ms."""
        if self._proc is not None and self._proc.poll() is None:
            return 0.0
        from pipeline_config import find_gimp, gimp_env

        gimp_bin = self.gimp_exe or find_gimp()
        self._wdir = Path(tempfile.mkdtemp(prefix="cpu_swap_gimp_worker_"))
        ready_path = self._wdir / "ready.flag"
        env = gimp_env()
        env["CPU_SWAP_GIMP_WORKER_DIR"] = str(self._wdir)
        script_path = Path(__file__).resolve().as_posix()
        batch_expr = f"exec(compile(open({script_path!r}, encoding='utf-8').read(), {script_path!r}, 'exec'))"

        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            [
                gimp_bin,
                "-i",
                "--no-data",
                "--no-fonts",
                "--batch-interpreter=python-fu-eval",
                "-b",
                batch_expr,
                "--quit",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = t0 + self.boot_timeout_s
        while not ready_path.exists():
            if self._proc.poll() is not None:
                out = self._proc.stdout.read() if self._proc.stdout else ""
                self.close()
                raise RuntimeError(f"Persistent GIMP worker exited during boot (code={self._proc.returncode}): {out}")
            if time.perf_counter() > deadline:
                self.close()
                raise TimeoutError(f"Persistent GIMP worker boot exceeded {self.boot_timeout_s}s.")
            time.sleep(0.02)
        self.boot_ms = (time.perf_counter() - t0) * 1000.0
        self.total_boot_ms += self.boot_ms
        self.jobs_since_boot = 0
        self.last_rss_mb = _process_rss_mb(self._proc)
        return self.boot_ms

    def recycle(self, reason: str) -> float:
        """Tear down current GIMP process and boot a clean instance."""
        self.recycle_count += 1
        self.recycle_events.append(reason)
        self.close()
        self.active_profile_key = None
        return self.start()

    def run_job(
        self,
        job_payload: Dict[str, object],
        timeout_s: float = 60.0,
        profile_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Dispatch a prep job, applying policy-gated recycling if triggered."""
        recycle_reason: Optional[str] = None
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        else:
            rss_now = _process_rss_mb(self._proc)
            self.last_rss_mb = rss_now
            if self.max_jobs > 0 and self.jobs_since_boot >= self.max_jobs:
                recycle_reason = f"max_jobs({self.jobs_since_boot}>={self.max_jobs})"
            elif self.max_rss_mb > 0.0 and rss_now >= self.max_rss_mb:
                recycle_reason = f"rss_watermark({rss_now:.1f}>={self.max_rss_mb:.1f}MB)"
            elif profile_key is not None and self.active_profile_key is not None and profile_key != self.active_profile_key:
                recycle_reason = f"profile_mismatch({self.active_profile_key}->{profile_key})"

        if recycle_reason is not None:
            self.recycle(recycle_reason)

        if profile_key is not None:
            self.active_profile_key = profile_key

        assert self._wdir is not None and self._proc is not None
        req_tmp = self._wdir / "req.tmp"
        req_path = self._wdir / "req.json"
        ack_path = self._wdir / "ack.json"
        ack_path.unlink(missing_ok=True)

        t0 = time.perf_counter()
        req_tmp.write_text(json.dumps(job_payload), encoding="utf-8")
        os.replace(req_tmp, req_path)

        try:
            deadline = t0 + timeout_s
            while not ack_path.exists():
                if self._proc.poll() is not None:
                    out = self._proc.stdout.read() if self._proc.stdout else ""
                    raise RuntimeError(f"Persistent GIMP worker died mid-job (code={self._proc.returncode}): {out}")
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"Persistent GIMP job timed out after {timeout_s}s.")
                time.sleep(0.005)
            ack = json.loads(ack_path.read_text(encoding="utf-8"))
            ack_path.unlink(missing_ok=True)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if not ack.get("ok"):
                raise RuntimeError(f"Persistent GIMP job failed: {ack.get('error')}")
            self.jobs_since_boot += 1
            self.total_jobs += 1
            self.last_rss_mb = _process_rss_mb(self._proc)
            ack["wall_ms"] = round(wall_ms, 2)
            ack["rss_mb"] = self.last_rss_mb
            ack["recycled_before_job"] = recycle_reason
            return ack
        except Exception as exc:
            if self.recycle_on_failure:
                self.recycle_count += 1
                self.recycle_events.append(f"failure({type(exc).__name__})")
                self.close()
                self.active_profile_key = None
            raise

    def close(self) -> None:
        if self._wdir is not None:
            try:
                (self._wdir / "stop.flag").write_text("1", encoding="utf-8")
            except OSError:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._wdir is not None:
            shutil.rmtree(self._wdir, ignore_errors=True)
            self._wdir = None

    def __enter__(self) -> "PersistentGimpWorker":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def run_gimp_prep(
    input_png: str | Path,
    output_png: str | Path,
    target_width: int = 0,
    target_height: int = 0,
    brightness: float = 0.0,
    contrast: float = 0.0,
    cyan_red: float = 0.0,
    magenta_green: float = 0.0,
    yellow_blue: float = 0.0,
    perspective_quad: Optional[list[float]] = None,
    gimp_exe: Optional[str] = None,
    worker: Optional[PersistentGimpWorker] = None,
    profile_key: Optional[str] = None,
) -> Path:
    """Invoke headless GIMP 3 Python-Fu batch preparation on a sprite PNG."""
    from pipeline_config import find_gimp, gimp_env

    out_path = Path(output_png).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    job_payload: Dict[str, object] = {
        "input_png": str(Path(input_png).resolve()),
        "output_png": str(out_path),
        "target_width": int(target_width),
        "target_height": int(target_height),
        "brightness": float(brightness),
        "contrast": float(contrast),
        "cyan_red": float(cyan_red),
        "magenta_green": float(magenta_green),
        "yellow_blue": float(yellow_blue),
        "perspective_quad": perspective_quad,
    }

    if worker is not None:
        worker.run_job(job_payload, profile_key=profile_key)
        if not out_path.is_file():
            raise RuntimeError(f"Persistent GIMP prep did not produce output file: {out_path}")
        return out_path

    gimp_bin = gimp_exe or find_gimp()

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(job_payload, tmp)
        job_file = Path(tmp.name)

    try:
        env = gimp_env()
        env["CPU_SWAP_GIMP_JOB_JSON"] = str(job_file)
        script_path = Path(__file__).resolve().as_posix()
        batch_expr = f"import os; exec(compile(open({script_path!r}, encoding='utf-8').read(), {script_path!r}, 'exec'))"
        cmd = [
            gimp_bin,
            "-i",
            "--no-data",
            "--no-fonts",
            "--batch-interpreter=python-fu-eval",
            "-b",
            batch_expr,
            "--quit",
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"Headless GIMP 3 prep failed (code={proc.returncode}).\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return out_path
    finally:
        job_file.unlink(missing_ok=True)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Headless GIMP 3 keyframe batch preprocessor.")
    parser.add_argument("--input", required=True, help="Raw input sprite PNG")
    parser.add_argument("--output", required=True, help="Prepared output keyframe PNG")
    parser.add_argument("--width", type=int, default=0, help="Target template width (0=keep)")
    parser.add_argument("--height", type=int, default=0, help="Target template height (0=keep)")
    parser.add_argument("--brightness", type=float, default=0.0, help="Brightness offset [-0.5, 0.5]")
    parser.add_argument("--contrast", type=float, default=0.0, help="Contrast offset [-0.5, 0.5]")
    parser.add_argument("--cyan-red", type=float, default=0.0)
    parser.add_argument("--magenta-green", type=float, default=0.0)
    parser.add_argument("--yellow-blue", type=float, default=0.0)
    args = parser.parse_args()

    out = run_gimp_prep(
        input_png=args.input,
        output_png=args.output,
        target_width=args.width,
        target_height=args.height,
        brightness=args.brightness,
        contrast=args.contrast,
        cyan_red=args.cyan_red,
        magenta_green=args.magenta_green,
        yellow_blue=args.yellow_blue,
    )
    print(f"Prepared keyframe saved to {out}")


if os.environ.get("CPU_SWAP_GIMP_WORKER_DIR"):
    # Running inside persistent warm GIMP 3 python-fu-eval worker
    _run_worker_inside_gimp()
elif os.environ.get("CPU_SWAP_GIMP_JOB_JSON"):
    # Running inside single-shot GIMP 3 python-fu-eval
    _run_inside_gimp()
elif __name__ == "__main__":
    _cli()

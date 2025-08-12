from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt6 import QtCore


def resolve_ffmpeg_path_default() -> str:
    """Resolve ffmpeg executable path with sensible priority.

    Priority:
      1) User setting via QSettings (if executable)
      2) PATH lookup (shutil.which)
      3) Common Windows bundle paths under CWD
      4) Fallback to "ffmpeg"
    """
    # 1) User setting stored via QSettings (if any)
    try:
        settings = QtCore.QSettings("CameraRec", "CameraRec")
        ffmpeg_path = settings.value("ffmpeg_path", None)
        if ffmpeg_path:
            p = Path(str(ffmpeg_path))
            if p.exists() and p.is_file() and os.access(str(p), os.X_OK):  # type: ignore[name-defined]
                return str(p)
    except Exception:
        pass
    # 2) PATH
    path = shutil.which("ffmpeg")
    if path:
        return path
    # 3) Common Windows bundle paths
    if platform.system() == "Windows":
        for c in [Path.cwd() / "ffmpeg" / "bin" / "ffmpeg.exe", Path.cwd() / "ffmpeg.exe"]:
            if c.exists() and c.is_file():
                return str(c)
    # 4) Fallback
    return "ffmpeg"


def select_encoder() -> str:
    if platform.system() == "Windows" and detect_encoder("h264_nvenc"):
        return "h264_nvenc"
    return "libx264"


_ENCODER_DETECT_CACHE: dict[str, bool] = {}


def detect_encoder(name: str) -> bool:
    if name in _ENCODER_DETECT_CACHE:
        return _ENCODER_DETECT_CACHE[name]
    try:
        out = subprocess.check_output(
            [resolve_ffmpeg_path_default(), "-hide_banner", "-encoders"],
            stderr=subprocess.STDOUT,
        )
        ok = name in out.decode("utf-8", "ignore")
    except Exception:
        ok = False
    _ENCODER_DETECT_CACHE[name] = ok
    return ok


def build_ffmpeg_cmd(width: int, height: int, fps: int, output_path: str, encoder: str) -> list[str]:
    ffmpeg = resolve_ffmpeg_path_default()
    base = [
        ffmpeg,
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
    ]
    enc = (
        [
            "-c:v",
            "h264_nvenc",
            "-rc",
            "vbr",
            "-cq",
            "22",
            "-b:v",
            "0",
            "-preset",
            "p4",
            "-g",
            "60",
        ]
        if encoder == "h264_nvenc"
        else ["-c:v", "libx264", "-crf", "20", "-preset", "medium", "-g", "60"]
    )
    tail = ["-pix_fmt", "yuv420p", "-movflags", "+faststart", output_path]
    return base + enc + tail


class RecordingWorker(QtCore.QThread):
    error_occurred = QtCore.pyqtSignal(str)

    def __init__(self, width: int, height: int, fps: int, ffmpeg_cmd: list[str]):
        super().__init__()
        self._width = width
        self._height = height
        self._fps = fps
        self._cmd = ffmpeg_cmd
        self._running = False
        self._proc: Optional[subprocess.Popen] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    def update_latest_frame(self, frame_bgr: np.ndarray) -> None:
        if not self._running:
            return
        with self._lock:
            self._latest_frame = frame_bgr

    def run(self) -> None:
        print("[RecordingWorker.run] called")
        self._running = True
        try:
            print(f"  Launching ffmpeg: {' '.join(self._cmd)}")
            self._proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception as e:
            print(f"  FFmpeg launch failed: {e}")
            self.error_occurred.emit(f"FFmpeg launch failed: {e}")
            return

        try:
            interval = 1.0 / max(1, self._fps)
            next_t = time.perf_counter()
            while self._running:
                now = time.perf_counter()
                if now < next_t:
                    time.sleep(max(0.0, next_t - now))
                    continue
                with self._lock:
                    frame = self._latest_frame
                if frame is None:
                    next_t += interval
                    continue
                out_frame = frame
                if out_frame.shape[1] != self._width or out_frame.shape[0] != self._height:
                    out_frame = cv2.resize(out_frame, (self._width, self._height), interpolation=cv2.INTER_AREA)
                if self._proc.stdin is None:
                    print("  ffmpeg stdin is None; break")
                    break
                try:
                    self._proc.stdin.write(out_frame.tobytes())
                except Exception as e:
                    print(f"  FFmpeg write error: {e}")
                    self.error_occurred.emit(f"FFmpeg write error: {e}")
                    break
                next_t += interval
        finally:
            try:
                if self._proc and self._proc.stdin:
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
            except Exception:
                pass
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
        print("[RecordingWorker.run] finished")

    def stop(self) -> None:
        self._running = False

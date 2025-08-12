from __future__ import annotations

import platform
from typing import Optional, List, Tuple, Union

import cv2
import numpy as np
from PyQt6 import QtCore
import subprocess
from camera_rec.ffmpeg_recorder import resolve_ffmpeg_path_default


def select_cv_backends() -> List[int]:
    """Return preferred backend candidates by platform, in order.

    On Windows, prefer DirectShow first to avoid MSMF index-capture warnings
    on some systems, then try MSMF and finally CAP_ANY.
    """
    if platform.system() == "Windows":
        dshow = getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
        msmf = getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)
        return [dshow, msmf, cv2.CAP_ANY]
    if platform.system() == "Darwin":
        avf = getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)
        return [avf, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def list_dshow_device_names() -> List[str]:
    names: List[str] = []
    if platform.system() != "Windows":
        return names
    try:
        ff = resolve_ffmpeg_path_default()
        out = subprocess.check_output(
            [ff, "-hide_banner", "-f", "dshow", "-list_devices", "true", "-i", "dummy"],
            stderr=subprocess.STDOUT,
        )
        text = out.decode("utf-8", "ignore")
        taking = False
        for line in text.splitlines():
            if "DirectShow video devices" in line:
                taking = True
                continue
            if taking:
                s = line.strip()
                if not s:
                    continue
                # expect lines like: "\"Integrated Camera\""
                if s.startswith("\"") and s.endswith("\""):
                    names.append(s.strip("\""))
    except Exception:
        pass
    return names


def enumerate_devices(max_devices: int = 6, consecutive_fail_limit: int = 2) -> List[Union[int, str]]:
    found: List[Union[int, str]] = []
    # Prefer named DSHOW devices when available
    if platform.system() == "Windows":
        for name in list_dshow_device_names():
            found.append(f"video={name}")
        if found:
            return found
    consecutive_fail = 0
    for i in range(max_devices):
        opened = False
        for backend in select_cv_backends():
            try:
                cap = cv2.VideoCapture(i, backend)
                if cap.isOpened():
                    found.append(i)
                    opened = True
                    break
            finally:
                try:
                    cap.release()
                except Exception:
                    pass
        if opened:
            consecutive_fail = 0
        else:
            consecutive_fail += 1
        if consecutive_fail >= consecutive_fail_limit and found:
            break
    return found if found else [0]


def test_camera_mode(device_index: Union[int, str], width: int, height: int, fps: int) -> bool:
    try:
        cap = None
        if isinstance(device_index, str) and platform.system() == "Windows" and device_index.startswith("video="):
            cap = cv2.VideoCapture(device_index, getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY))
        else:
            for backend in select_cv_backends():
                cap = cv2.VideoCapture(int(device_index), backend)
                if cap.isOpened():
                    break
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
        if cap is None or not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_FPS, float(fps))
        ok, frame = False, None
        for _ in range(8):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            QtCore.QThread.msleep(5)
        cap.release()
        return bool(ok and frame is not None)
    except Exception:
        return False


class CameraWorker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(np.ndarray)
    error_occurred = QtCore.pyqtSignal(str)

    def __init__(self, device_index: int = 0, width: int = 1920, height: int = 1080, fps: int = 30, parent: Optional[QtCore.QObject] = None, device_identifier: Optional[str] = None):
        super().__init__(parent)
        self._device_index = device_index
        self._device_identifier = device_identifier
        self._width = width
        self._height = height
        self._fps = fps
        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None

    def run(self) -> None:
        self._running = True
        candidates = self._build_fallback_modes(self._width, self._height, self._fps)
        opened = False
        # Try named DSHOW device first when specified
        if platform.system() == "Windows" and isinstance(getattr(self, "_device_identifier", None), str):
            spec = str(self._device_identifier)
            if spec.startswith("video="):
                for w, h, f in candidates:
                    cap = cv2.VideoCapture(spec, getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY))
                    if not cap.isOpened():
                        try:
                            cap.release()
                        except Exception:
                            pass
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
                    cap.set(cv2.CAP_PROP_FPS, float(f))
                    got = False
                    frame = None
                    for _ in range(10):
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            got = True
                            break
                        QtCore.QThread.msleep(10)
                    if got and frame is not None:
                        eff_h, eff_w = int(frame.shape[0]), int(frame.shape[1])
                        eff_fps = int(cap.get(cv2.CAP_PROP_FPS) or 0) or int(f)
                        self._cap = cap
                        self._width, self._height, self._fps = eff_w, eff_h, eff_fps
                        opened = True
                        self.frame_ready.emit(frame)
                        
                        
                        break
                    try:
                        cap.release()
                    except Exception:
                        pass
        if not opened:
            for backend in select_cv_backends():
                for w, h, f in candidates:
                    cap = cv2.VideoCapture(self._device_index, backend)
                    if not cap.isOpened():
                        try:
                            cap.release()
                        except Exception:
                            pass
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
                    cap.set(cv2.CAP_PROP_FPS, float(f))
                    got = False
                    frame = None
                    for _ in range(10):
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            got = True
                            break
                        QtCore.QThread.msleep(10)
                    if got and frame is not None:
                        eff_h, eff_w = int(frame.shape[0]), int(frame.shape[1])
                        eff_fps = int(cap.get(cv2.CAP_PROP_FPS) or 0) or int(f)
                        self._cap = cap
                        self._width, self._height, self._fps = eff_w, eff_h, eff_fps
                        opened = True
                        self.frame_ready.emit(frame)
                        break
                    try:
                        cap.release()
                    except Exception:
                        pass
            if opened:
                break

        if not opened:
            self.error_occurred.emit("Camera open/initialize failed")
            return

        consecutive_fail = 0
        while self._running:
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok or frame is None:
                consecutive_fail += 1
                if consecutive_fail >= 15:
                    self.error_occurred.emit("Camera read failed")
                    break
                self.msleep(5)
                continue
            consecutive_fail = 0
            self.frame_ready.emit(frame)
            self.msleep(max(1, int(1000 / max(1, self._fps))))

        if self._cap is not None:
            self._cap.release()

    def stop(self) -> None:
        self._running = False

    @staticmethod
    def _build_fallback_modes(width: int, height: int, fps: int) -> List[Tuple[int, int, int]]:
        common_res = [
            (width, height),
            (1920, 1080), (1280, 720), (1024, 576), (800, 600), (640, 480), (640, 360), (320, 240)
        ]
        common_fps = [fps, 30, 25, 24, 15]
        seen = set()
        modes: List[Tuple[int, int, int]] = []
        for (w, h) in common_res:
            for f in common_fps:
                key = (int(w), int(h), int(f))
                if key in seen:
                    continue
                seen.add(key)
                modes.append(key)
        return modes



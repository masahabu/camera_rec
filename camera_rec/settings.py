"""Settings management for camera recording application."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PyQt6 import QtCore


class AppSettings:
    """Centralized settings management using QSettings."""
    
    def __init__(self) -> None:
        self._settings = QtCore.QSettings("CameraRec", "CameraRec")
        
    @property
    def save_directory(self) -> Path:
        """Get the save directory for snapshots and recordings."""
        default_dir = Path.home() / "Pictures" / "CameraRec"
        return Path(self._settings.value("save_dir", str(default_dir)))
    
    @save_directory.setter
    def save_directory(self, path: Path) -> None:
        """Set the save directory."""
        self._settings.setValue("save_dir", str(path))
    
    @property
    def snapshot_counter(self) -> int:
        """Get the current snapshot counter."""
        return int(self._settings.value("snapshot_counter", 1))
    
    @snapshot_counter.setter
    def snapshot_counter(self, value: int) -> None:
        """Set the snapshot counter."""
        self._settings.setValue("snapshot_counter", value)
    
    @property
    def ffmpeg_path(self) -> Optional[str]:
        """Get the custom FFmpeg path if set."""
        return self._settings.value("ffmpeg_path", None)
    
    @ffmpeg_path.setter
    def ffmpeg_path(self, path: str) -> None:
        """Set the custom FFmpeg path."""
        self._settings.setValue("ffmpeg_path", path)
    
    @property
    def last_device_index(self) -> int:
        """Get the last used camera device index."""
        return int(self._settings.value("device_index", 0))
    
    @last_device_index.setter
    def last_device_index(self, index: int) -> None:
        """Set the last used camera device index."""
        self._settings.setValue("device_index", index)

    @property
    def last_device_spec(self) -> Optional[str]:
        """Get the last used camera device spec string (e.g., 'video=Name')."""
        val = self._settings.value("device_spec", None)
        return str(val) if val else None

    @last_device_spec.setter
    def last_device_spec(self, spec: Optional[str]) -> None:
        """Set the last used camera device spec string."""
        if spec is None:
            self._settings.remove("device_spec")
        else:
            self._settings.setValue("device_spec", spec)
    
    @property
    def last_resolution(self) -> tuple[int, int]:
        """Get the last used resolution."""
        width = int(self._settings.value("resolution_width", 1920))
        height = int(self._settings.value("resolution_height", 1080))
        return (width, height)
    
    @last_resolution.setter
    def last_resolution(self, resolution: tuple[int, int]) -> None:
        """Set the last used resolution."""
        width, height = resolution
        self._settings.setValue("resolution_width", width)
        self._settings.setValue("resolution_height", height)
    
    @property
    def last_fps(self) -> int:
        """Get the last used FPS."""
        return int(self._settings.value("fps", 30))
    
    @last_fps.setter
    def last_fps(self, fps: int) -> None:
        """Set the last used FPS."""
        self._settings.setValue("fps", fps)


def is_executable(path: str) -> bool:
    """Check if a file path is executable."""
    try:
        p = Path(path)
        return p.exists() and os.access(str(p), os.X_OK)
    except Exception:
        return False

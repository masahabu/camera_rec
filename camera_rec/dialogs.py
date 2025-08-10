"""Dialog components for camera recording application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PyQt6 import QtCore, QtWidgets

from .camera import enumerate_devices, test_camera_mode
from .settings import is_executable
from .ui import AdjustPanel, ImageAdjustments


@dataclass
class DeviceSelection:
    """Data class for device selection results."""
    device_index: int
    width: int
    height: int
    fps: int


class AdjustDialog(QtWidgets.QDialog):
    """Dialog for adjusting image parameters."""
    
    def __init__(self, parent: QtWidgets.QWidget, initial: ImageAdjustments) -> None:
        super().__init__(parent)
        self.setWindowTitle("Image Adjustments")
        self.setModal(True)
        self.resize(400, 300)
        
        self._panel = AdjustPanel()
        self._panel.set_adjustments(initial)
        
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._panel)
        layout.addWidget(buttons)
    
    def get_adjustments(self) -> ImageAdjustments:
        """Get the current adjustments."""
        return self._panel.get_adjustments()


class DeviceDialog(QtWidgets.QDialog):
    """Dialog for selecting camera device and settings."""
    
    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Device Selection")
        self.setModal(True)
        self._devices = enumerate_devices()
        self._res_candidates = [
            (1920, 1080), (1280, 720), (1024, 576), (800, 600), 
            (640, 480), (640, 360), (320, 240)
        ]
        self._fps_candidates = [60, 30, 24, 15]
        
        # Device selection
        self._device_combo = QtWidgets.QComboBox()
        for idx in self._devices:
            self._device_combo.addItem(f"Camera {idx}", idx)
        
        # Resolution selection
        self._res_combo = QtWidgets.QComboBox()
        self._fps_combo = QtWidgets.QComboBox()
        
        # Layout
        form = QtWidgets.QFormLayout()
        form.addRow("Device:", self._device_combo)
        form.addRow("Resolution:", self._res_combo)
        form.addRow("FPS:", self._fps_combo)
        
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        
        # Connect device change to update resolution/fps
        self._device_combo.currentIndexChanged.connect(self._on_device_changed)
        self._res_combo.currentIndexChanged.connect(self._on_resolution_changed)
        
        # Initialize with first device
        if self._devices:
            self._on_device_changed(0)
    
    def set_current_selection(self, selection: DeviceSelection) -> None:
        """Set the current selection in the dialog."""
        # Set device
        for i in range(self._device_combo.count()):
            if self._device_combo.itemData(i) == selection.device_index:
                self._device_combo.setCurrentIndex(i)
                break
        
        # Set resolution
        for i in range(self._res_combo.count()):
            if self._res_combo.itemData(i) == (selection.width, selection.height):
                self._res_combo.setCurrentIndex(i)
                break
        
        # Set FPS
        for i in range(self._fps_combo.count()):
            if self._fps_combo.itemData(i) == selection.fps:
                self._fps_combo.setCurrentIndex(i)
                break
    
    def _on_device_changed(self, index: int) -> None:
        """Handle device selection change."""
        if index < 0 or index >= len(self._devices):
            return
        
        idx = self._devices[index]
        supported_res = []
        for (w, h) in self._res_candidates:
            if test_camera_mode(idx, w, h, 30):
                supported_res.append((w, h))
        
        # Update resolution combo (mark supported first)
        self._res_combo.clear()
        for (w, h) in supported_res:
            self._res_combo.addItem(f"{w}×{h} ✓", (w, h))
        for (w, h) in self._res_candidates:
            if (w, h) not in supported_res:
                self._res_combo.addItem(f"{w}×{h}", (w, h))
        
        if supported_res:
            self._on_resolution_changed(0)
    
    def _on_resolution_changed(self, index: int) -> None:
        """Handle resolution selection change."""
        if index < 0:
            return
        
        device_idx = self._device_combo.currentData()
        if device_idx is None:
            return
        
        w, h = self._res_combo.currentData()
        supported_fps = []
        for f in self._fps_candidates:
            if test_camera_mode(device_idx, w, h, f):
                supported_fps.append(f)
        
        self._fps_combo.clear()
        for f in supported_fps:
            self._fps_combo.addItem(f"{f} fps ✓", f)
        for f in self._fps_candidates:
            if f not in supported_fps:
                self._fps_combo.addItem(f"{f} fps", f)
    
    def get_selection(self) -> DeviceSelection:
        """Get the selected device configuration."""
        idx = int(self._device_combo.currentData())
        w, h = self._res_combo.currentData()
        f = int(self._fps_combo.currentData())
        return DeviceSelection(idx, int(w), int(h), f)


class FilePathDialog:
    """Utility class for file/directory selection dialogs."""
    
    @staticmethod
    def get_save_directory(parent: QtWidgets.QWidget, current_dir: Path) -> Optional[Path]:
        """Show directory selection dialog."""
        dirpath = QtWidgets.QFileDialog.getExistingDirectory(
            parent, "Select Save Directory", str(current_dir)
        )
        return Path(dirpath) if dirpath else None
    
    @staticmethod
    def get_ffmpeg_executable(parent: QtWidgets.QWidget, start_dir: Path) -> Optional[str]:
        """Show FFmpeg executable selection dialog."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent, "Select FFmpeg Executable", str(start_dir)
        )
        if path and is_executable(path):
            return path
        elif path:
            QtWidgets.QMessageBox.warning(
                parent, "FFmpeg", "Selected file is not executable"
            )
        return None

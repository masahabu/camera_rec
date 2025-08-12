"""Dialog components for camera recording application."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PyQt6 import QtCore, QtWidgets

from camera_rec.camera import enumerate_devices, test_camera_mode
from camera_rec.settings import is_executable
from camera_rec.ui import AdjustPanel, ImageAdjustments


@dataclass
class DeviceSelection:
    """Data class for device selection results."""
    device_index: int
    width: int
    height: int
    fps: int


class AdjustDialog(QtWidgets.QDialog):
    """Dialog for adjusting image parameters."""
    
    adjustments_changed = QtCore.pyqtSignal(ImageAdjustments)

    def __init__(self, parent: QtWidgets.QWidget, initial: ImageAdjustments) -> None:
        super().__init__(parent)
        self.setWindowTitle("Image Adjustments")
        self.setModal(True)
        self.resize(400, 300)

        self._panel = AdjustPanel()
        self._panel.set_adjustments(initial)

        # AdjustPanelのシグナルをこのダイアログのシグナルに中継
        self._panel.adjustments_changed.connect(self.adjustments_changed)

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


class ModeProber(QtCore.QObject):
    """Background prober for device capabilities."""
    res_tested = QtCore.pyqtSignal(int, int, bool)  # w, h, supported
    fps_tested = QtCore.pyqtSignal(int)  # fps value supported
    done = QtCore.pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self._stop = False

    @QtCore.pyqtSlot()
    def stop(self) -> None:
        self._stop = True

    @QtCore.pyqtSlot(int, list)
    def probe_resolutions(self, device_idx: int, res_list: list[tuple[int, int]]) -> None:
        self._stop = False
        for (w, h) in res_list:
            if self._stop:
                break
            ok = test_camera_mode(device_idx, w, h, 30)
            self.res_tested.emit(int(w), int(h), bool(ok))
        self.done.emit()

    @QtCore.pyqtSlot(int, int, int, list)
    def probe_fps(self, device_idx: int, w: int, h: int, fps_list: list[int]) -> None:
        self._stop = False
        for f in fps_list:
            if self._stop:
                break
            ok = test_camera_mode(device_idx, w, h, f)
            if ok:
                self.fps_tested.emit(int(f))
        self.done.emit()


class DeviceDialog(QtWidgets.QDialog):
    """Dialog for selecting camera device and settings (non-blocking probes)."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Device Selection")
        self.setModal(True)
        self._devices = enumerate_devices()
        self._res_candidates = [
            (1920, 1080), (1280, 720), (1024, 576), (800, 600), (640, 480), (640, 360), (320, 240)
        ]
        self._fps_candidates = [60, 30, 24, 15]

        # Device selection
        self._device_combo = QtWidgets.QComboBox()
        for idx in self._devices:
            self._device_combo.addItem(f"Camera {idx}", idx)

        # Resolution/FPS selection
        self._res_combo = QtWidgets.QComboBox()
        self._fps_combo = QtWidgets.QComboBox()

        # Layout
        form = QtWidgets.QFormLayout()
        form.addRow("Device:", self._device_combo)
        form.addRow("Resolution:", self._res_combo)
        form.addRow("FPS:", self._fps_combo)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

        # Probe thread
        self._thread = QtCore.QThread(self)
        self._prober = ModeProber()
        self._prober.moveToThread(self._thread)
        self._thread.start()

        # Connect device change to update resolution/fps
        self._device_combo.currentIndexChanged.connect(self._on_device_changed)
        self._res_combo.currentIndexChanged.connect(self._on_resolution_changed)

        # Connect probe results
        self._prober.res_tested.connect(self._on_res_tested)
        self._prober.fps_tested.connect(self._on_fps_tested)

        # Initialize
        if self._devices:
            self._on_device_changed(0)

    def shutdown(self) -> None:
        """Ensure background prober thread stops before dialog is destroyed."""
        try:
            self._prober.stop()
        except Exception:
            pass
        try:
            self._thread.quit()
            self._thread.wait(500)
        except Exception:
            pass

    def closeEvent(self, e: QtWidgets.QCloseEvent) -> None:  # type: ignore[override]
        try:
            self._prober.stop()
            self._thread.quit()
            self._thread.wait(500)
        except Exception:
            pass
        super().closeEvent(e)
    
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
        """Handle device selection change without blocking UI."""
        if index < 0 or index >= len(self._devices):
            return
        device_idx = int(self._devices[index])
        # Populate all candidates first
        self._res_combo.blockSignals(True)
        self._res_combo.clear()
        for (w, h) in self._res_candidates:
            self._res_combo.addItem(f"{w}×{h}", (w, h))
        self._res_combo.blockSignals(False)
        self._fps_combo.clear()
        # Select first resolution by default and trigger fps population
        if self._res_combo.count() > 0:
            self._res_combo.setCurrentIndex(0)
            self._on_resolution_changed(0)
        # Kick async probe for resolutions
        try:
            self._prober.stop()
        except Exception:
            pass
        QtCore.QMetaObject.invokeMethod(
            self._prober,
            "probe_resolutions",
            QtCore.Qt.ConnectionType.QueuedConnection,
            QtCore.Q_ARG(int, device_idx),
            QtCore.Q_ARG(list, list(self._res_candidates)),
        )
    
    def _on_resolution_changed(self, index: int) -> None:
        """Handle resolution selection change without blocking UI."""
        if index < 0:
            return
        device_idx = self._device_combo.currentData()
        if device_idx is None:
            return
        w, h = self._res_combo.currentData()
        self._fps_combo.clear()
        for f in self._fps_candidates:
            self._fps_combo.addItem(f"{f} fps", f)
        if self._fps_combo.count() > 0:
            self._fps_combo.setCurrentIndex(0)
        # Kick async probe for fps
        try:
            self._prober.stop()
        except Exception:
            pass
        QtCore.QMetaObject.invokeMethod(
            self._prober,
            "probe_fps",
            QtCore.Qt.ConnectionType.QueuedConnection,
            QtCore.Q_ARG(int, int(device_idx)),
            QtCore.Q_ARG(int, int(w)),
            QtCore.Q_ARG(int, int(h)),
            QtCore.Q_ARG(list, list(self._fps_candidates)),
        )

    @QtCore.pyqtSlot(int, int, bool)
    def _on_res_tested(self, w: int, h: int, supported: bool) -> None:
        # Update the label of the matching item
        for i in range(self._res_combo.count()):
            cw, ch = self._res_combo.itemData(i)
            if int(cw) == int(w) and int(ch) == int(h):
                text = f"{w}×{h} {'✓' if supported else ''}".rstrip()
                self._res_combo.setItemText(i, text)
                break

    @QtCore.pyqtSlot(int)
    def _on_fps_tested(self, fps: int) -> None:
        # Add ✓ to the matching fps
        for i in range(self._fps_combo.count()):
            val = self._fps_combo.itemData(i)
            if int(val) == int(fps):
                text = self._fps_combo.itemText(i)
                if not text.endswith("✓"):
                    self._fps_combo.setItemText(i, f"{fps} fps ✓")
                break
    
    def get_selection(self) -> DeviceSelection:
        """Get the selected device configuration."""
        idx = int(self._device_combo.currentData() or 0)
        res = self._res_combo.currentData() or (
            self._res_candidates[0] if self._res_candidates else (1280, 720)
        )
        w, h = res
        fps_data = self._fps_combo.currentData()
        f = int(fps_data) if fps_data is not None else (
            self._fps_candidates[0] if self._fps_candidates else 30
        )
        return DeviceSelection(int(idx), int(w), int(h), int(f))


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

from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .camera import CameraWorker
from .dialogs import AdjustDialog, DeviceDialog, DeviceSelection, FilePathDialog
from .ffmpeg_recorder import RecordingWorker, build_ffmpeg_cmd, select_encoder
from .settings import AppSettings
from .ui import (
    HoverToolbar, 
    ImageAdjustments, 
    PreviewWidget, 
    apply_adjustments, 
    build_gamma_lut
)





class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Camera Rec - Preview")

        self.preview = PreviewWidget()
        self.setCentralWidget(self.preview)

        # Initialize settings and camera
        self._settings = AppSettings()
        self._camera = CameraWorker(
            device_index=self._settings.last_device_index,
            width=self._settings.last_resolution[0],
            height=self._settings.last_resolution[1],
            fps=self._settings.last_fps
        )
        self._camera.frame_ready.connect(self._on_frame)
        self._camera.error_occurred.connect(self._on_camera_error)

        self._current_adjustments = ImageAdjustments()
        self._gamma_lut = build_gamma_lut(self._current_adjustments.gamma)
        
        # Right-click context menu on preview
        self.preview.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.preview.customContextMenuRequested.connect(self._on_context_menu)

        # Setup hover toolbar
        self._setup_hover_toolbar()

        self._last_adjusted_bgr: Optional[np.ndarray] = None

        self._setup_ui()

        # Recording state
        self._is_recording = False
        self._rec_worker: Optional[RecordingWorker] = None
        self._rec_start_ms = 0
        self._last_record_path: Optional[Path] = None
        self._rec_timer = QtCore.QTimer(self)
        self._rec_timer.setInterval(1000)
        self._rec_timer.timeout.connect(self._update_rec_status)

    def _setup_hover_toolbar(self) -> None:
        """Initialize hover toolbar and mouse tracking."""
        self.preview.setMouseTracking(True)
        self.preview.installEventFilter(self)
        self.installEventFilter(self)
        
        self._hover_toolbar = HoverToolbar(self.preview)
        self._hover_toolbar.save_btn.clicked.connect(self.save_snapshot)
        self._hover_toolbar.record_btn.clicked.connect(self.toggle_recording)
        self._hover_toolbar.adjust_btn.clicked.connect(self.open_adjust_dialog)
        self._hover_toolbar.device_btn.clicked.connect(self.open_device_dialog)
        self._hover_toolbar.installEventFilter(self)
        self._hover_toolbar.hide()
        self._hover_visible = False
        
        # Timer for mouse position checking
        self._hover_check_timer = QtCore.QTimer(self)
        self._hover_check_timer.setInterval(50)
        self._hover_check_timer.timeout.connect(self._check_mouse_position)
        self._hover_check_timer.start()

    def _setup_ui(self) -> None:
        """Setup menus and shortcuts."""
        self._build_menu()
        self._install_shortcuts()

    def start(self) -> None:
        self._camera.start()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._is_recording:
            self.stop_recording()
        self._camera.stop()
        self._camera.wait(2000)
        super().closeEvent(event)

    def _on_camera_error(self, msg: str) -> None:
        QtWidgets.QMessageBox.critical(self, "Camera Error", msg)

    def adjust_window_to_frame(self, frame_bgr: np.ndarray) -> None:
        """Resize main window to fit the video frame but keep inside screen and resizable"""
        if hasattr(self, "_did_fit_window"):
            return
        self._did_fit_window = True

        h, w, _ = frame_bgr.shape
        screen_geo = self.screen().availableGeometry()
        max_w, max_h = int(screen_geo.width() * 0.9), int(screen_geo.height() * 0.9)
        
        # Estimate chrome (menubar + statusbar + window frame)
        chrome_w, chrome_h = 20, 80
        
        # Scale to fit within max bounds
        scale = min(max_w / (w + chrome_w), max_h / (h + chrome_h))
        if scale < 1.0:
            target_preview_w = int(w * scale)
            target_preview_h = int(h * scale)
        else:
            target_preview_w, target_preview_h = w, h

        target_win_w = min(max_w, target_preview_w + chrome_w)
        target_win_h = min(max_h, target_preview_h + chrome_h)
        self.resize(target_win_w, target_win_h)

    def _build_menu(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("File")

        snapshot_action = QtGui.QAction("Save Snapshot (Space)", self)
        snapshot_action.triggered.connect(self.save_snapshot)
        file_menu.addAction(snapshot_action)

        choose_dir_action = QtGui.QAction("Choose Save Directory...", self)
        choose_dir_action.triggered.connect(self.choose_save_directory)
        file_menu.addAction(choose_dir_action)

        file_menu.addSeparator()

        quit_action = QtGui.QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = bar.addMenu("View")
        toggle_fullscreen = QtGui.QAction("Toggle Fullscreen", self)
        toggle_fullscreen.setShortcut(QtGui.QKeySequence("F"))
        toggle_fullscreen.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(toggle_fullscreen)

        tools = bar.addMenu("Settings")
        reset_action = QtGui.QAction("Reset Adjustments (0)", self)
        reset_action.setShortcut(QtGui.QKeySequence("0"))
        reset_action.triggered.connect(self.reset_adjustments)
        tools.addAction(reset_action)

        ffmpeg_action = QtGui.QAction("FFmpeg Path...", self)
        ffmpeg_action.triggered.connect(self.choose_ffmpeg_path)
        tools.addAction(ffmpeg_action)

        device_action = QtGui.QAction("Device...", self)
        device_action.triggered.connect(self.open_device_dialog)
        tools.addAction(device_action)

        record_menu = bar.addMenu("Record")
        self._record_toggle_action = QtGui.QAction("Start Recording (R)", self)
        self._record_toggle_action.triggered.connect(self.toggle_recording)
        record_menu.addAction(self._record_toggle_action)

    def _install_shortcuts(self) -> None:
        QtGui.QShortcut(QtGui.QKeySequence("0"), self, activated=self.reset_adjustments)
        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.save_snapshot)
        QtGui.QShortcut(QtGui.QKeySequence("R"), self, activated=self.toggle_recording)
        QtGui.QShortcut(QtGui.QKeySequence("F"), self, activated=self.toggle_fullscreen)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _on_frame(self, frame_bgr: np.ndarray) -> None:
        adjusted = apply_adjustments(frame_bgr, self._current_adjustments, self._gamma_lut)
        self._last_adjusted_bgr = adjusted
        self.preview.set_frame_bgr(adjusted)
        if not hasattr(self, "_did_fit_window"):
            self.adjust_window_to_frame(adjusted)
        if self._is_recording and self._rec_worker is not None:
            self._rec_worker.update_latest_frame(adjusted)

    def _on_adjustments_changed(self, adj: ImageAdjustments) -> None:
        self._current_adjustments = adj
        self._gamma_lut = build_gamma_lut(adj.gamma)


    def _on_context_menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        snap = menu.addAction("Save Snapshot (Space)")
        snap.triggered.connect(self.save_snapshot)
        rec_text = "Stop Recording (R)" if self._is_recording else "Start Recording (R)"
        rec = menu.addAction(rec_text)
        rec.triggered.connect(self.toggle_recording)
        menu.addSeparator()
        adj = menu.addAction("Adjust...")
        adj.triggered.connect(self.open_adjust_dialog)
        device = menu.addAction("Device...")
        device.triggered.connect(self.open_device_dialog)
        menu.exec(self.preview.mapToGlobal(pos))
        # Keep toolbar visible briefly after context menu
        self._show_hover_toolbar()

    def open_adjust_dialog(self) -> None:
        prev = self._current_adjustments
        dialog = AdjustDialog(self, prev)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            new_adjustments = dialog.get_adjustments()
            self._on_adjustments_changed(new_adjustments)

    def reset_adjustments(self) -> None:
        self._on_adjustments_changed(ImageAdjustments())


    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:  # type: ignore[override]
        et = event.type()
        if obj is self.preview:
            if et == QtCore.QEvent.Type.Resize:
                self._position_hover_toolbar()
        elif obj is self:
            if et == QtCore.QEvent.Type.Resize:
                self._position_hover_toolbar()
        # Timer handles mouse events now, so no need for Enter/Leave events
        return super().eventFilter(obj, event)

    def _position_hover_toolbar(self) -> None:
        if not self._hover_toolbar:
            return
        width = min(self.preview.width(), 700)
        height = 56
        x = (self.preview.width() - width) // 2
        y = 12
        self._hover_toolbar.setGeometry(x, y, width, height)
        self._hover_toolbar.raise_()

    def _show_hover_toolbar(self) -> None:
        if not self._hover_visible:
            self._hover_visible = True
            self._position_hover_toolbar()
            self._hover_toolbar.set_recording(self._is_recording)
            self._hover_toolbar.show_with_fade()

    def _hide_hover_toolbar(self) -> None:
        # Handled by timer now, but keep for event-based fallback
        pass

    def _check_mouse_position(self) -> None:
        """Continuously check if mouse is over preview or toolbar"""
        mouse_over_preview = self.preview.underMouse()
        mouse_over_toolbar = self._hover_toolbar.underMouse()
        mouse_inside = mouse_over_preview or mouse_over_toolbar
        
        if mouse_inside and not self._hover_visible:
            self._show_hover_toolbar()
        elif not mouse_inside and self._hover_visible:
            self._hover_visible = False
            self._hover_toolbar.hide_with_fade()


    def save_snapshot(self) -> None:
        if self._last_adjusted_bgr is None:
            QtWidgets.QMessageBox.information(self, "Save Snapshot", "No frame available")
            return
        try:
            save_dir = self._settings.save_directory
            save_dir.mkdir(parents=True, exist_ok=True)
            ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
            counter = self._settings.snapshot_counter
            filename = f"{ts}_{counter:03d}.png"
            path = save_dir / filename
            ok = cv2.imwrite(str(path), self._last_adjusted_bgr)
            if not ok:
                raise RuntimeError("cv2.imwrite failed")
            self._settings.snapshot_counter = counter + 1
            self.statusBar().showMessage(f"Saved: {path}", 3000)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Save Snapshot", f"Failed to save: {e}")

    def choose_save_directory(self) -> None:
        current_dir = self._settings.save_directory
        new_dir = FilePathDialog.get_save_directory(self, current_dir)
        if new_dir:
            self._settings.save_directory = new_dir
            self.statusBar().showMessage(f"Save directory: {new_dir}", 3000)


    def toggle_recording(self) -> None:
        if not self._is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self) -> None:
        if self._last_adjusted_bgr is None:
            QtWidgets.QMessageBox.information(self, "Recording", "No frame available")
            return
        try:
            save_dir = self._settings.save_directory
            save_dir.mkdir(parents=True, exist_ok=True)
            ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
            filename = f"{ts}.mp4"
            out_path = save_dir / filename

            h, w, _ = self._last_adjusted_bgr.shape
            # Use camera-reported FPS if available; otherwise estimate to 30
            fps = int(getattr(self._camera, "_fps", 30))
            encoder = select_encoder()
            cmd = build_ffmpeg_cmd(w, h, fps, str(out_path), encoder)

            self._rec_worker = RecordingWorker(w, h, fps, cmd)
            self._rec_worker.error_occurred.connect(self._on_record_error)
            self._rec_worker.finished.connect(self._on_record_finished)
            self._rec_worker.start()

            self._is_recording = True
            self._hover_toolbar.set_recording(True)
            self._record_toggle_action.setText("Stop Recording (R)")
            self._rec_start_ms = int(time.time() * 1000)
            self._rec_timer.start()
            self._last_record_path = out_path
            self.statusBar().showMessage(f"Recording started: {out_path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Recording", f"Failed to start: {e}")

    def stop_recording(self) -> None:
        if not self._is_recording:
            return
        self._rec_timer.stop()
        if self._rec_worker is not None:
            self._rec_worker.stop()
            self._rec_worker.wait(3000)
            self._rec_worker = None
        self._is_recording = False
        self._hover_toolbar.set_recording(False)
        self._record_toggle_action.setText("Start Recording (R)")
        if self._last_record_path is not None:
            self.statusBar().showMessage(f"Saved: {self._last_record_path}", 4000)
        else:
            self.statusBar().showMessage("Recording stopped", 3000)

    def _update_rec_status(self) -> None:
        elapsed_s = max(0, (int(time.time() * 1000) - self._rec_start_ms) // 1000)
        hh = elapsed_s // 3600
        mm = (elapsed_s % 3600) // 60
        ss = elapsed_s % 60
        self.statusBar().showMessage(f"● REC {hh:02d}:{mm:02d}:{ss:02d}")

    def _on_record_error(self, msg: str) -> None:
        QtWidgets.QMessageBox.critical(self, "Recording", msg)
        self.stop_recording()

    def _on_record_finished(self) -> None:
        self.stop_recording()

    def choose_ffmpeg_path(self) -> None:
        start_dir = self._settings.save_directory
        path = FilePathDialog.get_ffmpeg_executable(self, start_dir)
        if path:
            self._settings.ffmpeg_path = path
            self.statusBar().showMessage(f"FFmpeg: {path}", 4000)


    def open_device_dialog(self) -> None:
        current_selection = DeviceSelection(
            device_index=getattr(self._camera, "_device_index", 0),
            width=getattr(self._camera, "_width", 1920),
            height=getattr(self._camera, "_height", 1080),
            fps=getattr(self._camera, "_fps", 30)
        )
        dialog = DeviceDialog(self)
        dialog.set_current_selection(current_selection)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            selection = dialog.get_selection()
            self._settings.last_device_index = selection.device_index
            self._settings.last_resolution = (selection.width, selection.height)
            self._settings.last_fps = selection.fps
            self._apply_device_selection(selection)

    def _apply_device_selection(self, sel: DeviceSelection) -> None:
        # Validate device index; fallback if invalid
        try:
            test = cv2.VideoCapture(sel.device_index, cv2.CAP_ANY)
            valid = test.isOpened()
            test.release()
        except Exception:
            valid = False
        if not valid:
            from .camera import enumerate_devices
            devices = enumerate_devices()
            if not devices:
                QtWidgets.QMessageBox.warning(self, "Device", "No available cameras found")
                return
            sel = DeviceSelection(devices[0], sel.width, sel.height, sel.fps)

        # Stop and disconnect old camera
        old = getattr(self, "_camera", None)
        if old is not None:
            try:
                old.frame_ready.disconnect(self._on_frame)
            except Exception:
                pass
            try:
                old.error_occurred.disconnect(self._on_camera_error)
            except Exception:
                pass
            old.stop()
            old.wait(2000)

        # Create new camera
        self._camera = CameraWorker(sel.device_index, sel.width, sel.height, sel.fps)
        self._camera.frame_ready.connect(self._on_frame)
        self._camera.error_occurred.connect(self._on_camera_error)
        self._camera.start()

        # Reset window fit flag to resize for new resolution
        if hasattr(self, "_did_fit_window"):
            delattr(self, "_did_fit_window")


def _macos_preflight_authorization(device_index: int = 0) -> None:
    if platform.system() != "Darwin":
        return
    # Avoid AVFoundation auth prompt from background thread
    try:
        cap = cv2.VideoCapture(device_index, cv2.CAP_ANY)
        if cap.isOpened():
            _ = cap.read()
            cap.release()
    except Exception:
        pass


def main() -> None:
    # On macOS, avoid AVFoundation authorization from worker thread
    if platform.system() == "Darwin":
        os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

    app = QtWidgets.QApplication(sys.argv)
    # Suppress noisy OpenCV logs about device indexes
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    if platform.system() == "Darwin":
        _macos_preflight_authorization(0)

    win = MainWindow()
    win.resize(1280, 800)
    win.show()
    win.start()
    sys.exit(app.exec())


if __name__ == "__main__":  # for direct script execution
    main()

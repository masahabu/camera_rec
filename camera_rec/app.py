from __future__ import annotations

import os
from pathlib import Path
import platform
import sys
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
import subprocess
import time
import shutil
import threading


@dataclass
class ImageAdjustments:
    contrast_alpha: float = 1.0  # α: 0.5..3.0
    brightness_beta: int = 0     # β: -100..100
    gamma: float = 1.0           # γ: 0.5..2.2


# ---------- Camera worker (grabs latest frame on a separate thread) ----------
class CameraWorker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(np.ndarray)
    error_occurred = QtCore.pyqtSignal(str)

    def __init__(self, device_index: int = 0, width: int = 1920, height: int = 1080, fps: int = 30):
        super().__init__()
        self._device_index = device_index
        self._width = width
        self._height = height
        self._fps = fps
        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None

    def run(self) -> None:
        self._running = True
        # Fallback ladder for mode selection
        candidates = self._build_fallback_modes(self._width, self._height, self._fps)
        opened = False
        backend = select_cv_backend()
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
            # Warm-up: try a few frames to let backend settle
            got = False
            frame = None
            for _ in range(10):
                ok, frame = cap.read()
                if ok and frame is not None:
                    got = True
                    break
                QtCore.QThread.msleep(10)
            if got and frame is not None:
                # Update to effective properties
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
            self.error_occurred.emit("Camera open/initialize failed")
            return

        # Read loop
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
    def _build_fallback_modes(width: int, height: int, fps: int) -> list[tuple[int, int, int]]:
        # Common ladder, highest preference first
        common_res = [
            (width, height),
            (1920, 1080), (1280, 720), (1024, 576), (800, 600), (640, 480), (640, 360), (320, 240)
        ]
        common_fps = [fps, 30, 25, 24, 15]
        seen = set()
        modes: list[tuple[int, int, int]] = []
        for (w, h) in common_res:
            for f in common_fps:
                key = (int(w), int(h), int(f))
                if key in seen:
                    continue
                seen.add(key)
                modes.append(key)
        return modes


# ---------- Widget that displays frames with aspect-ratio preserving scale ----------
class PreviewWidget(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._latest_rgb: Optional[np.ndarray] = None
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setAutoFillBackground(True)

    def set_frame_bgr(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._latest_rgb = rgb
        self.update()

    def sizeHint(self) -> QtCore.QSize:  # type: ignore[override]
        if self._latest_rgb is not None:
            h, w, _ = self._latest_rgb.shape
            return QtCore.QSize(w, h)
        return QtCore.QSize(640, 360)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QtGui.QPalette.ColorRole.Base))
        if self._latest_rgb is None:
            return

        h, w, _ = self._latest_rgb.shape
        target_rect = self._fit_aspect(QtCore.QRect(0, 0, self.width(), self.height()), w, h)
        qimg = QtGui.QImage(self._latest_rgb.data, w, h, w * 3, QtGui.QImage.Format.Format_RGB888)
        pixmap = QtGui.QPixmap.fromImage(qimg)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(target_rect, pixmap, QtCore.QRect(0, 0, w, h))

    @staticmethod
    def _fit_aspect(bounds: QtCore.QRect, content_w: int, content_h: int) -> QtCore.QRect:
        if content_w <= 0 or content_h <= 0:
            return bounds
        br = bounds
        bw, bh = br.width(), br.height()
        scale = min(bw / content_w, bh / content_h)
        disp_w = int(content_w * scale)
        disp_h = int(content_h * scale)
        x = br.x() + (bw - disp_w) // 2
        y = br.y() + (bh - disp_h) // 2
        return QtCore.QRect(x, y, disp_w, disp_h)


# ---------- Controls panel for α/β/γ ----------
class AdjustPanel(QtWidgets.QWidget):
    adjustments_changed = QtCore.pyqtSignal(ImageAdjustments)

    def __init__(self) -> None:
        super().__init__()
        self._alpha_slider = self._make_slider(50, 300, 100)  # 0.5..3.0 → 50..300
        self._beta_slider = self._make_slider(-100, 100, 0)   # -100..100
        self._gamma_slider = self._make_slider(50, 220, 100)  # 0.5..2.2 → 50..220

        self._alpha_label = QtWidgets.QLabel("コントラスト α: 1.00")
        self._beta_label = QtWidgets.QLabel("輝度 β: 0")
        self._gamma_label = QtWidgets.QLabel("ガンマ γ: 1.00")

        reset_btn = QtWidgets.QPushButton("リセット")
        reset_btn.clicked.connect(self.reset)

        grid = QtWidgets.QGridLayout(self)
        row = 0
        grid.addWidget(self._beta_label, row, 0)
        grid.addWidget(self._beta_slider, row, 1); row += 1
        grid.addWidget(self._alpha_label, row, 0)
        grid.addWidget(self._alpha_slider, row, 1); row += 1
        grid.addWidget(self._gamma_label, row, 0)
        grid.addWidget(self._gamma_slider, row, 1); row += 1
        grid.addWidget(reset_btn, row, 0, 1, 2)

        self._alpha_slider.valueChanged.connect(self._emit)
        self._beta_slider.valueChanged.connect(self._emit)
        self._gamma_slider.valueChanged.connect(self._emit)

        self._emit()  # initialize labels

    @staticmethod
    def _make_slider(min_val: int, max_val: int, init_val: int) -> QtWidgets.QSlider:
        s = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        s.setRange(min_val, max_val)
        s.setValue(init_val)
        s.setTickPosition(QtWidgets.QSlider.TickPosition.NoTicks)
        return s

    def _emit(self) -> None:
        alpha = self._alpha_slider.value() / 100.0
        beta = self._beta_slider.value()
        gamma = self._gamma_slider.value() / 100.0
        self._alpha_label.setText(f"コントラスト α: {alpha:.2f}")
        self._beta_label.setText(f"輝度 β: {beta}")
        self._gamma_label.setText(f"ガンマ γ: {gamma:.2f}")
        self.adjustments_changed.emit(ImageAdjustments(alpha, beta, gamma))

    def reset(self) -> None:
        self._alpha_slider.setValue(100)
        self._beta_slider.setValue(0)
        self._gamma_slider.setValue(100)


class AdjustDialog(QtWidgets.QDialog):
    adjustments_changed = QtCore.pyqtSignal(ImageAdjustments)

    def __init__(self, parent: QtWidgets.QWidget | None, initial: ImageAdjustments) -> None:
        super().__init__(parent)
        self.setWindowTitle("調整")
        self._panel = AdjustPanel()
        # Initialize to provided values
        self._panel._alpha_slider.setValue(int(round(initial.contrast_alpha * 100)))
        self._panel._beta_slider.setValue(int(initial.brightness_beta))
        self._panel._gamma_slider.setValue(int(round(initial.gamma * 100)))
        self._panel._emit()
        self._panel.adjustments_changed.connect(self.adjustments_changed)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._panel)
        layout.addWidget(btns)


class HoverToolbar(QtWidgets.QWidget):
    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(self.backgroundRole(), QtGui.QColor(20, 20, 20, 170))
        self.setPalette(pal)

        # Rounded corners and button style
        self.setStyleSheet(
            """
            QWidget {
              border-radius: 10px;
            }
            QToolButton {
              color: white;
              background-color: rgba(255,255,255,28);
              border: 1px solid rgba(255,255,255,60);
              border-radius: 20px;
              padding: 10px 14px;
              font-weight: 600;
              font-size: 14px;
            }
            QToolButton:hover {
              background-color: rgba(255,255,255,40);
            }
            QToolButton#record {
              background-color: rgba(220, 20, 60, 180);
              border-color: rgba(255,255,255,90);
              color: white;
            }
            QToolButton#record:disabled {
              background-color: rgba(220,20,60,90);
            }
            """
        )

        # Buttons (bigger, with clear text)
        self.device_btn = QtWidgets.QToolButton(self)
        self.device_btn.setText("🎥 デバイス")
        self.device_btn.setToolTip("デバイスの選択")
        self.device_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)

        self.adjust_btn = QtWidgets.QToolButton(self)
        self.adjust_btn.setText("🛠 調整...")
        self.adjust_btn.setToolTip("輝度/コントラスト/ガンマ")
        self.adjust_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)

        self.save_btn = QtWidgets.QToolButton(self)
        self.save_btn.setText("📷 静止画保存")
        self.save_btn.setToolTip("静止画保存 (Space)")
        self.save_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)

        self.record_btn = QtWidgets.QToolButton(self)
        self.record_btn.setObjectName("record")
        self.record_btn.setText("⏺ 録画開始")
        self.record_btn.setToolTip("録画開始/停止 (R)")
        self.record_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(10)
        layout.addStretch(1)
        layout.addWidget(self.device_btn)
        layout.addWidget(self.adjust_btn)
        layout.addWidget(self.save_btn)
        layout.addWidget(self.record_btn)
        layout.addStretch(1)

    def set_recording(self, is_rec: bool) -> None:
        if is_rec:
            self.record_btn.setText("⏹ 録画停止")
        else:
            self.record_btn.setText("⏺ 録画開始")

    # Smooth fade in/out for hover toolbar
    def _ensure_opacity_anim(self) -> None:
        if getattr(self, "_opacity_eff", None) is None:
            eff = QtWidgets.QGraphicsOpacityEffect(self)
            self.setGraphicsEffect(eff)
            self._opacity_eff = eff
            self._anim = QtCore.QPropertyAnimation(eff, b"opacity", self)
            self._anim.setDuration(140)
            self._anim.setStartValue(0.0)
            self._anim.setEndValue(1.0)
            self._anim.setEasingCurve(QtCore.QEasingCurve.Type.InOutSine)

    def show_with_fade(self) -> None:
        self._ensure_opacity_anim()
        # Avoid restarting if already visible and fully opaque
        if self.isVisible() and getattr(self, "_opacity_eff", None) and abs(self._opacity_eff.opacity() - 1.0) < 0.05:
            return
        self._anim.stop()
        self._anim.setDirection(QtCore.QAbstractAnimation.Direction.Forward)
        self._anim.start()
        self.show()

    def hide_with_fade(self) -> None:
        self._ensure_opacity_anim()
        self._anim.stop()
        self._anim.setDirection(QtCore.QAbstractAnimation.Direction.Backward)
        # Ensure visible while fading out
        self.show()
        try:
            self._anim.finished.disconnect(self.hide)
        except Exception:
            pass
        self._anim.finished.connect(self.hide)
        self._anim.start()


def apply_adjustments(frame_bgr: np.ndarray, adj: ImageAdjustments, gamma_lut: Optional[np.ndarray]) -> np.ndarray:
    adjusted = cv2.convertScaleAbs(frame_bgr, alpha=adj.contrast_alpha, beta=adj.brightness_beta)
    if gamma_lut is not None:
        adjusted = cv2.LUT(adjusted, gamma_lut)
    return adjusted


def build_gamma_lut(gamma: float) -> np.ndarray:
    gamma = max(0.01, float(gamma))
    inv = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.float32)
    return np.clip(lut, 0, 255).astype(np.uint8)


# ---------- Main window ----------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Camera Rec - Preview")

        self.preview = PreviewWidget()
        self.setCentralWidget(self.preview)

        # Settings
        self._settings = QtCore.QSettings("CameraRec", "CameraRec")
        default_dir = Path.home() / "Pictures" / "CameraRec"
        self._save_dir = Path(self._settings.value("save_dir", str(default_dir)))
        self._snapshot_counter = int(self._settings.value("snapshot_counter", 1))

        # FFmpeg path
        self._ffmpeg_path = resolve_ffmpeg_path_default()

        # Capture worker
        self._camera = CameraWorker(device_index=0, width=1920, height=1080, fps=30)
        self._camera.frame_ready.connect(self._on_frame)
        self._camera.error_occurred.connect(self._on_camera_error)

        self._current_adjustments = ImageAdjustments()
        self._gamma_lut = build_gamma_lut(self._current_adjustments.gamma)
        # Right-click context menu on preview
        self.preview.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.preview.customContextMenuRequested.connect(self._on_context_menu)

        # Hover toolbar on preview
        self.preview.setMouseTracking(True)
        self.preview.installEventFilter(self)
        self._hover_toolbar = HoverToolbar(self.preview)
        self._hover_toolbar.save_btn.clicked.connect(self.save_snapshot)
        self._hover_toolbar.record_btn.clicked.connect(self.toggle_recording)
        self._hover_toolbar.adjust_btn.clicked.connect(self.open_adjust_dialog)
        self._hover_toolbar.device_btn.clicked.connect(self.open_device_dialog)
        self._hover_toolbar.installEventFilter(self)
        self._hover_toolbar.hide()
        # Simple presence flags (no timers to avoid flicker)
        self._inside_preview = False
        self._inside_toolbar = False

        self._last_adjusted_bgr: Optional[np.ndarray] = None

        self._build_menu()
        self._install_shortcuts()

        # Recording state
        self._is_recording = False
        self._rec_worker: Optional[RecordingWorker] = None
        self._rec_start_ms = 0
        self._rec_timer = QtCore.QTimer(self)
        self._rec_timer.setInterval(1000)
        self._rec_timer.timeout.connect(self._update_rec_status)

    def start(self) -> None:
        self._camera.start()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        # Ensure recording and camera threads are stopped before closing
        try:
            self.stop_recording()
        except Exception:
            pass
        self._camera.stop()
        self._camera.wait(1000)
        super().closeEvent(event)

    def adjust_window_to_frame(self, frame_bgr: np.ndarray) -> None:
        # Resize main window to fit the video frame but keep inside screen and resizable
        h, w, _ = frame_bgr.shape
        screen = self.screen() or QtGui.QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1280, 800)
        max_w = int(avail.width() * 0.9)
        max_h = int(avail.height() * 0.9)
        scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
        target_preview_w = max(320, int(w * scale))
        target_preview_h = max(180, int(h * scale))

        # Preserve current non-preview chrome sizes (menus, status bar, panel)
        self.preview.updateGeometry()
        chrome_w = max(0, self.width() - self.preview.width())
        chrome_h = max(0, self.height() - self.preview.height())

        target_win_w = min(max_w, target_preview_w + chrome_w)
        target_win_h = min(max_h, target_preview_h + chrome_h)
        self.resize(target_win_w, target_win_h)

    def _build_menu(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("ファイル")

        snapshot_action = QtGui.QAction("静止画保存 (Space)", self)
        snapshot_action.triggered.connect(self.save_snapshot)
        file_menu.addAction(snapshot_action)

        choose_dir_action = QtGui.QAction("保存先フォルダ...", self)
        choose_dir_action.triggered.connect(self.choose_save_directory)
        file_menu.addAction(choose_dir_action)

        file_menu.addSeparator()

        quit_action = QtGui.QAction("終了", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = bar.addMenu("表示")
        toggle_fullscreen = QtGui.QAction("フルスクリーン", self)
        toggle_fullscreen.setShortcut(QtGui.QKeySequence("F"))
        toggle_fullscreen.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(toggle_fullscreen)

        tools = bar.addMenu("設定")
        reset_action = QtGui.QAction("調整をリセット (0)", self)
        reset_action.setShortcut(QtGui.QKeySequence("0"))
        reset_action.triggered.connect(self.reset_adjustments)
        tools.addAction(reset_action)

        ffmpeg_action = QtGui.QAction("FFmpeg のパス...", self)
        ffmpeg_action.triggered.connect(self.choose_ffmpeg_path)
        tools.addAction(ffmpeg_action)

        device_action = QtGui.QAction("デバイス...", self)
        device_action.triggered.connect(self.open_device_dialog)
        tools.addAction(device_action)

        record_menu = bar.addMenu("録画")
        self._record_toggle_action = QtGui.QAction("録画開始 (R)", self)
        self._record_toggle_action.triggered.connect(self.toggle_recording)
        record_menu.addAction(self._record_toggle_action)

    def _install_shortcuts(self) -> None:
        QtGui.QShortcut(QtGui.QKeySequence("0"), self, activated=self.reset_adjustments)
        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.save_snapshot)
        QtGui.QShortcut(QtGui.QKeySequence("R"), self, activated=self.toggle_recording)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _on_camera_error(self, msg: str) -> None:
        QtWidgets.QMessageBox.critical(self, "カメラエラー", msg)

    def _on_adjustments_changed(self, adj: ImageAdjustments) -> None:
        self._current_adjustments = adj
        self._gamma_lut = build_gamma_lut(adj.gamma)

    def _on_frame(self, frame_bgr: np.ndarray) -> None:
        adjusted = apply_adjustments(frame_bgr, self._current_adjustments, self._gamma_lut)
        self._last_adjusted_bgr = adjusted
        self.preview.set_frame_bgr(adjusted)
        # Resize window on first frame
        if not hasattr(self, "_did_fit_window"):
            self._did_fit_window = True
            self.adjust_window_to_frame(adjusted)
        if self._is_recording and self._rec_worker is not None:
            self._rec_worker.update_latest_frame(adjusted)

    # ---------- Context menu ----------
    def _on_context_menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        snap = menu.addAction("静止画保存 (Space)")
        snap.triggered.connect(self.save_snapshot)
        rec_text = "録画停止 (R)" if self._is_recording else "録画開始 (R)"
        rec = menu.addAction(rec_text)
        rec.triggered.connect(self.toggle_recording)
        menu.addSeparator()
        adj = menu.addAction("調整...")
        adj.triggered.connect(self.open_adjust_dialog)
        device = menu.addAction("デバイス...")
        device.triggered.connect(self.open_device_dialog)
        menu.exec(self.preview.mapToGlobal(pos))
        # Keep toolbar visible briefly after context menu
        self._show_hover_toolbar()

    def open_adjust_dialog(self) -> None:
        prev = self._current_adjustments
        dlg = AdjustDialog(self, initial=prev)
        dlg.adjustments_changed.connect(self._on_adjustments_changed)
        code = dlg.exec()
        if code != QtWidgets.QDialog.DialogCode.Accepted:
            # Revert adjustments on cancel
            self._on_adjustments_changed(prev)

    def reset_adjustments(self) -> None:
        self._on_adjustments_changed(ImageAdjustments())

    # ---------- Hover support ----------
    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:  # type: ignore[override]
        et = event.type()
        if obj is self.preview:
            if et == QtCore.QEvent.Type.Enter:
                self._show_hover_toolbar()
            elif et == QtCore.QEvent.Type.Leave:
                # Hide only if cursor is truly outside preview AND toolbar
                if not self._cursor_inside_preview_or_toolbar():
                    self._hide_hover_toolbar()
            elif et == QtCore.QEvent.Type.Resize:
                self._position_hover_toolbar()
        elif obj is self._hover_toolbar:
            if et == QtCore.QEvent.Type.Enter:
                # Keep visible while pointer is over toolbar
                self._show_hover_toolbar()
            elif et == QtCore.QEvent.Type.Leave:
                if not self._cursor_inside_preview_or_toolbar():
                    self._hide_hover_toolbar()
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
        self._position_hover_toolbar()
        self._hover_toolbar.set_recording(self._is_recording)
        if not self._hover_toolbar.isVisible():
            self._hover_toolbar.show_with_fade()

    def _hide_hover_toolbar(self) -> None:
        # Re-check before hiding to avoid flicker when moving between child widgets
        if self._cursor_inside_preview_or_toolbar():
            return
        if self._hover_toolbar.isVisible():
            self._hover_toolbar.hide_with_fade()

    def _cursor_inside_preview_or_toolbar(self) -> bool:
        gp = QtGui.QCursor.pos()
        # Inflate rectangles slightly to avoid transient leave on edges
        def inflated(rect: QtCore.QRect, m: int = 2) -> QtCore.QRect:
            r = QtCore.QRect(rect)
            r.adjust(-m, -m, m, m)
            return r
        lp = self.preview.mapFromGlobal(gp)
        if inflated(self.preview.rect()).contains(lp):
            return True
        if self._hover_toolbar.isVisible():
            lt = self._hover_toolbar.mapFromGlobal(gp)
            if inflated(self._hover_toolbar.rect()).contains(lt):
                return True
        return False

    # ---------- Snapshot ----------
    def save_snapshot(self) -> None:
        if self._last_adjusted_bgr is None:
            QtWidgets.QMessageBox.information(self, "静止画保存", "フレームがありません")
            return
        try:
            self._ensure_save_dir()
            ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
            seq = f"{self._snapshot_counter:03d}"
            filename = f"{ts}_{seq}.png"
            path = self._save_dir / filename
            ok = cv2.imwrite(str(path), self._last_adjusted_bgr)
            if not ok:
                raise RuntimeError("cv2.imwrite failed")
            self._snapshot_counter += 1
            self._settings.setValue("snapshot_counter", self._snapshot_counter)
            self.statusBar().showMessage(f"保存しました: {path}", 3000)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "静止画保存", f"保存に失敗しました: {e}")

    def choose_save_directory(self) -> None:
        dirpath = QtWidgets.QFileDialog.getExistingDirectory(self, "保存先フォルダの選択", str(self._save_dir))
        if dirpath:
            self._save_dir = Path(dirpath)
            self._settings.setValue("save_dir", str(self._save_dir))
            self.statusBar().showMessage(f"保存先: {self._save_dir}", 3000)

    def _ensure_save_dir(self) -> None:
        self._save_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Recording ----------
    def toggle_recording(self) -> None:
        if not self._is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self) -> None:
        if self._last_adjusted_bgr is None:
            QtWidgets.QMessageBox.information(self, "録画", "フレームがありません")
            return
        try:
            self._ensure_save_dir()
            ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
            filename = f"{ts}.mp4"
            out_path = self._save_dir / filename

            h, w, _ = self._last_adjusted_bgr.shape
            fps = int(getattr(self._camera, "_fps", 30))
            encoder = select_encoder()
            cmd = build_ffmpeg_cmd(w, h, fps, str(out_path), encoder)

            self._rec_worker = RecordingWorker(w, h, fps, cmd)
            self._rec_worker.error_occurred.connect(self._on_record_error)
            self._rec_worker.finished.connect(self._on_record_finished)
            self._rec_worker.start()

            self._is_recording = True
            self._record_toggle_action.setText("録画停止 (R)")
            self._rec_start_ms = int(time.time() * 1000)
            self._rec_timer.start()
            self.statusBar().showMessage(f"録画開始: {out_path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "録画", f"開始に失敗しました: {e}")

    def stop_recording(self) -> None:
        if not self._is_recording:
            return
        self._rec_timer.stop()
        if self._rec_worker is not None:
            self._rec_worker.stop()
            self._rec_worker.wait(3000)
            self._rec_worker = None
        self._is_recording = False
        self._record_toggle_action.setText("録画開始 (R)")
        self.statusBar().showMessage("録画停止", 3000)

    def _update_rec_status(self) -> None:
        elapsed_s = max(0, (int(time.time() * 1000) - self._rec_start_ms) // 1000)
        hh = elapsed_s // 3600
        mm = (elapsed_s % 3600) // 60
        ss = elapsed_s % 60
        self.statusBar().showMessage(f"● REC {hh:02d}:{mm:02d}:{ss:02d}")

    def _on_record_error(self, msg: str) -> None:
        QtWidgets.QMessageBox.critical(self, "録画", msg)
        self.stop_recording()

    def _on_record_finished(self) -> None:
        self.stop_recording()

    def choose_ffmpeg_path(self) -> None:
        start_dir = str(self._save_dir.parent) if self._save_dir else str(Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "FFmpeg 実行ファイルを選択", start_dir)
        if path:
            if is_executable(path):
                self._ffmpeg_path = path
                self._settings.setValue("ffmpeg_path", path)
                self.statusBar().showMessage(f"FFmpeg: {path}", 4000)
            else:
                QtWidgets.QMessageBox.warning(self, "FFmpeg", "実行ファイルではありません")

    # ---------- Device selection ----------
    def open_device_dialog(self) -> None:
        dlg = DeviceDialog(self, current_index=getattr(self._camera, "_device_index", 0))
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            sel = dlg.get_selection()
            self._settings.setValue("device_index", sel.device_index)
            self._settings.setValue("width", sel.width)
            self._settings.setValue("height", sel.height)
            self._settings.setValue("fps", sel.fps)
            self._apply_device_selection(sel)

    def _apply_device_selection(self, sel: "DeviceSelection") -> None:
        # Validate device index; fallback if invalid
        try:
            test = cv2.VideoCapture(sel.device_index, cv2.CAP_ANY)
            valid = test.isOpened()
            test.release()
        except Exception:
            valid = False
        if not valid:
            devices = enumerate_devices()
            if not devices:
                QtWidgets.QMessageBox.warning(self, "デバイス", "利用可能なカメラが見つかりません")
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
            old.wait(1000)

        # Start new camera
        self._camera = CameraWorker(device_index=sel.device_index, width=sel.width, height=sel.height, fps=sel.fps)
        self._camera.frame_ready.connect(self._on_frame)
        self._camera.error_occurred.connect(self._on_camera_error)
        self._camera.start()
        # Reset fit flag to adjust window to new stream size
        if hasattr(self, "_did_fit_window"):
            delattr(self, "_did_fit_window")


@dataclass
class DeviceSelection:
    device_index: int
    width: int
    height: int
    fps: int


class DeviceDialog(QtWidgets.QDialog):
    def __init__(self, parent: QtWidgets.QWidget | None, current_index: int) -> None:
        super().__init__(parent)
        self.setWindowTitle("デバイス選択")
        self.setModal(True)
        self._devices = enumerate_devices()
        self._res_candidates = [
            (1920, 1080), (1280, 720), (1024, 576), (800, 600), (640, 480), (640, 360), (320, 240)
        ]
        self._fps_candidates = [60, 30, 25, 24, 15]

        self._device_combo = QtWidgets.QComboBox()
        for idx in self._devices:
            self._device_combo.addItem(f"カメラ {idx}", userData=idx)
        # Clamp current index into available list
        cur_row = 0
        if current_index in self._devices:
            try:
                cur_row = self._devices.index(current_index)
            except Exception:
                cur_row = 0
        self._device_combo.setCurrentIndex(cur_row)

        self._res_combo = QtWidgets.QComboBox()
        for w, h in self._res_candidates:
            self._res_combo.addItem(f"{w} x {h}", userData=(w, h))
        self._fps_combo = QtWidgets.QComboBox()
        for f in self._fps_candidates:
            self._fps_combo.addItem(f"{f} fps", userData=f)

        self._scan_btn = QtWidgets.QPushButton("候補検出")
        self._scan_btn.clicked.connect(self._scan_support)

        form = QtWidgets.QFormLayout()
        form.addRow("デバイス", self._device_combo)
        form.addRow("解像度", self._res_combo)
        form.addRow("FPS", self._fps_combo)
        form.addRow(self._scan_btn)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(btns)

    def _scan_support(self) -> None:
        idx = self._device_combo.currentData()
        supported_res = []
        for (w, h) in self._res_candidates:
            if test_camera_mode(idx, w, h, 30):
                supported_res.append((w, h))
        # Update resolution combo (mark supported first)
        self._res_combo.clear()
        for (w, h) in supported_res + [r for r in self._res_candidates if r not in supported_res]:
            mark = "✓ " if (w, h) in supported_res else "  "
            self._res_combo.addItem(f"{mark}{w} x {h}", userData=(w, h))

        # FPS quick test at selected resolution (refresh w,h after reordering)
        w, h = self._res_combo.currentData()
        supported_fps = []
        for f in self._fps_candidates:
            if test_camera_mode(idx, w, h, f):
                supported_fps.append(f)
        self._fps_combo.clear()
        for f in supported_fps + [x for x in self._fps_candidates if x not in supported_fps]:
            mark = "✓ " if f in supported_fps else "  "
            self._fps_combo.addItem(f"{mark}{f} fps", userData=f)

    def get_selection(self) -> DeviceSelection:
        idx = int(self._device_combo.currentData())
        w, h = self._res_combo.currentData()
        f = int(self._fps_combo.currentData())
        return DeviceSelection(idx, int(w), int(h), f)


def enumerate_devices(max_devices: int = 6, consecutive_fail_limit: int = 2) -> list[int]:
    found: list[int] = []
    consecutive_fail = 0
    for i in range(max_devices):
        try:
            cap = cv2.VideoCapture(i, select_cv_backend())
            if cap.isOpened():
                found.append(i)
                consecutive_fail = 0
            else:
                consecutive_fail += 1
        finally:
            try:
                cap.release()
            except Exception:
                pass
        if consecutive_fail >= consecutive_fail_limit and found:
            break
    return found if found else [0]


def test_camera_mode(device_index: int, width: int, height: int, fps: int) -> bool:
    try:
        cap = cv2.VideoCapture(device_index, select_cv_backend())
        if not cap.isOpened():
            cap.release()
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


def select_cv_backend() -> int:
    # Prefer platform-specific backends
    if platform.system() == "Windows":
        # Media Foundation is generally better; fall back to DirectShow is handled by OpenCV
        return getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)
    if platform.system() == "Darwin":
        return getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)
    return cv2.CAP_ANY

    # ---------- Snapshot ----------
def save_snapshot(self) -> None:
    if self._last_adjusted_bgr is None:
        QtWidgets.QMessageBox.information(self, "静止画保存", "フレームがありません")
        return
    try:
        self._ensure_save_dir()
        ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
        seq = f"{self._snapshot_counter:03d}"
        filename = f"{ts}_{seq}.png"
        path = self._save_dir / filename
        # Write PNG in BGR
        ok = cv2.imwrite(str(path), self._last_adjusted_bgr)
        if not ok:
            raise RuntimeError("cv2.imwrite failed")
        self._snapshot_counter += 1
        self._settings.setValue("snapshot_counter", self._snapshot_counter)
        self.statusBar().showMessage(f"保存しました: {path}", 3000)
    except Exception as e:
        QtWidgets.QMessageBox.critical(self, "静止画保存", f"保存に失敗しました: {e}")

    def choose_save_directory(self) -> None:
        dirpath = QtWidgets.QFileDialog.getExistingDirectory(self, "保存先フォルダの選択", str(self._save_dir))
        if dirpath:
            self._save_dir = Path(dirpath)
            self._settings.setValue("save_dir", str(self._save_dir))
            self.statusBar().showMessage(f"保存先: {self._save_dir}", 3000)

    def _ensure_save_dir(self) -> None:
        self._save_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Recording ----------
    def toggle_recording(self) -> None:
        if not self._is_recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self) -> None:
        if self._last_adjusted_bgr is None:
            QtWidgets.QMessageBox.information(self, "録画", "フレームがありません")
            return
        try:
            self._ensure_save_dir()
            ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
            filename = f"{ts}.mp4"
            out_path = self._save_dir / filename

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
            self._record_toggle_action.setText("録画停止 (R)")
            self._rec_start_ms = int(time.time() * 1000)
            self._rec_timer.start()
            self.statusBar().showMessage(f"録画開始: {out_path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "録画", f"開始に失敗しました: {e}")

    def stop_recording(self) -> None:
        if not self._is_recording:
            return
        self._rec_timer.stop()
        if self._rec_worker is not None:
            self._rec_worker.stop()
            self._rec_worker.wait(3000)
            self._rec_worker = None
        self._is_recording = False
        self._record_toggle_action.setText("録画開始 (R)")
        self.statusBar().showMessage("録画停止", 3000)

    def _update_rec_status(self) -> None:
        elapsed_s = max(0, (int(time.time() * 1000) - self._rec_start_ms) // 1000)
        hh = elapsed_s // 3600
        mm = (elapsed_s % 3600) // 60
        ss = elapsed_s % 60
        self.statusBar().showMessage(f"● REC {hh:02d}:{mm:02d}:{ss:02d}")

    def _on_record_error(self, msg: str) -> None:
        QtWidgets.QMessageBox.critical(self, "録画", msg)
        self.stop_recording()

    def _on_record_finished(self) -> None:
        self.stop_recording()

    def choose_ffmpeg_path(self) -> None:
        start_dir = str(self._save_dir.parent) if self._save_dir else str(Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "FFmpeg 実行ファイルを選択", start_dir)
        if path:
            if is_executable(path):
                self._ffmpeg_path = path
                self._settings.setValue("ffmpeg_path", path)
                self.statusBar().showMessage(f"FFmpeg: {path}", 4000)
            else:
                QtWidgets.QMessageBox.warning(self, "FFmpeg", "実行ファイルではありません")


def select_encoder() -> str:
    # Try NVENC on Windows, otherwise use libx264
    if platform.system() == "Windows" and detect_encoder("h264_nvenc"):
        return "h264_nvenc"
    return "libx264"


_encoder_detection_cache: dict[str, bool] = {}


def detect_encoder(name: str) -> bool:
    if name in _encoder_detection_cache:
        return _encoder_detection_cache[name]
    try:
        ffmpeg = resolve_ffmpeg_path_default()
        out = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], stderr=subprocess.STDOUT).decode("utf-8", "ignore")
        ok = name in out
    except Exception:
        ok = False
    _encoder_detection_cache[name] = ok
    return ok


def build_ffmpeg_cmd(width: int, height: int, fps: int, output_path: str, encoder: str) -> list[str]:
    ffmpeg = resolve_ffmpeg_path_default()
    base = [
        ffmpeg,
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
    ]
    if encoder == "h264_nvenc":
        enc = ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "22", "-b:v", "0", "-preset", "p4", "-g", "60"]
    else:
        enc = ["-c:v", "libx264", "-crf", "20", "-preset", "medium", "-g", "60"]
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
        self._running = True
        try:
            self._proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception as e:
            self.error_occurred.emit(f"FFmpeg起動に失敗: {e}")
            return

        # Write frames at a steady fps, duplicating latest when needed
        try:
            interval = 1.0 / max(1, self._fps)
            next_t = time.perf_counter()
            while self._running:
                now = time.perf_counter()
                if now < next_t:
                    time.sleep(max(0.0, next_t - now))
                    continue
                # Snapshot latest frame
                with self._lock:
                    frame = None if self._latest_frame is None else self._latest_frame
                if frame is None:
                    # No frame yet; try again next tick
                    next_t += interval
                    continue
                out_frame = frame
                if out_frame.shape[1] != self._width or out_frame.shape[0] != self._height:
                    out_frame = cv2.resize(out_frame, (self._width, self._height), interpolation=cv2.INTER_AREA)
                if self._proc.stdin is None:
                    break
                try:
                    self._proc.stdin.write(out_frame.tobytes())
                except Exception as e:
                    self.error_occurred.emit(f"FFmpeg書き込みエラー: {e}")
                    break
                next_t += interval
        finally:
            # Close stdin to finalize mp4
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

    def stop(self) -> None:
        self._running = False
        # loop will exit and close ffmpeg stdin gracefully


def resolve_ffmpeg_path_default() -> str:
    # Order: user setting → PATH detection
    app = QtWidgets.QApplication.instance()
    ffmpeg_in_settings = None
    if app is not None:
        settings = QtCore.QSettings("CameraRec", "CameraRec")
        ffmpeg_in_settings = settings.value("ffmpeg_path", None)
    if ffmpeg_in_settings and is_executable(ffmpeg_in_settings):
        return ffmpeg_in_settings
    # PATH
    path = shutil.which("ffmpeg")
    if path:
        return path
    # Common Windows bundle path hint (not used on macOS dev)
    if platform.system() == "Windows":
        candidates = [
            str(Path.cwd() / "ffmpeg" / "bin" / "ffmpeg.exe"),
            str(Path.cwd() / "ffmpeg.exe"),
        ]
        for c in candidates:
            if is_executable(c):
                return c
    # Fallback & will trigger error on use
    return "ffmpeg"


def is_executable(path: str) -> bool:
    try:
        p = Path(path)
        return p.exists() and os.access(str(p), os.X_OK)
    except Exception:
        return False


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



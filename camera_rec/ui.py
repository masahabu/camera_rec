from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets


@dataclass
class ImageAdjustments:
    contrast_alpha: float = 1.0
    brightness_beta: int = 0
    gamma: float = 1.0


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


class HoverToolbar(QtWidgets.QWidget):
    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(self.backgroundRole(), QtGui.QColor(20, 20, 20, 170))
        self.setPalette(pal)

        self.setStyleSheet(
            """
            QWidget { border-radius: 10px; }
            QToolButton {
              color: white; background-color: rgba(255,255,255,28);
              border: 1px solid rgba(255,255,255,60); border-radius: 20px;
              padding: 10px 14px; font-weight: 600; font-size: 14px;
            }
            QToolButton:hover { background-color: rgba(255,255,255,40); }
            QToolButton#record { background-color: rgba(220,20,60,180); border-color: rgba(255,255,255,90); color: white; }
            QToolButton#record:disabled { background-color: rgba(220,20,60,90); }
            """
        )

        self.device_btn = QtWidgets.QToolButton(self); self.device_btn.setText("🎥 デバイス")
        self.device_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.adjust_btn = QtWidgets.QToolButton(self); self.adjust_btn.setText("🛠 調整...")
        self.adjust_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.save_btn = QtWidgets.QToolButton(self); self.save_btn.setText("📷 静止画保存")
        self.save_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.record_btn = QtWidgets.QToolButton(self); self.record_btn.setObjectName("record")
        self.record_btn.setText("⏺ 録画開始")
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

        self._opacity_eff = QtWidgets.QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity_eff)
        self._anim = QtCore.QPropertyAnimation(self._opacity_eff, b"opacity", self)
        self._anim.setDuration(140)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QtCore.QEasingCurve.Type.InOutSine)

    def set_recording(self, is_rec: bool) -> None:
        self.record_btn.setText("⏹ 録画停止" if is_rec else "⏺ 録画開始")

    def show_with_fade(self) -> None:
        if self.isVisible() and abs(self._opacity_eff.opacity() - 1.0) < 0.05:
            return
        self._anim.stop(); self._anim.setDirection(QtCore.QAbstractAnimation.Direction.Forward)
        self._anim.start(); self.show()

    def hide_with_fade(self) -> None:
        if not self.isVisible():
            return
        self._anim.stop(); self._anim.setDirection(QtCore.QAbstractAnimation.Direction.Backward)
        self.show()
        try: self._anim.finished.disconnect(self.hide)
        except Exception: pass
        self._anim.finished.connect(self.hide)
        self._anim.start()


class AdjustPanel(QtWidgets.QWidget):
    adjustments_changed = QtCore.pyqtSignal(ImageAdjustments)

    def __init__(self) -> None:
        super().__init__()
        self._alpha_slider = self._make_slider(50, 300, 100)
        self._beta_slider = self._make_slider(-100, 100, 0)
        self._gamma_slider = self._make_slider(50, 220, 100)

        self._alpha_label = QtWidgets.QLabel("コントラスト α: 1.00")
        self._beta_label = QtWidgets.QLabel("輝度 β: 0")
        self._gamma_label = QtWidgets.QLabel("ガンマ γ: 1.00")

        reset_btn = QtWidgets.QPushButton("リセット")
        reset_btn.clicked.connect(self.reset)

        grid = QtWidgets.QGridLayout(self)
        row = 0
        grid.addWidget(self._beta_label, row, 0); grid.addWidget(self._beta_slider, row, 1); row += 1
        grid.addWidget(self._alpha_label, row, 0); grid.addWidget(self._alpha_slider, row, 1); row += 1
        grid.addWidget(self._gamma_label, row, 0); grid.addWidget(self._gamma_slider, row, 1); row += 1
        grid.addWidget(reset_btn, row, 0, 1, 2)

        self._alpha_slider.valueChanged.connect(self._emit)
        self._beta_slider.valueChanged.connect(self._emit)
        self._gamma_slider.valueChanged.connect(self._emit)
        self._emit()

    @staticmethod
    def _make_slider(min_val: int, max_val: int, init_val: int) -> QtWidgets.QSlider:
        s = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        s.setRange(min_val, max_val); s.setValue(init_val)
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
        self._alpha_slider.setValue(100); self._beta_slider.setValue(0); self._gamma_slider.setValue(100)


class AdjustDialog(QtWidgets.QDialog):
    adjustments_changed = QtCore.pyqtSignal(ImageAdjustments)

    def __init__(self, parent: QtWidgets.QWidget | None, initial: ImageAdjustments) -> None:
        super().__init__(parent)
        self.setWindowTitle("調整")
        self._panel = AdjustPanel()
        self._panel._alpha_slider.setValue(int(round(initial.contrast_alpha * 100)))
        self._panel._beta_slider.setValue(int(initial.brightness_beta))
        self._panel._gamma_slider.setValue(int(round(initial.gamma * 100)))
        self._panel._emit()
        self._panel.adjustments_changed.connect(self.adjustments_changed)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._panel); layout.addWidget(btns)



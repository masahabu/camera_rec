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

from camera_rec.camera import CameraWorker
from camera_rec.dialogs import AdjustDialog, DeviceDialog, DeviceSelection, FilePathDialog
from camera_rec.ffmpeg_recorder import RecordingWorker, build_ffmpeg_cmd, select_encoder
from camera_rec.settings import AppSettings
from camera_rec.ui import (
    HoverToolbar, 
    ImageAdjustments, 
    PreviewWidget, 
    apply_adjustments, 
    build_gamma_lut
)

class PreviewWidget(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._latest_rgb: Optional[np.ndarray] = None
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setAutoFillBackground(True)
        # 背景色を黒に設定
        pal = self.palette()
        pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(0, 0, 0))
        self.setPalette(pal)

    def set_frame_bgr(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._latest_rgb = rgb
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(0, 0, 0))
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
    

class MainWindow(QtWidgets.QMainWindow):
    # ...existing code...
    def toggle_recording(self):
        print("[toggle_recording] called")
        if getattr(self, "_is_recording", False):
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        print("[start_recording] called")
        if self._is_recording:
            print("  already recording; skip")
            return
        # 保存先ディレクトリ
        save_dir = self._settings.save_directory
        save_dir = Path(save_dir) if save_dir else Path.home() / "Videos" / "CameraRec"
        save_dir.mkdir(parents=True, exist_ok=True)
        # ファイル名
        ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
        filename = f"record_{ts}.mp4"
        out_path = str(save_dir / filename)
        print(f"  out_path={out_path}")

        # プレビューサイズ・FPS
        w = self.preview.width()
        h = self.preview.height()
        fps = 30  # 固定 or 必要に応じて設定から取得
        print(f"  size={w}x{h} fps={fps}")

        # エンコーダ選択（必要ならUIや設定から取得）
        encoder = "libx264"
        print(f"  encoder={encoder}")

        # FFmpegコマンド生成
        ffmpeg_cmd = build_ffmpeg_cmd(w, h, fps, out_path, encoder)
        print(f"  ffmpeg_cmd={' '.join(ffmpeg_cmd)}")

        # ワーカー生成・開始
        self._rec_worker = RecordingWorker(w, h, fps, ffmpeg_cmd)
        self._rec_worker.error_occurred.connect(self._on_recording_error)
        self._rec_worker.start()
        print("  RecordingWorker started")
        self._is_recording = True
        self._hover_toolbar.set_recording(True)
        QtWidgets.QMessageBox.information(self, "録画", f"録画を開始しました: {out_path}")

    def stop_recording(self):
        print("[stop_recording] called")
        if not self._is_recording:
            print("  not recording; skip")
            return
        if self._rec_worker is not None:
            self._rec_worker._running = False
            self._rec_worker.wait(2000)
            self._rec_worker = None
            print("  RecordingWorker stopped")
        self._is_recording = False
        self._hover_toolbar.set_recording(False)
        QtWidgets.QMessageBox.information(self, "録画", "録画を停止しました")

    def _on_recording_error(self, msg: str):
        print(f"[_on_recording_error] {msg}")
        QtWidgets.QMessageBox.critical(self, "録画エラー", msg)
        self.stop_recording()
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Camera Rec - Preview")
        self._settings = AppSettings()
        self._is_recording = False
        self._rec_worker = None
        self._is_switching = False
        self._switch_timer: Optional[QtCore.QTimer] = None
        self._prev_camera_settings: Optional[tuple[int, int, int, int]] = None  # (dev,w,h,fps)
        self._current_adjustments = ImageAdjustments()
        self._gamma_lut = build_gamma_lut(self._current_adjustments.gamma)
        self._last_adjusted_bgr = None
        self._did_fit_window = False
        # プレビューウィジェット
        self.preview = PreviewWidget()
        self.setCentralWidget(self.preview)
        # ホバーツールバー
        self._hover_toolbar = HoverToolbar(self.preview)
        self._hover_toolbar.save_btn.clicked.connect(self.save_snapshot)
        self._hover_toolbar.record_btn.clicked.connect(self.toggle_recording)
        self._hover_toolbar.adjust_btn.clicked.connect(self.open_adjust_dialog)
        self._hover_toolbar.device_btn.clicked.connect(self.open_device_dialog)
        self._hover_toolbar.hide()
        self._hover_visible = False
        self._hover_animating = False
        # イベントフィルタと右クリックメニュー
        self.preview.installEventFilter(self)
        self._hover_toolbar.installEventFilter(self)
        self.preview.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.preview.customContextMenuRequested.connect(self._on_context_menu)
        # カメラワーカー
        self._camera = CameraWorker(parent=self)
        self._camera.frame_ready.connect(self._on_frame)
        self._camera.error_occurred.connect(self._on_camera_error)
        self._camera.start()
        # メニュー・ショートカット
        self._build_menu()
        self._install_shortcuts()
        # 切替中オーバーレイ初期化
        self._switch_overlay = None
        self._switch_anim = None
        self._init_switch_overlay()

    def choose_ffmpeg_path(self) -> None:
        current_dir = self._settings.ffmpeg_path or str(Path.home())
        new_path = FilePathDialog.get_ffmpeg_executable(self, Path(current_dir))
        if new_path:
            self._settings.ffmpeg_path = new_path
            QtWidgets.QMessageBox.information(self, "FFmpeg", f"FFmpegパスを変更しました: {new_path}")

    def open_device_dialog(self) -> None:
        w, h = self._settings.last_resolution
        current = DeviceSelection(
            device_index=self._settings.last_device_index,
            width=w,
            height=h,
            fps=self._settings.last_fps,
        )
        # 現在の稼働設定を退避
        prev_device = getattr(self._camera, "_device_index", 0) if hasattr(self, "_camera") else 0
        prev_w = getattr(self._camera, "_width", w) if hasattr(self, "_camera") else w
        prev_h = getattr(self._camera, "_height", h) if hasattr(self, "_camera") else h
        prev_fps = getattr(self._camera, "_fps", self._settings.last_fps) if hasattr(self, "_camera") else self._settings.last_fps
        self._prev_camera_settings = (int(prev_device), int(prev_w), int(prev_h), int(prev_fps))

        # 一時的にカメラを停止してデバイスプローブ時の競合を避ける
        try:
            if hasattr(self, "_camera") and self._camera is not None:
                self._camera.stop()
                self._camera.wait(1500)
        except Exception:
            pass

        dialog = DeviceDialog(self)
        dialog.set_current_selection(current)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            selection = dialog.get_selection()
            # 設定保存
            self._settings.last_device_index = selection.device_index
            self._settings.last_resolution = (selection.width, selection.height)
            self._settings.last_fps = selection.fps
            # 即時適用: 選択値で再起動
            new_device, new_w, new_h, new_fps = selection.device_index, selection.width, selection.height, selection.fps
            self._did_fit_window = False
        else:
            # キャンセル: 退避した設定で再起動
            new_device, new_w, new_h, new_fps = prev_device, prev_w, prev_h, prev_fps
        # ダイアログのバックグラウンドスレッドを確実に停止
        try:
            dialog.shutdown()
        except Exception:
            pass
        # ダイアログクローズ後にカメラを再開
        self._restart_camera(int(new_device), int(new_w), int(new_h), int(new_fps))

    def _stop_camera_safely(self, timeout_ms: int = 3000) -> None:
        cam = getattr(self, "_camera", None)
        if cam is None:
            return
        try:
            cam.stop()
            cam.wait(timeout_ms)
            if cam.isRunning():
                cam.quit()
                cam.wait(1000)
            if cam.isRunning():
                cam.terminate()
                cam.wait(1000)
        except Exception:
            pass
        self._camera = None

    def _restart_camera(self, device: int, w: int, h: int, fps: int) -> None:
        try:
            self._show_switch_overlay("切替中…")
            self._is_switching = True
        except Exception:
            self._is_switching = True
        self._stop_camera_safely()
        try:
            self._camera = CameraWorker(device_index=device, width=w, height=h, fps=fps, parent=self)
            self._camera.frame_ready.connect(self._on_frame)
            self._camera.error_occurred.connect(self._on_camera_error)
            self._camera.start()
            # タイムアウト監視（2.5秒）
            if self._switch_timer is None:
                self._switch_timer = QtCore.QTimer(self)
                self._switch_timer.setSingleShot(True)
                self._switch_timer.timeout.connect(self._on_switch_timeout)
            self._switch_timer.start(2500)
        except Exception:
            pass

    def _on_switch_timeout(self) -> None:
        # フレームが来ず切替中のまま → 元の設定にリバート
        if not self._is_switching:
            return
        prev = self._prev_camera_settings
        self._is_switching = False
        try:
            self._hide_switch_overlay()
        except Exception:
            pass
        if prev is not None:
            dev, w, h, fps = prev
            QtWidgets.QMessageBox.warning(self, "Camera", "カメラ切替に失敗しました。元の設定に戻します。")
            self._restart_camera(int(dev), int(w), int(h), int(fps))

    def choose_save_directory(self) -> None:
        current_dir = self._settings.save_directory
        new_dir = FilePathDialog.get_save_directory(self, current_dir)
        if new_dir:
            self._settings.save_directory = new_dir
            QtWidgets.QMessageBox.information(self, "保存先", f"保存先を変更しました: {new_dir}")

    def save_snapshot(self) -> None:
        if not hasattr(self, '_last_adjusted_bgr') or self._last_adjusted_bgr is None:
            QtWidgets.QMessageBox.information(self, "スナップショット", "保存できる画像がありません")
            return
        try:
            save_dir = Path.home() / "Pictures" / "CameraRec"
            save_dir.mkdir(parents=True, exist_ok=True)
            ts = QtCore.QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
            filename = f"snapshot_{ts}.png"
            path = save_dir / filename
            ok = cv2.imwrite(str(path), self._last_adjusted_bgr)
            if not ok:
                raise RuntimeError("cv2.imwrite failed")
            QtWidgets.QMessageBox.information(self, "スナップショット", f"保存しました: {path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "スナップショット", f"保存に失敗: {e}")

    # （重複定義を削除）

    def _on_context_menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        actions = [
            ("スナップショットを保存 (Space)", self.save_snapshot, "Space"),
            ("録画停止 (R)" if self._is_recording else "録画開始 (R)", self.toggle_recording, "R"),
            ("画質調整...", self.open_adjust_dialog, None),
            ("デバイス選択...", self.open_device_dialog, None),
            ("保存先ディレクトリを選択...", self.choose_save_directory, None),
            ("FFmpegパスを選択...", self.choose_ffmpeg_path, None),
            ("フルスクリーン切替 (F)", self.toggle_fullscreen, "F"),
            ("調整リセット (0)", self.reset_adjustments, "0"),
        ]
        for text, slot, shortcut in actions:
            act = menu.addAction(text)
            if shortcut:
                act.setShortcut(QtGui.QKeySequence(shortcut))
            act.triggered.connect(slot)
        menu.addSeparator()
        quit_action = menu.addAction("終了")
        quit_action.triggered.connect(self.close)
        menu.exec(self.preview.mapToGlobal(pos))
        self._show_hover_toolbar()
    def _on_hover_fade_in(self):
        self._hover_animating = False

    def _on_hover_fade_out(self):
        self._hover_visible = False
        self._hover_animating = False
        self._hover_toolbar.hide()
    # （重複定義を削除）

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _on_frame(self, frame_bgr: np.ndarray) -> None:
        adjusted = apply_adjustments(frame_bgr, self._current_adjustments, self._gamma_lut)
        self._last_adjusted_bgr = adjusted
        self.preview.set_frame_bgr(adjusted)
        if not self._did_fit_window:
            self.adjust_window_to_frame(adjusted)
        if getattr(self, "_is_switching", False):
            try:
                self._hide_switch_overlay()
            except Exception:
                pass
            self._is_switching = False
        if self._is_recording and self._rec_worker is not None:
            self._rec_worker.update_latest_frame(adjusted)

    def _on_adjustments_changed(self, adj: ImageAdjustments) -> None:
        self._current_adjustments = adj
        self._gamma_lut = build_gamma_lut(adj.gamma)


    # （重複定義を削除）


    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:  # type: ignore[override]
        if obj in (self.preview, self._hover_toolbar):
            if event.type() == QtCore.QEvent.Type.Enter:
                self._show_hover_toolbar()
                return True
            elif event.type() == QtCore.QEvent.Type.Leave:
                QtCore.QTimer.singleShot(10, self._check_hover_leave)
                return True
        return super().eventFilter(obj, event)

    def _check_hover_leave(self):
        if not self.preview.underMouse() and not self._hover_toolbar.underMouse():
            self._hide_hover_toolbar()

    # _check_mouse_positionは不要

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
        if self._hover_visible:
            return
        self._hover_visible = True
        self._hover_animating = True
        self._position_hover_toolbar()
        self._hover_toolbar.set_recording(self._is_recording)
        self._hover_toolbar.show_with_fade()
        try:
            self._hover_toolbar._anim.finished.disconnect(self._on_hover_fade_in)
        except Exception:
            pass
        self._hover_toolbar._anim.finished.connect(self._on_hover_fade_in)

    def _hide_hover_toolbar(self) -> None:
        if not self._hover_visible or self._hover_animating:
            return
        self._hover_animating = True
        self._hover_toolbar.hide_with_fade()
        try:
            self._hover_toolbar._anim.finished.disconnect(self._on_hover_fade_out)
        except Exception:
            pass
        self._hover_toolbar._anim.finished.connect(self._on_hover_fade_out)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._is_recording:
            self.stop_recording()
        self._camera.stop()
        self._camera.wait(2000)
        super().closeEvent(event)

    def _on_camera_error(self, msg: str) -> None:
        # 切替中にエラーの場合は自動的にロールバック
        if getattr(self, "_is_switching", False):
            prev = self._prev_camera_settings
            self._is_switching = False
            try:
                self._hide_switch_overlay()
            except Exception:
                pass
            if prev is not None:
                dev, w, h, fps = prev
                self._restart_camera(int(dev), int(w), int(h), int(fps))
                QtWidgets.QMessageBox.critical(self, "Camera Error", f"{msg}\n元の設定に戻しました。")
                return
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





    # （重複定義を削除）

    def open_adjust_dialog(self) -> None:
        prev = self._current_adjustments
        dialog = AdjustDialog(self, prev)
        # 設定変更時に即時反映
        dialog.adjustments_changed.connect(self._on_adjustments_changed)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            new_adjustments = dialog.get_adjustments()
            self._on_adjustments_changed(new_adjustments)

    def reset_adjustments(self) -> None:
        self._on_adjustments_changed(ImageAdjustments())

    def _init_switch_overlay(self) -> None:
        overlay = QtWidgets.QWidget(self)
        overlay.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        overlay.setAutoFillBackground(True)
        pal = overlay.palette()
        pal.setColor(overlay.backgroundRole(), QtGui.QColor(0, 0, 0, 150))
        overlay.setPalette(pal)
        layout = QtWidgets.QVBoxLayout(overlay)
        layout.setContentsMargins(24, 16, 24, 16)
        label = QtWidgets.QLabel("切替中…", overlay)
        label.setStyleSheet("color: white; font-size: 16px; font-weight: 600;")
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        overlay.hide()
        eff = QtWidgets.QGraphicsOpacityEffect(overlay)
        overlay.setGraphicsEffect(eff)
        anim = QtCore.QPropertyAnimation(eff, b"opacity", self)
        anim.setDuration(150)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QtCore.QEasingCurve.Type.InOutSine)
        self._switch_overlay = overlay
        self._switch_anim = anim
        self._position_switch_overlay()

    def _position_switch_overlay(self) -> None:
        ov = self._switch_overlay
        if not ov:
            return
        w = min(self.preview.width(), 260)
        h = 64
        x = self.preview.x() + (self.preview.width() - w) // 2
        y = self.preview.y() + (self.preview.height() - h) // 2
        ov.setGeometry(x, y, w, h)
        ov.raise_()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._position_switch_overlay()

    def _show_switch_overlay(self, message: str) -> None:
        ov = self._switch_overlay
        if ov is None:
            return
        if ov.layout() and ov.layout().count() > 0:
            item = ov.layout().itemAt(0)
            w = item.widget()
            if isinstance(w, QtWidgets.QLabel):
                w.setText(message)
        self._position_switch_overlay()
        eff = ov.graphicsEffect()
        if isinstance(eff, QtWidgets.QGraphicsOpacityEffect):
            eff.setOpacity(0.0)
        ov.show()
        try:
            self._switch_anim.stop()
        except Exception:
            pass
        self._switch_anim.setDirection(QtCore.QAbstractAnimation.Direction.Forward)
        self._switch_anim.start()

    def _hide_switch_overlay(self) -> None:
        ov = self._switch_overlay
        if ov is None or not ov.isVisible():
            return
        try:
            self._switch_anim.stop()
        except Exception:
            pass
        eff = ov.graphicsEffect()
        if isinstance(eff, QtWidgets.QGraphicsOpacityEffect):
            eff.setOpacity(0.0)
        ov.hide()


def main():
    app = QtWidgets.QApplication(sys.argv)
    # Suppress OpenCV warnings (keep errors)
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

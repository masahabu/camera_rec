## Camera Rec (USB Camera Live View & Recorder)

Minimal cross-platform development setup (target runtime: Windows 10/11).

### Features (incremental roadmap)

- Live preview with low-latency, aspect-ratio-preserving resize
- Brightness/Contrast/Gamma adjustments
- Snapshot (PNG/JPEG) save
- H.264 recording via FFmpeg (NVENC preferred, libx264 fallback)

### Prerequisites

- Python 3.11 (3.10–3.12 should work)
- pip
- FFmpeg (Windows runtime will bundle ffmpeg.exe; for development, install FFmpeg and ensure it is on PATH)

### Setup

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Run (development)

```bash
python -m camera_rec
```

### Notes

- On Windows, the app prefers Media Foundation (fallback to DirectShow). On macOS, AVFoundation is used implicitly by OpenCV.
- On macOS, the first run may prompt for Camera permission. The app preflights authorization on the main thread to avoid background-thread errors. If issues persist, grant camera access in System Settings > Privacy & Security > Camera.
- For 1080p30 raw frames, stdin bandwidth to FFmpeg is high (~186 MB/s for bgr24). This is acceptable locally; conversion to yuv420p may be offloaded to FFmpeg.

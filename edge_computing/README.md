# Edge Computing — Real-Time Sri Lankan ANPR Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![YOLOv11](https://img.shields.io/badge/YOLOv11-2--Stage%20Detection-00FFFF)
![ONNX](https://img.shields.io/badge/ONNX%20Runtime-fast--plate--ocr-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4K%20%2F%201080p%20RTSP-green)
![Raspberry Pi 5](https://img.shields.io/badge/Edge%20Ready-Raspberry%20Pi%205%20(NCNN%20FP16)-C51A4A)

A production-grade, multi-threaded **Automatic Number Plate Recognition (ANPR)** edge engine purpose-built for **Sri Lankan Department of Motor Traffic (DMT)** license plates. Designed for real-time CCTV/RTSP feeds, it combines a 2-stage YOLO detection pipeline, pinned CPU ONNX OCR, Sri Lankan DMT grammar repair, multi-frame character-level voting, an embedded live dashboard (Port `8001`), and zero-drop offline-resilient FastAPI synchronization.

---

## 1. Key Highlights

- **Smart 2-Stage Detection:** Fast 960p ROI vehicle detection (`YOLOv11n`) paired with native high-res (4K/1080p) lower-72% bumper cropping for custom steep-angle plate detection (`best.pt`), eliminating roof and windshield false positives.
- **Decoupled 3-Thread + Async Sync Architecture:** Video decoding, GPU/CPU detection, pinned 2-thread ONNX OCR, MJPEG streaming, and backend HTTP syncing run in isolated threads with strict native thread pinning (`edge_config.py`) to prevent CPU thrashing.
- **Sri Lankan DMT Grammar & Multi-Frame Voting:** Validates `3L` (`CBA-1234`), `2L` (`KA-1234`), and `OLD_NUM` (`01-99` / `100-309`) formats, repairs OCR confusion errors (`0/O`, `8/B`, `5/S`), and locks plates via weighted character-position consensus across 3–9 frames.
- **Interactive 4-Point Road Zone:** Live browser-editable road trapezoid (`RoadZoneManager`) saved per camera/video in `road_zones.json`.
- **Zero-Drop Outage Resilience:** Non-blocking `BackendAPIClient` uses idempotent UUID4 `event_id`s, exponential backoff, HTTP `429 Retry-After` handling, and automatic JSONL disk spooling (`logs/unsynced_events.jsonl`) with background replay.

---

## 2. Pipeline Architecture

```text
[RTSP / Webcam / Video]
          │
          ▼
┌──────────────────────────────────────────────────────────┐
│ Thread A: SmoothVideoSource (Low-Delay TCP / Strided)    │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│ Thread 1 (Main): 960p Resize, 1.0x Pacer & Box Extrap.   │
└──────────────┬─────────────────────────────┬─────────────┘
               │ Latest-Frame Slot           │ JPEG Stream
               ▼                             ▼
┌──────────────────────────────┐  ┌────────────────────────┐
│ Thread 2: 2-Stage AI Worker  │  │ Embedded Web UI (:8001)│
│ • Stage-1: YOLOv11n (960p)   │  │ • /video_feed (MJPEG)  │
│ • VelocityVehicleTracker     │  │ • /api/state (JSON)    │
│ • 4-Point Zone ROI Filter    │  │ • /api/zone (Live Edit)│
│ • Stage-2: Custom YOLO (4K)  │  └────────────────────────┘
└──────────────┬───────────────┘
               │ OCRFrameJob (SAMPLE / FINALIZE)
               ▼
┌──────────────────────────────────────────────────────────┐
│ Thread 3: Pinned 2-Thread CPU OCR & Voting Worker        │
│ • Deskew + LAB-CLAHE + Dark-Plate Invert + 2-Line Stitch │
│ • fast-plate-ocr (ONNX CPU) -> True char_probs           │
│ • Sri Lankan DMT Grammar & Multi-Frame Char Voting       │
│ • Optional EasyOCR Province Stamp (Once per locked plate)│
└──────────────┬─────────────────────────────┬─────────────┘
               ▼                             ▼
┌──────────────────────────────┐  ┌────────────────────────┐
│ Local Storage (anpr_pro_out) │  │ Thread 5: Backend Sync │
│ • SQLite (WAL) & CSV Log     │  │ • POST /vehicle-events │
│ • Zoomed Plate Crops (.jpg)  │  │ • JSONL Offline Spool  │
└──────────────────────────────┘  └────────────────────────┘
```

---

## 3. AI / ML Models & Computer Vision Stack

| Stage | Model / Engine | Artifact / Variant | Role |
| :--- | :--- | :--- | :--- |
| **Stage 1: Vehicle Detection** | **YOLOv11 Nano** (`ultralytics`) | `yolo11n.pt` (or `yolo11n_ncnn_model`) | Detects `CAR (2)`, `BIKE (3)`, `BUS (5)`, `TRUCK (7)` inside the 960p road ROI |
| **Stage 2: Plate Detection** | **Custom Fine-Tuned YOLO** | `finetune_steep_angle_final/weights/best.pt` | Steep-angle license plate localization on native high-res bumper crops |
| **Stage 3: Primary OCR** | **`fast-plate-ocr`** (ONNX Runtime) | `cct-xs-v1-global-model` / `cct-s-v1-global-model` | Pinned 2-thread `CPUExecutionProvider` extracting text & per-character probabilities |
| **Stage 4: Province Stamp** | **`EasyOCR`** (Optional, CPU-only) | `easyocr.Reader(["en"], gpu=False)` | Reads left-edge Sri Lankan province stamps (`WP`, `CP`, `SP`, etc.) once per locked plate |

### Custom Computer Vision & Logic Modules
- **`VelocityVehicleTracker`:** Velocity-predicted centroid (`vx`, `vy`) + IoU matching with `ENTRY` / `EXIT` direction classification.
- **Adaptive Plate Preprocessing:** Laplacian sharpness scoring, Hough-line deskewing, LAB-space CLAHE, unsharp masking, automatic dark-plate polarity inversion (`p75 < 115.0`), and horizontal two-line plate stitching (`aspect_ratio < 1.85`).
- **`ANPRStateManager`:** Character-position weighted consensus voting (`min_votes=3`, `max_votes=9`), 30-second duplicate suppression, and synchronized SQLite (WAL mode) + CSV + JPEG crop persistence.

---

## 4. Directory Structure

```text
edge_computing/
├── anpr_live_pro_2.py                  # Main 3-thread ANPR pipeline & Port 8001 Web UI
├── edge_config.py                      # Env-driven config loader (EDGE_CFG) & thread pinning
├── backend_client.py                   # Async FastAPI client + JSONL offline spooler
├── .env.example                        # Sanitized environment template
├── .env                                # Local secrets & RTSP/video source (gitignored)
├── yolo11n.pt                          # Stage-1 vehicle detector weights (gitignored)
├── finetune_steep_angle_final/weights/
│   └── best.pt                         # Stage-2 custom steep-angle plate detector (gitignored)
├── anpr_pro_output/                    # Local DB, CSV, road_zones.json & crops (gitignored)
└── logs/unsynced_events.jsonl          # Offline backend outage spool (gitignored)
```

---

## 5. Quick Start

### 1. Environment Setup
```bash
cd edge_computing
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1
# Linux / Raspberry Pi OS
source venv/bin/activate

pip install ultralytics opencv-python numpy onnxruntime fast-plate-ocr easyocr python-dotenv
```

### 2. Configure `.env`
Copy the template and set your video/RTSP source and shared FastAPI key:
```bash
cp .env.example .env
```
Key variables in `.env`:
```env
ANPR_SOURCE=rtsp://admin:password@192.168.1.50:554/Streaming/Channels/101
ANPR_OCR_MODEL=cct-s-v1-global-model
BACKEND_API_URL=http://127.0.0.1:8000
CAMERA_API_KEY=your_shared_camera_api_key
ANPR_SYNC_MODE=final
```

### 3. Run the Pipeline
```bash
python anpr_live_pro_2.py --port 8001 --hold-dashboard
```
Override the video source or OCR model via CLI without editing `.env`:
```bash
python anpr_live_pro_2.py --source "path/to/test_video.MOV" --ocr-model cct-s-v1-global-model --port 8001
```

---

## 6. Embedded Dashboard & API Endpoints (Port `8001`)

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Dark-mode Live ANPR Dashboard with KPIs, zoomed plate readout & HTML5 Canvas zone editor |
| `/video_feed` | `GET` | Live MJPEG stream (`multipart/x-mixed-replace`) with real-time overlays |
| `/api/state` | `GET` | Real-time JSON telemetry (KPIs, latest plate, last 40 events, Video/AI FPS, OCR latency) |
| `/api/zone` | `POST` | Live-updates the 4-point road polygon (`polygon`, `default`, or `full`) |
| `/latest_plate.jpg` | `GET` | High-contrast zoomed crop of the latest locked plate |
| `/crops/<filename>` | `GET` | Saved zoomed plate crop JPEGs |

---

## 7. Raspberry Pi 5 Deployment (NCNN FP16 — Zero Accuracy Loss)

For edge deployment on a **Raspberry Pi 5 (8GB + Active Cooler, 64-bit OS)** without an external NPU, export both YOLO models to **NCNN FP16** to leverage ARMv8.2 NEON hardware acceleration (~3x–4x faster than raw PyTorch `.pt` with ~0% accuracy drop):

```bash
yolo export model=yolo11n.pt format=ncnn imgsz=480 half=True
yolo export model=finetune_steep_angle_final/weights/best.pt format=ncnn imgsz=320 half=True
```

Then update `edge_computing/.env` on the Pi 5:
```env
ANPR_VEHICLE_MODEL=yolo11n_ncnn_model
ANPR_PLATE_MODEL=finetune_steep_angle_final/weights/best_ncnn_model
ANPR_OCR_MODEL=cct-s-v1-global-model
ANPR_NO_PROVINCE=true
ANPR_FORCE_CPU=true
ANPR_NATIVE_THREADS=2
ANPR_CV2_THREADS=1
ANPR_TORCH_THREADS=2
ANPR_VEH_IMGSZ=480
ANPR_DISPLAY_WIDTH=640
ANPR_DISPLAY_FPS=15.0
```
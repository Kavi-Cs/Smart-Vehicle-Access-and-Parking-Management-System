"""
anpr_server.py
Built directly on the proven anpr_server_2.py detection & streaming pipeline,
upgraded with:
1. Inner Plate Extractor (isolates white/yellow plate rectangle from grille/emblems)
2. 0.55s Lane-Grouped Best-Read Window (picks closest/sharpest read & merges ByteTrack splits)
3. Sri Lankan Province & 2/3-Letter Series Auto-Correction
4. Padded Lanczos4 grayscale preprocessing (prevents edge-character clipping & 3->8 / 8->0 distortion)
"""

from ultralytics import YOLO
import cv2
import numpy as np
import torch
import os
import re
import time
import base64
import threading
import queue
import asyncio
import itertools
from collections import deque
from difflib import SequenceMatcher
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn
import easyocr

# ============================== CONFIG ==============================
MODEL_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle_final\weights\best.pt"
VIDEO_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_43_IMG_0146.MOV"
LOOP_VIDEO = True

OUTPUT_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\plate_crops"
DEBUG_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\ocr_debug"
os.makedirs(OUTPUT_CROPS_DIR, exist_ok=True)
os.makedirs(DEBUG_CROPS_DIR, exist_ok=True)

# --- GPU setup ---
CUDA_AVAILABLE = torch.cuda.is_available()
YOLO_DEVICE = 0 if CUDA_AVAILABLE else "cpu"
HALF_PRECISION = CUDA_AVAILABLE
OCR_GPU = CUDA_AVAILABLE
if not CUDA_AVAILABLE:
    print("[WARNING] CUDA not available — running on CPU. Activate .\\venv\\Scripts\\activate to use RTX 3050 GPU!")

# --- ROI: exact working polygon from anpr_server_2.py ---
ROI_POLYGON_NORM = np.array([
    [0.08, 0.97],
    [0.92, 0.97],
    [0.75, 0.32],
    [0.25, 0.32],
], dtype=np.float32)

# Exact working detection parameters from anpr_server_2.py
INFERENCE_IMGSZ = 640
CONF_THRESHOLD = 0.22
LINE_Y_RATIO = 0.68
CAPTURE_BAND_PX = 180
CROP_PADDING_RATIO = 0.16

# --- License plate geometry filter (supports both 1-line & 2-line SL plates) ---
ASPECT_RATIO_MIN = 0.75
ASPECT_RATIO_MAX = 6.5
MAX_BOX_WIDTH_RATIO = 0.16
MAX_BOX_HEIGHT_RATIO = 0.16

# --- OCR & Lane-Window Aggregation config ---
OCR_QUEUE_MAXSIZE = 30
MAX_OCR_ATTEMPTS = 8
OCR_UPSCALE_WIDTH = 480
BEST_READ_WINDOW_SEC = 0.55     # collects reads for 0.55s as vehicle approaches, then emits the best one
LANE_BUCKET_DIVISOR = 6         # divides frame width into 6 lane buckets to group split track IDs
DEDUP_COOLDOWN_SEC = 5.0
DEDUP_SIMILARITY = 0.78

# --- Streaming / display ---
STREAM_WIDTH = 1280
STREAM_HEIGHT = 720
STREAM_JPEG_QUALITY = 85
STREAM_SERVE_FPS = 30

# --- Site identity ---
CAMERA_ID = "CAM-01"
DEVICE_ID = "RPI-01"

VALID_SL_PROVINCES = {"WP", "CP", "SP", "NP", "EP", "NW", "NC", "UV", "SG"}

def _normalize_plate_key(text: str) -> str:
    return re.sub(r'[\s\-]', '', text.upper())

REGISTERED_PLATES = {
    "CAB 6789": "Student — Faculty of Engineering",
    "WP CAA 1234": "Staff — Administration",
    "65 SRI 1234": "Staff — Vintage registered vehicle",
}
REGISTERED_PLATES_NORM = {_normalize_plate_key(k): v for k, v in REGISTERED_PLATES.items()}

def classify_plate(plate_text: str):
    key = _normalize_plate_key(plate_text)
    if key in REGISTERED_PLATES_NORM:
        return "Registered", "Authorized"
    return "Not Registered", "Unauthorized"

PLATE_PATTERNS = [
    re.compile(r'^[A-Z]{2,3}[\s\-]?\d{4}$'),
    re.compile(r'^(WP|CP|SP|NP|EP|NW|NC|UV|SG)[\s\-][A-Z]{2,3}[\s\-]?\d{4}$'),
    re.compile(r'^\d{2,3}[\s\-]?SRI[\s\-]?\d{4}$'),
]
# ======================================================================


frame_lock = threading.Lock()
latest_jpeg_bytes: bytes | None = None

event_queue: "queue.Queue[dict]" = queue.Queue(maxsize=200)
event_id_counter = itertools.count(1048)

events_history: list[dict] = []
events_history_lock = threading.Lock()
MAX_HISTORY = 1000

recent_emitted: list[tuple[float, str, str, int]] = []  # (time, compact_plate, direction, lane_id)
recent_emitted_lock = threading.Lock()

shutdown_event = threading.Event()
connected_clients: list[WebSocket] = []


def is_duplicate_vehicle(plate_text: str, direction: str, lane_id: int) -> bool:
    """Suppresses duplicates within 5s if either the plate text is >=78% similar
    OR it's the exact same lane+direction within 2.2 seconds."""
    now = time.time()
    compact = _normalize_plate_key(plate_text)
    with recent_emitted_lock:
        recent_emitted[:] = [item for item in recent_emitted if (now - item[0]) < DEDUP_COOLDOWN_SEC]
        for prev_ts, prev_plate, prev_dir, prev_lane in recent_emitted:
            if prev_dir != direction:
                continue
            if SequenceMatcher(None, compact, prev_plate).ratio() >= DEDUP_SIMILARITY:
                return True
            if prev_lane == lane_id and (now - prev_ts) < 2.2:
                return True
        recent_emitted.append((now, compact, direction, lane_id))
        return False


def append_to_history(event: dict):
    with events_history_lock:
        events_history.append(event)
        if len(events_history) > MAX_HISTORY:
            del events_history[0: len(events_history) - MAX_HISTORY]


def build_vehicle_event(plate_text, confidence, direction_raw, crop_bgr):
    event_id = f"EVT-{next(event_id_counter)}"
    registration, authorization = classify_plate(plate_text)
    direction = "ENTRY" if direction_raw == "IN" else "EXIT"

    crop_b64 = None
    if crop_bgr is not None and crop_bgr.size > 0:
        ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            crop_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    return {
        "id": event_id,
        "plate": plate_text,
        "time": datetime.now().strftime("%H:%M:%S"),
        "camera": CAMERA_ID,
        "device": DEVICE_ID,
        "confidence": round(confidence * 100, 1),
        "direction": direction,
        "registration": registration,
        "authorization": authorization,
        "crop_image": crop_b64,
    }


def emit_best_vehicle_event(best: dict):
    plate_text = best["text"]
    direction = best["direction"]
    lane_id = best["lane_id"]

    if is_duplicate_vehicle(plate_text, direction, lane_id):
        print(f"[DEDUP] Suppressed duplicate '{plate_text}' ({direction}, lane={lane_id})")
        return

    event = build_vehicle_event(plate_text, best["conf"], direction, best["crop"])
    append_to_history(event)
    try:
        event_queue.put_nowait(event)
    except queue.Full:
        try:
            event_queue.get_nowait()
        except queue.Empty:
            pass
        event_queue.put_nowait(event)
    print(f"[CAPTURED] {event['id']} | {plate_text} | {direction} | conf={event['confidence']}% | reads={best['votes']}")


# ==========================================================================
# INNER PLATE EXTRACTOR (isolates white/yellow plate from car grille/logos)
# ==========================================================================
def extract_inner_plate(bumper_crop: np.ndarray) -> np.ndarray:
    """Finds the bright white or yellow license plate rectangle inside a vehicle
    front/rear crop so car brand emblems (Honda H, Suzuki S) and dark grilles
    are stripped before OCR."""
    h, w = bumper_crop.shape[:2]
    if h < 18 or w < 36:
        return bumper_crop

    lab = cv2.cvtColor(bumper_crop, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # White plates: bright L channel, low color deviation around 128
    white_mask = (L > 140) & (np.abs(A.astype(np.int16) - 128) < 22) & (np.abs(B.astype(np.int16) - 128) < 24)
    # Yellow plates: bright L channel, strong positive B channel (yellow)
    yellow_mask = (L > 125) & (B > 145)

    plate_mask = np.where(white_mask | yellow_mask, 255, 0).astype(np.uint8)

    # Close dark character strokes inside the plate into one solid rectangle
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    plate_mask = cv2.morphologyEx(plate_mask, cv2.MORPH_CLOSE, close_kernel)
    plate_mask = cv2.morphologyEx(plate_mask, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(plate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_rect = None
    best_score = -1.0

    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / max(ch, 1)
        if cw < w * 0.28 or cw > w * 0.96:
            continue
        if ch < h * 0.16 or ch > h * 0.85:
            continue
        if aspect < 1.15 or aspect > 6.5:
            continue

        # Prefer blobs located in the lower-middle part of the bumper crop
        # (car emblems sit near the top edge y < 0.35*h)
        cy_norm = (cy + ch / 2.0) / h
        pos_weight = 1.3 if cy_norm >= 0.35 else 0.7
        score = (cw * ch) * pos_weight
        if score > best_score:
            best_score = score
            best_rect = (cx, cy, cw, ch)

    if best_rect is not None:
        cx, cy, cw, ch = best_rect
        pad_x = max(4, int(cw * 0.10))
        pad_y = max(4, int(ch * 0.16))
        nx1 = max(0, cx - pad_x)
        ny1 = max(0, cy - pad_y)
        nx2 = min(w, cx + cw + pad_x)
        ny2 = min(h, cy + ch + pad_y)
        inner = bumper_crop[ny1:ny2, nx1:nx2]
        if inner.size > 0:
            return inner

    # Safe fallback: if crop is tall (includes upper grille/windshield), trim top 22%
    if h > w * 0.62:
        trimmed = bumper_crop[int(h * 0.22):, :]
        if trimmed.size > 0:
            return trimmed

    return bumper_crop


# ==========================================================================
# ASYNC OCR WORKER WITH 0.55s LANE-GROUPED BEST-READ WINDOW
# ==========================================================================
class OCRWorker:
    def __init__(self, gpu=True):
        print(f"Loading EasyOCR model (gpu={gpu})...")
        self.reader = easyocr.Reader(['en'], gpu=gpu)
        self.task_queue: "queue.Queue[tuple]" = queue.Queue(maxsize=OCR_QUEUE_MAXSIZE)
        self.lock = threading.Lock()
        self.track_best_text: dict[int, str] = {}
        # Active lane windows: {(lane_id, direction): {"start_time": float, "track_ids": set, "reads": list}}
        self.active_windows: dict[tuple[int, str], dict] = {}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)

    def start(self):
        self.thread.start()
        print("OCR worker thread started.")

    def submit(self, track_id: int, crop: np.ndarray, direction: str, lane_id: int):
        try:
            self.task_queue.put_nowait((track_id, crop, direction, lane_id))
        except queue.Full:
            pass

    def _preprocess_for_ocr(self, crop: np.ndarray):
        """Natural Lanczos4 upscale + gentle CLAHE + 16px border so EasyOCR
        never clips edge characters or distorts 3/8/0 curves."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape
        if w < OCR_UPSCALE_WIDTH:
            scale = OCR_UPSCALE_WIDTH / max(w, 1)
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4)

        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 16px neutral padding helps CRAFT detector catch first & last characters cleanly
        padded = cv2.copyMakeBorder(enhanced, 16, 16, 16, 16, cv2.BORDER_REPLICATE)

        binarized = cv2.adaptiveThreshold(
            padded, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 35, 11
        )
        return padded, binarized

    def _normalize_sl_plate(self, text: str) -> str | None:
        cleaned = re.sub(r'[^A-Z0-9\s\-]', '', text.upper()).strip()
        compact = re.sub(r'[\s\-]+', '', cleaned)
        if len(compact) < 6 or len(compact) > 9:
            return None

        digit_to_letter = {'0': 'O', '1': 'I', '8': 'B', '5': 'S', '2': 'Z', '6': 'G'}
        letter_to_digit = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'B': '8', 'S': '5', 'Z': '2', 'G': '6'}

        # Vintage SRI format: e.g. 65 SRI 1234
        if "SRI" in compact:
            parts = compact.split("SRI")
            if len(parts) == 2:
                left = ''.join(letter_to_digit.get(c, c) for c in parts[0])
                right = ''.join(letter_to_digit.get(c, c) for c in parts[1])
                if left.isdigit() and right.isdigit() and len(left) in (2, 3) and len(right) == 4:
                    return f"{left} SRI {right}"
            return None

        # Modern Sri Lankan format: [optional valid 2-letter province] + 2-3 letters + 4 digits
        tail_digits = ''.join(letter_to_digit.get(c, c) for c in compact[-4:])
        head_raw = compact[:-4]
        head_letters = ''.join(digit_to_letter.get(c, c) for c in head_raw)

        if tail_digits.isdigit() and head_letters.isalpha():
            if len(head_letters) in (2, 3):
                return f"{head_letters} {tail_digits}"

            if len(head_letters) == 4:
                prov = head_letters[:2]
                if prov in VALID_SL_PROVINCES:
                    return f"{prov} {head_letters[2:]} {tail_digits}"
                # Single stray emblem/province char before a 3-letter series (e.g. HCAF -> CAF)
                return f"{head_letters[1:]} {tail_digits}"

            if len(head_letters) == 5:
                prov = head_letters[:2]
                series = head_letters[2:]
                if prov in VALID_SL_PROVINCES:
                    return f"{prov} {series} {tail_digits}"
                return f"{series} {tail_digits}"

        for candidate in [cleaned, compact, re.sub(r'\s+', '-', cleaned)]:
            for pattern in PLATE_PATTERNS:
                if pattern.match(candidate):
                    return cleaned

        return None

    def _try_ocr_variant(self, image: np.ndarray):
        ocr_results = self.reader.readtext(
            image,
            detail=1,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- '
        )
        if not ocr_results:
            return None, 0.0

        # Filter tiny ultra-low-confidence fragments
        valid_boxes = [item for item in ocr_results if item[2] >= 0.15]
        if not valid_boxes:
            valid_boxes = ocr_results

        def sort_key(item):
            bbox, _, _ = item
            top_left = bbox[0]
            return (round(top_left[1] / 14), top_left[0])

        sorted_results = sorted(valid_boxes, key=sort_key)
        joined_text = " ".join(text for (_, text, _) in sorted_results)
        avg_conf = sum(conf for (_, _, conf) in sorted_results) / len(sorted_results)

        validated = self._normalize_sl_plate(joined_text)
        return validated, avg_conf

    def _flush_mature_windows(self, force_all: bool = False):
        now = time.time()
        to_emit = []
        with self.lock:
            expired_keys = [
                key for key, win in self.active_windows.items()
                if force_all or (now - win["start_time"]) >= BEST_READ_WINDOW_SEC
            ]
            for key in expired_keys:
                win = self.active_windows.pop(key)
                reads = win["reads"]
                if not reads:
                    continue
                # Pick the highest-scoring read (larger plate area + higher OCR confidence)
                best = max(reads, key=lambda r: r["score"])
                best["votes"] = len(reads)
                for tid in win["track_ids"]:
                    self.track_best_text[tid] = best["text"]
                to_emit.append(best)

        for best in to_emit:
            emit_best_vehicle_event(best)

    def _worker_loop(self):
        while not self.stop_event.is_set():
            try:
                track_id, raw_crop, direction, lane_id = self.task_queue.get(timeout=0.15)
            except queue.Empty:
                self._flush_mature_windows(force_all=False)
                continue

            try:
                if raw_crop.size == 0:
                    self._flush_mature_windows(force_all=False)
                    continue

                # Step 1: Isolate the white/yellow plate rectangle from grille/emblems
                plate_crop = extract_inner_plate(raw_crop)
                plate_area = plate_crop.shape[0] * plate_crop.shape[1]

                # Step 2: Preprocess cleanly and run OCR
                padded_gray, binarized = self._preprocess_for_ocr(plate_crop)
                best_text, best_conf = self._try_ocr_variant(padded_gray)
                if best_text is None:
                    best_text, best_conf = self._try_ocr_variant(binarized)

                if best_text:
                    # Score prioritizes larger (closer) plates + higher OCR confidence
                    score = (plate_area ** 0.5) * max(best_conf, 0.12)
                    key = (lane_id, direction)
                    with self.lock:
                        win = self.active_windows.get(key)
                        if win is None:
                            win = {
                                "start_time": time.time(),
                                "track_ids": set(),
                                "reads": [],
                            }
                            self.active_windows[key] = win
                        win["track_ids"].add(track_id)
                        win["reads"].append({
                            "text": best_text,
                            "conf": best_conf,
                            "score": score,
                            "crop": plate_crop,
                            "direction": direction,
                            "lane_id": lane_id,
                        })
                        # Show tentative best label on live bounding box immediately
                        current_best = max(win["reads"], key=lambda r: r["score"])
                        self.track_best_text[track_id] = current_best["text"]

                    print(f"[OCR-CAND] ID {track_id} (lane={lane_id}, {direction}) -> '{best_text}' (conf={best_conf:.2f})")

            except Exception as e:
                print(f"[OCR] Error processing ID {track_id}: {e}")

            self._flush_mature_windows(force_all=False)

        self._flush_mature_windows(force_all=True)

    def get_label(self, track_id: int) -> str | None:
        with self.lock:
            return self.track_best_text.get(track_id)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5.0)


def build_roi_mask_from_norm(frame_shape, polygon_norm):
    h, w = frame_shape[:2]
    polygon_px = (polygon_norm * np.array([w, h])).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon_px], 255)
    return mask, polygon_px


def apply_roi_mask(frame, mask):
    return cv2.bitwise_and(frame, frame, mask=mask)


def passes_plate_geometry(x1, y1, x2, y2, frame_width, frame_height):
    box_w = x2 - x1
    box_h = y2 - y1
    if box_h <= 4 or box_w <= 8:
        return False
    aspect_ratio = box_w / box_h
    if aspect_ratio < ASPECT_RATIO_MIN or aspect_ratio > ASPECT_RATIO_MAX:
        return False
    if box_w > frame_width * MAX_BOX_WIDTH_RATIO:
        return False
    if box_h > frame_height * MAX_BOX_HEIGHT_RATIO:
        return False
    return True


def infer_direction(position_history):
    if len(position_history) < 2:
        return "IN"
    delta = position_history[-1] - position_history[0]
    return "IN" if delta > 0 else "OUT"


# ==========================================================================
# VISION THREAD — exact smooth loop from anpr_server_2.py
# ==========================================================================
def vision_loop(ocr_worker: OCRWorker):
    global latest_jpeg_bytes

    model = YOLO(MODEL_PATH)

    dummy = np.zeros((INFERENCE_IMGSZ, INFERENCE_IMGSZ, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=INFERENCE_IMGSZ, device=YOLO_DEVICE, half=HALF_PRECISION, verbose=False)

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    step_frames = 2 if source_fps >= 50.0 else 1
    target_interval = step_frames / source_fps

    line_y = int(frame_height * LINE_Y_RATIO)
    zone_top = line_y - CAPTURE_BAND_PX
    zone_bottom = line_y + CAPTURE_BAND_PX

    roi_mask, roi_polygon_px = build_roi_mask_from_norm((frame_height, frame_width), ROI_POLYGON_NORM)

    track_position_history = {}
    ocr_attempt_counts = {}

    print(f"[Vision] Device: {'CUDA:0' if CUDA_AVAILABLE else 'CPU'} | half={HALF_PRECISION}")
    print(f"[Vision] Source: {frame_width}x{frame_height} @ {source_fps:.2f} FPS (step={step_frames})")
    print(f"[Vision] Capture zone: y=[{zone_top}, {zone_bottom}] | imgsz={INFERENCE_IMGSZ} | conf={CONF_THRESHOLD}")

    while not shutdown_event.is_set():
        loop_start = time.perf_counter()

        if step_frames > 1:
            cap.grab()

        ret, frame = cap.read()
        if not ret:
            if LOOP_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                track_position_history.clear()
                ocr_attempt_counts.clear()
                continue
            else:
                break

        masked_frame = apply_roi_mask(frame, roi_mask)

        results = model.track(
            masked_frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=INFERENCE_IMGSZ,
            conf=CONF_THRESHOLD,
            device=YOLO_DEVICE,
            half=HALF_PRECISION,
            verbose=False,
        )

        annotated = frame.copy()
        cv2.line(annotated, (0, line_y), (frame_width, line_y), (0, 0, 255), 3)
        cv2.line(annotated, (0, zone_top), (frame_width, zone_top), (0, 165, 255), 2)
        cv2.line(annotated, (0, zone_bottom), (frame_width, zone_bottom), (0, 165, 255), 2)
        cv2.polylines(annotated, [roi_polygon_px], isClosed=True, color=(255, 200, 0), thickness=2)

        boxes_obj = results[0].boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            boxes = boxes_obj.xyxy.cpu().numpy()
            confs = boxes_obj.conf.cpu().numpy()
            if boxes_obj.id is not None:
                track_ids = boxes_obj.id.cpu().numpy().astype(int)
            else:
                track_ids = np.arange(len(boxes)) + 90000

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = box.astype(int)

                if not passes_plate_geometry(x1, y1, x2, y2, frame_width, frame_height):
                    continue

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                lane_id = int((center_x / max(frame_width, 1)) * LANE_BUCKET_DIVISOR)

                plate_label = ocr_worker.get_label(track_id)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
                label = plate_label if plate_label else f"ID:{track_id} {conf:.2f}"
                label_color = (0, 255, 255) if plate_label else (0, 255, 0)
                cv2.putText(annotated, label, (x1, max(25, y1 - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, label_color, 2)

                history = track_position_history.setdefault(track_id, deque(maxlen=6))
                history.append(center_y)

                in_zone = zone_top <= center_y <= zone_bottom
                attempts_so_far = ocr_attempt_counts.get(track_id, 0)

                if in_zone and attempts_so_far < MAX_OCR_ATTEMPTS:
                    direction = infer_direction(history)

                    pad_x = int((x2 - x1) * CROP_PADDING_RATIO)
                    pad_y = int((y2 - y1) * CROP_PADDING_RATIO)
                    px1 = max(0, x1 - pad_x)
                    py1 = max(0, y1 - pad_y)
                    px2 = min(frame_width, x2 + pad_x)
                    py2 = min(frame_height, y2 + pad_y)
                    crop = frame[py1:py2, px1:px2]

                    if crop.size > 0:
                        ocr_worker.submit(track_id, crop, direction, lane_id)
                        ocr_attempt_counts[track_id] = attempts_so_far + 1

        display_frame = cv2.resize(
            annotated, (STREAM_WIDTH, STREAM_HEIGHT), interpolation=cv2.INTER_AREA
        )
        ok, buf = cv2.imencode(
            ".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY]
        )
        if ok:
            with frame_lock:
                latest_jpeg_bytes = buf.tobytes()

        elapsed = time.perf_counter() - loop_start
        if elapsed < target_interval:
            time.sleep(target_interval - elapsed)

    cap.release()
    print("[Vision] Thread stopped.")


# ==========================================================================
# FASTAPI APP
# ==========================================================================
app = FastAPI(title="ANPR Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ocr_worker = OCRWorker(gpu=OCR_GPU)
vision_thread: threading.Thread | None = None


@app.on_event("startup")
async def startup_event():
    global vision_thread
    ocr_worker.start()
    vision_thread = threading.Thread(target=vision_loop, args=(ocr_worker,), daemon=True)
    vision_thread.start()
    asyncio.create_task(broadcast_worker())
    print("[Server] Vision thread, OCR thread, and broadcast task started.")


@app.on_event("shutdown")
async def shutdown_event_handler():
    shutdown_event.set()
    ocr_worker.stop()
    if vision_thread is not None:
        vision_thread.join(timeout=5.0)
    print("[Server] Shutdown complete.")


async def broadcast_json(data: dict):
    dead = []
    for ws in connected_clients:
        try:
            await ws.send_json(data)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in connected_clients:
            connected_clients.remove(ws)


async def broadcast_worker():
    loop = asyncio.get_event_loop()
    while True:
        event = await loop.run_in_executor(None, event_queue.get)
        await broadcast_json(event)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    print(f"[WS] Client connected. Total: {len(connected_clients)}")
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        if websocket in connected_clients:
            connected_clients.remove(websocket)
        print(f"[WS] Client disconnected. Total: {len(connected_clients)}")


@app.get("/api/events")
async def get_events(limit: int = 500):
    with events_history_lock:
        snapshot = list(reversed(events_history))[:limit]
    return snapshot


async def mjpeg_generator():
    boundary = b"--frame\r\n"
    interval = 1.0 / STREAM_SERVE_FPS
    while True:
        with frame_lock:
            frame_bytes = latest_jpeg_bytes
        if frame_bytes is not None:
            yield (
                boundary
                + b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )
        await asyncio.sleep(interval)


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "clients_connected": len(connected_clients),
        "cuda_available": CUDA_AVAILABLE,
        "events_in_history": len(events_history),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
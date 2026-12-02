"""
anpr_server.py
3-Stage Pure YOLOv11n Sri Lankan ANPR Pipeline (v3.2 — Tight Zoom + Agnostic NMS):
1. Stage 1 YOLOv11n (finetune_steep_angle_final): Steep-angle Plate Region + ByteTrack
2. Stage 2 YOLOv11n (train/weights/best.pt): Strips bumper/grille & zooms into the plate
   with generous left (26%) and right (32%) margins so zero characters clip
3. Stage 3 YOLOv11n (sl_char_reader_pro): Raw RGB Inference with agnostic_nms=True
   (eliminates duplicate overlapping boxes like A+F on the same character)
4. Locked per-track direction resolution + global cross-direction plate dedup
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
from collections import deque, defaultdict
from difflib import SequenceMatcher
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn

# ============================== CONFIG ==============================
STAGE1_MODEL_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle_final\weights\best.pt"
STAGE2_TIGHT_PLATE_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\train\weights\best.pt"
STAGE3_CHAR_MODEL_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\sl_char_reader_pro\weights\best.pt"

VIDEO_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_43_IMG_0146.MOV"
LOOP_VIDEO = True
PLAYBACK_SPEED = 1.0

OUTPUT_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\plate_crops"
DEBUG_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\ocr_debug"
os.makedirs(OUTPUT_CROPS_DIR, exist_ok=True)
os.makedirs(DEBUG_CROPS_DIR, exist_ok=True)
SAVE_DEBUG_IMAGES = True

CUDA_AVAILABLE = torch.cuda.is_available()
YOLO_DEVICE = 0 if CUDA_AVAILABLE else "cpu"
HALF_PRECISION = CUDA_AVAILABLE
if not CUDA_AVAILABLE:
    print("[WARNING] CUDA not available — running on CPU.")

ROI_POLYGON_NORM = np.array([
    [0.08, 0.97],
    [0.92, 0.97],
    [0.75, 0.32],
    [0.25, 0.32],
], dtype=np.float32)

INFERENCE_IMGSZ = 640
CONF_THRESHOLD = 0.22
LINE_Y_RATIO = 0.70
CAPTURE_BAND_PX = 165

# --- Stage 1 Region Padding ---
STAGE1_PAD_X = 0.28
STAGE1_PAD_Y = 0.22

# --- Stage 2 Tight Plate Zoom Padding (strips bumper/grille, keeps full plate) ---
TIGHT_PLATE_IMGSZ = 320
TIGHT_PLATE_CONF = 0.25
TIGHT_PAD_LEFT = 0.26
TIGHT_PAD_RIGHT = 0.32
TIGHT_PAD_Y = 0.16

# --- Stage 3 Character Reader ---
CHAR_IMGSZ = 416
CHAR_CONF_THRESHOLD = 0.20
CHAR_IOU_NMS = 0.42
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

ASPECT_RATIO_MIN = 0.75
ASPECT_RATIO_MAX = 6.5
MAX_BOX_WIDTH_RATIO = 0.16
MAX_BOX_HEIGHT_RATIO = 0.16

OCR_QUEUE_MAXSIZE = 48
MAX_OCR_ATTEMPTS = 12
BEST_READ_WINDOW_SEC = 0.85
LANE_BUCKET_DIVISOR = 6
DEDUP_COOLDOWN_SEC = 6.0
DEDUP_SIMILARITY = 0.75

MIN_DIRECTION_DISPLACEMENT_PX = 28
CROSS_DIRECTION_DEDUP_SEC = 8.0

STREAM_WIDTH = 1280
STREAM_HEIGHT = 720
STREAM_JPEG_QUALITY = 85
STREAM_SERVE_FPS = 30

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
# ======================================================================


frame_lock = threading.Lock()
latest_jpeg_bytes: bytes | None = None

event_queue: "queue.Queue[dict]" = queue.Queue(maxsize=200)
event_id_counter = itertools.count(1048)

events_history: list[dict] = []
events_history_lock = threading.Lock()
MAX_HISTORY = 1000

recent_emitted: list[tuple[float, str, str, int]] = []
recent_emitted_lock = threading.Lock()

shutdown_event = threading.Event()
connected_clients: list[WebSocket] = []


def is_duplicate_vehicle(plate_text: str, direction: str, lane_id: int) -> bool:
    now = time.time()
    compact = _normalize_plate_key(plate_text)
    tail4 = compact[-4:] if len(compact) >= 4 else compact
    window = max(DEDUP_COOLDOWN_SEC, CROSS_DIRECTION_DEDUP_SEC)

    with recent_emitted_lock:
        recent_emitted[:] = [item for item in recent_emitted if (now - item[0]) < window]

        for prev_ts, prev_plate, prev_dir, prev_lane in recent_emitted:
            similar = SequenceMatcher(None, compact, prev_plate).ratio() >= DEDUP_SIMILARITY
            same_tail = len(tail4) == 4 and prev_plate.endswith(tail4)

            if (similar or same_tail) and prev_dir != direction and (now - prev_ts) < CROSS_DIRECTION_DEDUP_SEC:
                return True

            if similar and (now - prev_ts) < DEDUP_COOLDOWN_SEC:
                return True

            if prev_lane == lane_id and prev_dir == direction and (now - prev_ts) < 2.6:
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
        ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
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


def _decompose_sl_plate(plate: str):
    tokens = plate.split()
    if "SRI" in tokens and len(tokens) == 3:
        return ("SRI", "", tokens[0], tokens[2])
    if len(tokens) == 3 and tokens[0] in VALID_SL_PROVINCES:
        return ("MODERN", tokens[0], tokens[1], tokens[2])
    if len(tokens) == 2:
        return ("MODERN", "", tokens[0], tokens[1])
    return ("RAW", "", plate, "")


def vote_best_plate(reads: list[dict]) -> dict:
    best_visual = max(reads, key=lambda r: r["score"])

    if len(reads) == 1:
        res = dict(best_visual)
        res["votes"] = 1
        return res

    decomposed = [(r, _decompose_sl_plate(r["text"])) for r in reads]
    sri_items = [(r, d) for (r, d) in decomposed if d[0] == "SRI"]
    modern_items = [(r, d) for (r, d) in decomposed if d[0] == "MODERN"]

    if len(sri_items) > len(modern_items):
        scores_by_text = defaultdict(float)
        for r, _ in sri_items:
            scores_by_text[r["text"]] += r["score"]
        winner_text = max(scores_by_text.items(), key=lambda kv: kv[1])[0]
        res = dict(best_visual)
        res["text"] = winner_text
        res["votes"] = len(reads)
        return res

    if not modern_items:
        res = dict(best_visual)
        res["votes"] = len(reads)
        return res

    digit_votes = [defaultdict(float) for _ in range(4)]
    for r, (_, _, _, digits) in modern_items:
        if len(digits) == 4:
            for i, ch in enumerate(digits):
                digit_votes[i][ch] += r["score"]

    voted_digits = "".join(
        max(dv.items(), key=lambda kv: kv[1])[0] if dv else best_visual["text"][-4:][i]
        for i, dv in enumerate(digit_votes)
    )

    len_votes = defaultdict(float)
    for r, (_, _, series, _) in modern_items:
        if len(series) in (2, 3):
            w_len = 1.40 if len(series) == 3 else 1.0
            len_votes[len(series)] += r["score"] * w_len

    target_series_len = max(len_votes.items(), key=lambda kv: kv[1])[0] if len_votes else 3
    matching_series = [(r, series) for (r, (_, _, series, _)) in modern_items if len(series) == target_series_len]

    if matching_series:
        series_votes = [defaultdict(float) for _ in range(target_series_len)]
        for r, series in matching_series:
            for i, ch in enumerate(series):
                series_votes[i][ch] += r["score"]
        voted_series = "".join(max(sv.items(), key=lambda kv: kv[1])[0] for sv in series_votes)
    else:
        voted_series = best_visual["text"].split()[-2]

    prov_votes = defaultdict(float)
    prov_count = 0
    for r, (_, prov, _, _) in modern_items:
        if prov in VALID_SL_PROVINCES:
            prov_votes[prov] += r["score"]
            prov_count += 1

    voted_prov = ""
    if prov_votes and (prov_count >= 2 or max(r["conf"] for r, (_, p, _, _) in modern_items if p) >= 0.55):
        voted_prov = max(prov_votes.items(), key=lambda kv: kv[1])[0]

    final_plate = f"{voted_prov} {voted_series} {voted_digits}".strip()
    max_conf = max(r["conf"] for r in reads)

    full_len_reads = [r for r in reads if len(r["text"].replace(" ", "")) >= len(final_plate.replace(" ", ""))]
    best_crop_read = max(full_len_reads or reads, key=lambda r: r["score"])

    res = dict(best_crop_read)
    res["text"] = final_plate
    res["conf"] = max_conf
    res["votes"] = len(reads)
    return res


class CascadePlateReaderWorker:
    def __init__(self, tight_plate_model_path: str, char_model_path: str, device=0, half=True):
        print(f"Loading Stage-2 Tight Plate Detector: {tight_plate_model_path}")
        self.tight_plate_model = YOLO(tight_plate_model_path)

        print(f"Loading Stage-3 SL Character Reader: {char_model_path}")
        self.char_model = YOLO(char_model_path)

        self.device = device
        self.half = half

        dummy_s2 = np.zeros((TIGHT_PLATE_IMGSZ, TIGHT_PLATE_IMGSZ, 3), dtype=np.uint8)
        self.tight_plate_model.predict(dummy_s2, imgsz=TIGHT_PLATE_IMGSZ, device=self.device, half=self.half, verbose=False)

        dummy_s3 = np.zeros((CHAR_IMGSZ, CHAR_IMGSZ, 3), dtype=np.uint8)
        self.char_model.predict(dummy_s3, imgsz=CHAR_IMGSZ, device=self.device, half=self.half, verbose=False)

        self.task_queue: "queue.Queue[tuple]" = queue.Queue(maxsize=OCR_QUEUE_MAXSIZE)
        self.lock = threading.Lock()
        self.track_best_text: dict[int, str] = {}
        self.active_windows: dict[tuple[int, str], dict] = {}
        self.stop_event = threading.Event()
        self.debug_counter = 0
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)

    def start(self):
        self.thread.start()
        print("3-Stage Cascade + Agnostic-NMS Plate Reader thread started.")

    def submit(self, track_id: int, crop: np.ndarray, direction: str, lane_id: int):
        try:
            self.task_queue.put_nowait((track_id, crop, direction, lane_id))
        except queue.Full:
            pass

    def _detect_tight_plate(self, region_crop: np.ndarray) -> tuple[np.ndarray, bool]:
        """Strips bumper/grille so the plate occupies ~80% of the Stage-3 input."""
        rh, rw = region_crop.shape[:2]
        if rh < 16 or rw < 32:
            return region_crop, False

        res = self.tight_plate_model.predict(
            region_crop,
            imgsz=TIGHT_PLATE_IMGSZ,
            conf=TIGHT_PLATE_CONF,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        boxes_obj = res[0].boxes
        if boxes_obj is None or len(boxes_obj) == 0:
            return region_crop, False

        boxes = boxes_obj.xyxy.cpu().numpy()
        confs = boxes_obj.conf.cpu().numpy()
        best_idx = int(np.argmax(confs))
        x1, y1, x2, y2 = boxes[best_idx].astype(int)

        w, h = x2 - x1, y2 - y1
        nx1 = max(0, x1 - int(w * TIGHT_PAD_LEFT))
        ny1 = max(0, y1 - int(h * TIGHT_PAD_Y))
        nx2 = min(rw, x2 + int(w * TIGHT_PAD_RIGHT))
        ny2 = min(rh, y2 + int(h * TIGHT_PAD_Y))

        tight_crop = region_crop[ny1:ny2, nx1:nx2]
        if tight_crop.size > 0 and tight_crop.shape[1] >= 24 and tight_crop.shape[0] >= 10:
            return tight_crop, True

        return region_crop, False

    def _normalize_sl_plate(self, raw_compact: str) -> str | None:
        compact = re.sub(r'[^A-Z0-9]', '', raw_compact.upper())
        if len(compact) < 6 or len(compact) > 9:
            return None

        digit_to_letter = {'0': 'O', '1': 'I', '8': 'B', '5': 'S', '2': 'Z', '6': 'G'}
        letter_to_digit = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'B': '8', 'S': '5', 'Z': '2', 'G': '6'}

        if "SRI" in compact:
            parts = compact.split("SRI")
            if len(parts) == 2:
                left = ''.join(letter_to_digit.get(c, c) for c in parts[0])
                right = ''.join(letter_to_digit.get(c, c) for c in parts[1])
                if left.isdigit() and right.isdigit() and len(left) in (2, 3) and len(right) == 4:
                    return f"{left} SRI {right}"
            return None

        tail_digits = ''.join(letter_to_digit.get(c, c) for c in compact[-4:])
        head_raw = compact[:-4]
        head_letters = ''.join(digit_to_letter.get(c, c) for c in head_raw)

        if head_letters.startswith("Q"):
            head_letters = "C" + head_letters[1:]

        if tail_digits.isdigit() and head_letters.isalpha():
            if len(head_letters) in (2, 3):
                return f"{head_letters} {tail_digits}"
            if len(head_letters) == 4:
                prov = head_letters[:2]
                if prov in VALID_SL_PROVINCES:
                    return f"{prov} {head_letters[2:]} {tail_digits}"
                return f"{head_letters[-3:]} {tail_digits}"
            if len(head_letters) == 5:
                prov = head_letters[:2]
                series = head_letters[2:]
                if prov in VALID_SL_PROVINCES:
                    return f"{prov} {series} {tail_digits}"
                return f"{series} {tail_digits}"

        return None

    def _read_plate(self, plate_crop: np.ndarray):
        # Raw RGB + agnostic_nms=True so duplicate overlapping boxes (e.g. A+F on same char)
        # are suppressed to the highest-confidence character
        results = self.char_model.predict(
            plate_crop,
            imgsz=CHAR_IMGSZ,
            conf=CHAR_CONF_THRESHOLD,
            iou=CHAR_IOU_NMS,
            agnostic_nms=True,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        boxes_obj = results[0].boxes
        if boxes_obj is None or len(boxes_obj) < 6:
            return None, 0.0, []

        xyxy = boxes_obj.xyxy.cpu().numpy()
        confs = boxes_obj.conf.cpu().numpy()
        clss = boxes_obj.cls.cpu().numpy().astype(int)

        detections = []
        for box, conf, cid in zip(xyxy, confs, clss):
            if cid < 0 or cid >= len(CHARS):
                continue
            x1, y1, x2, y2 = box
            detections.append({
                "char": CHARS[cid], "conf": float(conf),
                "xc": float((x1 + x2) / 2.0), "yc": float((y1 + y2) / 2.0),
                "h": float(y2 - y1), "box": (int(x1), int(y1), int(x2), int(y2)),
            })

        if len(detections) < 6:
            return None, 0.0, detections

        med_y = float(np.median([d["yc"] for d in detections]))
        avg_h = sum(d["h"] for d in detections) / len(detections)
        detections = [d for d in detections if abs(d["yc"] - med_y) <= avg_h * 1.9]

        if len(detections) < 6:
            return None, 0.0, detections

        row_threshold = max(avg_h * 0.65, 6.0)
        detections.sort(key=lambda d: d["yc"])
        rows: list[list[dict]] = []
        for det in detections:
            placed = False
            for row in rows:
                row_mean_y = sum(item["yc"] for item in row) / len(row)
                if abs(det["yc"] - row_mean_y) <= row_threshold:
                    row.append(det)
                    placed = True
                    break
            if not placed:
                rows.append([det])

        rows.sort(key=lambda r: sum(item["yc"] for item in r) / len(r))
        ordered = []
        for row in rows:
            row.sort(key=lambda item: item["xc"])
            ordered.extend(row)

        raw_str = "".join(d["char"] for d in ordered)
        avg_conf = sum(d["conf"] for d in ordered) / len(ordered)
        validated = self._normalize_sl_plate(raw_str)
        return validated, avg_conf, ordered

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
                voted_best = vote_best_plate(reads)
                for tid in win["track_ids"]:
                    self.track_best_text[tid] = voted_best["text"]
                to_emit.append(voted_best)

        for best in to_emit:
            emit_best_vehicle_event(best)

    def _worker_loop(self):
        while not self.stop_event.is_set():
            try:
                track_id, stage1_crop, direction, lane_id = self.task_queue.get(timeout=0.15)
            except queue.Empty:
                self._flush_mature_windows(force_all=False)
                continue

            try:
                if stage1_crop.size == 0:
                    self._flush_mature_windows(force_all=False)
                    continue

                tight_crop, found_tight = self._detect_tight_plate(stage1_crop)

                plate_area = tight_crop.shape[0] * tight_crop.shape[1]
                gray_sharp = cv2.cvtColor(tight_crop, cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray_sharp, cv2.CV_64F).var())
                sharpness_weight = min(max(sharpness / 140.0, 0.35), 2.5)
                tight_bonus = 1.4 if found_tight else 0.85

                best_text, best_conf, char_dets = self._read_plate(tight_crop)
                used_crop = tight_crop

                if best_text is None and found_tight:
                    best_text, best_conf, char_dets = self._read_plate(stage1_crop)
                    used_crop = stage1_crop

                if SAVE_DEBUG_IMAGES and best_text and self.debug_counter < 150:
                    self.debug_counter += 1
                    vis = used_crop.copy()
                    if vis.shape[1] < 360:
                        s = 360.0 / max(vis.shape[1], 1)
                        vis = cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)))
                    else:
                        s = 1.0
                    for d in char_dets:
                        bx1, by1, bx2, by2 = [int(v * s) for v in d["box"]]
                        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 255, 0), 1)
                        cv2.putText(vis, d["char"], (bx1, max(12, by1 - 2)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                    safe_name = best_text.replace(" ", "_")
                    cv2.imwrite(
                        os.path.join(DEBUG_CROPS_DIR, f"{self.debug_counter:03d}_{safe_name}_{best_conf:.2f}.jpg"),
                        vis,
                    )

                if best_text:
                    char_len_bonus = 1.35 if len(best_text.replace(" ", "")) >= 7 else 0.85
                    score = (plate_area ** 0.5) * sharpness_weight * tight_bonus * char_len_bonus * max(best_conf, 0.20)
                    key = (lane_id, direction)
                    with self.lock:
                        win = self.active_windows.get(key)
                        if win is None:
                            win = {"start_time": time.time(), "track_ids": set(), "reads": []}
                            self.active_windows[key] = win
                        win["track_ids"].add(track_id)
                        win["reads"].append({
                            "text": best_text, "conf": best_conf, "score": score,
                            "crop": used_crop, "direction": direction, "lane_id": lane_id,
                        })
                        tentative = vote_best_plate(win["reads"])
                        self.track_best_text[track_id] = tentative["text"]

                    print(f"[ANPR-3STAGE] ID {track_id} (tight={found_tight}, {direction}) -> '{best_text}' (conf={best_conf:.2f})")

            except Exception as e:
                print(f"[ANPR-3STAGE] Error processing ID {track_id}: {e}")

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


direction_locked: dict[int, str] = {}

def resolve_direction(track_id: int, position_history: deque) -> str | None:
    if track_id in direction_locked:
        return direction_locked[track_id]

    if len(position_history) < 4:
        return None

    hist = list(position_history)
    mid = len(hist) // 2
    early_half = sorted(hist[:mid])
    late_half = sorted(hist[mid:])
    early_median = early_half[len(early_half) // 2]
    late_median = late_half[len(late_half) // 2]
    delta = late_median - early_median

    if abs(delta) < MIN_DIRECTION_DISPLACEMENT_PX:
        return None

    direction = "IN" if delta > 0 else "OUT"
    direction_locked[track_id] = direction
    return direction


# ==========================================================================
# VISION THREAD
# ==========================================================================
def vision_loop(plate_worker: CascadePlateReaderWorker):
    global latest_jpeg_bytes

    model = YOLO(STAGE1_MODEL_PATH)

    dummy = np.zeros((INFERENCE_IMGSZ, INFERENCE_IMGSZ, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=INFERENCE_IMGSZ, device=YOLO_DEVICE, half=HALF_PRECISION, verbose=False)

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    line_y = int(frame_height * LINE_Y_RATIO)
    zone_top = line_y - CAPTURE_BAND_PX
    zone_bottom = line_y + CAPTURE_BAND_PX

    roi_mask, roi_polygon_px = build_roi_mask_from_norm((frame_height, frame_width), ROI_POLYGON_NORM)

    track_position_history = {}
    ocr_attempt_counts = {}

    print(f"[Vision] Device: {'CUDA:0' if CUDA_AVAILABLE else 'CPU'} | half={HALF_PRECISION}")
    print(f"[Vision] Source: {frame_width}x{frame_height} @ {source_fps:.2f} FPS | speed={PLAYBACK_SPEED}x")
    print(f"[Vision] Capture zone: y=[{zone_top}, {zone_bottom}] | imgsz={INFERENCE_IMGSZ} | conf={CONF_THRESHOLD}")

    wall_start: float | None = None
    skip_one_next = False
    frames_read = 0

    while not shutdown_event.is_set():
        if skip_one_next:
            cap.grab()
            frames_read += 1
            skip_one_next = False

        ret, frame = cap.read()
        if not ret:
            if LOOP_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                track_position_history.clear()
                ocr_attempt_counts.clear()
                direction_locked.clear()
                wall_start = None
                skip_one_next = False
                frames_read = 0
                continue
            else:
                break
        frames_read += 1

        pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        video_sec = (pos_msec / 1000.0) if pos_msec > 0 else (frames_read / source_fps)
        target_elapsed = video_sec / PLAYBACK_SPEED

        if wall_start is None:
            wall_start = time.perf_counter() - target_elapsed

        masked_frame = apply_roi_mask(frame, roi_mask)

        results = model.track(
            masked_frame, persist=True, tracker="bytetrack.yaml",
            imgsz=INFERENCE_IMGSZ, conf=CONF_THRESHOLD,
            device=YOLO_DEVICE, half=HALF_PRECISION, verbose=False,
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

                plate_label = plate_worker.get_label(track_id)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
                label = plate_label if plate_label else f"ID:{track_id} {conf:.2f}"
                label_color = (0, 255, 255) if plate_label else (0, 255, 0)
                cv2.putText(annotated, label, (x1, max(25, y1 - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, label_color, 2)

                history = track_position_history.setdefault(track_id, deque(maxlen=8))
                history.append(center_y)

                in_zone = zone_top <= center_y <= zone_bottom
                attempts_so_far = ocr_attempt_counts.get(track_id, 0)

                direction = resolve_direction(track_id, history)

                if direction is not None and in_zone and attempts_so_far < MAX_OCR_ATTEMPTS:
                    pad_x = int((x2 - x1) * STAGE1_PAD_X)
                    pad_y = int((y2 - y1) * STAGE1_PAD_Y)
                    px1 = max(0, x1 - pad_x)
                    py1 = max(0, y1 - pad_y)
                    px2 = min(frame_width, x2 + pad_x)
                    py2 = min(frame_height, y2 + pad_y)
                    crop = frame[py1:py2, px1:px2]

                    if crop.size > 0:
                        plate_worker.submit(track_id, crop, direction, lane_id)
                        ocr_attempt_counts[track_id] = attempts_so_far + 1

        display_frame = cv2.resize(annotated, (STREAM_WIDTH, STREAM_HEIGHT), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
        if ok:
            with frame_lock:
                latest_jpeg_bytes = buf.tobytes()

        actual_elapsed = time.perf_counter() - wall_start
        diff = target_elapsed - actual_elapsed

        if diff > 0:
            time.sleep(min(diff, 0.25))
        elif diff < -0.5:
            wall_start = time.perf_counter() - target_elapsed
        elif diff < -0.04:
            skip_one_next = True

    cap.release()
    print("[Vision] Thread stopped.")


# ==========================================================================
# FASTAPI APP
# ==========================================================================
app = FastAPI(title="ANPR Backend")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

plate_worker = CascadePlateReaderWorker(
    tight_plate_model_path=STAGE2_TIGHT_PLATE_PATH,
    char_model_path=STAGE3_CHAR_MODEL_PATH,
    device=YOLO_DEVICE, half=HALF_PRECISION,
)
vision_thread: threading.Thread | None = None


@app.on_event("startup")
async def startup_event():
    global vision_thread
    plate_worker.start()
    vision_thread = threading.Thread(target=vision_loop, args=(plate_worker,), daemon=True)
    vision_thread.start()
    asyncio.create_task(broadcast_worker())
    print("[Server] 3-Stage Cascade + Agnostic-NMS ANPR v3.2 Vision & Broadcast tasks started.")


@app.on_event("shutdown")
async def shutdown_event_handler():
    shutdown_event.set()
    plate_worker.stop()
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
            yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        await asyncio.sleep(interval)


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/health")
async def health():
    return {
        "status": "ok", "clients_connected": len(connected_clients),
        "cuda_available": CUDA_AVAILABLE, "events_in_history": len(events_history),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
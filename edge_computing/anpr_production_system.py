"""
anpr_production_system.py
Production-grade real-time ANPR pipeline: resolution-independent ROI masking,
zone-based directional capture (robust to ID churn), YOLO11n + ByteTrack,
asynchronous EasyOCR, regex-validated results, live dashboard overlay.
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
import re
import time
import threading
import queue
from collections import deque
from datetime import datetime
import easyocr

# ============================== CONFIG ==============================
MODEL_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle_final\weights\best.pt"
VIDEO_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_43_IMG_0146.MOV"
OUTPUT_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\plate_crops"
DEBUG_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\ocr_debug"
os.makedirs(OUTPUT_CROPS_DIR, exist_ok=True)
os.makedirs(DEBUG_CROPS_DIR, exist_ok=True)

# --- RESOLUTION-INDEPENDENT ROI (normalized 0.0-1.0 ratios) ---
# Run roi_calibrator_normalized.py against THIS video to regenerate these.
# These placeholders trace a rough trapezoid road shape — recalibrate before trusting.
ROI_POLYGON_NORM = np.array([
    [0.05, 0.60],   # bottom-left
    [0.95, 0.60],   # bottom-right
    [0.78, 0.18],   # top-right
    [0.22, 0.18],   # top-left
], dtype=np.float32)

INFERENCE_IMGSZ = 640
CONF_THRESHOLD = 0.35
HALF_PRECISION = True
LINE_Y_RATIO = 0.55

# --- Capture zone: how many pixels (in original frame) of vertical band
# around the line counts as "crossing" — wider band = more forgiving of
# low frame rate / ID churn, but risks double-triggering if too wide
# relative to vehicle speed. 40-60px is a reasonable start at 1080p-class footage.
CAPTURE_BAND_PX = 50

# --- OCR / UI config ---
OCR_QUEUE_MAXSIZE = 10
MAX_RESULTS_SIDEBAR = 8
OCR_GPU = False
SAVE_OCR_DEBUG_CROPS = True   # writes every submitted crop + its preprocessed
                                # version to DEBUG_CROPS_DIR — inspect these
                                # directly if OCR still isn't validating

CROP_PADDING_RATIO = 0.20      # expand detected box by 20% each side before
                                 # cropping — prevents clipping plate edges,
                                 # a common cause of truncated OCR reads

PLATE_PATTERNS = [
    re.compile(r'^[A-Z]{2,3}[\s\-]?\d{4}$'),
    re.compile(r'^[A-Z]{2}[\s\-][A-Z]{2,3}[\s\-]?\d{4}$'),
    re.compile(r'^\d{2,3}[\s\-]?SRI[\s\-]?\d{4}$'),
]
# ======================================================================


class OCRWorker:
    def __init__(self, gpu=True):
        print(f"Loading EasyOCR model (gpu={gpu})...")
        self.reader = easyocr.Reader(['en'], gpu=gpu)
        self.task_queue = queue.Queue(maxsize=OCR_QUEUE_MAXSIZE)
        self.results = {}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)

    def start(self):
        self.thread.start()
        print("OCR worker thread started.")

    def submit(self, track_id, crop, direction, cam_timestamp):
        try:
            self.task_queue.put_nowait((track_id, crop, direction, cam_timestamp))
        except queue.Full:
            print(f"[OCR] Queue full — dropped read request for ID {track_id}")

    def _preprocess_for_ocr(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if w < 400:
            scale = 400 / w
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        binarized = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 15
        )
        return gray, binarized  # return BOTH — try both against OCR, ensemble-style

    def _validate_plate_text(self, text):
        cleaned = text.upper().strip()
        cleaned = re.sub(r'[^A-Z0-9\s\-]', '', cleaned)
        candidates = [
            cleaned,
            cleaned.replace(' ', '').replace('-', ''),
            re.sub(r'\s+', '-', cleaned),
        ]
        for candidate in candidates:
            for pattern in PLATE_PATTERNS:
                if pattern.match(candidate):
                    return cleaned
        return None

    def _try_ocr_variant(self, image, track_id, variant_name):
        ocr_results = self.reader.readtext(image, detail=1)
        raw_fragments = [text for (_, text, _) in ocr_results]
        print(f"[OCR-DEBUG] ID {track_id} [{variant_name}] raw: {raw_fragments}")

        if not ocr_results:
            return None, 0.0

        def sort_key(item):
            bbox, text, conf = item
            top_left = bbox[0]
            return (round(top_left[1] / 10), top_left[0])

        sorted_results = sorted(ocr_results, key=sort_key)
        joined_text = " ".join(text for (_, text, _) in sorted_results)
        avg_conf = sum(conf for (_, _, conf) in sorted_results) / len(sorted_results)

        print(f"[OCR-DEBUG] ID {track_id} [{variant_name}] joined: '{joined_text}'")
        validated = self._validate_plate_text(joined_text)
        return validated, avg_conf

    def _worker_loop(self):
        while not self.stop_event.is_set():
            try:
                track_id, crop, direction, cam_timestamp = self.task_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                if crop.size == 0:
                    continue

                gray_variant, binarized_variant = self._preprocess_for_ocr(crop)

                if SAVE_OCR_DEBUG_CROPS:
                    ts = datetime.now().strftime("%H%M%S_%f")[:-3]
                    cv2.imwrite(os.path.join(DEBUG_CROPS_DIR, f"ID{track_id}_{ts}_raw.jpg"), crop)
                    cv2.imwrite(os.path.join(DEBUG_CROPS_DIR, f"ID{track_id}_{ts}_gray.jpg"), gray_variant)
                    cv2.imwrite(os.path.join(DEBUG_CROPS_DIR, f"ID{track_id}_{ts}_binarized.jpg"), binarized_variant)

                # Ensemble: try grayscale (often better for EasyOCR than hard
                # binarization, which can fragment thin characters) THEN
                # binarized as fallback — keep whichever validates.
                best_text, best_conf = self._try_ocr_variant(gray_variant, track_id, "grayscale")
                if best_text is None:
                    best_text, best_conf = self._try_ocr_variant(binarized_variant, track_id, "binarized")

                if best_text:
                    self.results[track_id] = {
                        "text": best_text,
                        "confidence": best_conf,
                        "direction": direction,
                        "timestamp": cam_timestamp,
                    }
                    print(f"[OCR] ID {track_id} ({direction}) -> '{best_text}' (conf={best_conf:.2f})")
                else:
                    print(f"[OCR] ID {track_id} ({direction}) -> NO VALID READ from either variant "
                          f"(check {DEBUG_CROPS_DIR} for the actual crop quality)")

            except Exception as e:
                print(f"[OCR] Error processing ID {track_id}: {e}")

    def get_result(self, track_id):
        return self.results.get(track_id)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5.0)


def build_roi_mask_from_norm(frame_shape, polygon_norm):
    """Converts normalized (0-1) ROI coordinates into pixel coordinates
    for THIS frame's actual resolution — resolution-independent, fixes
    the diagonal-garbage-line bug from hardcoded pixel coordinates."""
    h, w = frame_shape[:2]
    polygon_px = (polygon_norm * np.array([w, h])).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon_px], 255)
    return mask, polygon_px


def apply_roi_mask(frame, mask):
    return cv2.bitwise_and(frame, frame, mask=mask)


def draw_dashboard(annotated_frame, recent_detections, frame_width, frame_height):
    panel_width = 320
    panel_x = frame_width - panel_width
    overlay = annotated_frame.copy()

    cv2.rectangle(overlay, (panel_x, 0), (frame_width, frame_height), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.75, annotated_frame, 0.25, 0, annotated_frame)

    cv2.putText(annotated_frame, "RECENT DETECTIONS", (panel_x + 15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.line(annotated_frame, (panel_x + 15, 50), (frame_width - 15, 50), (0, 255, 255), 1)

    y_offset = 85
    for det in recent_detections[-MAX_RESULTS_SIDEBAR:][::-1]:
        direction_color = (0, 255, 0) if det["direction"] == "IN" else (0, 140, 255)
        cv2.putText(annotated_frame, det["text"], (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"{det['direction']}", (panel_x + 220, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, direction_color, 2)
        cv2.putText(annotated_frame, det["timestamp"], (panel_x + 15, y_offset + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
        y_offset += 55

    return annotated_frame


def infer_direction(position_history):
    """Infers travel direction from recent y-position trend rather than
    requiring an exact line-cross between two consecutive frames. Falls
    back to 'IN' if there isn't enough history to determine a trend —
    acceptable since the zone-trigger below guarantees SOME capture
    happens even for IDs born mid-zone."""
    if len(position_history) < 2:
        return "IN"
    delta = position_history[-1] - position_history[0]
    return "IN" if delta > 0 else "OUT"


def main():
    model = YOLO(MODEL_PATH)
    ocr_worker = OCRWorker(gpu=OCR_GPU)
    ocr_worker.start()

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval_sec = 1.0 / source_fps

    line_y = int(frame_height * LINE_Y_RATIO)
    zone_top = line_y - CAPTURE_BAND_PX
    zone_bottom = line_y + CAPTURE_BAND_PX

    roi_mask, roi_polygon_px = build_roi_mask_from_norm((frame_height, frame_width), ROI_POLYGON_NORM)

    WINDOW_NAME = "ANPR Production Feed"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, min(frame_width, 1600), min(frame_height, 900))

    track_position_history = {}   # {track_id: deque of recent center_y values}
    triggered_ids = set()
    displayed_text_ids = set()
    recent_detections = []
    active_plate_labels = {}

    print(f"Source FPS: {source_fps:.2f} | Resolution: {frame_width}x{frame_height}")
    print(f"Capture zone: y=[{zone_top}, {zone_bottom}] | ROI mask active | imgsz={INFERENCE_IMGSZ}")

    while cap.isOpened():
        loop_start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        masked_frame = apply_roi_mask(frame, roi_mask)

        results = model.track(
            masked_frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=INFERENCE_IMGSZ,
            conf=CONF_THRESHOLD,
            half=HALF_PRECISION,
            verbose=False,
        )

        annotated = frame.copy()
        cv2.line(annotated, (0, line_y), (frame_width, line_y), (0, 0, 255), 2)
        cv2.line(annotated, (0, zone_top), (frame_width, zone_top), (0, 165, 255), 1)
        cv2.line(annotated, (0, zone_bottom), (frame_width, zone_bottom), (0, 165, 255), 1)
        cv2.polylines(annotated, [roi_polygon_px], isClosed=True, color=(255, 200, 0), thickness=2)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = box.astype(int)
                center_y = (y1 + y2) // 2

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = active_plate_labels.get(track_id, f"ID:{track_id} {conf:.2f}")
                label_color = (0, 255, 255) if track_id in active_plate_labels else (0, 255, 0)
                cv2.putText(annotated, label, (x1, max(0, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)

                history = track_position_history.setdefault(track_id, deque(maxlen=5))
                history.append(center_y)

                # --- ZONE-BASED CAPTURE (replaces strict line-crossing) ---
                # Triggers the FIRST time this track's center lands in the
                # band, regardless of where it was previously tracked (or
                # whether it was tracked at all before this frame). This is
                # what fixes vehicles whose ID is "born" already near the line.
                if track_id not in triggered_ids and zone_top <= center_y <= zone_bottom:
                    direction = infer_direction(history)

                    pad_x = int((x2 - x1) * CROP_PADDING_RATIO)
                    pad_y = int((y2 - y1) * CROP_PADDING_RATIO)
                    px1 = max(0, x1 - pad_x)
                    py1 = max(0, y1 - pad_y)
                    px2 = min(frame_width, x2 + pad_x)
                    py2 = min(frame_height, y2 + pad_y)
                    crop = frame[py1:py2, px1:px2]

                    if crop.size > 0:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                        filename = f"ID{track_id}_{direction}_{timestamp}.jpg"
                        cv2.imwrite(os.path.join(OUTPUT_CROPS_DIR, filename), crop)

                        display_ts = datetime.now().strftime("%H:%M:%S")
                        ocr_worker.submit(track_id, crop, direction, display_ts)

                        print(f"ID {track_id} entered capture zone ({direction}, conf={conf:.2f}) "
                              f"- Crop queued: {filename}")

                    triggered_ids.add(track_id)

        for track_id in list(triggered_ids):
            if track_id in displayed_text_ids:
                continue
            result = ocr_worker.get_result(track_id)
            if result is not None:
                active_plate_labels[track_id] = result['text']
                recent_detections.append({
                    "track_id": track_id,
                    "text": result["text"],
                    "direction": result["direction"],
                    "timestamp": result["timestamp"],
                })
                displayed_text_ids.add(track_id)

        annotated = draw_dashboard(annotated, recent_detections, frame_width, frame_height)
        cv2.imshow(WINDOW_NAME, annotated)

        elapsed = time.time() - loop_start
        remaining = frame_interval_sec - elapsed
        wait_ms = max(1, int(remaining * 1000))
        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            break

    ocr_worker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession complete. {len(triggered_ids)} unique vehicles logged, "
          f"{len(recent_detections)} plates successfully OCR-validated.")


if __name__ == '__main__':
    main()
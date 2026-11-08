"""
anpr_production_system.py
Production-grade real-time ANPR pipeline: ROI-masked YOLO11n inference,
ByteTrack vehicle tracking, and single-fire IN/OUT plate crop extraction.
Target: RTX 3050 6GB VRAM | Bridge-mounted steep-angle CCTV.
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
import time
from datetime import datetime

# ============================== CONFIG ==============================
MODEL_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle_final\weights\best.pt"
VIDEO_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_38_IMG_0142.MOV"
OUTPUT_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\plate_crops"
os.makedirs(OUTPUT_CROPS_DIR, exist_ok=True)

# --- ROI Polygon — HARDCODE per your camera mount (calibrate once, see note below) ---
# Covers only the road surface: excludes sea, sky, buildings, pedestrian walkway
ROI_POLYGON = np.array( [[213, 1955], [1763, 763], [2243, 766], [2643, 2020], [221, 1976]] , dtype=np.int32)

INFERENCE_IMGSZ = 960     # higher res for small motorcycle plates
CONF_THRESHOLD = 0.35
HALF_PRECISION = True        # FP16 — essential for 6GB VRAM headroom at imgsz=1280
LINE_Y_RATIO = 0.55           # virtual crossing line at 55% of frame height
# ======================================================================


def build_roi_mask(frame_shape, polygon):
    """Precompute the ROI mask ONCE — reused every frame, avoids per-frame
    fillPoly cost which would otherwise burn CPU cycles 30+ times/sec."""
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def apply_roi_mask(frame, mask):
    """Black out everything outside the road ROI before the frame ever
    reaches the model — false positives on buildings/sea/sky become
    structurally impossible, not just statistically suppressed."""
    return cv2.bitwise_and(frame, frame, mask=mask)


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval_sec = 1.0 / source_fps

    line_y = int(frame_height * LINE_Y_RATIO)
    roi_mask = build_roi_mask((frame_height, frame_width), ROI_POLYGON)

    # Display window: WINDOW_NORMAL + explicit resize to source resolution —
    # prevents OpenCV's default auto-scaling/cropping behavior on large frames
    WINDOW_NAME = "ANPR Production Feed"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, frame_width, frame_height)

    # Track state
    track_history = {}     # {track_id: previous_center_y} — for crossing-direction detection
    triggered_ids = set()   # {track_id} — guarantees exactly ONE crop/log per vehicle

    print(f"Source FPS: {source_fps:.2f} | Resolution: {frame_width}x{frame_height}")
    print(f"Virtual line Y: {line_y}px | ROI mask active | Inference imgsz: {INFERENCE_IMGSZ}")

    while cap.isOpened():
        loop_start = time.time()

        ret, frame = cap.read()
        if not ret:
            break

        # --- 1. ROI masking BEFORE inference ---
        masked_frame = apply_roi_mask(frame, roi_mask)

        # --- 2. Detection + tracking ---
        results = model.track(
            masked_frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=INFERENCE_IMGSZ,
            conf=CONF_THRESHOLD,
            half=HALF_PRECISION,
            verbose=False,
        )

        # Draw on the ORIGINAL (unmasked) frame — operators should see full
        # scene context, the mask is an inference-only filter, not a display filter
        annotated = frame.copy()
        cv2.line(annotated, (0, line_y), (frame_width, line_y), (0, 0, 255), 2)
        cv2.polylines(annotated, [ROI_POLYGON], isClosed=True, color=(255, 200, 0), thickness=1)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = box.astype(int)
                center_y = (y1 + y2) // 2

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated, f"ID:{track_id} {conf:.2f}", (x1, max(0, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                prev_y = track_history.get(track_id)

                if prev_y is not None and track_id not in triggered_ids:
                    direction = None
                    if prev_y < line_y <= center_y:
                        direction = "IN"
                    elif prev_y > line_y >= center_y:
                        direction = "OUT"

                    if direction is not None:
                        crop = frame[max(0, y1):y2, max(0, x1):x2]
                        if crop.size > 0:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                            filename = f"ID{track_id}_{direction}_{timestamp}.jpg"
                            cv2.imwrite(os.path.join(OUTPUT_CROPS_DIR, filename), crop)
                            print(f"ID {track_id} crossed {direction} (conf={conf:.2f}) - Plate saved: {filename}")

                        triggered_ids.add(track_id)  # permanent — no re-trigger for this ID

                track_history[track_id] = center_y

        cv2.imshow(WINDOW_NAME, annotated)

        # --- 3. Real-time pacing ---
        # Sleep only for the REMAINING time budget after inference/draw cost,
        # so playback matches source FPS without artificially slowing down
        # frames that process faster than real-time, and without silently
        # dropping frames when inference runs slower than source FPS.
        elapsed = time.time() - loop_start
        remaining = frame_interval_sec - elapsed
        wait_ms = max(1, int(remaining * 1000))

        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession complete. {len(triggered_ids)} unique vehicles logged.")


if __name__ == '__main__':
    main()
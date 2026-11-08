from ultralytics import YOLO
import cv2
import os
from datetime import datetime

# ============== CONFIG ==============
MODEL_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle_final\weights\best.pt"
VIDEO_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video\2026_11_02_07_59_IMG_0133.MOV"
OUTPUT_CROPS_DIR = r"C:\Users\kavee\EdgeAI_Project\captures\plate_crops"
os.makedirs(OUTPUT_CROPS_DIR, exist_ok=True)

INFERENCE_IMGSZ = 1280      # higher res for small motorcycle plates
CONF_THRESHOLD = 0.35        # raise from 0.25 — post-cleaning, trust higher confidence
LINE_Y_RATIO = 0.55          # virtual line at 55% of frame height — calibrate per camera

# VRAM safety: imgsz=1280 on 6GB RTX 3050 is workable for inference-only (no gradient
# buffers like training needs), but half-precision is essential to avoid OOM headroom issues
USE_HALF_PRECISION = True
# =====================================

def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_SOURCE)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y = int(frame_height * LINE_Y_RATIO)

    # Track state: remembers each ID's previous center-y position and whether
    # it has ALREADY triggered a crossing event (prevents duplicate DB writes)
    track_history = {}      # {track_id: previous_center_y}
    triggered_ids = set()    # {track_id} — ensures ONE crossing event per vehicle only

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,              # maintains track IDs across frames
            tracker="bytetrack.yaml",
            imgsz=INFERENCE_IMGSZ,
            conf=CONF_THRESHOLD,
            half=USE_HALF_PRECISION,   # FP16 — critical for VRAM headroom at imgsz=1280
            verbose=False,
        )

        annotated = frame.copy()
        cv2.line(annotated, (0, line_y), (frame_width, line_y), (0, 0, 255), 2)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = box.astype(int)
                center_y = (y1 + y2) // 2

                # Draw box + ID for visual debug
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated, f"ID:{track_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                prev_y = track_history.get(track_id)

                # Crossing detection: compare previous center_y to current, check
                # if the line_y threshold was crossed between the two frames
                if prev_y is not None and track_id not in triggered_ids:
                    direction = None
                    if prev_y < line_y <= center_y:
                        direction = "IN"
                    elif prev_y > line_y >= center_y:
                        direction = "OUT"

                    if direction is not None:
                        # Crop the plate bounding box at the EXACT crossing frame
                        crop = frame[max(0, y1):y2, max(0, x1):x2]

                        if crop.size > 0:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                            filename = f"ID{track_id}_{direction}_{timestamp}.jpg"
                            filepath = os.path.join(OUTPUT_CROPS_DIR, filename)
                            cv2.imwrite(filepath, crop)

                            print(f"ID {track_id} crossed {direction} (conf={conf:.2f}) "
                                  f"- Plate saved: {filename}")

                        # Mark this ID as triggered — prevents re-firing on subsequent
                        # frames even if the box jitters across the line boundary
                        triggered_ids.add(track_id)

                track_history[track_id] = center_y

        cv2.imshow("ANPR Live", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
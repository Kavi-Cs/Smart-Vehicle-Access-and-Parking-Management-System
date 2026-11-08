from ultralytics import YOLO
import cv2
import os

# ============== CONFIG ==============
MODEL_PATH = r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle_final\weights\best.pt"
VIDEO_SOURCES = [
    r"C:\Users\kavee\Downloads\numberplate_video\vid.mp4",
]

OUTPUT_IMAGES_DIR = r"C:\Users\kavee\EdgeAI_Project\datasets\hard_negatives\images"
OUTPUT_LABELS_DIR = r"C:\Users\kavee\EdgeAI_Project\datasets\hard_negatives\labels"

CONF_THRESHOLD = 0.15      # low threshold — deliberately catch marginal false positives
FRAME_SAMPLE_INTERVAL = 5  # process every Nth frame — avoids near-duplicate saturation
MAX_NEGATIVES = 200         # stop once you've collected enough hard negatives
# =====================================

os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)

def main():
    model = YOLO(MODEL_PATH)
    saved_count = 0

    for source in VIDEO_SOURCES:
        if saved_count >= MAX_NEGATIVES:
            break

        cap = cv2.VideoCapture(source)
        frame_idx = 0
        source_tag = os.path.splitext(os.path.basename(source))[0]

        while cap.isOpened() and saved_count < MAX_NEGATIVES:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % FRAME_SAMPLE_INTERVAL != 0:
                continue

            results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)

            if len(results[0].boxes) > 0:
                # A detection fired at low confidence — this is a hard negative candidate
                # (in your uncleaned footage, these are almost certainly roofs/bus boards)
                img_name = f"neg_{source_tag}_f{frame_idx}.jpg"
                label_name = f"neg_{source_tag}_f{frame_idx}.txt"

                cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, img_name), frame)

                # EMPTY label file = tells YOLO "this frame, with this trigger pattern, has NO objects"
                open(os.path.join(OUTPUT_LABELS_DIR, label_name), "w").close()

                saved_count += 1
                print(f"[{saved_count}/{MAX_NEGATIVES}] Saved hard negative: {img_name} "
                      f"(triggered {len(results[0].boxes)} false positive(s))")

        cap.release()

    print(f"\nDone. {saved_count} hard negative frames saved to {OUTPUT_IMAGES_DIR}")
    print("Next: manually spot-check a sample, then merge into train/images + train/labels.")

if __name__ == '__main__':
    main()
import os
import glob
from ultralytics import YOLO

# ඔයාගේ රූපයේ පේන හරියටම තියෙන best.pt path එක
MODEL_PATH = "runs/detect/finetune_steep_angle/weights/best.pt"
SOURCE_DIR = "../datasets/raw_video_frames"
OUTPUT_DIR = "../datasets/raw_video_frames_labels"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Model එක load කිරීම
model = YOLO(MODEL_PATH)

print("Starting auto-labeling process...")

# confidence එක 0.05 ට දාලා run කිරීම (කෝණය නිසා මගහැරෙන ඒවා අල්ලගන්න)
results = model.predict(
    source=SOURCE_DIR,
    conf=0.02,
    imgsz=640,
    save=False,
    stream=True
)

generated_count = 0
for r in results:
    filename = os.path.splitext(os.path.basename(r.path))[0]
    label_path = os.path.join(OUTPUT_DIR, f"{filename}.txt")
    
    # ඛණ්ඩාංක .txt එකට ලිවීම
    with open(label_path, "w") as f:
        for box in r.boxes:
            cls = int(box.cls[0])
            x, y, w, h = box.xywhn[0].tolist()
            f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
            generated_count += 1

print(f"Done! Generated draft annotations into '{OUTPUT_DIR}'.")
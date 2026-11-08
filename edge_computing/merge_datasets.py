import os
import glob
import shutil
import random
# ============== CONFIG — EDIT THESE PATHS ==============
NEW_IMAGES_DIR = "../datasets/raw_video_frames"
NEW_LABELS_DIR = "../datasets/raw_video_frames_labels"

DATASET_ROOT = "../datasets/smartvehicle_dataset"
TRAIN_IMG_DIR = os.path.join(DATASET_ROOT, "train/images")
TRAIN_LBL_DIR = os.path.join(DATASET_ROOT, "train/labels")
VAL_IMG_DIR   = os.path.join(DATASET_ROOT, "val/images")
VAL_LBL_DIR   = os.path.join(DATASET_ROOT, "val/labels")

VAL_SPLIT = 0.15      # 15% of new frames go to validation
FILENAME_PREFIX = "bridgecam_"   # prevents collisions with existing eye-level filenames
SEED = 42
# =========================================================

random.seed(SEED)

for d in [TRAIN_IMG_DIR, TRAIN_LBL_DIR, VAL_IMG_DIR, VAL_LBL_DIR]:
    os.makedirs(d, exist_ok=True)

# Only take images that actually have a non-empty label file —
# skip frames you marked as "no plate visible" (empty or missing .txt)
image_paths = sorted(glob.glob(os.path.join(NEW_IMAGES_DIR, "*.jpg")) +
                      glob.glob(os.path.join(NEW_IMAGES_DIR, "*.png")))

valid_pairs = []
skipped = 0
for img_path in image_paths:
    stem = os.path.splitext(os.path.basename(img_path))[0]
    label_path = os.path.join(NEW_LABELS_DIR, f"{stem}.txt")
    if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
        valid_pairs.append((img_path, label_path))
    else:
        skipped += 1

print(f"Found {len(valid_pairs)} labeled frames with valid annotations.")
print(f"Skipped {skipped} frames (empty/missing labels — no plate visible).")

# Shuffle and split
random.shuffle(valid_pairs)
split_idx = int(len(valid_pairs) * (1 - VAL_SPLIT))
train_pairs = valid_pairs[:split_idx]
val_pairs = valid_pairs[split_idx:]

def copy_pairs(pairs, img_dest, lbl_dest, split_name):
    for img_path, label_path in pairs:
        ext = os.path.splitext(img_path)[1]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        new_name = f"{FILENAME_PREFIX}{stem}"

        new_img_path = os.path.join(img_dest, new_name + ext)
        new_lbl_path = os.path.join(lbl_dest, new_name + ".txt")

        # Safety: if a collision somehow still exists, append a counter
        counter = 1
        while os.path.exists(new_img_path) or os.path.exists(new_lbl_path):
            new_img_path = os.path.join(img_dest, f"{new_name}_{counter}{ext}")
            new_lbl_path = os.path.join(lbl_dest, f"{new_name}_{counter}.txt")
            counter += 1

        shutil.copy2(img_path, new_img_path)
        shutil.copy2(label_path, new_lbl_path)

    print(f"Copied {len(pairs)} frames into {split_name}.")

copy_pairs(train_pairs, TRAIN_IMG_DIR, TRAIN_LBL_DIR, "train")
copy_pairs(val_pairs, VAL_IMG_DIR, VAL_LBL_DIR, "val")

print("\nMerge complete.")
print(f"Train set now includes {len(train_pairs)} new bridge-cam frames.")
print(f"Val set now includes {len(val_pairs)} new bridge-cam frames.")
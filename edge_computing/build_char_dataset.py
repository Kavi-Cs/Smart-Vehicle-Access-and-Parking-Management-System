import os
import glob
import cv2
import numpy as np
import easyocr
from pathlib import Path

# ==================== PATHS ====================
BASE_DIR = Path(r"C:\Users\kavee\EdgeAI_Project\datasets")
SMART_DS = BASE_DIR / "smartvehicle_dataset"
RAW_FRAMES_DIR = BASE_DIR / "raw_video_frames"
RAW_LABELS_DIR = BASE_DIR / "raw_video_frames_labels"

OUT_DIR = BASE_DIR / "sl_char_dataset"
OUT_IMAGES = OUT_DIR / "images" / "train"
OUT_LABELS = OUT_DIR / "labels" / "train"
OUT_PREVIEW = OUT_DIR / "preview_check"

OUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUT_LABELS.mkdir(parents=True, exist_ok=True)
OUT_PREVIEW.mkdir(parents=True, exist_ok=True)

# 36 Classes: 0-9 (ids 0..9), A-Z (ids 10..35)
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_ID = {c: i for i, c in enumerate(CHARS)}

# Write data.yaml automatically for YOLOv11 training
yaml_content = f"""path: {OUT_DIR.as_posix()}
train: images/train
val: images/train

nc: {len(CHARS)}
names: {list(CHARS)}
"""
(OUT_DIR / "data.yaml").write_text(yaml_content, encoding="utf-8")
print(f"[INFO] Created {OUT_DIR / 'data.yaml'} with {len(CHARS)} classes.")


def collect_plate_pairs():
    """Finds all (image_path, label_path) pairs from smartvehicle_dataset and raw_video_frames."""
    pairs = []

    # 1. smartvehicle_dataset (train / val / test)
    for split in ["train", "val", "test"]:
        img_dir = SMART_DS / split / "images"
        lbl_dir = SMART_DS / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append(("smart", img_path, lbl_path))

    # 2. raw_video_frames + raw_video_frames_labels
    if RAW_FRAMES_DIR.exists() and RAW_LABELS_DIR.exists():
        for img_path in RAW_FRAMES_DIR.glob("*.*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = RAW_LABELS_DIR / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append(("bridge", img_path, lbl_path))

    return pairs


def crop_plates_from_pair(tag, img_path: Path, lbl_path: Path):
    img = cv2.imread(str(img_path))
    if img is None:
        return []
    h, w = img.shape[:2]

    crops = []
    lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()
    for idx, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        # YOLO format: class xc yc bw bh
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = int((xc - bw / 2.0) * w)
        y1 = int((yc - bh / 2.0) * h)
        x2 = int((xc + bw / 2.0) * w)
        y2 = int((yc + bh / 2.0) * h)

        # Add 8% tight padding around plate
        pad_x = int((x2 - x1) * 0.08)
        pad_y = int((y2 - y1) * 0.08)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)

        crop = img[y1:y2, x1:x2]
        if crop.size > 0 and crop.shape[1] >= 40 and crop.shape[0] >= 16:
            crops.append((f"{tag}_{img_path.stem}_p{idx}", crop))
    return crops


def auto_label_characters(reader, crop_bgr):
    """Splits detected text boxes into individual character YOLO boxes."""
    ch, cw = crop_bgr.shape[:2]
    scale = max(1.0, 360.0 / max(cw, 1))
    up = cv2.resize(crop_bgr, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LANCZOS4)
    uh, uw = up.shape[:2]

    results = reader.readtext(up, detail=1, allowlist=CHARS)
    yolo_lines = []

    for bbox, text, conf in results:
        if conf < 0.35:
            continue
        clean = "".join(c for c in text.upper() if c in CHAR_TO_ID)
        if not clean:
            continue

        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        bx1, bx2 = max(0.0, min(xs)), min(float(uw), max(xs))
        by1, by2 = max(0.0, min(ys)), min(float(uh), max(ys))
        box_w = bx2 - bx1
        box_h = by2 - by1

        if box_h < uh * 0.18 or box_w <= 4:
            continue

        # Split multi-character word box evenly across its characters
        n = len(clean)
        char_w = box_w / n
        for i, ch_char in enumerate(clean):
            cx1 = bx1 + i * char_w
            cx2 = cx1 + char_w
            xc = ((cx1 + cx2) / 2.0) / uw
            yc = ((by1 + by2) / 2.0) / uh
            nw = (cx2 - cx1) / uw
            nh = box_h / uh
            cls_id = CHAR_TO_ID[ch_char]
            yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

    return up, yolo_lines


def main():
    pairs = collect_plate_pairs()
    print(f"[INFO] Found {len(pairs)} labeled source images.")

    reader = easyocr.Reader(["en"], gpu=True)
    saved_count = 0

    for tag, img_path, lbl_path in pairs:
        for name, crop in crop_plates_from_pair(tag, img_path, lbl_path):
            up_img, yolo_lines = auto_label_characters(reader, crop)
            if len(yolo_lines) < 4:
                continue

            img_out = OUT_IMAGES / f"{name}.jpg"
            lbl_out = OUT_LABELS / f"{name}.txt"
            cv2.imwrite(str(img_out), up_img)
            lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

            # Save preview image with drawn character boxes for quick visual inspection
            if saved_count < 120:
                vis = up_img.copy()
                vh, vw = vis.shape[:2]
                for ln in yolo_lines:
                    cid, xc, yc, nw, nh = map(float, ln.split())
                    x1 = int((xc - nw / 2) * vw)
                    y1 = int((yc - nh / 2) * vh)
                    x2 = int((xc + nw / 2) * vw)
                    y2 = int((yc + nh / 2) * vh)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    cv2.putText(vis, CHARS[int(cid)], (x1, max(12, y1 - 2)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                cv2.imwrite(str(OUT_PREVIEW / f"{name}.jpg"), vis)

            saved_count += 1
            if saved_count % 50 == 0:
                print(f"[PROGRESS] Auto-labeled {saved_count} plate crops...")

    print(f"\n[DONE] Saved {saved_count} character-labeled plates to: {OUT_DIR}")
    print(f"[NEXT] Check '{OUT_PREVIEW}' or open in LabelImg/Roboflow to fix any wrong character boxes, then train YOLOv11n!")


if __name__ == "__main__":
    main()
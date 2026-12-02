import random
import re
import shutil
from pathlib import Path
from ultralytics import YOLO

# ==================== PATHS ====================
DS_DIR = Path(r"C:\Users\kavee\EdgeAI_Project\datasets\sl_char_dataset")
TRAIN_IMG = DS_DIR / "images" / "train"
TRAIN_LBL = DS_DIR / "labels" / "train"

VAL_IMG = DS_DIR / "images" / "val"
VAL_LBL = DS_DIR / "labels" / "val"

REJECT_DIR = DS_DIR / "rejected_noisy"
VAL_IMG.mkdir(parents=True, exist_ok=True)
VAL_LBL.mkdir(parents=True, exist_ok=True)
REJECT_DIR.mkdir(parents=True, exist_ok=True)

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VALID_PROVINCES = {"WP", "CP", "SP", "NP", "EP", "NW", "NC", "UV", "SG"}


def clean_and_validate_label(lbl_path: Path) -> list[str] | None:
    """
    1. Removes duplicate overlapping character boxes (IoU > 0.55)
    2. Reconstructs the text in reading order (top-to-bottom, left-to-right)
    3. Keeps ONLY labels that match valid Sri Lankan plate structure (clean ground truth)
    """
    raw_lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()
    boxes = []
    for ln in raw_lines:
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        if cid < 0 or cid >= len(CHARS):
            continue
        boxes.append({
            "cid": cid,
            "char": CHARS[cid],
            "xc": xc,
            "yc": yc,
            "bw": bw,
            "bh": bh,
            "x1": xc - bw / 2.0,
            "y1": yc - bh / 2.0,
            "x2": xc + bw / 2.0,
            "y2": yc + bh / 2.0,
            "line": f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}",
        })

    if len(boxes) < 6 or len(boxes) > 9:
        return None

    # Non-Maximum Suppression to strip duplicate overlapping auto-boxes
    boxes.sort(key=lambda b: b["bw"] * b["bh"], reverse=True)
    kept = []
    for b in boxes:
        overlap = False
        for k in kept:
            ix1 = max(b["x1"], k["x1"])
            iy1 = max(b["y1"], k["y1"])
            ix2 = min(b["x2"], k["x2"])
            iy2 = min(b["y2"], k["y2"])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (b["bw"] * b["bh"]) + (k["bw"] * k["bh"]) - inter
            if union > 0 and (inter / union) > 0.50:
                overlap = True
                break
        if not overlap:
            kept.append(b)

    if len(kept) < 6 or len(kept) > 9:
        return None

    # Sort reading order: cluster rows by Y center, then sort left-to-right
    avg_h = sum(b["bh"] for b in kept) / len(kept)
    kept.sort(key=lambda b: (round(b["yc"] / max(avg_h * 0.65, 0.08)), b["xc"]))
    text = "".join(b["char"] for b in kept)

    # Validate Sri Lankan Plate Grammar so the model trains ONLY on clean samples
    is_valid_sl = (
        re.match(r"^[A-Z]{2,3}\d{4}$", text) is not None
        or (len(text) in (8, 9) and text[:2] in VALID_PROVINCES and re.match(r"^[A-Z]{2,3}\d{4}$", text[2:]) is not None)
        or re.match(r"^\d{2,3}SRI\d{4}$", text) is not None
    )
    if not is_valid_sl:
        return None

    return [b["line"] for b in kept]


def prepare_dataset():
    # Move any existing val files back so split is deterministic
    for p in VAL_IMG.glob("*.jpg"):
        shutil.move(str(p), str(TRAIN_IMG / p.name))
    for p in VAL_LBL.glob("*.txt"):
        shutil.move(str(p), str(TRAIN_LBL / p.name))

    all_images = sorted(TRAIN_IMG.glob("*.jpg"))
    clean_images = []
    rejected = 0

    for img_path in all_images:
        lbl_path = TRAIN_LBL / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        cleaned_lines = clean_and_validate_label(lbl_path)
        if cleaned_lines is None:
            shutil.move(str(img_path), str(REJECT_DIR / img_path.name))
            shutil.move(str(lbl_path), str(REJECT_DIR / lbl_path.name))
            rejected += 1
        else:
            lbl_path.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")
            clean_images.append(img_path)

    random.seed(42)
    random.shuffle(clean_images)
    val_count = int(len(clean_images) * 0.15)
    val_set = clean_images[:val_count]

    for img_path in val_set:
        lbl_path = TRAIN_LBL / f"{img_path.stem}.txt"
        shutil.move(str(img_path), str(VAL_IMG / img_path.name))
        shutil.move(str(lbl_path), str(VAL_LBL / lbl_path.name))

    yaml_path = DS_DIR / "data.yaml"
    yaml_content = f"""path: {DS_DIR.as_posix()}
train: images/train
val: images/val

nc: {len(CHARS)}
names: {list(CHARS)}
"""
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"[DATASET READY] Clean Train: {len(clean_images) - len(val_set)} | Clean Val: {len(val_set)} | Filtered Noisy: {rejected}")
    return yaml_path


def train_model(yaml_path: Path):
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(yaml_path),
        epochs=65,
        patience=15,
        imgsz=416,
        batch=32,
        device=0,
        workers=4,
        project=r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect",
        name="sl_char_reader_pro",
        exist_ok=True,
        # --- Pro ANPR Augmentations (NEVER flip or mosaic license plate characters!) ---
        fliplr=0.0,         # Critical: horizontal flip turns '3','B','E','5' backwards
        flipud=0.0,
        mosaic=0.0,         # Critical: mosaic cuts characters in half
        mixup=0.0,
        degrees=6.0,        # Slight tilt robustness for camera angle
        shear=4.0,          # Perspective slant robustness
        perspective=0.0005,
        scale=0.25,
        translate=0.05,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,          # Handles shadow & headlight glare
        cos_lr=True,
        amp=True,
    )


if __name__ == "__main__":
    yaml_file = prepare_dataset()
    train_model(yaml_file)
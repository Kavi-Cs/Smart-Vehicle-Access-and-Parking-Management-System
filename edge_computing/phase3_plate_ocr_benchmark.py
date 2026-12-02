import argparse
import csv
import inspect
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import easyocr
import numpy as np

try:
    from fast_plate_ocr import LicensePlateRecognizer
    HAS_FAST_PLATE_OCR = True
except ImportError:
    LicensePlateRecognizer = None  # type: ignore
    HAS_FAST_PLATE_OCR = False

# ==============================================================================
# CONFIGURATION & SRI LANKAN DMT CONSTANTS
# ==============================================================================
DEFAULT_INPUT_DIR = Path(__file__).resolve().parent / "phase2_output"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "phase3_output"

# Global end-to-end LPR models (handles both 1-line & 2-line plates directly)
FPO_PRIMARY_MODEL = "cct-s-v1-global-model"
FPO_FALLBACK_MODEL = "cct-xs-v1-global-model"

PROVINCE_CODES = {"WP", "CP", "SP", "NP", "EP", "NW", "NC", "UP", "SG"}
PROVINCE_ALLOWLIST = "CEGNPSUW"
PROVINCE_POS1_ALLOWLIST = "CENSUW"
PROVINCE_POS2_ALLOWLIST = "CGPW"

# Hotfix #3: P75 interior luminance gate lowered to 115.0.
# White/yellow plates have P75 >= 115 even with dark bumper margins -> NORM ONLY.
# Only genuinely black-background plates (P75 < 115) trigger INV polarity.
DARK_PLATE_P75_THRESHOLD = 115.0

# Hotfix #2: Early-exit & fallback thresholds
FPO_RANK1_EARLY_EXIT_CONF = 0.72
FPO_RANK2_EARLY_EXIT_CONF = 0.75
FPO_SUFFICIENT_CONF = 0.55        # Skip EasyOCR fallback when FPO + DMT yields valid plate >= 0.55
PROVINCE_MIN_CONF = 0.55

# Context-aware character confusion tables
DIGIT_TO_LETTER = {
    "0": "O", "1": "I", "2": "Z", "3": "E", "4": "A",
    "5": "S", "6": "G", "7": "T", "8": "B", "9": "P",
}
LETTER_TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0", "U": "0",
    "I": "1", "L": "1", "J": "1", "|": "1",
    "Z": "2",
    "E": "3",
    "A": "4", "H": "4", "K": "4",
    "S": "5",
    "G": "6", "C": "6",
    "T": "7",
    "B": "8",
}

ALNUM_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
ALPHA_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGIT_ALLOWLIST = "0123456789"

SHARPEN_KERNEL_3X3 = np.array(
    [[0, -1, 0],
     [-1, 5, -1],
     [0, -1, 0]],
    dtype=np.float32,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PLATELESS_TOKENS = ("plateless", "no_plate", "noplate", "unplated", "without_plate")


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
@dataclass
class CropItem:
    rank: int
    path: Path


@dataclass
class VehicleRecord:
    vehicle_id: int
    vehicle_class: str
    direction: str
    crops: List[CropItem] = field(default_factory=list)
    is_plate_locked: bool = True


@dataclass
class OCRCandidate:
    plate: str
    is_valid: bool
    format_type: str       # '3L', '2L', 'OLD_NUM', 'PLATELESS', 'INVALID'
    conf: float
    score: float
    raw_text: str
    engine: str            # 'FPO' or 'EASY'
    polarity: str          # 'NORM' or 'INV'
    mode: str              # 'FPO-FULL', 'FPO-2L-CONCAT', '1-LINE', '1-LINE-REC', '2-LINE', 'PLATELESS'
    edit_cost: int = 0
    embedded_prov: str = ""
    rank: int = 1
    p75_lum: float = 180.0
    crop_path: Optional[Path] = None
    vis_image: Optional[np.ndarray] = None


# ==============================================================================
# DATASET AUTO-DISCOVERY (PHASE 2 LAYOUTS + PLATE-LOCKED DETECTION)
# ==============================================================================
def normalize_class(raw_cls: str) -> str:
    s = str(raw_cls).upper().strip().replace("_", "/").replace("-", "/")
    if any(k in s for k in ("BIKE", "MOTOR", "3W", "TUK", "THREE", "AUTO")):
        return "BIKE/3W"
    if any(k in s for k in ("TRUCK", "LORRY", "BUS", "HEAVY", "VAN")):
        return "TRUCK" if any(k in s for k in ("TRUCK", "LORRY", "HEAVY")) else ("BUS" if "BUS" in s else "CAR")
    return "CAR" if not s else s


def normalize_direction(raw_dir: str) -> str:
    s = str(raw_dir).upper().strip()
    if "EXIT" in s or "OUT" in s:
        return "EXIT"
    if "ENT" in s or "IN" in s:
        return "ENTRY"
    return s or "UNKNOWN"


def parse_int_id(val: str) -> Optional[int]:
    m = re.search(r"(\d+)", str(val))
    return int(m.group(1)) if m else None


def parse_bool_flag(val: object) -> Optional[bool]:
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "y", "locked", "plate_locked", "detected"):
        return True
    if s in ("false", "0", "no", "n", "plateless", "no_plate", "unplated", "none", "missing"):
        return False
    return None


def parse_rank_from_name(name: str) -> int:
    for pat in (r"rank[_\-#]?(\d+)", r"[_\-]r(\d+)(?:[_\-\.]|$)", r"top[_\-]?(\d+)", r"crop[_\-]?(\d+)"):
        m = re.search(pat, name, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return 99


def parse_metadata_from_path(path: Path) -> Tuple[Optional[int], str, str, int]:
    joined = f"{path.parent.name}_{path.stem}"
    vid = None
    for pat in (r"(?:id|veh|vehicle|track|trk)[_\-#]?0*(\d+)", r"^0*(\d+)[_\-]"):
        m = re.search(pat, joined, re.IGNORECASE)
        if m:
            vid = int(m.group(1))
            break

    upper = joined.upper()
    vcls = "CAR"
    if any(k in upper for k in ("BIKE", "3W", "TUK", "MOTOR")):
        vcls = "BIKE/3W"
    elif any(k in upper for k in ("TRUCK", "LORRY")):
        vcls = "TRUCK"
    elif "BUS" in upper:
        vcls = "BUS"

    vdir = "EXIT" if "EXIT" in upper else ("ENTRY" if "ENTRY" in upper else "UNKNOWN")
    rank = parse_rank_from_name(path.stem)
    return vid, vcls, vdir, rank


def discover_plate_locked_ids(input_dir: Path) -> Optional[Set[int]]:
    """Checks phase2_output/plate_locked/ to identify plate-locked vehicle IDs."""
    locked_dir = input_dir / "plate_locked"
    if not locked_dir.exists() or not locked_dir.is_dir():
        found = [p for p in input_dir.iterdir() if p.is_dir() and p.name.lower() == "plate_locked"]
        if not found:
            return None
        locked_dir = found[0]

    locked_ids: Set[int] = set()
    for p in locked_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            vid, _, _, _ = parse_metadata_from_path(p)
            if vid is not None:
                locked_ids.add(vid)
    return locked_ids if locked_ids else None


def load_phase2_dataset(input_dir: Path) -> List[VehicleRecord]:
    """Auto-discovers Phase 2 vehicles, Top-3 crops, and plate-locked status."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Phase 2 input directory not found: {input_dir}")

    locked_ids = discover_plate_locked_ids(input_dir)
    vehicles: Dict[int, VehicleRecord] = {}
    explicit_locked_flags: Dict[int, bool] = {}

    all_images = [
        p for p in sorted(input_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        and not any(skip in p.parts for skip in ("ocr_cards", "debug", "annotated_frames"))
    ]

    for csv_path in sorted(input_dir.glob("*.csv")):
        try:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    continue
                fields = {c.lower().strip(): c for c in reader.fieldnames}
                id_col = next((fields[k] for k in ("vehicle_id", "track_id", "id", "tid") if k in fields), None)
                if not id_col:
                    continue

                cls_col = next((fields[k] for k in ("vehicle_class", "class", "cls", "type", "label", "category") if k in fields), None)
                dir_col = next((fields[k] for k in ("direction", "dir", "event", "flow") if k in fields), None)
                crop_col = next((fields[k] for k in ("crop_path", "plate_path", "image_path", "filepath", "file", "path") if k in fields), None)
                crops_list_col = next((fields[k] for k in ("crop_paths", "top3_paths", "plate_crops", "crops") if k in fields), None)
                rank_col = next((fields[k] for k in ("rank", "crop_rank", "top_rank") if k in fields), None)
                lock_col = next((fields[k] for k in ("plate_locked", "has_plate", "plate_detected", "plate_status", "status", "locked") if k in fields), None)

                for row in reader:
                    vid = parse_int_id(row.get(id_col, ""))
                    if vid is None:
                        continue
                    vcls = normalize_class(row.get(cls_col, "CAR")) if cls_col else "CAR"
                    vdir = normalize_direction(row.get(dir_col, "UNKNOWN")) if dir_col else "UNKNOWN"
                    if vid not in vehicles:
                        vehicles[vid] = VehicleRecord(vid, vcls, vdir)
                    else:
                        if vehicles[vid].vehicle_class == "CAR" and vcls != "CAR":
                            vehicles[vid].vehicle_class = vcls
                        if vehicles[vid].direction == "UNKNOWN" and vdir != "UNKNOWN":
                            vehicles[vid].direction = vdir

                    if lock_col and row.get(lock_col) is not None:
                        bf = parse_bool_flag(row[lock_col])
                        if bf is not None:
                            explicit_locked_flags[vid] = bf

                    def resolve_crop(p_str: str) -> Optional[Path]:
                        p_str = p_str.strip().strip('"').strip("'")
                        if not p_str:
                            return None
                        p = Path(p_str)
                        if p.exists():
                            return p
                        rel = input_dir / p_str
                        if rel.exists():
                            return rel
                        return next((img for img in all_images if img.name == p.name), None)

                    if crop_col and row.get(crop_col):
                        rp = resolve_crop(row[crop_col])
                        if rp:
                            rk = parse_int_id(row[rank_col]) if (rank_col and row.get(rank_col)) else parse_rank_from_name(rp.stem)
                            vehicles[vid].crops.append(CropItem(rk or 1, rp))
                    elif crops_list_col and row.get(crops_list_col):
                        parts = re.split(r"[;|,]", row[crops_list_col].strip("[]"))
                        for idx, item in enumerate(parts, 1):
                            rp = resolve_crop(item)
                            if rp:
                                vehicles[vid].crops.append(CropItem(idx, rp))
        except Exception:
            continue

    if not any(v.crops for v in vehicles.values()):
        for json_path in sorted(input_dir.glob("*.json")):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                records = data if isinstance(data, list) else data.get("vehicles", data.get("tracks", []))
                if not isinstance(records, list):
                    continue
                for rec in records:
                    if not isinstance(rec, dict):
                        continue
                    vid = parse_int_id(rec.get("vehicle_id", rec.get("track_id", rec.get("id", ""))))
                    if vid is None:
                        continue
                    vcls = normalize_class(rec.get("vehicle_class", rec.get("class", "CAR")))
                    vdir = normalize_direction(rec.get("direction", "UNKNOWN"))
                    veh = vehicles.setdefault(vid, VehicleRecord(vid, vcls, vdir))
                    for lk in ("plate_locked", "has_plate", "plate_detected", "plate_status"):
                        if lk in rec:
                            bf = parse_bool_flag(rec[lk])
                            if bf is not None:
                                explicit_locked_flags[vid] = bf
                    for idx, cp in enumerate(rec.get("crops", rec.get("top3_crops", rec.get("plate_crops", []))), 1):
                        p_str = cp["path"] if isinstance(cp, dict) else str(cp)
                        p = Path(p_str) if Path(p_str).exists() else (input_dir / p_str)
                        if p.exists():
                            rk = int(cp.get("rank", idx)) if isinstance(cp, dict) else idx
                            veh.crops.append(CropItem(rk, p))
            except Exception:
                continue

    attached_paths = {c.path.resolve() for v in vehicles.values() for c in v.crops}
    for img_path in all_images:
        if img_path.resolve() in attached_paths:
            continue
        if any(tok in img_path.stem.lower() for tok in ("full_frame", "vehicle_frame", "overview", "card")):
            continue
        vid, vcls, vdir, rank = parse_metadata_from_path(img_path)
        if vid is None:
            continue
        if vid not in vehicles:
            vehicles[vid] = VehicleRecord(vid, vcls, vdir)
        vehicles[vid].crops.append(CropItem(rank, img_path))

    final_vehicles: List[VehicleRecord] = []
    for vid in sorted(vehicles.keys()):
        veh = vehicles[vid]
        seen = set()
        unique_crops = []
        for c in sorted(veh.crops, key=lambda x: (x.rank, x.path.name)):
            rp = c.path.resolve()
            if rp not in seen:
                seen.add(rp)
                unique_crops.append(c)

        for i, c in enumerate(unique_crops, 1):
            if c.rank == 99:
                c.rank = i
        veh.crops = unique_crops[:3]

        if vid in explicit_locked_flags:
            veh.is_plate_locked = explicit_locked_flags[vid] and bool(veh.crops)
        elif locked_ids is not None:
            veh.is_plate_locked = (vid in locked_ids) and bool(veh.crops)
        else:
            if not veh.crops:
                veh.is_plate_locked = False
            else:
                all_plateless_paths = all(
                    any(tok in str(c.path).lower() for tok in PLATELESS_TOKENS)
                    for c in veh.crops
                )
                veh.is_plate_locked = not all_plateless_paths

        if not veh.crops and veh.is_plate_locked:
            continue
        final_vehicles.append(veh)

    return final_vehicles


# ==============================================================================
# P75 LUMINANCE GATE & PLATE PREPROCESSING
# ==============================================================================
def measure_p75_interior_luminance(bgr: np.ndarray) -> float:
    """
    Computes 75th-percentile grayscale luminance of the inner plate core.
    White/yellow plates stay >= 115 even with dark bumper margins -> NORM ONLY.
    Only genuinely black-background plates fall < 115 -> INV polarity.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    y0, y1 = int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.82))
    x0, x1 = int(w * 0.14), max(int(w * 0.14) + 1, int(w * 0.86))
    core = gray[y0:y1, x0:x1]
    if core.size == 0:
        return float(np.percentile(gray, 75))
    return float(np.percentile(core, 75))


def estimate_and_deskew(gray_or_bgr: np.ndarray, max_angle: float = 12.0) -> np.ndarray:
    """Estimates dominant plate tilt via HoughLinesP and rotates gently to level."""
    gray = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY) if gray_or_bgr.ndim == 3 else gray_or_bgr
    h, w = gray.shape[:2]
    if h < 16 or w < 24:
        return gray_or_bgr

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=25,
        minLineLength=max(18, int(w * 0.25)),
        maxLineGap=10,
    )
    if lines is None:
        return gray_or_bgr

    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 10:
            continue
        angle = np.degrees(np.arctan2(dy, dx))
        if -max_angle <= angle <= max_angle:
            angles.append(angle)

    if not angles:
        return gray_or_bgr

    median_angle = float(np.median(angles))
    if abs(median_angle) < 1.2:
        return gray_or_bgr

    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    border_val = (255, 255, 255) if gray_or_bgr.ndim == 3 else 255
    return cv2.warpAffine(
        gray_or_bgr,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
        borderValue=border_val,
    )


def unsharp_mask(img: np.ndarray, sigma: float = 1.0, strength: float = 0.55) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)


def apply_small_crop_sharpening(gray: np.ndarray) -> np.ndarray:
    sharp = cv2.filter2D(gray, -1, SHARPEN_KERNEL_3X3)
    return cv2.addWeighted(sharp, 0.55, gray, 0.45, 0)


def pad_for_ocr(img: np.ndarray, pad: int = 14) -> np.ndarray:
    if img is None or img.size == 0:
        return img
    if img.ndim == 2:
        border_val = int(np.percentile(img, 85))
    else:
        border_val = tuple(int(np.percentile(img[:, :, c], 85)) for c in range(3))
    return cv2.copyMakeBorder(
        img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=border_val
    )


def preprocess_plate(
    bgr: np.ndarray,
    vehicle_class: str = "CAR",
    target_h: int = 96,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float, float]:
    """
    Returns (deskewed_bgr, norm_gray, inv_gray_or_None, aspect_ratio, p75_lum):
      - P75 >= 115 -> NORM ONLY (inv_gray is None; white/yellow plates never inverted)
      - P75 < 115  -> generates INV polarity (255 - gray) + CLAHE for dark plates
    """
    h, w = bgr.shape[:2]
    ar = w / max(float(h), 1.0)
    p75_lum = measure_p75_interior_luminance(bgr)
    is_small_or_bike = (h < 38) or (vehicle_class == "BIKE/3W")

    if ar < 1.85:
        effective_h = 160 if is_small_or_bike else 144
    elif is_small_or_bike:
        effective_h = 128
    elif h < 42:
        effective_h = 112
    else:
        effective_h = target_h

    scale = effective_h / max(float(h), 1.0)
    new_w = max(24, int(round(w * scale)))
    resized = cv2.resize(bgr, (new_w, effective_h), interpolation=cv2.INTER_CUBIC)
    deskewed_bgr = estimate_and_deskew(resized)

    lab = cv2.cvtColor(deskewed_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    norm_gray = apply_small_crop_sharpening(l_eq) if is_small_or_bike else unsharp_mask(l_eq, sigma=1.0, strength=0.55)

    inv_gray: Optional[np.ndarray] = None
    if p75_lum < DARK_PLATE_P75_THRESHOLD:
        raw_gray = cv2.cvtColor(deskewed_bgr, cv2.COLOR_BGR2GRAY)
        inv_eq = clahe.apply(cv2.bitwise_not(raw_gray))
        inv_gray = apply_small_crop_sharpening(inv_eq) if is_small_or_bike else unsharp_mask(inv_eq, sigma=1.0, strength=0.55)

    return deskewed_bgr, norm_gray, inv_gray, ar, p75_lum


# ==============================================================================
# SRI LANKAN DMT GRAMMAR ENGINE (LETTER-FIRST PRIORITY)
# ==============================================================================
def clean_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def repair_to_letters(s: str) -> Tuple[str, int]:
    out = []
    edits = 0
    for ch in s:
        if "A" <= ch <= "Z":
            out.append(ch)
        elif ch in DIGIT_TO_LETTER:
            out.append(DIGIT_TO_LETTER[ch])
            edits += 1
        else:
            return "", 99
    return "".join(out), edits


def repair_to_digits(s: str) -> Tuple[str, int]:
    out = []
    edits = 0
    for ch in s:
        if "0" <= ch <= "9":
            out.append(ch)
        elif ch in LETTER_TO_DIGIT:
            out.append(LETTER_TO_DIGIT[ch])
            edits += 1
        else:
            return "", 99
    return "".join(out), edits


def parse_sri_lankan_dmt(raw_text: str) -> Tuple[str, bool, str, int, str]:
    """
    Parses raw OCR text into canonical Sri Lankan DMT format:
      - Modern 3-letter : [A-Z]{3}-\\d{4}
      - Modern 2-letter : [A-Z]{2}-\\d{4}
      - Old numeric     : \\d{2,3}-\\d{4} (strictly when raw prefix is digits-only)
    """
    cleaned = clean_alnum(raw_text)
    if len(cleaned) < 6:
        return cleaned, False, "INVALID", 99, ""

    embedded_prov = ""
    body = cleaned

    if len(body) >= 8 and body[:2] in PROVINCE_CODES:
        if not (body[:2] == "EP" and len(body) == 8):
            embedded_prov = body[:2]
            body = body[2:]

    candidate_splits: List[Tuple[str, str, int]] = []

    def add_split(pref: str, tail: str, base_pen: int = 0):
        if len(tail) == 4 and 2 <= len(pref) <= 3:
            candidate_splits.append((pref, tail, base_pen))

    tokens = [re.sub(r"[^A-Z0-9]", "", t) for t in re.split(r"[\s\-]+", raw_text.upper()) if re.sub(r"[^A-Z0-9]", "", t)]
    if len(tokens) >= 2 and len(tokens[-1]) == 4:
        prev = tokens[-2]
        if 2 <= len(prev) <= 3:
            add_split(prev, tokens[-1], 0)
        elif len(prev) == 4 and prev[0] in ("E", "I", "L", "B", "1"):
            add_split(prev[1:], tokens[-1], 1)
        elif len(prev) == 1 and len(tokens) >= 3 and 2 <= len(tokens[-3]) <= 3:
            add_split(tokens[-3], tokens[-1], 1)

    if len(body) in (6, 7):
        add_split(body[:-4], body[-4:], 0)
    elif len(body) == 8:
        add_split(body[1:-4], body[-4:], 1)
        add_split(body[:-5], body[-5:-1], 1)
        add_split(body[2:-4], body[-4:], 2)
    elif len(body) == 9:
        add_split(body[2:-4], body[-4:], 1)
        add_split(body[1:-5], body[-5:-1], 2)
    elif len(body) > 9:
        add_split(body[-7:-4], body[-4:], 2)
        add_split(body[-6:-4], body[-4:], 2)

    best_tuple = (cleaned, False, "INVALID", 99, embedded_prov)
    best_rank_key = (-1, -99, -1)

    for raw_pref, raw_tail, base_pen in candidate_splits:
        tail_digits, tail_edits = repair_to_digits(raw_tail)
        if not tail_digits or tail_edits > 2:
            continue

        has_alpha_in_pref = any("A" <= ch <= "Z" for ch in raw_pref)
        all_digits_in_pref = all("0" <= ch <= "9" for ch in raw_pref)

        if has_alpha_in_pref:
            pref_letters, pref_edits = repair_to_letters(raw_pref)
            if pref_letters and pref_edits <= 1:
                total_edits = base_pen + pref_edits + tail_edits
                if total_edits > 2:
                    continue
                fmt = "3L" if len(pref_letters) == 3 else "2L"
                tier = 30 if total_edits == 0 else 24
                len_tie = 2 if fmt == "3L" else 1
                rank_key = (tier, -total_edits, len_tie)
                if rank_key > best_rank_key:
                    best_rank_key = rank_key
                    best_tuple = (f"{pref_letters}-{tail_digits}", True, fmt, total_edits, embedded_prov)

        elif all_digits_in_pref:
            pref_num = int(raw_pref)
            if (len(raw_pref) == 2 and 1 <= pref_num <= 99) or (len(raw_pref) == 3 and 100 <= pref_num <= 309):
                total_edits = base_pen + tail_edits
                if total_edits > 1:
                    continue
                rank_key = (15, -total_edits, 0)
                if rank_key > best_rank_key:
                    best_rank_key = rank_key
                    best_tuple = (f"{raw_pref}-{tail_digits}", True, "OLD_NUM", total_edits, embedded_prov)

    return best_tuple


def compute_candidate_score(
    is_valid: bool,
    fmt: str,
    conf: float,
    edit_cost: int,
    engine: str,
    mode: str,
) -> float:
    """Ranks OCR candidates across fast-plate-ocr (FPO) and EasyOCR (EASY)."""
    if not is_valid:
        return conf * 0.45
    fmt_bonus = {"3L": 1.24, "2L": 1.22, "OLD_NUM": 0.92}.get(fmt, 0.0)
    edit_penalty = 0.11 * edit_cost
    engine_bonus = 0.04 if engine == "FPO" else 0.0
    mode_tiebreak = 0.01 if "REC" not in mode else 0.0
    return fmt_bonus + conf - edit_penalty + engine_bonus + mode_tiebreak


# ==============================================================================
# FAST-PLATE-OCR WRAPPER (HOTFIX #1: UNPACK PlatePrediction + HOTFIX #2: CPU)
# ==============================================================================
def init_fast_plate_ocr(use_gpu: bool = False) -> Optional[object]:
    """
    Hotfix #2: Initializes fast-plate-ocr on CPU by default (eliminates CUDA 13
    cublasLt64_13.dll warnings and runs at ~12ms/crop with zero DLL overhead).
    """
    if not HAS_FAST_PLATE_OCR or LicensePlateRecognizer is None:
        print("[WARN] fast-plate-ocr is not installed. Run: pip install fast-plate-ocr")
        print("[WARN] Falling back to P75-gated EasyOCR only.")
        return None

    sig = inspect.signature(LicensePlateRecognizer.__init__)
    params = sig.parameters
    device_str = "cuda" if use_gpu else "cpu"
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]

    for model_name in (FPO_PRIMARY_MODEL, FPO_FALLBACK_MODEL):
        try:
            kwargs = {}
            if "device" in params:
                kwargs["device"] = device_str
            elif "providers" in params:
                kwargs["providers"] = providers

            first_param = next((p for p in params if p != "self"), None)
            if first_param:
                kwargs[first_param] = model_name
                recognizer = LicensePlateRecognizer(**kwargs)
            else:
                recognizer = LicensePlateRecognizer(model_name, **kwargs)

            dummy = np.full((64, 160, 3), 200, dtype=np.uint8)
            recognizer.run(dummy, return_confidence=True)
            print(f"[INFO] Initialized fast-plate-ocr ({model_name}, device={device_str})")
            return recognizer
        except Exception as exc:
            print(f"[WARN] Could not load {model_name}: {exc}")

    return None


def run_fpo_inference(recognizer: object, img: np.ndarray) -> Tuple[str, float]:
    """
    Hotfix #1: Properly unpacks PlatePrediction(plate=..., charprobs=...) objects
    (as well as legacy tuple/dict/string outputs) and averages active charprobs.
    """
    if recognizer is None or img is None or img.size == 0:
        return "", 0.0
    try:
        res = recognizer.run(img, return_confidence=True)

        if isinstance(res, tuple) and len(res) >= 2:
            plates, conf_arr = res[0], res[1]
            first_item = plates[0] if isinstance(plates, (list, tuple, np.ndarray)) and len(plates) > 0 else plates
            first_conf = conf_arr[0] if isinstance(conf_arr, (list, tuple, np.ndarray)) and len(conf_arr) > 0 else conf_arr
        elif isinstance(res, (list, tuple)) and len(res) > 0:
            first_item = res[0]
            first_conf = None
        else:
            first_item = res
            first_conf = None

        if hasattr(first_item, "plate"):
            raw_plate = str(getattr(first_item, "plate") or "")
            char_probs = getattr(first_item, "charprobs", first_conf)
        elif isinstance(first_item, dict):
            raw_plate = str(first_item.get("plate", ""))
            char_probs = first_item.get("charprobs", first_conf)
        else:
            raw_plate = str(first_item or "")
            char_probs = first_conf

        clean_plate = raw_plate.replace("_", "").strip().upper()
        if not clean_plate:
            return "", 0.0

        if char_probs is not None:
            c_flat = np.asarray(char_probs, dtype=np.float32).reshape(-1)
            n_chars = max(1, len(clean_plate))
            valid_probs = c_flat[:n_chars] if c_flat.size >= n_chars else c_flat
            conf = float(np.mean(valid_probs)) if valid_probs.size > 0 else 0.0
        else:
            conf = 0.75

        return clean_plate, conf
    except Exception:
        return "", 0.0


def run_fpo_crop_pass(
    recognizer: object,
    deskewed_bgr: np.ndarray,
    norm_gray: np.ndarray,
    inv_gray: Optional[np.ndarray],
    ar: float,
    p75_lum: float,
    rank: int,
    crop_path: Path,
) -> List[OCRCandidate]:
    """
    Runs fast-plate-ocr on the crop with P75 < 115 luminance gating:
      - Evaluates deskewed BGR & enhanced gray directly (natively reads 1-line & 2-line plates).
      - For 2-line plates (AR < 1.85), also tests a horizontal [top | bottom] strip stitch.
      - Never runs INV polarity when P75 >= 115.
    """
    candidates: List[OCRCandidate] = []
    if recognizer is None:
        return candidates

    is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)

    def eval_fpo_image(img_in: np.ndarray, pol_tag: str, mode_tag: str, vis_img: np.ndarray):
        raw_txt, conf = run_fpo_inference(recognizer, img_in)
        if not raw_txt:
            return
        plate, is_valid, fmt, edits, prov = parse_sri_lankan_dmt(raw_txt)
        score = compute_candidate_score(is_valid, fmt, conf, edits, "FPO", mode_tag)
        candidates.append(
            OCRCandidate(
                plate, is_valid, fmt, conf, score, raw_txt,
                "FPO", pol_tag, mode_tag, edits, prov, rank, p75_lum, crop_path, vis_img
            )
        )

    if is_dark:
        eval_fpo_image(inv_gray, "INV", "FPO-FULL", inv_gray)
        best_inv = max(candidates, key=lambda c: c.score) if candidates else None
        if best_inv is None or (not best_inv.is_valid) or best_inv.conf < 0.70:
            eval_fpo_image(deskewed_bgr, "NORM", "FPO-FULL", norm_gray)
    else:
        eval_fpo_image(deskewed_bgr, "NORM", "FPO-FULL", norm_gray)
        best_bgr = max(candidates, key=lambda c: c.score) if candidates else None
        if best_bgr is None or (not best_bgr.is_valid) or best_bgr.conf < 0.72:
            eval_fpo_image(norm_gray, "NORM", "FPO-FULL", norm_gray)

    best_so_far = max(candidates, key=lambda c: c.score) if candidates else None
    if ar < 1.85 and (best_so_far is None or not best_so_far.is_valid or best_so_far.conf < 0.75 or best_so_far.edit_cost > 0):
        target_vis = inv_gray if (is_dark and inv_gray is not None) else norm_gray
        pol_use = "INV" if is_dark else "NORM"
        th, tw = target_vis.shape[:2]
        top_band = target_vis[0 : int(round(th * 0.58)), :]
        bot_band = target_vis[int(round(th * 0.42)) : th, :]
        band_h = 64
        top_r = cv2.resize(top_band, (max(16, int(round(top_band.shape[1] * band_h / max(top_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        bot_r = cv2.resize(bot_band, (max(16, int(round(bot_band.shape[1] * band_h / max(bot_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        sep = np.full((band_h, 12), int(np.percentile(target_vis, 85)), dtype=np.uint8)
        stitched = np.hstack([top_r, sep, bot_r])
        eval_fpo_image(stitched, pol_use, "FPO-2L-CONCAT", stitched)

    return candidates


# ==============================================================================
# EASYOCR FALLBACK WRAPPERS (P75-GATED SECONDARY VOTER)
# ==============================================================================
def run_readtext(
    reader: easyocr.Reader,
    img: np.ndarray,
    allowlist: str = ALNUM_ALLOWLIST + "- ",
) -> Tuple[str, float]:
    if img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        return "", 0.0
    padded = pad_for_ocr(img, pad=14)
    results = reader.readtext(
        padded,
        detail=1,
        paragraph=False,
        allowlist=allowlist,
        text_threshold=0.35,
        low_text=0.25,
        link_threshold=0.30,
        mag_ratio=1.5,
        canvas_size=1280,
        slope_ths=0.3,
        width_ths=0.75,
    )
    if not results:
        return "", 0.0

    items = []
    for bbox, txt, conf in results:
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        cx = sum(xs) / 4.0
        cy = sum(ys) / 4.0
        bh = max(ys) - min(ys)
        items.append((cx, cy, bh, txt.strip(), float(conf)))

    med_h = statistics.median([it[2] for it in items]) if items else 20.0
    items.sort(key=lambda it: it[1])
    lines: List[List[tuple]] = []
    for it in items:
        if not lines or abs(it[1] - lines[-1][0][1]) > max(12.0, med_h * 0.45):
            lines.append([it])
        else:
            lines[-1].append(it)

    ordered_texts = []
    confs = []
    for line in lines:
        line.sort(key=lambda it: it[0])
        for it in line:
            if it[3]:
                ordered_texts.append(it[3])
                confs.append(it[4])

    if not ordered_texts:
        return "", 0.0
    return " ".join(ordered_texts), float(np.mean(confs))


def run_recognize(
    reader: easyocr.Reader,
    img: np.ndarray,
    allowlist: str = ALNUM_ALLOWLIST,
) -> Tuple[str, float]:
    if img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        return "", 0.0
    padded = pad_for_ocr(img, pad=10)
    try:
        res = reader.recognize(
            padded,
            detail=1,
            allowlist=allowlist,
            batch_size=1,
        )
    except Exception:
        return "", 0.0

    if not res:
        return "", 0.0
    txt = str(res[0][1]).strip()
    conf = float(res[0][2])
    return txt, conf


def ocr_single_line_easy(
    reader: easyocr.Reader,
    gray: np.ndarray,
    polarity: str,
    rank: int,
    p75_lum: float,
    crop_path: Path,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    h, w = gray.shape[:2]

    raw_txt, conf = run_readtext(reader, gray, allowlist=ALNUM_ALLOWLIST + "- ")
    plate, is_valid, fmt, edits, prov = parse_sri_lankan_dmt(raw_txt)
    score = compute_candidate_score(is_valid, fmt, conf, edits, "EASY", "1-LINE")
    candidates.append(
        OCRCandidate(plate, is_valid, fmt, conf, score, raw_txt, "EASY", polarity, "1-LINE", edits, prov, rank, p75_lum, crop_path, gray)
    )

    if is_valid and conf >= 0.72 and edits == 0:
        return candidates

    rec_txt, rec_conf = run_recognize(reader, gray, allowlist=ALNUM_ALLOWLIST)
    if rec_txt:
        p2, v2, f2, e2, pr2 = parse_sri_lankan_dmt(rec_txt)
        s2 = compute_candidate_score(v2, f2, rec_conf, e2, "EASY", "1-LINE-REC")
        candidates.append(
            OCRCandidate(p2, v2, f2, rec_conf, s2, rec_txt, "EASY", polarity, "1-LINE-REC", e2, pr2, rank, p75_lum, crop_path, gray)
        )
        if v2 and rec_conf >= 0.78 and e2 == 0:
            return candidates

    body_crop = gray[:, int(w * 0.18):]
    if body_crop.shape[1] >= 24:
        rec_b_txt, rec_b_conf = run_recognize(reader, body_crop, allowlist=ALNUM_ALLOWLIST)
        if rec_b_txt:
            p3, v3, f3, e3, pr3 = parse_sri_lankan_dmt(rec_b_txt)
            s3 = compute_candidate_score(v3, f3, rec_b_conf, e3, "EASY", "1-LINE-REC")
            candidates.append(
                OCRCandidate(p3, v3, f3, rec_b_conf, s3, rec_b_txt, "EASY", polarity, "1-LINE-REC", e3, pr3, rank, p75_lum, crop_path, gray)
            )

    return candidates


def extract_top_prefix_letters(
    reader: easyocr.Reader,
    top_strip: np.ndarray,
) -> List[Tuple[str, float, str, str]]:
    h, w = top_strip.shape[:2]
    margin_x = max(1, int(w * 0.02))
    full_top = top_strip[:, margin_x : max(margin_x + 1, w - margin_x)]
    right_top = top_strip[:, int(w * 0.24) : max(int(w * 0.24) + 1, w - margin_x)]

    results: List[Tuple[str, float, str, str]] = []

    def clean_alpha_prefix(raw: str) -> Tuple[str, str]:
        s = re.sub(r"[^A-Z]", "", raw.upper())
        prov = ""
        if len(s) in (4, 5) and s[:2] in PROVINCE_CODES and s[:2] != "EP":
            prov = s[:2]
            s = s[2:]
        elif len(s) == 4 and s[0] in ("I", "L", "J", "E"):
            s = s[1:]
        return s, prov

    for roi in (right_top, full_top):
        if roi.shape[1] < 16 or roi.shape[0] < 12:
            continue
        t_rt, c_rt = run_readtext(reader, roi, allowlist=ALPHA_ALLOWLIST)
        if t_rt:
            pref, prov = clean_alpha_prefix(t_rt)
            if 2 <= len(pref) <= 3:
                results.append((pref, c_rt, t_rt, prov))
                if c_rt >= 0.72:
                    break

        if not t_rt or c_rt < 0.65:
            t_rec, c_rec = run_recognize(reader, roi, allowlist=ALPHA_ALLOWLIST)
            if t_rec:
                pref, prov = clean_alpha_prefix(t_rec)
                if 2 <= len(pref) <= 3:
                    results.append((pref, c_rec, t_rec, prov))
                    if c_rec >= 0.72:
                        break

    if not results or max(r[1] for r in results) < 0.35:
        if right_top.shape[1] >= 16 and right_top.shape[0] >= 12:
            t_num, c_num = run_recognize(reader, right_top, allowlist=DIGIT_ALLOWLIST)
            digits = re.sub(r"[^0-9]", "", t_num)
            if len(digits) in (2, 3):
                results.append((digits, c_num * 0.90, t_num, ""))

    return results


def extract_bottom_digits(
    reader: easyocr.Reader,
    bot_strip: np.ndarray,
) -> List[Tuple[str, float, str]]:
    h, w = bot_strip.shape[:2]
    margin_x = max(1, int(w * 0.03))
    clean_bot = bot_strip[:, margin_x : max(margin_x + 1, w - margin_x)]

    results: List[Tuple[str, float, str]] = []
    if clean_bot.shape[1] < 16 or clean_bot.shape[0] < 12:
        return results

    def normalize_4digits(raw: str) -> str:
        d = re.sub(r"[^0-9]", "", raw)
        if len(d) == 4:
            return d
        if len(d) == 5:
            if d[0] == "1":
                return d[1:]
            if d[-1] == "1":
                return d[:-1]
            return d[-4:]
        if len(d) > 5:
            return d[-4:]
        return ""

    t_rt, c_rt = run_readtext(reader, clean_bot, allowlist=DIGIT_ALLOWLIST)
    d_rt = normalize_4digits(t_rt)
    if d_rt:
        results.append((d_rt, c_rt, t_rt))

    if not d_rt or c_rt < 0.72:
        t_rec, c_rec = run_recognize(reader, clean_bot, allowlist=DIGIT_ALLOWLIST)
        d_rec = normalize_4digits(t_rec)
        if d_rec:
            results.append((d_rec, c_rec, t_rec))

    return results


def ocr_two_line_easy(
    reader: easyocr.Reader,
    gray: np.ndarray,
    polarity: str,
    rank: int,
    p75_lum: float,
    crop_path: Path,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    h, w = gray.shape[:2]

    top_strip = gray[0 : int(round(h * 0.58)), :]
    bot_strip = gray[int(round(h * 0.42)) : h, :]

    top_reads = extract_top_prefix_letters(reader, top_strip)
    bot_reads = extract_bottom_digits(reader, bot_strip)

    for pref, c_top, raw_top, prov in top_reads:
        for dig4, c_bot, raw_bot in bot_reads:
            combined_raw = f"{raw_top} {raw_bot}".strip()
            combined_clean = f"{pref}{dig4}"
            plate, is_valid, fmt, edits, prov2 = parse_sri_lankan_dmt(combined_clean)
            final_prov = prov or prov2
            conf = float(0.5 * (c_top + c_bot))
            score = compute_candidate_score(is_valid, fmt, conf, edits, "EASY", "2-LINE")
            candidates.append(
                OCRCandidate(
                    plate, is_valid, fmt, conf, score, combined_raw,
                    "EASY", polarity, "2-LINE", edits, final_prov, rank, p75_lum, crop_path, gray
                )
            )

    if not candidates or max(c.score for c in candidates) < 1.75:
        raw_full, conf_full = run_readtext(reader, gray, allowlist=ALNUM_ALLOWLIST + "- ")
        if raw_full:
            p_f, v_f, f_f, e_f, pr_f = parse_sri_lankan_dmt(raw_full)
            s_f = compute_candidate_score(v_f, f_f, conf_full, e_f, "EASY", "2-LINE-REC")
            candidates.append(
                OCRCandidate(p_f, v_f, f_f, conf_full, s_f, raw_full, "EASY", polarity, "2-LINE-REC", e_f, pr_f, rank, p75_lum, crop_path, gray)
            )

    if not candidates and (top_reads or bot_reads):
        best_top = max(top_reads, key=lambda r: r[1]) if top_reads else ("", 0.0, "", "")
        best_bot = max(bot_reads, key=lambda r: r[1]) if bot_reads else ("", 0.0, "")
        partial_raw = f"{best_top[2]} {best_bot[2]}".strip()
        partial_conf = max(best_top[1], best_bot[1]) * 0.5
        candidates.append(
            OCRCandidate(
                clean_alnum(partial_raw), False, "INVALID", partial_conf,
                partial_conf * 0.45, partial_raw, "EASY", polarity, "2-LINE", 99,
                best_top[3], rank, p75_lum, crop_path, gray
            )
        )

    return candidates


def run_easy_crop_pass(
    reader: easyocr.Reader,
    norm_gray: np.ndarray,
    inv_gray: Optional[np.ndarray],
    ar: float,
    p75_lum: float,
    rank: int,
    crop_path: Path,
) -> List[OCRCandidate]:
    """P75-gated EasyOCR fallback pass."""
    candidates: List[OCRCandidate] = []
    is_two_line = ar < 1.85
    is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)

    def run_pol(img_g: np.ndarray, pol_tag: str):
        if is_two_line:
            candidates.extend(ocr_two_line_easy(reader, img_g, pol_tag, rank, p75_lum, crop_path))
        else:
            candidates.extend(ocr_single_line_easy(reader, img_g, pol_tag, rank, p75_lum, crop_path))
            best_so_far = max((c.score for c in candidates), default=0.0)
            if ar < 2.15 and best_so_far < 1.45:
                candidates.extend(ocr_two_line_easy(reader, img_g, pol_tag, rank, p75_lum, crop_path))

    if is_dark:
        run_pol(inv_gray, "INV")
        best_first = max(candidates, key=lambda c: c.score) if candidates else None
        if best_first is None or (not best_first.is_valid) or best_first.conf < 0.60:
            run_pol(norm_gray, "NORM")
    else:
        run_pol(norm_gray, "NORM")

    return candidates


# ==============================================================================
# VERTICAL-PROJECTION PROVINCE STAMP EXTRACTOR
# ==============================================================================
def verify_stacked_w_vs_e(top_char_mask: np.ndarray, raw_char: str, conf: float) -> Tuple[str, float]:
    """Prevents blurred stacked 'W/P' from being misclassified as 'EP'."""
    if raw_char != "E":
        return raw_char, conf

    h, w = top_char_mask.shape[:2]
    if h < 6 or w < 6:
        return "", 0.0

    ys, xs = np.where(top_char_mask > 0)
    if ys.size < 10:
        return "", 0.0
    sub = top_char_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sh, sw = sub.shape[:2]
    if sh < 5 or sw < 5:
        return "", 0.0

    q_w = max(1, int(round(sw * 0.28)))
    left_band = sub[:, :q_w]
    right_band = sub[:, sw - q_w:]
    left_half = sub[:, :sw // 2]
    right_half = sub[:, sw - (sw // 2):]

    left_ink = float(np.count_nonzero(left_half))
    right_ink = float(np.count_nonzero(right_half))
    total_ink = max(left_ink + right_ink, 1.0)
    lr_symmetry = 1.0 - abs(left_ink - right_ink) / total_ink

    left_row_cov = float(np.mean(np.any(left_band > 0, axis=1)))
    right_row_cov = float(np.mean(np.any(right_band > 0, axis=1)))

    if lr_symmetry >= 0.72 and right_row_cov >= 0.55:
        return "W", min(conf, 0.78)
    if left_row_cov >= 0.78 and right_row_cov <= 0.65 and conf >= 0.75:
        return "E", conf
    return "", 0.0


def extract_province_stamp(
    reader: easyocr.Reader,
    bgr: np.ndarray,
    ar: float,
    p75_lum: float,
    preferred_polarity: str = "NORM",
) -> Tuple[str, float, Optional[np.ndarray]]:
    """Extracts Sri Lankan province stamp via vertical ink projection & W-vs-E guard."""
    h, w = bgr.shape[:2]
    if h < 12 or w < 24:
        return "", 0.0, None

    if ar < 1.85:
        roi_bgr = bgr[max(0, int(h * 0.02)) : max(8, int(h * 0.54)), max(0, int(w * 0.01)) : max(8, int(w * 0.26))]
    else:
        roi_bgr = bgr[max(0, int(h * 0.04)) : max(8, int(h * 0.96)), max(0, int(w * 0.01)) : max(8, int(w * 0.19))]

    rh, rw = roi_bgr.shape[:2]
    if rh < 8 or rw < 8:
        return "", 0.0, None

    scale = max(3.0, 72.0 / max(float(rh), 1.0))
    up = cv2.resize(roi_bgr, (max(16, int(round(rw * scale))), max(16, int(round(rh * scale)))), interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(4, 4))
    if p75_lum < DARK_PLATE_P75_THRESHOLD and preferred_polarity == "INV":
        raw_gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        roi_gray = unsharp_mask(clahe.apply(cv2.bitwise_not(raw_gray)), sigma=0.8, strength=0.55)
    else:
        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
        l_ch, _, _ = cv2.split(lab)
        roi_gray = unsharp_mask(clahe.apply(l_ch), sigma=0.8, strength=0.55)

    _, bin_inv = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bin_inv[:2, :] = 0
    bin_inv[-2:, :] = 0
    bin_inv[:, :2] = 0
    bin_inv[:, -2:] = 0

    ys, xs = np.where(bin_inv > 0)
    if ys.size < 30:
        return "", 0.0, roi_gray

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    ink_h = y1 - y0
    ink_w = x1 - x0
    if ink_h < 14 or ink_w < 8:
        return "", 0.0, roi_gray

    ink_ar = ink_w / float(ink_h)
    ink_mask = bin_inv[y0:y1, x0:x1]
    ink_gray = roi_gray[y0:y1, x0:x1]

    row_proj = np.sum(ink_mask > 0, axis=1).astype(np.float32)
    mid_lo = max(1, int(ink_h * 0.30))
    mid_hi = max(mid_lo + 1, int(ink_h * 0.70))
    top_peak = float(np.max(row_proj[:mid_lo])) if mid_lo > 0 else 0.0
    bot_peak = float(np.max(row_proj[mid_hi:])) if mid_hi < ink_h else 0.0
    valley_rel = int(np.argmin(row_proj[mid_lo:mid_hi]))
    valley_y = mid_lo + valley_rel
    valley_val = float(row_proj[valley_y])

    has_vertical_valley = (top_peak > 0 and bot_peak > 0 and valley_val <= 0.35 * min(top_peak, bot_peak))
    is_stacked = (ink_ar < 1.15) or has_vertical_valley

    best_code = ""
    best_conf = 0.0

    if is_stacked:
        split_y = valley_y if has_vertical_valley else (ink_h // 2)
        pad_ov = max(1, int(ink_h * 0.04))
        top_img = ink_gray[0 : min(ink_h, split_y + pad_ov), :]
        bot_img = ink_gray[max(0, split_y - pad_ov) : ink_h, :]
        top_msk = ink_mask[0 : min(ink_h, split_y + pad_ov), :]

        t1_raw, c1 = run_recognize(reader, top_img, allowlist=PROVINCE_POS1_ALLOWLIST)
        t2_raw, c2 = run_recognize(reader, bot_img, allowlist=PROVINCE_POS2_ALLOWLIST)

        ch1 = re.sub(r"[^A-Z]", "", t1_raw.upper())[:1]
        ch2 = re.sub(r"[^A-Z]", "", t2_raw.upper())[:1]

        if ch1 and ch2:
            if ch1 == "E" and ch2 == "P":
                ch1, c1 = verify_stacked_w_vs_e(top_msk, ch1, c1)
            code = ch1 + ch2
            conf = float(0.5 * (c1 + c2))
            if code in PROVINCE_CODES and conf >= PROVINCE_MIN_CONF:
                best_code, best_conf = code, conf
    else:
        txt, conf = run_recognize(reader, ink_gray, allowlist=PROVINCE_ALLOWLIST)
        clean = re.sub(r"[^A-Z]", "", txt.upper())
        if len(clean) == 2 and clean in PROVINCE_CODES:
            min_req = 0.78 if clean == "EP" else PROVINCE_MIN_CONF
            if conf >= min_req:
                best_code, best_conf = clean, conf

    if best_conf < PROVINCE_MIN_CONF:
        return "", 0.0, roi_gray
    return best_code, best_conf, roi_gray


# ==============================================================================
# TWO-STAGE ENSEMBLE FUSION (FAST-PLATE-OCR PRIMARY -> P75 EASYOCR FALLBACK)
# ==============================================================================
def select_vehicle_winner(
    fpo_recognizer: Optional[object],
    easy_reader: easyocr.Reader,
    veh: VehicleRecord,
) -> Tuple[OCRCandidate, List[Tuple[CropItem, OCRCandidate, np.ndarray, float]], str, float, Optional[np.ndarray], int, bool]:
    """
    Two-Stage LPR Pipeline:
      Stage 1: Run fast-plate-ocr (~12ms/crop on CPU) across Top-3 crops with smart early-exit.
               Skips EasyOCR fallback completely whenever FPO + DMT produces a valid plate
               with conf >= 0.55 (or 2-crop valid consensus).
      Stage 2: Runs P75-gated EasyOCR fallback voter only on unverified/low-confidence plates.
    """
    if not veh.is_plate_locked or not veh.crops:
        plateless = OCRCandidate("", False, "PLATELESS", 0.0, 0.0, "", "FPO", "NORM", "PLATELESS", 0, "", 0, 0.0)
        return plateless, [], "", 0.0, None, 0, False

    preprocessed_crops = []
    for crop_item in veh.crops:
        bgr = cv2.imread(str(crop_item.path))
        if bgr is None:
            continue
        deskewed_bgr, norm_gray, inv_gray, ar, p75_lum = preprocess_plate(bgr, vehicle_class=veh.vehicle_class, target_h=96)
        preprocessed_crops.append((crop_item, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum))

    if not preprocessed_crops:
        empty = OCRCandidate("", False, "INVALID", 0.0, 0.0, "", "FPO", "NORM", "NONE", 99, "", 1, 180.0)
        return empty, [], "", 0.0, None, 0, False

    per_crop_candidates: Dict[int, List[OCRCandidate]] = defaultdict(list)
    evaluated_indices: List[int] = []
    early_exited = False

    # --------------------------------------------------------------------------
    # STAGE 1: FAST-PLATE-OCR (PRIMARY END-TO-END LPR MODEL)
    # --------------------------------------------------------------------------
    if fpo_recognizer is not None:
        for idx, (crop_item, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum) in enumerate(preprocessed_crops):
            evaluated_indices.append(idx)
            fpo_cands = run_fpo_crop_pass(
                fpo_recognizer, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum, crop_item.rank, crop_item.path
            )
            per_crop_candidates[idx].extend(fpo_cands)

            best_here = max(fpo_cands, key=lambda c: c.score) if fpo_cands else None
            # Rank 1 early-exit
            if idx == 0 and best_here and best_here.is_valid and best_here.conf >= FPO_RANK1_EARLY_EXIT_CONF and best_here.edit_cost == 0:
                early_exited = True
                break

            # Rank 2 early-exit (high confidence or 2-crop valid consensus)
            if idx == 1 and len(preprocessed_crops) > 2 and best_here and best_here.is_valid:
                r1_cands = per_crop_candidates.get(0, [])
                r1_best = max(r1_cands, key=lambda c: c.score) if r1_cands else None
                if (best_here.conf >= FPO_RANK2_EARLY_EXIT_CONF and best_here.edit_cost == 0) or (
                    r1_best and r1_best.is_valid and r1_best.plate == best_here.plate
                ):
                    early_exited = True
                    break

    # Skip EasyOCR fallback whenever fast-plate-ocr + DMT Grammar yields a valid plate (conf >= 0.55)
    stage1_best_per_crop = [
        max(per_crop_candidates[i], key=lambda c: c.score)
        for i in evaluated_indices
        if per_crop_candidates[i]
    ]
    stage1_valid_counts = Counter(c.plate for c in stage1_best_per_crop if c.is_valid and c.plate)
    stage1_best = max(stage1_best_per_crop, key=lambda c: c.score) if stage1_best_per_crop else None
    has_fpo_consensus = bool(stage1_best and stage1_best.is_valid and stage1_valid_counts[stage1_best.plate] >= 2)

    need_easy_fallback = (
        fpo_recognizer is None
        or stage1_best is None
        or (not stage1_best.is_valid)
        or (stage1_best.conf < FPO_SUFFICIENT_CONF and not has_fpo_consensus)
    )

    # --------------------------------------------------------------------------
    # STAGE 2: P75-GATED EASYOCR FALLBACK VOTER (ONLY FOR UNVERIFIED / <0.55 CONF)
    # --------------------------------------------------------------------------
    if need_easy_fallback:
        for idx, (crop_item, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum) in enumerate(preprocessed_crops):
            if idx not in evaluated_indices:
                evaluated_indices.append(idx)
            easy_cands = run_easy_crop_pass(
                easy_reader, norm_gray, inv_gray, ar, p75_lum, crop_item.rank, crop_item.path
            )
            per_crop_candidates[idx].extend(easy_cands)

            best_now = max(per_crop_candidates[idx], key=lambda c: c.score) if per_crop_candidates[idx] else None
            if idx == 0 and best_now and best_now.is_valid and best_now.conf >= 0.78 and best_now.edit_cost == 0:
                early_exited = True
                break

    crop_results: List[Tuple[CropItem, OCRCandidate, np.ndarray, float]] = []
    for idx in sorted(evaluated_indices):
        crop_item, bgr, _, norm_gray, inv_gray, ar, p75_lum = preprocessed_crops[idx]
        cands = per_crop_candidates[idx]
        if cands:
            best_c = max(cands, key=lambda c: c.score)
        else:
            is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)
            best_c = OCRCandidate(
                "", False, "INVALID", 0.0, 0.0, "", "EASY",
                "INV" if is_dark else "NORM", "NONE", 99, "",
                crop_item.rank, p75_lum, crop_item.path, inv_gray if is_dark else norm_gray
            )
        crop_results.append((crop_item, best_c, bgr, ar))

    valid_counts = Counter(c.plate for _, c, _, _ in crop_results if c.is_valid and c.plate)

    def fused_score(cand: OCRCandidate) -> float:
        votes = valid_counts.get(cand.plate, 0) if cand.is_valid else 0
        consensus_boost = 0.30 * max(0, votes - 1)
        return cand.score + consensus_boost

    winner_idx = max(range(len(crop_results)), key=lambda i: fused_score(crop_results[i][1]))
    win_crop, winner, win_bgr, win_ar = crop_results[winner_idx]
    votes = valid_counts.get(winner.plate, 1 if winner.is_valid else 0)

    # Extract Province Stamp on winning crop (strictly conf >= 0.55)
    prov_votes: Dict[str, List[float]] = defaultdict(list)
    if winner.embedded_prov in PROVINCE_CODES and winner.embedded_prov != "EP" and winner.conf >= 0.65:
        prov_votes[winner.embedded_prov].append(winner.conf * 0.95)

    p_code, p_conf, best_prov_vis = extract_province_stamp(
        easy_reader, win_bgr, win_ar, winner.p75_lum, preferred_polarity=winner.polarity
    )
    if p_code and p_conf >= PROVINCE_MIN_CONF:
        prov_votes[p_code].append(p_conf)
    elif len(crop_results) > 1:
        for idx, (_, cand, bgr, ar) in enumerate(crop_results):
            if idx == winner_idx:
                continue
            pc2, pconf2, pvis2 = extract_province_stamp(
                easy_reader, bgr, ar, cand.p75_lum, preferred_polarity=cand.polarity
            )
            if pc2 and pconf2 >= PROVINCE_MIN_CONF:
                prov_votes[pc2].append(pconf2)
                best_prov_vis = pvis2
                break

    final_prov = ""
    final_prov_conf = 0.0
    if prov_votes:
        final_prov = max(prov_votes.keys(), key=lambda k: (len(prov_votes[k]), max(prov_votes[k])))
        final_prov_conf = max(prov_votes[final_prov])
        if final_prov_conf < PROVINCE_MIN_CONF:
            final_prov, final_prov_conf = "", 0.0

    return winner, crop_results, final_prov, final_prov_conf, best_prov_vis, votes, early_exited


# ==============================================================================
# OCR AUDIT CARD GENERATOR
# ==============================================================================
def fit_to_box(img: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    if img is None or img.size == 0:
        return np.full((box_h, box_w, 3), 30, dtype=np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    h, w = bgr.shape[:2]
    scale = min(box_w / max(w, 1), box_h / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((box_h, box_w, 3), 24, dtype=np.uint8)
    y0 = (box_h - nh) // 2
    x0 = (box_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def save_ocr_audit_card(
    out_dir: Path,
    veh: VehicleRecord,
    winner: OCRCandidate,
    crop_results: List[Tuple[CropItem, OCRCandidate, np.ndarray, float]],
    province: str,
    prov_conf: float,
    prov_vis: Optional[np.ndarray],
    early_exited: bool,
) -> Path:
    card_w = 1060
    header_h = 84
    row_h = 132
    card_h = header_h + row_h * max(1, len(crop_results)) + 16
    card = np.full((card_h, card_w, 3), 18, dtype=np.uint8)

    if not veh.is_plate_locked:
        hdr_color = (65, 65, 70)
    elif winner.is_valid:
        hdr_color = (28, 92, 42)
    else:
        hdr_color = (30, 36, 118)
    cv2.rectangle(card, (0, 0), (card_w, header_h), hdr_color, -1)

    if not veh.is_plate_locked:
        status_tag = "PLATELESS"
        full_disp = "NO PLATE LOCKED"
    else:
        plate_disp = winner.plate if winner.plate else "NO READ"
        full_disp = f"{province} {plate_disp}".strip() if (province and winner.is_valid) else plate_disp
        status_tag = "VALID" if winner.is_valid else "INVALID"

    line1 = f"ID:{veh.vehicle_id:03d} | {veh.vehicle_class} | {veh.direction} | FINAL: {full_disp} ({status_tag})"
    prov_str = f"{province} ({prov_conf:.2f})" if province else "NONE"
    exit_tag = f" [Early-Exit {len(crop_results)}/{len(veh.crops)}]" if early_exited else f" [Eval {len(crop_results)}/{len(veh.crops)}]"
    line2 = (
        f"Winner: Rank #{winner.rank} [{winner.engine}/{winner.polarity}/{winner.mode}] P75={winner.p75_lum:.0f}{exit_tag} | "
        f"Conf: {winner.conf:.2f} | Prov: {prov_str}"
    )

    cv2.putText(card, line1, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(card, line2, (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (225, 235, 235), 1, cv2.LINE_AA)

    if not crop_results:
        cv2.putText(
            card,
            "Excluded from plated OCR denominator (no locked plate crop in Phase 2).",
            (24, header_h + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (180, 180, 190),
            1,
            cv2.LINE_AA,
        )

    for idx, (crop_item, cand, raw_bgr, ar) in enumerate(crop_results):
        y_top = header_h + 10 + idx * row_h
        is_win = (crop_item.rank == winner.rank and cand.plate == winner.plate)
        border_col = (70, 220, 100) if is_win else (70, 70, 75)
        cv2.rectangle(card, (10, y_top), (card_w - 10, y_top + row_h - 10), border_col, 2 if is_win else 1)

        raw_thumb = fit_to_box(raw_bgr, 250, 92)
        proc_thumb = fit_to_box(cand.vis_image, 290, 92)
        card[y_top + 22 : y_top + 114, 20:270] = raw_thumb
        card[y_top + 22 : y_top + 114, 290:580] = proc_thumb

        cv2.putText(card, f"Rank #{crop_item.rank} Raw (AR={ar:.2f}, P75={cand.p75_lum:.0f})", (20, y_top + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 210), 1, cv2.LINE_AA)
        cv2.putText(card, f"Preprocessed [{cand.engine} | {cand.polarity} | {cand.mode}]", (290, y_top + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 225, 200), 1, cv2.LINE_AA)

        txt_x = 600
        res_col = (90, 240, 120) if cand.is_valid else (110, 130, 250)
        cv2.putText(card, f"Plate : {cand.plate or 'NO READ'} ({cand.format_type})", (txt_x, y_top + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, res_col, 1, cv2.LINE_AA)
        cv2.putText(card, f"Raw   : '{cand.raw_text}'", (txt_x, y_top + 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(card, f"Conf  : {cand.conf:.2f} | Score: {cand.score:.2f} | Edits: {cand.edit_cost}", (txt_x, y_top + 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (185, 195, 205), 1, cv2.LINE_AA)

        if is_win and prov_vis is not None:
            p_thumb = fit_to_box(prov_vis, 96, 86)
            card[y_top + 24 : y_top + 110, card_w - 116 : card_w - 20] = p_thumb
            cv2.putText(card, f"Prov:{province or '--'}", (card_w - 116, y_top + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 230, 255), 1, cv2.LINE_AA)

    safe_cls = re.sub(r"[^A-Z0-9]", "_", veh.vehicle_class.upper())
    safe_plate = "PLATELESS" if not veh.is_plate_locked else (re.sub(r"[^A-Z0-9\-]", "", winner.plate) if winner.plate else "NOREAD")
    fname = f"ID{veh.vehicle_id:03d}_{safe_cls}_{veh.direction}_{safe_plate}.jpg"
    out_path = out_dir / fname
    cv2.imwrite(str(out_path), card, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


# ==============================================================================
# MAIN BENCHMARK RUNNER
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Phase 3.3 Plate OCR Benchmark (fast-plate-ocr + P75 EasyOCR Ensemble)")
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR, help="Path to phase2_output directory")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Path to phase3_output directory")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution for EasyOCR as well")
    parser.add_argument("--fpo_gpu", action="store_true", help="Use CUDA for fast-plate-ocr (requires CUDA 13 + cuDNN 9)")
    args = parser.parse_args()

    use_easy_gpu = not args.cpu
    fpo_recognizer = init_fast_plate_ocr(use_gpu=args.fpo_gpu)
    print(f"[INFO] Initializing EasyOCR fallback & Province ROI reader (GPU={use_easy_gpu})...")
    easy_reader = easyocr.Reader(["en"], gpu=use_easy_gpu, verbose=False)

    vehicles = load_phase2_dataset(args.input_dir)
    if not vehicles:
        raise RuntimeError(f"No vehicles/crops discovered inside {args.input_dir}")

    total_crops_available = sum(len(v.crops) for v in vehicles)
    cards_dir = args.output_dir / "ocr_cards"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    for old_card in cards_dir.glob("*.jpg"):
        try:
            old_card.unlink()
        except OSError:
            pass

    rows = []
    valid_confs = []
    dir_stats_all = defaultdict(lambda: [0, 0])
    cls_stats_all = defaultdict(lambda: [0, 0])
    dir_stats_plated = defaultdict(lambda: [0, 0])
    cls_stats_plated = defaultdict(lambda: [0, 0])

    n_plated = 0
    n_plateless = 0
    total_crops_evaluated = 0
    early_exit_count = 0
    prov_found = 0
    top3_rescues = 0
    inv_rescues = 0
    fpo_wins = 0
    easy_wins = 0
    unverified = []
    plateless_ids = []

    t_start = time.perf_counter()

    for veh in vehicles:
        winner, crop_results, province, prov_conf, prov_vis, votes, early_exited = select_vehicle_winner(
            fpo_recognizer, easy_reader, veh
        )
        total_crops_evaluated += len(crop_results)
        if early_exited:
            early_exit_count += 1

        dir_stats_all[veh.direction][1] += 1
        cls_stats_all[veh.vehicle_class][1] += 1

        if veh.is_plate_locked:
            n_plated += 1
            dir_stats_plated[veh.direction][1] += 1
            cls_stats_plated[veh.vehicle_class][1] += 1
        else:
            n_plateless += 1
            plateless_ids.append(f"ID:{veh.vehicle_id}({veh.vehicle_class},{veh.direction})")

        if winner.is_valid:
            dir_stats_all[veh.direction][0] += 1
            cls_stats_all[veh.vehicle_class][0] += 1
            if veh.is_plate_locked:
                dir_stats_plated[veh.direction][0] += 1
                cls_stats_plated[veh.vehicle_class][0] += 1
            valid_confs.append(winner.conf)
            if winner.rank > 1:
                top3_rescues += 1
            if winner.polarity == "INV":
                inv_rescues += 1
            if winner.engine == "FPO":
                fpo_wins += 1
            else:
                easy_wins += 1
        elif veh.is_plate_locked:
            unverified.append(f"ID:{veh.vehicle_id}({veh.vehicle_class},{veh.direction},P75={winner.p75_lum:.0f},raw='{winner.raw_text}')")

        if province and veh.is_plate_locked:
            prov_found += 1

        save_ocr_audit_card(cards_dir, veh, winner, crop_results, province, prov_conf, prov_vis, early_exited)

        full_plate = f"{province} {winner.plate}".strip() if (province and winner.is_valid) else winner.plate
        top3_summary = " | ".join(
            f"R{ci.rank}:{c.plate or 'NONE'}({c.conf:.2f},{c.engine},{c.polarity},P75={c.p75_lum:.0f})"
            for ci, c, _, _ in crop_results
        )

        rows.append({
            "vehicle_id": veh.vehicle_id,
            "vehicle_class": veh.vehicle_class,
            "direction": veh.direction,
            "is_plate_locked": veh.is_plate_locked,
            "num_crops": len(veh.crops),
            "crops_evaluated": len(crop_results),
            "early_exit": early_exited,
            "best_rank": winner.rank,
            "best_engine": winner.engine,
            "best_polarity": winner.polarity,
            "best_mode": winner.mode,
            "p75_lum": round(winner.p75_lum, 1),
            "province": province,
            "province_conf": round(prov_conf, 3),
            "plate_number": winner.plate,
            "full_plate": full_plate,
            "format_type": winner.format_type,
            "is_dmt_valid": winner.is_valid,
            "ocr_conf": round(winner.conf, 3),
            "raw_text": winner.raw_text,
            "consensus_votes": votes,
            "top3_summary": top3_summary,
            "best_crop_path": str(winner.crop_path) if winner.crop_path else "",
        })

    elapsed = time.perf_counter() - t_start
    n_veh = len(vehicles)
    n_valid = len(valid_confs)
    valid_pct_all = 100.0 * n_valid / max(n_veh, 1)
    valid_pct_plated = 100.0 * n_valid / max(n_plated, 1)
    prov_pct_plated = 100.0 * prov_found / max(n_plated, 1)
    med_conf = statistics.median(valid_confs) if valid_confs else 0.0

    csv_path = args.output_dir / "phase3_ocr_results.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    dir_breakdown_plated = {k: f"{v[0]}/{v[1]}" for k, v in sorted(dir_stats_plated.items())}
    cls_breakdown_plated = {k: f"{v[0]}/{v[1]}" for k, v in sorted(cls_stats_plated.items())}
    cls_breakdown_all = {k: f"{v[0]}/{v[1]}" for k, v in sorted(cls_stats_all.items())}

    fpo_dev = "CUDA" if args.fpo_gpu else "CPU"
    easy_dev = "CUDA GPU" if use_easy_gpu else "CPU"
    engine_label = (
        f"fast-plate-ocr ({FPO_PRIMARY_MODEL}, {fpo_dev}) + EasyOCR Fallback ({easy_dev})"
        if fpo_recognizer
        else f"EasyOCR Only ({easy_dev})"
    )

    print("\n" + "=" * 86)
    print("PHASE 3.3 VERIFICATION REPORT — FAST-PLATE-OCR + P75-GATED EASYOCR ENSEMBLE")
    print("=" * 86)
    print(f"Input Dataset            : {args.input_dir} ({n_veh} total | {n_plated} plate-locked | {n_plateless} plateless)")
    print(f"Top-3 Crops              : {total_crops_evaluated} evaluated / {total_crops_available} available ({early_exit_count} early-exits)")
    print(f"OCR Engine / Device      : {engine_label}")
    print(f"Pipeline Upgrades (v3.3) : PlatePrediction Unpack | P75>={DARK_PLATE_P75_THRESHOLD:.0f} NORM-Only | FPO CPU Fast-Path | Stacked W/P Guard")
    print("-" * 86)
    print("1. THROUGHPUT & LATENCY")
    print(f"  Total Elapsed Time     : {elapsed:.2f}s")
    print(f"  Vehicle Throughput     : {n_veh / max(elapsed, 1e-6):.1f} vehicles/sec ({1000.0 * elapsed / max(n_veh, 1):.1f} ms/vehicle)")
    print(f"  Plated Throughput      : {n_plated / max(elapsed, 1e-6):.1f} plated/sec ({1000.0 * elapsed / max(n_plated, 1):.1f} ms/plated)")
    print(f"  Eval Crop Throughput   : {total_crops_evaluated / max(elapsed, 1e-6):.1f} crops/sec")
    print("-" * 86)
    print("2. SRI LANKAN DMT SYNTAX & EXTRACTION METRICS")
    print(f"  DMT-Valid (Plate-Lock) : {n_valid} / {n_plated} ({valid_pct_plated:.1f}%)")
    print(f"  DMT-Valid (All Veh)    : {n_valid} / {n_veh} ({valid_pct_all:.1f}%)")
    print(f"  Engine Attribution     : fast-plate-ocr={fpo_wins} | EasyOCR-fallback={easy_wins}")
    print(f"  Province Stamp (>=0.55): {prov_found} / {n_plated} ({prov_pct_plated:.1f}% of plated)")
    print(f"  Top-3 Buffer Rescues   : {top3_rescues} vehicles (Rank 2 or 3 beat Rank 1)")
    print(f"  Dark-Plate INV Wins    : {inv_rescues} vehicles (interior P75 < {DARK_PLATE_P75_THRESHOLD:.0f})")
    print(f"  Median Valid OCR Conf  : {med_conf:.3f}")
    print(f"  Direction (Plated)     : {dir_breakdown_plated}")
    print(f"  Class (Plated)         : {cls_breakdown_plated}")
    if n_plateless > 0:
        print(f"  Class (All Vehicles)   : {cls_breakdown_all}")
        print(f"  Plateless Excluded ({n_plateless}) : {', '.join(plateless_ids)}")
    print("-" * 86)
    print("3. SAMPLE VERIFIED READS (First 12)")
    for r in rows[:12]:
        tag = "[--]" if not r["is_plate_locked"] else ("[OK]" if r["is_dmt_valid"] else "[??]")
        prov_tag = f"{r['province']:2s}" if r["province"] else "--"
        plate_str = "PLATELESS" if not r["is_plate_locked"] else (r["plate_number"] or "")
        print(
            f"  {tag} ID:{r['vehicle_id']:03d} ({r['vehicle_class']:<7s} {r['direction']:<5s}) -> "
            f"[{prov_tag}] {plate_str:<10s} | conf={r['ocr_conf']:.2f} | "
            f"R{r['best_rank']}/{r['crops_evaluated']} | {r['best_engine']:<4s}/{r['best_polarity']:<4s}(P75={r['p75_lum']:<5.1f}) | raw='{r['raw_text']}'"
        )
    print("-" * 86)
    if unverified:
        shown = ", ".join(unverified[:10])
        print(f"  Unverified Plated ({len(unverified)}): {shown}")
        if len(unverified) > 10:
            print(f"    ... (+{len(unverified) - 10} more in phase3_ocr_results.csv)")
    else:
        print("  Unverified Plated (0): ALL PLATE-LOCKED VEHICLES DMT-VERIFIED!")
    print("-" * 86)
    print(f"  Artifacts Saved        : {args.output_dir}")
    print(f"- OCR Results CSV : {csv_path}")
    print(f"- OCR Audit Cards : {cards_dir} ({n_veh} cards)")
    print("=" * 86)


if __name__ == "__main__":
    main()
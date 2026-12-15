import argparse
import csv
import inspect
import json
import os
import queue
import re
import sqlite3
import statistics
import threading
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import easyocr
import numpy as np
import torch
from ultralytics import YOLO

try:
    from fast_plate_ocr import LicensePlateRecognizer
    HAS_FAST_PLATE_OCR = True
except ImportError:
    LicensePlateRecognizer = None  # type: ignore
    HAS_FAST_PLATE_OCR = False


# ==============================================================================
# CONFIGURATION & SRI LANKAN DMT CONSTANTS (EXACT PHASE 2.1 + PHASE 3.3)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_38_IMG_0142.MOV"
DEFAULT_VEHICLE_MODEL = "yolo11n.pt"
DEFAULT_PLATE_MODEL = "finetune_steep_angle_final/weights/best.pt"
DEFAULT_TRACKER_CFG = "bytetrack_vehicle.yaml"
DEFAULT_OUTPUT_DIR = BASE_DIR / "phase4_output"

# Phase 3.3 OCR Engine & Thresholds
FPO_PRIMARY_MODEL = "cct-s-v1-global-model"
FPO_FALLBACK_MODEL = "cct-xs-v1-global-model"

PROVINCE_CODES = {"WP", "CP", "SP", "NP", "EP", "NW", "NC", "UP", "SG"}
PROVINCE_ALLOWLIST = "CEGNPSUW"
PROVINCE_POS1_ALLOWLIST = "CENSUW"
PROVINCE_POS2_ALLOWLIST = "CGPW"

DARK_PLATE_P75_THRESHOLD = 115.0
FPO_RANK1_EARLY_EXIT_CONF = 0.72
FPO_RANK2_EARLY_EXIT_CONF = 0.75
FPO_SUFFICIENT_CONF = 0.55
PROVINCE_MIN_CONF = 0.55

# COCO vehicle class mapping -> normalized edge taxonomy
COCO_VEHICLE_MAP = {
    2: "CAR",
    3: "BIKE/3W",
    5: "BUS",
    7: "TRUCK",
}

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


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
@dataclass
class BufferedCrop:
    rank: int
    quality_score: float
    sharpness: float
    area: int
    det_conf: float
    frame_idx: int
    timestamp_sec: float
    crop_bgr: np.ndarray


@dataclass
class VehicleTrackState:
    track_id: int
    vehicle_class: str
    first_frame: int
    last_frame: int
    first_time_sec: float
    last_time_sec: float
    first_ground_y: float
    last_ground_y: float
    first_cy: float
    last_cy: float
    last_cx: float = 0.0
    vx_px_s: float = 0.0
    vy_px_s: float = 0.0
    entered_zone: bool = False
    direction: str = "ENTRY"
    top3_crops: List[BufferedCrop] = field(default_factory=list)
    dispatched: bool = False


@dataclass
class OCRJob:
    track_id: int
    vehicle_class: str
    direction: str
    event_epoch: float
    video_time_sec: float
    crops: List[BufferedCrop]


@dataclass
class OCRCandidate:
    plate: str
    is_valid: bool
    format_type: str       # '3L', '2L', 'OLD_NUM', 'INVALID'
    conf: float
    score: float
    raw_text: str
    engine: str            # 'FPO' or 'EASY'
    polarity: str          # 'NORM' or 'INV'
    mode: str              # 'FPO-FULL', 'FPO-2L-CONCAT', '1-LINE', '1-LINE-REC', '2-LINE'
    edit_cost: int = 0
    embedded_prov: str = ""
    rank: int = 1
    p75_lum: float = 180.0
    crop_bgr: Optional[np.ndarray] = None


@dataclass
class InsideVehicle:
    plate_number: str
    province: str
    vehicle_class: str
    entry_time_str: str
    entry_epoch: float
    entry_video_sec: float
    entry_track_id: int
    entry_event_id: int
    entry_crop_rel: str
    ocr_conf: float


@dataclass
class OverlayBox:
    tid: int
    x1: float
    y1: float
    x2: float
    y2: float
    vx: float
    vy: float
    vcls: str
    vdir: str
    lock_n: int
    dispatched: bool


@dataclass
class OverlaySnapshot:
    video_time_sec: float = 0.0
    wall_time: float = 0.0
    boxes: List[OverlayBox] = field(default_factory=list)
    plate_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)


# ==============================================================================
# DECOUPLED SMOOTH VIDEO / RTSP DECODER (ZERO STUTTER PREFETCHER)
# ==============================================================================
class SmoothVideoSource:
    def __init__(self, source_str: str, max_display_fps: float = 30.0, loop_video: bool = False):
        self.source_str = source_str
        self.is_live = is_live_stream_source(source_str)
        self.loop_video = loop_video and (not self.is_live)

        if self.is_live and source_str.lower().startswith(("rtsp://", "rtsps://")):
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
            )

        cap_src = int(source_str) if source_str.isdigit() else source_str
        self.cap = cv2.VideoCapture(cap_src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video/stream source: {source_str}")

        if self.is_live:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        raw_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not raw_fps or raw_fps <= 1.0 or raw_fps > 240.0:
            raw_fps = 30.0
        self.src_fps = float(raw_fps)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.is_live else 0
        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not self.is_live and self.src_fps > max_display_fps * 1.15:
            self.decode_stride = max(1, int(round(self.src_fps / max_display_fps)))
        else:
            self.decode_stride = 1
        self.effective_fps = self.src_fps / float(self.decode_stride)

        self.stop_event = threading.Event()
        self.ended = False

        self._live_cond = threading.Condition()
        self._live_seq = 0
        self._live_item: Optional[Tuple[int, float, np.ndarray]] = None

        self._file_queue: "queue.Queue[Optional[Tuple[int, float, np.ndarray]]]" = queue.Queue(maxsize=16)
        self._thread = threading.Thread(target=self._decoder_loop, daemon=True)

    def start(self):
        self._thread.start()

    def _decoder_loop(self):
        if self.is_live:
            fail_streak = 0
            seq = 0
            t0 = time.perf_counter()
            while not self.stop_event.is_set():
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    fail_streak = 0
                    seq += 1
                    vtime = time.perf_counter() - t0
                    with self._live_cond:
                        self._live_seq = seq
                        self._live_item = (seq, vtime, frame)
                        self._live_cond.notify_all()
                else:
                    fail_streak += 1
                    if fail_streak > 90:
                        with self._live_cond:
                            self.ended = True
                            self._live_cond.notify_all()
                        break
                    time.sleep(0.01)
        else:
            raw_idx = 0
            time_offset_sec = 0.0
            while not self.stop_event.is_set():
                if self.decode_stride > 1 and raw_idx > 0:
                    skipped_eof = False
                    for _ in range(self.decode_stride - 1):
                        if not self.cap.grab():
                            skipped_eof = True
                            break
                        raw_idx += 1
                    if skipped_eof:
                        if self.loop_video:
                            time_offset_sec += raw_idx / self.src_fps
                            raw_idx = 0
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        break

                ok, frame = self.cap.read()
                if not ok or frame is None:
                    if self.loop_video:
                        time_offset_sec += raw_idx / self.src_fps
                        raw_idx = 0
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

                raw_idx += 1
                vtime = time_offset_sec + (raw_idx / self.src_fps)
                while not self.stop_event.is_set():
                    try:
                        self._file_queue.put((raw_idx, vtime, frame), timeout=0.1)
                        break
                    except queue.Full:
                        continue

            self.ended = True
            while not self.stop_event.is_set():
                try:
                    self._file_queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def read_next_live(self, last_seq: int, timeout: float = 1.0) -> Tuple[bool, Optional[Tuple[int, float, np.ndarray]], int]:
        with self._live_cond:
            if self._live_seq == last_seq and not self.ended and not self.stop_event.is_set():
                self._live_cond.wait(timeout=timeout)
            if self._live_seq > last_seq and self._live_item is not None:
                return True, self._live_item, self._live_seq
            if self.ended or self.stop_event.is_set():
                return False, None, last_seq
            return True, None, last_seq

    def read_next_file(self, timeout: float = 1.0) -> Tuple[bool, Optional[Tuple[int, float, np.ndarray]]]:
        try:
            item = self._file_queue.get(timeout=timeout)
            if item is None:
                return False, None
            return True, item
        except queue.Empty:
            if self.ended:
                return False, None
            return True, None

    def stop(self):
        self.stop_event.set()
        with self._live_cond:
            self._live_cond.notify_all()
        try:
            while not self._file_queue.empty():
                self._file_queue.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2.0)
        self.cap.release()


# ==============================================================================
# PATH & TRACKER HELPERS
# ==============================================================================
def resolve_model_path(model_arg: str) -> str:
    p = Path(model_arg)
    if p.exists():
        return str(p)
    candidates = [
        BASE_DIR / model_arg,
        BASE_DIR.parent / model_arg,
        BASE_DIR / "runs" / "detect" / model_arg,
        BASE_DIR.parent / "runs" / "detect" / model_arg,
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return model_arg


def ensure_tracker_yaml(tracker_arg: str) -> str:
    p = Path(tracker_arg)
    if p.exists():
        return str(p)
    local_p = BASE_DIR / tracker_arg
    if local_p.exists():
        return str(local_p)

    local_p.write_text(
        "tracker_type: bytetrack\n"
        "track_high_thresh: 0.40\n"
        "track_low_thresh: 0.15\n"
        "new_track_thresh: 0.35\n"
        "track_buffer: 75\n"
        "match_thresh: 0.85\n"
        "fuse_score: True\n",
        encoding="utf-8",
    )
    return str(local_p)


def is_live_stream_source(source_str: str) -> bool:
    s = source_str.strip().lower()
    return s.isdigit() or s.startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://"))


def format_dwell_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--"
    sec = max(0, int(round(seconds)))
    hrs, rem = divmod(sec, 3600)
    mins, s = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {s:02d}s"
    if mins > 0:
        return f"{mins}m {s:02d}s"
    return f"{s}s"


# ==============================================================================
# PHASE 2.1 SHARPNESS & QUALITY SCORING
# ==============================================================================
def compute_plate_sharpness(bgr: np.ndarray) -> float:
    if bgr is None or bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    if h < 8 or w < 12:
        return 0.0
    norm = cv2.resize(gray, (128, 48), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(norm, cv2.CV_64F).var())


def compute_phase2_quality(sharpness: float, area: int, det_conf: float) -> float:
    return min(float(sharpness), 5000.0) * (float(max(1, area)) ** 0.75) * float(det_conf)


# ==============================================================================
# PHASE 3.3 PREPROCESSING & P75 INTERIOR LUMINANCE GATE
# ==============================================================================
def measure_p75_interior_luminance(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    y0, y1 = int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.82))
    x0, x1 = int(w * 0.14), max(int(w * 0.14) + 1, int(w * 0.86))
    core = gray[y0:y1, x0:x1]
    if core.size == 0:
        return float(np.percentile(gray, 75))
    return float(np.percentile(core, 75))


def estimate_and_deskew(gray_or_bgr: np.ndarray, max_angle: float = 12.0) -> np.ndarray:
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
    l_ch, _, _ = cv2.split(lab)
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
# PHASE 3.3 SRI LANKAN DMT GRAMMAR ENGINE & FUZZY LEVENSHTEIN
# ==============================================================================
def clean_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def levenshtein_distance(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    if len(s1) < len(s2):
        s1, s2 = s2, s1

    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i]
        for j, c2 in enumerate(s2, 1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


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

    tokens = [
        re.sub(r"[^A-Z0-9]", "", t)
        for t in re.split(r"[\s\-]+", raw_text.upper())
        if re.sub(r"[^A-Z0-9]", "", t)
    ]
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
    if not is_valid:
        return conf * 0.45
    fmt_bonus = {"3L": 1.24, "2L": 1.22, "OLD_NUM": 0.92}.get(fmt, 0.0)
    edit_penalty = 0.11 * edit_cost
    engine_bonus = 0.04 if engine == "FPO" else 0.0
    mode_tiebreak = 0.01 if "REC" not in mode else 0.0
    return fmt_bonus + conf - edit_penalty + engine_bonus + mode_tiebreak


# ==============================================================================
# PHASE 3.3 FAST-PLATE-OCR + EASYOCR ENSEMBLE (TRUE CHARPROBS UNPACKING)
# ==============================================================================
def init_fast_plate_ocr(use_gpu: bool = False) -> Optional[object]:
    if not HAS_FAST_PLATE_OCR or LicensePlateRecognizer is None:
        print("[WARN] fast-plate-ocr is not installed. Falling back to EasyOCR only.")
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
    if recognizer is None or img is None or img.size == 0:
        return "", 0.0
    try:
        res = recognizer.run(img, return_confidence=True)

        if hasattr(res, "plate"):
            first_item = res
            first_conf = getattr(res, "charprobs", None)
        elif isinstance(res, list) and len(res) > 0:
            first_item = res[0]
            first_conf = getattr(first_item, "charprobs", None)
        elif isinstance(res, tuple) and len(res) == 2:
            plates, conf_arr = res
            first_item = plates[0] if isinstance(plates, (list, tuple, np.ndarray)) and len(plates) > 0 else plates
            first_conf = conf_arr[0] if isinstance(conf_arr, (list, tuple, np.ndarray)) and len(conf_arr) > 0 else conf_arr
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
            active_probs = [
                float(c_flat[i])
                for i, ch in enumerate(raw_plate)
                if ch != "_" and i < c_flat.size
            ]
            if active_probs:
                conf = float(np.mean(active_probs))
            else:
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
    crop_bgr: np.ndarray,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    if recognizer is None:
        return candidates

    is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)

    def eval_fpo_image(img_in: np.ndarray, pol_tag: str, mode_tag: str):
        raw_txt, conf = run_fpo_inference(recognizer, img_in)
        if not raw_txt:
            return
        plate, is_valid, fmt, edits, prov = parse_sri_lankan_dmt(raw_txt)
        score = compute_candidate_score(is_valid, fmt, conf, edits, "FPO", mode_tag)
        candidates.append(
            OCRCandidate(
                plate, is_valid, fmt, conf, score, raw_txt,
                "FPO", pol_tag, mode_tag, edits, prov, rank, p75_lum, crop_bgr
            )
        )

    if is_dark:
        eval_fpo_image(inv_gray, "INV", "FPO-FULL")
        best_inv = max(candidates, key=lambda c: c.score) if candidates else None
        if best_inv is None or (not best_inv.is_valid) or best_inv.conf < 0.70:
            eval_fpo_image(deskewed_bgr, "NORM", "FPO-FULL")
    else:
        eval_fpo_image(deskewed_bgr, "NORM", "FPO-FULL")
        best_bgr = max(candidates, key=lambda c: c.score) if candidates else None
        if best_bgr is None or (not best_bgr.is_valid) or best_bgr.conf < 0.72:
            eval_fpo_image(norm_gray, "NORM", "FPO-FULL")

    best_so_far = max(candidates, key=lambda c: c.score) if candidates else None
    if ar < 1.85 and (best_so_far is None or not best_so_far.is_valid or best_so_far.conf < 0.75 or best_so_far.edit_cost > 0):
        target_vis = inv_gray if (is_dark and inv_gray is not None) else norm_gray
        pol_use = "INV" if is_dark else "NORM"
        th, _ = target_vis.shape[:2]
        top_band = target_vis[0 : int(round(th * 0.58)), :]
        bot_band = target_vis[int(round(th * 0.42)) : th, :]
        band_h = 64
        top_r = cv2.resize(top_band, (max(16, int(round(top_band.shape[1] * band_h / max(top_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        bot_r = cv2.resize(bot_band, (max(16, int(round(bot_band.shape[1] * band_h / max(bot_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        sep = np.full((band_h, 12), int(np.percentile(target_vis, 85)), dtype=np.uint8)
        stitched = np.hstack([top_r, sep, bot_r])
        eval_fpo_image(stitched, pol_use, "FPO-2L-CONCAT")

    return candidates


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
    return str(res[0][1]).strip(), float(res[0][2])


def ocr_single_line_easy(
    reader: easyocr.Reader,
    gray: np.ndarray,
    polarity: str,
    rank: int,
    p75_lum: float,
    crop_bgr: np.ndarray,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    h, w = gray.shape[:2]

    raw_txt, conf = run_readtext(reader, gray, allowlist=ALNUM_ALLOWLIST + "- ")
    plate, is_valid, fmt, edits, prov = parse_sri_lankan_dmt(raw_txt)
    score = compute_candidate_score(is_valid, fmt, conf, edits, "EASY", "1-LINE")
    candidates.append(
        OCRCandidate(plate, is_valid, fmt, conf, score, raw_txt, "EASY", polarity, "1-LINE", edits, prov, rank, p75_lum, crop_bgr)
    )

    if is_valid and conf >= 0.72 and edits == 0:
        return candidates

    rec_txt, rec_conf = run_recognize(reader, gray, allowlist=ALNUM_ALLOWLIST)
    if rec_txt:
        p2, v2, f2, e2, pr2 = parse_sri_lankan_dmt(rec_txt)
        s2 = compute_candidate_score(v2, f2, rec_conf, e2, "EASY", "1-LINE-REC")
        candidates.append(
            OCRCandidate(p2, v2, f2, rec_conf, s2, rec_txt, "EASY", polarity, "1-LINE-REC", e2, pr2, rank, p75_lum, crop_bgr)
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
                OCRCandidate(p3, v3, f3, rec_b_conf, s3, rec_b_txt, "EASY", polarity, "1-LINE-REC", e3, pr3, rank, p75_lum, crop_bgr)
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
    crop_bgr: np.ndarray,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    h, _ = gray.shape[:2]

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
                    "EASY", polarity, "2-LINE", edits, final_prov, rank, p75_lum, crop_bgr
                )
            )

    if not candidates or max(c.score for c in candidates) < 1.75:
        raw_full, conf_full = run_readtext(reader, gray, allowlist=ALNUM_ALLOWLIST + "- ")
        if raw_full:
            p_f, v_f, f_f, e_f, pr_f = parse_sri_lankan_dmt(raw_full)
            s_f = compute_candidate_score(v_f, f_f, conf_full, e_f, "EASY", "2-LINE-REC")
            candidates.append(
                OCRCandidate(p_f, v_f, f_f, conf_full, s_f, raw_full, "EASY", polarity, "2-LINE-REC", e_f, pr_f, rank, p75_lum, crop_bgr)
            )

    return candidates


def run_easy_crop_pass(
    reader: easyocr.Reader,
    norm_gray: np.ndarray,
    inv_gray: Optional[np.ndarray],
    ar: float,
    p75_lum: float,
    rank: int,
    crop_bgr: np.ndarray,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    is_two_line = ar < 1.85
    is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)

    def run_pol(img_g: np.ndarray, pol_tag: str):
        if is_two_line:
            candidates.extend(ocr_two_line_easy(reader, img_g, pol_tag, rank, p75_lum, crop_bgr))
        else:
            candidates.extend(ocr_single_line_easy(reader, img_g, pol_tag, rank, p75_lum, crop_bgr))
            best_so_far = max((c.score for c in candidates), default=0.0)
            if ar < 2.15 and best_so_far < 1.45:
                candidates.extend(ocr_two_line_easy(reader, img_g, pol_tag, rank, p75_lum, crop_bgr))

    if is_dark and inv_gray is not None:
        run_pol(inv_gray, "INV")
        best_first = max(candidates, key=lambda c: c.score) if candidates else None
        if best_first is None or (not best_first.is_valid) or best_first.conf < 0.60:
            run_pol(norm_gray, "NORM")
    else:
        run_pol(norm_gray, "NORM")

    return candidates


# ==============================================================================
# PHASE 3.3 VERTICAL-PROJECTION PROVINCE STAMP EXTRACTOR
# ==============================================================================
def verify_stacked_w_vs_e(top_char_mask: np.ndarray, raw_char: str, conf: float) -> Tuple[str, float]:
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
) -> Tuple[str, float]:
    h, w = bgr.shape[:2]
    if h < 12 or w < 24:
        return "", 0.0

    if ar < 1.85:
        roi_bgr = bgr[max(0, int(h * 0.02)) : max(8, int(h * 0.54)), max(0, int(w * 0.01)) : max(8, int(w * 0.26))]
    else:
        roi_bgr = bgr[max(0, int(h * 0.04)) : max(8, int(h * 0.96)), max(0, int(w * 0.01)) : max(8, int(w * 0.19))]

    rh, rw = roi_bgr.shape[:2]
    if rh < 8 or rw < 8:
        return "", 0.0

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
        return "", 0.0

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    ink_h = y1 - y0
    ink_w = x1 - x0
    if ink_h < 14 or ink_w < 8:
        return "", 0.0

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
        return "", 0.0
    return best_code, best_conf


# ==============================================================================
# PHASE 3.3 TWO-STAGE TOP-3 BUFFER EVALUATOR
# ==============================================================================
def evaluate_vehicle_top3_phase33(
    fpo_recognizer: Optional[object],
    easy_reader: easyocr.Reader,
    job: OCRJob,
) -> Tuple[OCRCandidate, str, float, int]:
    preprocessed_crops = []
    for idx, buf_crop in enumerate(job.crops[:3], 1):
        bgr = buf_crop.crop_bgr
        if bgr is None or bgr.size == 0:
            continue
        deskewed_bgr, norm_gray, inv_gray, ar, p75_lum = preprocess_plate(
            bgr, vehicle_class=job.vehicle_class, target_h=96
        )
        preprocessed_crops.append((idx, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum))

    if not preprocessed_crops:
        empty = OCRCandidate("", False, "INVALID", 0.0, 0.0, "", "FPO", "NORM", "NONE", 99, "", 1, 180.0, None)
        return empty, "", 0.0, 0

    per_crop_candidates: Dict[int, List[OCRCandidate]] = defaultdict(list)
    evaluated_indices: List[int] = []

    if fpo_recognizer is not None:
        for idx, (rk, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum) in enumerate(preprocessed_crops):
            evaluated_indices.append(idx)
            fpo_cands = run_fpo_crop_pass(
                fpo_recognizer, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum, rk, bgr
            )
            per_crop_candidates[idx].extend(fpo_cands)

            best_here = max(fpo_cands, key=lambda c: c.score) if fpo_cands else None
            if idx == 0 and best_here and best_here.is_valid and best_here.conf >= FPO_RANK1_EARLY_EXIT_CONF and best_here.edit_cost == 0:
                break

            if idx == 1 and len(preprocessed_crops) > 2 and best_here and best_here.is_valid:
                r1_cands = per_crop_candidates.get(0, [])
                r1_best = max(r1_cands, key=lambda c: c.score) if r1_cands else None
                if (best_here.conf >= FPO_RANK2_EARLY_EXIT_CONF and best_here.edit_cost == 0) or (
                    r1_best and r1_best.is_valid and r1_best.plate == best_here.plate
                ):
                    break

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

    if need_easy_fallback:
        for idx, (rk, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum) in enumerate(preprocessed_crops):
            if idx not in evaluated_indices:
                evaluated_indices.append(idx)
            easy_cands = run_easy_crop_pass(
                easy_reader, norm_gray, inv_gray, ar, p75_lum, rk, bgr
            )
            per_crop_candidates[idx].extend(easy_cands)

            best_now = max(per_crop_candidates[idx], key=lambda c: c.score) if per_crop_candidates[idx] else None
            if idx == 0 and best_now and best_now.is_valid and best_now.conf >= 0.78 and best_now.edit_cost == 0:
                break

    crop_results: List[Tuple[OCRCandidate, np.ndarray, float]] = []
    for idx in sorted(evaluated_indices):
        rk, bgr, _, _, _, ar, p75_lum = preprocessed_crops[idx]
        cands = per_crop_candidates[idx]
        if cands:
            best_c = max(cands, key=lambda c: c.score)
        else:
            best_c = OCRCandidate("", False, "INVALID", 0.0, 0.0, "", "EASY", "NORM", "NONE", 99, "", rk, p75_lum, bgr)
        crop_results.append((best_c, bgr, ar))

    valid_counts = Counter(c.plate for c, _, _ in crop_results if c.is_valid and c.plate)

    def fused_score(cand: OCRCandidate) -> float:
        votes = valid_counts.get(cand.plate, 0) if cand.is_valid else 0
        return cand.score + 0.30 * max(0, votes - 1)

    winner_idx = max(range(len(crop_results)), key=lambda i: fused_score(crop_results[i][0]))
    winner, win_bgr, win_ar = crop_results[winner_idx]
    votes = valid_counts.get(winner.plate, 1 if winner.is_valid else 0)

    prov_votes: Dict[str, List[float]] = defaultdict(list)
    if winner.embedded_prov in PROVINCE_CODES and winner.embedded_prov != "EP" and winner.conf >= 0.65:
        prov_votes[winner.embedded_prov].append(winner.conf * 0.95)

    p_code, p_conf = extract_province_stamp(
        easy_reader, win_bgr, win_ar, winner.p75_lum, preferred_polarity=winner.polarity
    )
    if p_code and p_conf >= PROVINCE_MIN_CONF:
        prov_votes[p_code].append(p_conf)
    elif len(crop_results) > 1:
        for idx, (cand, bgr, ar) in enumerate(crop_results):
            if idx == winner_idx:
                continue
            pc2, pconf2 = extract_province_stamp(
                easy_reader, bgr, ar, cand.p75_lum, preferred_polarity=cand.polarity
            )
            if pc2 and pconf2 >= PROVINCE_MIN_CONF:
                prov_votes[pc2].append(pconf2)
                break

    final_prov = ""
    final_prov_conf = 0.0
    if prov_votes:
        final_prov = max(prov_votes.keys(), key=lambda k: (len(prov_votes[k]), max(prov_votes[k])))
        final_prov_conf = max(prov_votes[final_prov])
        if final_prov_conf < PROVINCE_MIN_CONF:
            final_prov, final_prov_conf = "", 0.0

    return winner, final_prov, final_prov_conf, votes


# ==============================================================================
# ENTRY-EXIT RE-ID, FUZZY LEVENSHTEIN MATCHER & SQLITE/CSV PERSISTENCE
# ==============================================================================
class EventStateManager:
    def __init__(self, output_dir: Path, dedup_window_sec: float = 45.0):
        self.output_dir = output_dir
        self.crops_dir = output_dir / "crops"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.output_dir / "lpr_events.db"
        self.csv_path = self.output_dir / "live_lpr_log.csv"
        self.dedup_window_sec = dedup_window_sec
        self.lock = threading.RLock()

        self.active_inside: Dict[str, InsideVehicle] = {}
        self.recent_plate_dir_ts: Dict[Tuple[str, str], float] = {}
        self.events_history: List[dict] = []
        self.latest_plate_info: Optional[dict] = None
        self.latest_plate_jpeg: Optional[bytes] = None

        self.total_entries = 0
        self.total_exits = 0
        self.matched_round_trips = 0
        self.exact_matches = 0
        self.fuzzy_matches = 0
        self.suppressed_invalid_count = 0
        self.suppressed_dup_count = 0
        self.province_count = 0
        self.valid_confs: List[float] = []
        self.dwell_times_sec: List[float] = []
        self.ocr_latencies_ms: List[float] = []

        self._init_storage()

    def _init_storage(self):
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lpr_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                video_time_sec REAL NOT NULL,
                direction TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_class TEXT NOT NULL,
                province TEXT,
                plate_number TEXT NOT NULL,
                raw_plate TEXT,
                full_plate TEXT NOT NULL,
                format_type TEXT NOT NULL,
                is_dmt_valid INTEGER NOT NULL,
                ocr_conf REAL NOT NULL,
                matched_entry_id INTEGER,
                fuzzy_matched INTEGER NOT NULL DEFAULT 0,
                edit_distance INTEGER NOT NULL DEFAULT 0,
                dwell_time_sec REAL,
                dwell_time_fmt TEXT,
                crop_path TEXT
            )
            """
        )
        self.conn.commit()

        self.csv_fields = [
            "event_id", "timestamp", "video_time_sec", "direction", "track_id",
            "vehicle_class", "province", "plate_number", "raw_plate", "full_plate",
            "format_type", "is_dmt_valid", "ocr_conf", "matched_entry_id",
            "fuzzy_matched", "edit_distance", "dwell_time_sec", "dwell_time_fmt", "crop_path",
        ]
        with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_fields)
            writer.writeheader()

    def _save_crop_image(self, track_id: int, direction: str, plate: str, crop_bgr: np.ndarray) -> str:
        safe_plate = re.sub(r"[^A-Z0-9\-]", "", plate) if plate else "PLATE"
        fname = f"T{track_id:03d}_{direction}_{safe_plate}.jpg"
        fpath = self.crops_dir / fname
        cv2.imwrite(str(fpath), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        h, w = crop_bgr.shape[:2]
        scale = max(1.0, 260.0 / max(float(w), 1.0))
        zoomed = cv2.resize(crop_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
        ok, enc = cv2.imencode(".jpg", zoomed, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok:
            self.latest_plate_jpeg = enc.tobytes()
        return fname

    def _find_matching_entry(self, candidate_plate: str) -> Tuple[Optional[InsideVehicle], bool, int]:
        cand_clean = clean_alnum(candidate_plate)
        if len(cand_clean) < 6:
            return None, False, 99

        if candidate_plate in self.active_inside:
            return self.active_inside[candidate_plate], False, 0

        for k, inside_rec in self.active_inside.items():
            if clean_alnum(k) == cand_clean:
                return inside_rec, False, 0

        best_rec: Optional[InsideVehicle] = None
        best_dist = 99
        best_entry_epoch = -1.0

        for k, inside_rec in self.active_inside.items():
            inside_clean = clean_alnum(k)
            if abs(len(inside_clean) - len(cand_clean)) > 1:
                continue
            dist = levenshtein_distance(cand_clean, inside_clean)
            if dist <= 1:
                if dist < best_dist or (dist == best_dist and inside_rec.entry_epoch > best_entry_epoch):
                    best_dist = dist
                    best_rec = inside_rec
                    best_entry_epoch = inside_rec.entry_epoch

        if best_rec is not None:
            return best_rec, True, best_dist

        return None, False, 99

    def register_ocr_result(
        self,
        job: OCRJob,
        winner: OCRCandidate,
        province: str,
        latency_ms: float,
    ) -> Optional[dict]:
        with self.lock:
            self.ocr_latencies_ms.append(latency_ms)

            plate_str = winner.plate if winner.plate else clean_alnum(winner.raw_text)
            matched_inside: Optional[InsideVehicle] = None
            fuzzy_matched = False
            edit_dist = 0

            if job.direction == "EXIT" and len(clean_alnum(plate_str)) >= 6:
                matched_inside, fuzzy_matched, edit_dist = self._find_matching_entry(plate_str)
                if matched_inside is not None:
                    plate_str = matched_inside.plate_number
                    if not province and matched_inside.province:
                        province = matched_inside.province

            if not winner.is_valid and matched_inside is None:
                self.suppressed_invalid_count += 1
                return None

            dedup_key = (clean_alnum(plate_str), job.direction)
            last_seen_ts = self.recent_plate_dir_ts.get(dedup_key)
            if last_seen_ts is not None and (job.event_epoch - last_seen_ts) < self.dedup_window_sec:
                self.suppressed_dup_count += 1
                return None

            self.recent_plate_dir_ts[dedup_key] = job.event_epoch
            self.valid_confs.append(winner.conf)
            if province:
                self.province_count += 1

            ts_formatted = datetime.fromtimestamp(job.event_epoch).strftime("%Y-%m-%d %H:%M:%S")
            crop_bgr = winner.crop_bgr if winner.crop_bgr is not None else job.crops[0].crop_bgr
            crop_fname = self._save_crop_image(job.track_id, job.direction, plate_str, crop_bgr)
            full_plate = f"{province} {plate_str}".strip() if province else plate_str

            matched_entry_id: Optional[int] = None
            dwell_sec: Optional[float] = None
            dwell_fmt = "--"

            if job.direction == "ENTRY":
                self.total_entries += 1
            elif job.direction == "EXIT":
                self.total_exits += 1
                if matched_inside is not None:
                    matched_entry_id = matched_inside.entry_event_id
                    dwell_sec = round(max(0.0, job.event_epoch - matched_inside.entry_epoch), 2)
                    dwell_fmt = format_dwell_time(dwell_sec)
                    self.active_inside.pop(matched_inside.plate_number, None)
                    self.matched_round_trips += 1
                    if fuzzy_matched:
                        self.fuzzy_matches += 1
                    else:
                        self.exact_matches += 1
                    self.dwell_times_sec.append(dwell_sec)

            cur = self.conn.execute(
                """
                INSERT INTO lpr_events (
                    timestamp, video_time_sec, direction, track_id, vehicle_class,
                    province, plate_number, raw_plate, full_plate, format_type,
                    is_dmt_valid, ocr_conf, matched_entry_id, fuzzy_matched,
                    edit_distance, dwell_time_sec, dwell_time_fmt, crop_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_formatted,
                    round(job.video_time_sec, 2),
                    job.direction,
                    job.track_id,
                    job.vehicle_class,
                    province,
                    plate_str,
                    winner.raw_text,
                    full_plate,
                    winner.format_type,
                    1,
                    round(winner.conf, 3),
                    matched_entry_id,
                    1 if fuzzy_matched else 0,
                    edit_dist,
                    dwell_sec,
                    dwell_fmt,
                    crop_fname,
                ),
            )
            self.conn.commit()
            event_id = int(cur.lastrowid)

            if job.direction == "ENTRY":
                self.active_inside[plate_str] = InsideVehicle(
                    plate_number=plate_str,
                    province=province,
                    vehicle_class=job.vehicle_class,
                    entry_time_str=ts_formatted,
                    entry_epoch=job.event_epoch,
                    entry_video_sec=job.video_time_sec,
                    entry_track_id=job.track_id,
                    entry_event_id=event_id,
                    entry_crop_rel=crop_fname,
                    ocr_conf=round(winner.conf, 3),
                )

            event_dict = {
                "event_id": event_id,
                "timestamp": ts_formatted,
                "video_time_sec": round(job.video_time_sec, 2),
                "direction": job.direction,
                "track_id": job.track_id,
                "vehicle_class": job.vehicle_class,
                "province": province,
                "plate_number": plate_str,
                "raw_plate": winner.raw_text,
                "full_plate": full_plate,
                "format_type": winner.format_type,
                "is_dmt_valid": 1,
                "ocr_conf": round(winner.conf, 3),
                "matched_entry_id": matched_entry_id,
                "fuzzy_matched": 1 if fuzzy_matched else 0,
                "edit_distance": edit_dist,
                "dwell_time_sec": dwell_sec,
                "dwell_time_fmt": dwell_fmt,
                "crop_path": crop_fname,
            }

            self.events_history.append(event_dict)
            self.latest_plate_info = dict(event_dict)

            with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.csv_fields)
                writer.writerow({k: ("" if event_dict[k] is None else event_dict[k]) for k in self.csv_fields})

            return event_dict

    def get_dashboard_state(self, current_epoch: float, pipeline_stats: dict) -> dict:
        with self.lock:
            inside_list = []
            for rec in sorted(self.active_inside.values(), key=lambda r: r.entry_epoch, reverse=True):
                elapsed_s = max(0.0, current_epoch - rec.entry_epoch)
                inside_list.append({
                    "plate_number": rec.plate_number,
                    "province": rec.province,
                    "full_plate": f"{rec.province} {rec.plate_number}".strip() if rec.province else rec.plate_number,
                    "vehicle_class": rec.vehicle_class,
                    "entry_time": rec.entry_time_str,
                    "entry_track_id": rec.entry_track_id,
                    "live_dwell_fmt": format_dwell_time(elapsed_s),
                    "crop_path": rec.entry_crop_rel,
                })

            return {
                "kpis": {
                    "vehicles_inside": len(self.active_inside),
                    "total_entry": self.total_entries,
                    "total_exit": self.total_exits,
                    "matched_round_trips": self.matched_round_trips,
                    "exact_matches": self.exact_matches,
                    "fuzzy_matches": self.fuzzy_matches,
                },
                "latest_plate": self.latest_plate_info,
                "inside_vehicles": inside_list,
                "recent_events": list(reversed(self.events_history[-30:])),
                "pipeline": pipeline_stats,
            }


# ==============================================================================
# LIVE DARK-MODE WEB DASHBOARD (CONDITION-DRIVEN SMOOTH MJPEG)
# ==============================================================================
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EdgeAI Sri Lankan LPR & Dwell-Time Console</title>
<style>
  :root {
    --bg: #0b0f19;
    --panel: #111827;
    --panel-alt: #161f33;
    --border: #1f2937;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --emerald: #10b981;
    --emerald-bg: rgba(16, 185, 129, 0.14);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.14);
    --cyan: #06b6d4;
    --cyan-bg: rgba(6, 182, 212, 0.14);
    --indigo: #6366f1;
    --indigo-bg: rgba(99, 102, 241, 0.14);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    padding: 16px;
  }
  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 18px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 16px;
  }
  .title-wrap h1 { font-size: 1.15rem; font-weight: 700; letter-spacing: 0.3px; }
  .title-wrap p { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
  .status-pill {
    display: flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px;
    background: var(--emerald-bg); border: 1px solid rgba(16,185,129,0.35);
    color: var(--emerald); font-size: 0.8rem; font-weight: 600;
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--emerald);
    box-shadow: 0 0 8px var(--emerald);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 16px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }
  .kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }
  .kpi-val { font-size: 2rem; font-weight: 800; margin-top: 6px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 0.75rem; color: var(--muted); margin-top: 4px; }
  .c-cyan .kpi-val { color: var(--cyan); }
  .c-emerald .kpi-val { color: var(--emerald); }
  .c-amber .kpi-val { color: var(--amber); }
  .c-indigo .kpi-val { color: #818cf8; }

  .main-grid {
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 16px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    display: flex;
    flex-direction: column;
  }
  .card-header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border);
  }
  .card-title { font-size: 0.9rem; font-weight: 600; color: #e5e7eb; }
  .card-meta { font-size: 0.75rem; color: var(--muted); }

  .video-box {
    width: 100%; border-radius: 8px; overflow: hidden;
    background: #050811; border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center;
  }
  .video-box img { width: 100%; height: auto; display: block; }

  .right-col { display: flex; flex-direction: column; gap: 16px; }
  .latest-box {
    display: grid; grid-template-columns: 190px 1fr; gap: 14px; align-items: center;
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px;
  }
  .latest-img-wrap {
    width: 190px; height: 92px; border-radius: 8px; overflow: hidden;
    background: #070b14; border: 1px solid #283548;
    display: flex; align-items: center; justify-content: center;
  }
  .latest-img-wrap img { max-width: 100%; max-height: 100%; object-fit: contain; }
  .plate-hero {
    font-size: 1.45rem; font-weight: 800; letter-spacing: 1px;
    color: #ffffff; font-family: "Consolas", "Courier New", monospace;
  }
  .prov-chip {
    display: inline-block; padding: 2px 7px; border-radius: 5px;
    background: var(--cyan-bg); color: var(--cyan); border: 1px solid rgba(6,182,212,0.4);
    font-size: 0.78rem; font-weight: 700; margin-right: 6px; vertical-align: middle;
  }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.4px;
  }
  .b-entry { background: var(--emerald-bg); color: var(--emerald); border: 1px solid rgba(16,185,129,0.35); }
  .b-exit { background: var(--amber-bg); color: var(--amber); border: 1px solid rgba(245,158,11,0.35); }
  .b-fuzzy { background: var(--indigo-bg); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.4); }

  .inside-strip {
    display: flex; flex-wrap: wrap; gap: 8px; max-height: 92px; overflow-y: auto;
  }
  .inside-pill {
    background: var(--panel-alt); border: 1px solid #263244;
    border-radius: 8px; padding: 6px 10px; font-size: 0.78rem;
  }
  .inside-pill strong { font-family: "Consolas", monospace; color: var(--cyan); }
  .inside-pill span { color: var(--muted); margin-left: 6px; font-size: 0.72rem; }

  .table-wrap { max-height: 360px; overflow-y: auto; border-radius: 8px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
  th {
    position: sticky; top: 0; background: #161f33; color: var(--muted);
    text-align: left; padding: 9px 10px; font-weight: 600; font-size: 0.73rem;
    text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid var(--border);
  }
  td { padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  tr:hover td { background: rgba(255,255,255,0.02); }
  .mono { font-family: "Consolas", "Courier New", monospace; font-weight: 700; font-size: 0.86rem; }
  .thumb-sm { width: 64px; height: 28px; object-fit: contain; border-radius: 4px; background: #070b14; }

  @media (max-width: 1080px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .main-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
  <div class="topbar">
    <div class="title-wrap">
      <h1>EdgeAI Sri Lankan ANPR &amp; Dwell-Time Console</h1>
      <p id="pipelineMeta">Initializing Decoupled Smooth Live Stream + Phase 3.3 DMT OCR...</p>
    </div>
    <div class="status-pill">
      <div class="dot"></div>
      <span id="liveStatus">LIVE STREAM ACTIVE</span>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card c-cyan">
      <div class="kpi-label">Vehicles Inside</div>
      <div class="kpi-val" id="kpiInside">0</div>
      <div class="kpi-sub">Active DMT-verified occupancy</div>
    </div>
    <div class="kpi-card c-emerald">
      <div class="kpi-label">Total Entry</div>
      <div class="kpi-val" id="kpiEntry">0</div>
      <div class="kpi-sub">DMT-validated &amp; deduplicated</div>
    </div>
    <div class="kpi-card c-amber">
      <div class="kpi-label">Total Exit</div>
      <div class="kpi-val" id="kpiExit">0</div>
      <div class="kpi-sub">Outbound gate crossings</div>
    </div>
    <div class="kpi-card c-indigo">
      <div class="kpi-label">Matched Round-Trips</div>
      <div class="kpi-val" id="kpiMatched">0</div>
      <div class="kpi-sub" id="kpiMatchSub">Exact: 0 | Fuzzy (&le;1): 0</div>
    </div>
  </div>

  <div class="main-grid">
    <div class="card">
      <div class="card-header">
        <span class="card-title" id="zoneHeaderTitle">Foreground Focal Zone &amp; Exit-Gated Locking</span>
        <span class="card-meta" id="fpsBadge">Video: -- FPS | AI: -- FPS</span>
      </div>
      <div class="video-box">
        <img src="/video_feed" alt="Live ANPR Stream">
      </div>
    </div>

    <div class="right-col">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Latest Locked Plate (DMT-Verified)</span>
          <span class="card-meta" id="latestTime">Waiting for exit-gated lock...</span>
        </div>
        <div class="latest-box">
          <div class="latest-img-wrap">
            <img id="latestCropImg" src="/latest_plate.jpg" alt="Latest Plate" onerror="this.style.opacity=0.2">
          </div>
          <div>
            <div class="plate-hero" id="latestPlateText">--</div>
            <div style="margin-top: 6px;" id="latestBadges">
              <span class="badge b-entry">READY</span>
            </div>
            <div class="card-meta" style="margin-top: 6px;" id="latestDetails">
              Confidence: -- | Class: -- | Dwell: --
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">Active Vehicles Inside</span>
          <span class="card-meta" id="insideCountMeta">0 active</span>
        </div>
        <div class="inside-strip" id="insideStrip">
          <div class="card-meta">No vehicles currently inside premises.</div>
        </div>
      </div>

      <div class="card" style="flex:1;">
        <div class="card-header">
          <span class="card-title">Vehicle Registration &amp; Dwell-Time Log</span>
          <span class="card-meta">SQLite + CSV Synced</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Crop</th>
                <th>Plate</th>
                <th>Dir</th>
                <th>Class</th>
                <th>Conf</th>
                <th>Dwell Time</th>
                <th>Time</th>
              </tr>
            </thead>
            <tbody id="eventsBody">
              <tr><td colspan="7" style="color:#9ca3af;text-align:center;">Waiting for DMT-validated vehicle events...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

<script>
let lastEventId = -1;

async function refreshState() {
  try {
    const resp = await fetch('/api/state', { cache: 'no-store' });
    if (!resp.ok) return;
    const data = await resp.json();

    document.getElementById('kpiInside').textContent = data.kpis.vehicles_inside;
    document.getElementById('kpiEntry').textContent = data.kpis.total_entry;
    document.getElementById('kpiExit').textContent = data.kpis.total_exit;
    document.getElementById('kpiMatched').textContent = data.kpis.matched_round_trips;
    document.getElementById('kpiMatchSub').textContent =
      `Exact: ${data.kpis.exact_matches} | Fuzzy (<=1): ${data.kpis.fuzzy_matches}`;

    if (data.pipeline) {
      const vfps = (data.pipeline.video_fps || 0).toFixed(1);
      const afps = (data.pipeline.ai_fps || 0).toFixed(1);
      document.getElementById('fpsBadge').textContent =
        `Video: ${vfps} FPS | AI: ${afps} FPS | OCR Queue: ${data.pipeline.ocr_queue}`;
      document.getElementById('zoneHeaderTitle').textContent =
        `Foreground Focal Zone (Y=${data.pipeline.zone_min.toFixed(3)}..${data.pipeline.zone_max.toFixed(3)}) & Exit-Gated Locking`;
      document.getElementById('pipelineMeta').textContent =
        `Source: ${data.pipeline.source_name} | Focal Zone: Y=${data.pipeline.zone_min.toFixed(3)}..${data.pipeline.zone_max.toFixed(3)}`;
      document.getElementById('liveStatus').textContent = data.pipeline.status;
    }

    if (data.latest_plate) {
      const lp = data.latest_plate;
      const provHtml = lp.province ? `<span class="prov-chip">${lp.province}</span>` : '';
      document.getElementById('latestPlateText').innerHTML = `${provHtml}${lp.plate_number}`;
      document.getElementById('latestTime').textContent = lp.timestamp;

      let dirBadge = lp.direction === 'ENTRY'
        ? `<span class="badge b-entry">ENTRY</span>`
        : `<span class="badge b-exit">EXIT</span>`;
      let extraBadge = '';
      if (lp.fuzzy_matched) {
        extraBadge = ` <span class="badge b-fuzzy">FUZZY RE-ID (d=${lp.edit_distance})</span>`;
      } else if (lp.matched_entry_id) {
        extraBadge = ` <span class="badge b-fuzzy">EXACT RE-ID</span>`;
      }
      document.getElementById('latestBadges').innerHTML = dirBadge + extraBadge;
      document.getElementById('latestDetails').textContent =
        `Conf: ${(lp.ocr_conf * 100).toFixed(1)}% | Class: ${lp.vehicle_class} | Dwell: ${lp.dwell_time_fmt}`;

      if (lp.event_id !== lastEventId) {
        lastEventId = lp.event_id;
        const imgEl = document.getElementById('latestCropImg');
        imgEl.style.opacity = 1.0;
        imgEl.src = `/latest_plate.jpg?t=${Date.now()}`;
      }
    }

    const insideStrip = document.getElementById('insideStrip');
    document.getElementById('insideCountMeta').textContent = `${data.inside_vehicles.length} active`;
    if (data.inside_vehicles.length === 0) {
      insideStrip.innerHTML = `<div class="card-meta">No vehicles currently inside premises.</div>`;
    } else {
      insideStrip.innerHTML = data.inside_vehicles.map(v => `
        <div class="inside-pill">
          <strong>${v.full_plate}</strong>
          <span>${v.vehicle_class} &bull; ${v.live_dwell_fmt}</span>
        </div>
      `).join('');
    }

    const tbody = document.getElementById('eventsBody');
    if (data.recent_events.length > 0) {
      tbody.innerHTML = data.recent_events.map(ev => {
        const dirCls = ev.direction === 'ENTRY' ? 'b-entry' : 'b-exit';
        const fuzzyTag = ev.fuzzy_matched ? ` <span class="badge b-fuzzy" title="Fuzzy Levenshtein Match">~1</span>` : '';
        const timeShort = ev.timestamp.split(' ')[1] || ev.timestamp;
        return `
          <tr>
            <td><img class="thumb-sm" src="/crops/${ev.crop_path}" alt=""></td>
            <td class="mono">${ev.full_plate}${fuzzyTag}</td>
            <td><span class="badge ${dirCls}">${ev.direction}</span></td>
            <td>${ev.vehicle_class}</td>
            <td>${(ev.ocr_conf * 100).toFixed(1)}%</td>
            <td class="mono">${ev.dwell_time_fmt}</td>
            <td style="color:#9ca3af;">${timeShort}</td>
          </tr>
        `;
      }).join('');
    }
  } catch (e) {}
}

setInterval(refreshState, 600);
refreshState();
</script>
</body>
</html>
"""


class SharedWebState:
    def __init__(self, state_manager: EventStateManager):
        self.state_manager = state_manager
        self.frame_cond = threading.Condition()
        self.latest_mjpeg_frame: Optional[bytes] = None
        self.frame_seq: int = 0
        self.current_epoch: float = time.time()
        self.pipeline_stats: dict = {
            "video_fps": 0.0,
            "ai_fps": 0.0,
            "ocr_queue": 0,
            "source_name": "",
            "zone_min": 0.580,
            "zone_max": 0.880,
            "status": "INITIALIZING",
        }

    def publish_frame(self, disp_bgr: np.ndarray, current_epoch: float, stats: dict, jpeg_quality: int = 76):
        ok, enc = cv2.imencode(".jpg", disp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            return
        frame_bytes = enc.tobytes()
        with self.frame_cond:
            self.latest_mjpeg_frame = frame_bytes
            self.frame_seq += 1
            self.current_epoch = current_epoch
            self.pipeline_stats = stats
            self.frame_cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0) -> Tuple[Optional[bytes], int]:
        with self.frame_cond:
            if self.frame_seq == last_seq:
                self.frame_cond.wait(timeout=timeout)
            return self.latest_mjpeg_frame, self.frame_seq


def start_web_server(web_state: SharedWebState, preferred_port: int = 8000) -> Tuple[ThreadingHTTPServer, int]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            elif path == "/api/state":
                payload = web_state.state_manager.get_dashboard_state(
                    web_state.current_epoch, web_state.pipeline_stats
                )
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            elif path == "/latest_plate.jpg":
                with web_state.state_manager.lock:
                    img_bytes = web_state.state_manager.latest_plate_jpeg
                if not img_bytes:
                    blank = np.full((80, 180, 3), 20, dtype=np.uint8)
                    _, enc = cv2.imencode(".jpg", blank)
                    img_bytes = enc.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)

            elif path.startswith("/crops/"):
                fname = Path(path).name
                fpath = web_state.state_manager.crops_dir / fname
                if fpath.exists() and fpath.is_file():
                    data = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_error(404)

            elif path == "/video_feed":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_seq = 0
                try:
                    while True:
                        frame_bytes, new_seq = web_state.wait_for_frame(last_seq, timeout=1.0)
                        if frame_bytes is not None and new_seq != last_seq:
                            last_seq = new_seq
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(frame_bytes)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            else:
                self.send_error(404)

    for port in range(preferred_port, preferred_port + 10):
        try:
            server = ThreadingHTTPServer(("0.0.0.0", port), DashboardHandler)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            return server, port
        except OSError:
            continue

    raise RuntimeError(f"Could not bind web dashboard to ports {preferred_port}..{preferred_port + 9}")


# ==============================================================================
# DECOUPLED REAL-TIME EDGE PIPELINE (SMOOTH 30 FPS STREAM + FIXED BYTETRACK)
# ==============================================================================
def run_realtime_pipeline(args):
    device = "cuda:0" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    use_half = device.startswith("cuda")

    veh_model_path = resolve_model_path(args.vehicle_model)
    plate_model_path = resolve_model_path(args.plate_model)
    tracker_cfg_path = ensure_tracker_yaml(args.tracker)

    print(f"[INFO] Loading Vehicle Tracker Model : {veh_model_path} ({device})")
    vehicle_model = YOLO(veh_model_path)

    print(f"[INFO] Loading Steep-Angle Plate Model : {plate_model_path} ({device})")
    plate_model = YOLO(plate_model_path)

    # IMPORTANT: Warm up vehicle_model using .track() (NEVER .predict() before .track(),
    # otherwise Ultralytics creates a predictor without ByteTrack callbacks and boxes.id stays None!)
    print("[INFO] Warming up ByteTrack Vehicle Detector + Plate Detector...")
    dummy_v = np.zeros((384, 640, 3), dtype=np.uint8)
    dummy_p = np.zeros((args.plate_imgsz, args.plate_imgsz, 3), dtype=np.uint8)
    vehicle_model.track(
        dummy_v,
        imgsz=args.vehicle_imgsz,
        conf=0.25,
        iou=0.50,
        agnostic_nms=True,
        classes=list(COCO_VEHICLE_MAP.keys()),
        tracker=tracker_cfg_path,
        persist=True,
        half=use_half,
        verbose=False,
    )
    if getattr(vehicle_model, "predictor", None) is not None and hasattr(vehicle_model.predictor, "trackers"):
        for trk in vehicle_model.predictor.trackers:
            trk.reset()
        print("[INFO] ByteTrack tracker verified & reset cleanly.")
    else:
        print("[WARN] ByteTrack predictor not attached during warmup — resetting predictor.")
        vehicle_model.predictor = None

    plate_model.predict(dummy_p, imgsz=args.plate_imgsz, half=use_half, verbose=False)

    fpo_recognizer = init_fast_plate_ocr(use_gpu=args.fpo_gpu)
    print(f"[INFO] Initializing EasyOCR fallback & Province ROI reader (GPU={device.startswith('cuda')})...")
    easy_reader = easyocr.Reader(["en"], gpu=device.startswith("cuda"), verbose=False)

    state_manager = EventStateManager(output_dir=args.output_dir, dedup_window_sec=args.dedup_window)
    web_state = SharedWebState(state_manager)

    web_server = None
    bound_port = args.port
    if not args.no_web:
        web_server, bound_port = start_web_server(web_state, preferred_port=args.port)
        print(f"[INFO] Live Web Dashboard active at : http://127.0.0.1:{bound_port}/")

    # Open Decoupled Smooth Video / RTSP Source
    src_str = str(args.source)
    video_source = SmoothVideoSource(
        src_str,
        max_display_fps=args.display_fps,
        loop_video=args.loop,
    )
    frame_w = video_source.frame_w
    frame_h = video_source.frame_h
    src_fps = video_source.src_fps
    is_live = video_source.is_live
    total_duration_sec = (video_source.total_frames / src_fps) if (not is_live and video_source.total_frames > 0) else 0.0

    # Display dimensions (also used as fast input to vehicle tracker while cropping plates from full 4K!)
    disp_w = min(args.display_width, frame_w)
    disp_scale = float(disp_w) / float(max(1, frame_w))
    disp_h = max(1, int(round(frame_h * disp_scale)))
    inv_scale_x = float(frame_w) / float(disp_w)
    inv_scale_y = float(frame_h) / float(disp_h)

    # Exact Phase 2.1 Foreground Focal Zone (default Y=0.580..0.880)
    zone_center = float(np.clip(args.zone_center, 0.10, 0.90))
    zone_half = float(np.clip(args.zone_half, 0.04, 0.45))
    zone_min_norm = max(0.0, zone_center - zone_half)
    zone_max_norm = min(1.0, zone_center + zone_half)
    d_zone_y1 = int(round(disp_h * zone_min_norm))
    d_zone_y2 = int(round(disp_h * zone_max_norm))

    source_display_name = f"Camera/RTSP ({src_str})" if is_live else Path(src_str).name
    print(
        f"[INFO] Source: {source_display_name} ({frame_w}x{frame_h} @ {src_fps:.1f} FPS"
        f" -> Stream {disp_w}x{disp_h} @ {video_source.effective_fps:.1f} FPS, stride={video_source.decode_stride})"
    )
    print(f"[INFO] Phase 2.1 Focal Zone: Y={zone_min_norm:.3f}..{zone_max_norm:.3f}")

    # Shared inter-thread state
    stop_event = threading.Event()
    ocr_queue: "queue.Queue[Optional[OCRJob]]" = queue.Queue()
    live_track_badges: Dict[int, dict] = {}
    badges_lock = threading.Lock()

    # Latest frame handoff slot (Main Playback -> Async AI Thread, ZERO blocking!)
    ai_slot_cond = threading.Condition()
    ai_slot_data: Optional[Tuple[int, float, float, np.ndarray, np.ndarray]] = None
    ai_slot_seq = 0
    ai_stop_flag = False

    overlay_lock = threading.Lock()
    latest_overlay = OverlaySnapshot()

    tracks: Dict[int, VehicleTrackState] = {}
    ai_stats = {"processed": 0, "ai_fps": 0.0, "last_video_sec": 0.0, "last_epoch": time.time()}

    # --------------------------------------------------------------------------
    # THREAD 3: ASYNC PHASE 3.3 OCR WORKER
    # --------------------------------------------------------------------------
    def ocr_worker_loop():
        while True:
            job = ocr_queue.get()
            if job is None:
                ocr_queue.task_done()
                break
            try:
                t0 = time.perf_counter()
                winner, province, _, _ = evaluate_vehicle_top3_phase33(fpo_recognizer, easy_reader, job)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                ev = state_manager.register_ocr_result(job, winner, province, lat_ms)
                if ev is not None:
                    print(
                        f"[LOGGED] #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
                        f"{ev['vehicle_class']:<7s} | conf={ev['ocr_conf']:.3f} | "
                        f"dwell={ev['dwell_time_fmt']} | ocr={lat_ms:.0f}ms"
                    )
                    with badges_lock:
                        live_track_badges[job.track_id] = {
                            "full_plate": ev["full_plate"],
                            "direction": ev["direction"],
                            "fuzzy": bool(ev["fuzzy_matched"]),
                            "dwell": ev["dwell_time_fmt"],
                            "conf": ev["ocr_conf"],
                        }
            except Exception as exc:
                print(f"[WARN] Async OCR worker error on Track {job.track_id}: {exc}")
            finally:
                ocr_queue.task_done()

    ocr_thread = threading.Thread(target=ocr_worker_loop, daemon=True)
    ocr_thread.start()

    # --------------------------------------------------------------------------
    # THREAD 2: ASYNC AI TRACKER + PHASE 2.1 4K PLATE CAPTURE
    # --------------------------------------------------------------------------
    def classify_direction(st: VehicleTrackState) -> str:
        dy = st.last_ground_y - st.first_ground_y
        if abs(dy) >= 0.015:
            raw_dir = "ENTRY" if dy > 0 else "EXIT"
        else:
            raw_dir = "ENTRY" if st.last_ground_y >= zone_center else "EXIT"
        if args.invert_direction:
            return "EXIT" if raw_dir == "ENTRY" else "ENTRY"
        return raw_dir

    def dispatch_exit_gated_buffer(st: VehicleTrackState, current_epoch: float, video_sec: float):
        if st.dispatched or not st.top3_crops:
            st.dispatched = True
            return
        st.dispatched = True
        st.direction = classify_direction(st)
        for rk, crop_obj in enumerate(st.top3_crops[:3], 1):
            crop_obj.rank = rk
        ocr_queue.put(
            OCRJob(
                track_id=st.track_id,
                vehicle_class=st.vehicle_class,
                direction=st.direction,
                event_epoch=current_epoch,
                video_time_sec=video_sec,
                crops=list(st.top3_crops[:3]),
            )
        )

    def ai_worker_loop():
        nonlocal latest_overlay
        last_seen_seq = 0
        ai_fps_ema = 0.0
        ai_step = 0
        warned_no_id = False

        while True:
            with ai_slot_cond:
                while ai_slot_seq == last_seen_seq and not ai_stop_flag:
                    ai_slot_cond.wait(timeout=0.1)
                if ai_slot_seq == last_seen_seq and ai_stop_flag:
                    break
                last_seen_seq = ai_slot_seq
                packet = ai_slot_data

            if packet is None:
                continue

            frame_idx, video_time_sec, current_epoch, small_frame, frame_4k = packet
            t_ai_start = time.perf_counter()
            ai_step += 1

            try:
                # 1. Fast Vehicle Detection & ByteTrack Tracking on downscaled frame
                track_results = vehicle_model.track(
                    small_frame,
                    imgsz=args.vehicle_imgsz,
                    conf=0.25,
                    iou=0.50,
                    agnostic_nms=True,
                    classes=list(COCO_VEHICLE_MAP.keys()),
                    tracker=tracker_cfg_path,
                    persist=True,
                    half=use_half,
                    verbose=False,
                )

                zone_vehicle_crops: List[np.ndarray] = []
                zone_vehicle_meta: List[Tuple[int, int, int, int, int]] = []
                needs_plate_scan = False
                snap_boxes: List[OverlayBox] = []

                res0 = track_results[0] if track_results else None
                if res0 is not None and res0.boxes is not None and len(res0.boxes) > 0:
                    if res0.boxes.id is None:
                        if not warned_no_id:
                            print("[WARN] Vehicles detected but ByteTrack IDs are None on this frame.")
                            warned_no_id = True
                    else:
                        boxes_xyxy = res0.boxes.xyxy.cpu().numpy()
                        track_ids = res0.boxes.id.int().cpu().tolist()
                        cls_ids = res0.boxes.cls.int().cpu().tolist()

                        for box, tid, cid in zip(boxes_xyxy, track_ids, cls_ids):
                            # Map downscaled detection box back to exact 4K frame coordinates
                            x1 = max(0, int(round(box[0] * inv_scale_x)))
                            y1 = max(0, int(round(box[1] * inv_scale_y)))
                            x2 = min(frame_w, int(round(box[2] * inv_scale_x)))
                            y2 = min(frame_h, int(round(box[3] * inv_scale_y)))
                            if (x2 - x1) < 24 or (y2 - y1) < 24:
                                continue

                            vcls = COCO_VEHICLE_MAP.get(cid, "CAR")
                            ground_y = float(y2) / float(frame_h)
                            cx = 0.5 * (x1 + x2)
                            cy = 0.5 * (y1 + y2)

                            if tid not in tracks:
                                tracks[tid] = VehicleTrackState(
                                    track_id=tid,
                                    vehicle_class=vcls,
                                    first_frame=frame_idx,
                                    last_frame=frame_idx,
                                    first_time_sec=video_time_sec,
                                    last_time_sec=video_time_sec,
                                    first_ground_y=ground_y,
                                    last_ground_y=ground_y,
                                    first_cy=cy,
                                    last_cy=cy,
                                    last_cx=cx,
                                )
                            else:
                                st_prev = tracks[tid]
                                dt = video_time_sec - st_prev.last_time_sec
                                if 0.01 <= dt <= 0.6:
                                    raw_vx = (cx - st_prev.last_cx) / dt
                                    raw_vy = (cy - st_prev.last_cy) / dt
                                    st_prev.vx_px_s = 0.5 * st_prev.vx_px_s + 0.5 * float(np.clip(raw_vx, -1800.0, 1800.0))
                                    st_prev.vy_px_s = 0.5 * st_prev.vy_px_s + 0.5 * float(np.clip(raw_vy, -1800.0, 1800.0))
                                st_prev.last_frame = frame_idx
                                st_prev.last_time_sec = video_time_sec
                                st_prev.last_ground_y = ground_y
                                st_prev.last_cx = cx
                                st_prev.last_cy = cy

                            st = tracks[tid]
                            st.direction = classify_direction(st)

                            in_focal_zone = (zone_min_norm <= ground_y <= zone_max_norm)
                            if in_focal_zone and not st.dispatched:
                                st.entered_zone = True
                                if len(st.top3_crops) < 3 or (ai_step % 2 == 0):
                                    needs_plate_scan = True

                                # Crop full vehicle directly from original 4K frame (+6% padding)
                                bw = x2 - x1
                                bh = y2 - y1
                                pad_vx = int(round(bw * 0.06))
                                pad_vy = int(round(bh * 0.06))
                                vx1 = max(0, x1 - pad_vx)
                                vy1 = max(0, y1 - pad_vy)
                                vx2 = min(frame_w, x2 + pad_vx)
                                vy2 = min(frame_h, y2 + pad_vy)
                                v_roi = frame_4k[vy1:vy2, vx1:vx2]
                                if v_roi.size > 0:
                                    zone_vehicle_crops.append(v_roi)
                                    zone_vehicle_meta.append((tid, vx1, vy1, vx2, vy2))

                            snap_boxes.append(
                                OverlayBox(
                                    tid=tid,
                                    x1=float(x1),
                                    y1=float(y1),
                                    x2=float(x2),
                                    y2=float(y2),
                                    vx=st.vx_px_s,
                                    vy=st.vy_px_s,
                                    vcls=vcls,
                                    vdir=st.direction,
                                    lock_n=len(st.top3_crops),
                                    dispatched=st.dispatched,
                                )
                            )

                # 2. Batched 4K Full-Vehicle Plate Detection inside Focal Zone
                detected_plate_boxes_4k: List[Tuple[int, int, int, int]] = []
                if zone_vehicle_crops and needs_plate_scan:
                    plate_preds = plate_model.predict(
                        zone_vehicle_crops,
                        imgsz=args.plate_imgsz,
                        conf=args.plate_conf,
                        iou=0.45,
                        half=use_half,
                        verbose=False,
                    )
                    for pred, (tid, vx1, vy1, vx2, vy2) in zip(plate_preds, zone_vehicle_meta):
                        if pred.boxes is None or len(pred.boxes) == 0:
                            continue
                        p_xyxy = pred.boxes.xyxy.cpu().numpy()
                        p_confs = pred.boxes.conf.cpu().numpy()

                        best_idx = int(np.argmax(p_confs))
                        px1, py1, px2, py2 = p_xyxy[best_idx]
                        pconf = float(p_confs[best_idx])

                        pw = px2 - px1
                        ph = py2 - py1
                        gx1 = max(0, int(round(vx1 + px1 - pw * 0.04)))
                        gy1 = max(0, int(round(vy1 + py1 - ph * 0.05)))
                        gx2 = min(frame_w, int(round(vx1 + px2 + pw * 0.04)))
                        gy2 = min(frame_h, int(round(vy1 + py2 + ph * 0.05)))

                        crop_w = gx2 - gx1
                        crop_h = gy2 - gy1
                        if crop_w >= 18 and crop_h >= 10:
                            detected_plate_boxes_4k.append((gx1, gy1, gx2, gy2))
                            crop_4k = frame_4k[gy1:gy2, gx1:gx2].copy()
                            sharp = compute_plate_sharpness(crop_4k)
                            area = crop_w * crop_h
                            q_score = compute_phase2_quality(sharp, area, pconf)

                            st = tracks[tid]
                            st.top3_crops.append(
                                BufferedCrop(
                                    rank=1,
                                    quality_score=q_score,
                                    sharpness=sharp,
                                    area=area,
                                    det_conf=pconf,
                                    frame_idx=frame_idx,
                                    timestamp_sec=video_time_sec,
                                    crop_bgr=crop_4k,
                                )
                            )
                            st.top3_crops.sort(key=lambda c: c.quality_score, reverse=True)
                            st.top3_crops = st.top3_crops[:3]

                # 3. Time-Based Exit-Gated Locking
                for tid, st in tracks.items():
                    if st.dispatched:
                        continue
                    sec_missing = video_time_sec - st.last_time_sec
                    if st.entered_zone:
                        exited_bottom = (st.direction == "ENTRY" and st.last_ground_y > zone_max_norm)
                        exited_top = (st.direction == "EXIT" and st.last_ground_y < zone_min_norm)
                        if exited_bottom or exited_top or sec_missing >= 0.55:
                            dispatch_exit_gated_buffer(st, current_epoch, video_time_sec)
                    elif sec_missing >= 0.85:
                        st.dispatched = True

                # Publish smooth overlay snapshot to video thread
                with overlay_lock:
                    latest_overlay = OverlaySnapshot(
                        video_time_sec=video_time_sec,
                        wall_time=time.perf_counter(),
                        boxes=snap_boxes,
                        plate_boxes=detected_plate_boxes_4k,
                    )

                inst_ai_fps = 1.0 / max(time.perf_counter() - t_ai_start, 1e-6)
                ai_fps_ema = inst_ai_fps if ai_fps_ema == 0.0 else (0.85 * ai_fps_ema + 0.15 * inst_ai_fps)
                ai_stats["processed"] = ai_step
                ai_stats["ai_fps"] = ai_fps_ema
                ai_stats["last_video_sec"] = video_time_sec
                ai_stats["last_epoch"] = current_epoch

            except Exception:
                print("[ERROR] AI worker exception:")
                traceback.print_exc()

        # Flush remaining un-dispatched tracks holding Top-3 crops at EOF
        for tid, st in tracks.items():
            if not st.dispatched and st.top3_crops:
                dispatch_exit_gated_buffer(st, ai_stats["last_epoch"], ai_stats["last_video_sec"])

    ai_thread = threading.Thread(target=ai_worker_loop, daemon=True)
    ai_thread.start()

    # --------------------------------------------------------------------------
    # THREAD 1 (MAIN): CONTINUOUS SMOOTH LIVE VIDEO PACER & RENDERER
    # --------------------------------------------------------------------------
    video_source.start()

    base_wall_epoch = time.time()
    t_loop_start = time.perf_counter()
    t_playback_anchor: Optional[float] = None
    last_live_seq = 0
    streamed_frames = 0
    last_frame_idx = 0
    last_video_sec = 0.0
    video_fps_ema = 0.0
    prev_disp_ts = time.perf_counter()

    green_strip = np.zeros((max(1, d_zone_y2 - d_zone_y1), disp_w, 3), dtype=np.uint8)
    green_strip[:] = (16, 185, 129)

    try:
        while not stop_event.is_set():
            if is_live:
                ok, item, new_seq = video_source.read_next_live(last_live_seq, timeout=1.0)
                if not ok:
                    break
                if item is None:
                    continue
                last_live_seq = new_seq
                frame_idx, video_time_sec, frame = item
                current_epoch = time.time()
            else:
                ok, item = video_source.read_next_file(timeout=1.0)
                if not ok:
                    break
                if item is None:
                    continue
                frame_idx, video_time_sec, frame = item
                current_epoch = base_wall_epoch + video_time_sec

                if t_playback_anchor is None:
                    t_playback_anchor = time.perf_counter() - video_time_sec
                else:
                    target_wall = t_playback_anchor + video_time_sec
                    wait_s = target_wall - time.perf_counter()
                    if wait_s > 0.001:
                        time.sleep(wait_s)
                    elif wait_s < -0.35:
                        t_playback_anchor = time.perf_counter() - video_time_sec

            last_frame_idx = frame_idx
            last_video_sec = video_time_sec
            streamed_frames += 1

            # Resize once cleanly (shared between fast tracker & display overlay)
            if disp_scale < 0.999:
                small_clean = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
            else:
                small_clean = frame

            # Hand off clean downscaled frame + original 4K frame to Async AI thread (ZERO blocking)
            with ai_slot_cond:
                ai_slot_data = (frame_idx, video_time_sec, current_epoch, small_clean, frame)
                ai_slot_seq += 1
                ai_slot_cond.notify()

            # Smooth live rendering at ~30 FPS
            if not args.no_web or args.show_window:
                vis = small_clean.copy()

                if d_zone_y2 > d_zone_y1:
                    zone_slice = vis[d_zone_y1:d_zone_y2, :]
                    cv2.addWeighted(green_strip, 0.12, zone_slice, 0.88, 0, dst=zone_slice)

                cv2.line(vis, (0, d_zone_y1), (disp_w, d_zone_y1), (16, 185, 129), 2)
                cv2.line(vis, (0, d_zone_y2), (disp_w, d_zone_y2), (16, 185, 129), 2)
                cv2.putText(
                    vis,
                    f"FOCAL MONITORING ZONE (Y={zone_min_norm:.3f}..{zone_max_norm:.3f})",
                    (12, max(20, d_zone_y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (16, 225, 145),
                    2,
                    cv2.LINE_AA,
                )

                with overlay_lock:
                    snap = latest_overlay
                with badges_lock:
                    badges_snap = dict(live_track_badges)

                snap_age = time.perf_counter() - snap.wall_time
                if snap.wall_time > 0.0 and snap_age <= 0.85:
                    dt_extrap = float(np.clip(video_time_sec - snap.video_time_sec, 0.0, 0.25))
                    for ob in snap.boxes:
                        dx = ob.vx * dt_extrap
                        dy = ob.vy * dt_extrap
                        x1 = int(round((ob.x1 + dx) * disp_scale))
                        y1 = int(round((ob.y1 + dy) * disp_scale))
                        x2 = int(round((ob.x2 + dx) * disp_scale))
                        y2 = int(round((ob.y2 + dy) * disp_scale))

                        box_col = (16, 200, 120) if ob.vdir == "ENTRY" else (245, 158, 11)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)

                        badge = badges_snap.get(ob.tid)
                        if badge:
                            lbl = f"ID:{ob.tid} {ob.vcls} | {badge['full_plate']} [{badge['direction']}]"
                            if badge["dwell"] != "--":
                                lbl += f" Dwell:{badge['dwell']}"
                        else:
                            state_lbl = "LOCKED" if ob.dispatched else f"Top3:{ob.lock_n}/3"
                            lbl = f"ID:{ob.tid} {ob.vcls} [{ob.vdir}] ({state_lbl})"

                        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
                        ly1 = max(0, y1 - th - 8)
                        cv2.rectangle(vis, (x1, ly1), (x1 + tw + 8, ly1 + th + 6), box_col, -1)
                        cv2.putText(
                            vis, lbl, (x1 + 4, ly1 + th + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (10, 15, 25), 1, cv2.LINE_AA
                        )

                    if snap_age <= 0.30:
                        for gx1, gy1, gx2, gy2 in snap.plate_boxes:
                            cv2.rectangle(
                                vis,
                                (int(round(gx1 * disp_scale)), int(round(gy1 * disp_scale))),
                                (int(round(gx2 * disp_scale)), int(round(gy2 * disp_scale))),
                                (255, 220, 0),
                                2,
                            )

                now_disp = time.perf_counter()
                inst_vfps = 1.0 / max(now_disp - prev_disp_ts, 1e-6)
                prev_disp_ts = now_disp
                video_fps_ema = inst_vfps if video_fps_ema == 0.0 else (0.90 * video_fps_ema + 0.10 * inst_vfps)

                status_txt = (
                    "LIVE STREAM ACTIVE"
                    if is_live
                    else f"SMOOTH 1.0x ({video_time_sec:.1f}s / {total_duration_sec:.1f}s)"
                )
                stats_dict = {
                    "video_fps": video_fps_ema,
                    "ai_fps": ai_stats["ai_fps"],
                    "ocr_queue": ocr_queue.qsize(),
                    "source_name": source_display_name,
                    "zone_min": zone_min_norm,
                    "zone_max": zone_max_norm,
                    "status": status_txt,
                }
                if not args.no_web:
                    web_state.publish_frame(vis, current_epoch, stats_dict, jpeg_quality=args.jpeg_quality)

                if args.show_window:
                    cv2.imshow("EdgeAI Sri Lankan ANPR - Phase 4", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user. Flushing remaining plate buffers...")

    finally:
        stop_event.set()
        video_source.stop()
        if args.show_window:
            cv2.destroyAllWindows()

        with ai_slot_cond:
            ai_stop_flag = True
            ai_slot_cond.notify_all()
        ai_thread.join(timeout=10.0)

        ocr_queue.join()
        ocr_queue.put(None)
        ocr_thread.join(timeout=15.0)

        elapsed_total = time.perf_counter() - t_loop_start
        web_state.pipeline_stats["status"] = "COMPLETED"
        web_state.pipeline_stats["ocr_queue"] = 0

        if args.hold_dashboard and not args.no_web:
            print(f"\n[INFO] Holding dashboard open at http://127.0.0.1:{bound_port}/ (Press Ctrl+C to exit)...")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass

        if web_server is not None:
            web_server.shutdown()

    # ==========================================================================
    # END-OF-RUN PHASE 4 VERIFICATION REPORT
    # ==========================================================================
    plated_tracks = sum(1 for st in tracks.values() if st.top3_crops)
    total_logged = len(state_manager.events_history)
    med_conf = statistics.median(state_manager.valid_confs) if state_manager.valid_confs else 0.0
    avg_ocr_ms = statistics.mean(state_manager.ocr_latencies_ms) if state_manager.ocr_latencies_ms else 0.0
    avg_dwell_s = statistics.mean(state_manager.dwell_times_sec) if state_manager.dwell_times_sec else None

    print("\n" + "=" * 88)
    print("PHASE 4 END-TO-END SYSTEM VERIFICATION REPORT — DECOUPLED SMOOTH LIVE ENGINE")
    print("=" * 88)
    print(f"Video / Stream Source    : {source_display_name} ({frame_w}x{frame_h} @ {src_fps:.1f} FPS)")
    print(f"Foreground Focal Zone    : Y={zone_min_norm:.3f}..{zone_max_norm:.3f} (Center={zone_center:.2f}, Half={zone_half:.2f})")
    print(f"Compute & Models         : {device.upper()} ({Path(veh_model_path).name} + {Path(plate_model_path).name}) + FPO CPU + EasyOCR")
    print("-" * 88)
    print("1. END-TO-END PIPELINE THROUGHPUT & LATENCY")
    print(f"  Live Stream Frames     : {streamed_frames} frames ({streamed_frames / max(elapsed_total, 1e-6):.1f} FPS smooth display)")
    print(f"  Async AI Frames        : {ai_stats['processed']} frames ({ai_stats['processed'] / max(elapsed_total, 1e-6):.1f} FPS background AI)")
    print(f"  Total Wall Elapsed     : {elapsed_total:.2f}s (Video Timeline: {last_video_sec:.2f}s | Frame #{last_frame_idx})")
    print(f"  Async OCR Latency      : {avg_ocr_ms:.1f} ms/vehicle (non-blocking worker)")
    print("-" * 88)
    print("2. VEHICLE TRACKING, DMT EXTRACTION & ENTRY-EXIT RE-IDENTIFICATION")
    print(f"  Unique Tracked Vehicles: {len(tracks)} ({plated_tracks} plate-locked in focal zone)")
    print(f"  DMT-Valid Logged Events: {total_logged} (Entries={state_manager.total_entries} | Exits={state_manager.total_exits})")
    print(f"  Suppressed Noise/Dups  : {state_manager.suppressed_invalid_count} non-DMT rejected | {state_manager.suppressed_dup_count} duplicates (<{args.dedup_window:.0f}s)")
    print(f"  Median True CharProb   : {med_conf:.3f}")
    print(f"  Province Stamps Found  : {state_manager.province_count}")
    print(f"  Matched Round-Trips    : {state_manager.matched_round_trips} (Exact={state_manager.exact_matches} | Fuzzy Levenshtein<=1={state_manager.fuzzy_matches})")
    print(f"  Vehicles Still Inside  : {len(state_manager.active_inside)}")
    print(f"  Average Dwell Time     : {format_dwell_time(avg_dwell_s)}")
    print("-" * 88)
    print("3. LOGGED DMT-VALID VEHICLE EVENTS & DWELL-TIME SUMMARY")
    if state_manager.events_history:
        for ev in state_manager.events_history:
            reid_tag = ""
            if ev["fuzzy_matched"]:
                reid_tag = f" [FUZZY RE-ID d={ev['edit_distance']} -> Entry #{ev['matched_entry_id']}]"
            elif ev["matched_entry_id"]:
                reid_tag = f" [EXACT RE-ID -> Entry #{ev['matched_entry_id']}]"
            print(
                f"  #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
                f"{ev['vehicle_class']:<7s} | conf={ev['ocr_conf']:.3f} | "
                f"dwell={ev['dwell_time_fmt']:<9s} | t={ev['video_time_sec']:6.1f}s{reid_tag}"
            )
    else:
        print("  No DMT-valid vehicle events logged.")
    print("-" * 88)
    print("4. PERSISTED ARTIFACTS")
    print(f"  SQLite Database        : {state_manager.db_path}")
    print(f"  CSV Event Log          : {state_manager.csv_path}")
    print(f"  Locked Plate Crops     : {state_manager.crops_dir}")
    print("=" * 88)


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 4 Decoupled Smooth Real-Time Sri Lankan ANPR")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE, help="Path to recorded video or rtsp:// stream URL")
    parser.add_argument("--zone-center", type=float, default=0.73, help="Vertical center ratio of focal monitoring zone (default 0.73)")
    parser.add_argument("--zone-half", type=float, default=0.15, help="Vertical half-height ratio of focal monitoring zone (default 0.15)")
    parser.add_argument("--invert-direction", action="store_true", help="Flip ENTRY/EXIT direction mapping for inverted camera angles")
    parser.add_argument("--vehicle-model", type=str, default=DEFAULT_VEHICLE_MODEL, help="Path to vehicle detector weights")
    parser.add_argument("--plate-model", type=str, default=DEFAULT_PLATE_MODEL, help="Path to fine-tuned license plate weights")
    parser.add_argument("--tracker", type=str, default=DEFAULT_TRACKER_CFG, help="ByteTrack YAML config path")
    parser.add_argument("--vehicle-imgsz", type=int, default=640, help="Inference resolution for vehicle tracking (default 640)")
    parser.add_argument("--plate-imgsz", type=int, default=416, help="Inference resolution for batched plate detection")
    parser.add_argument("--plate-conf", type=float, default=0.18, help="Confidence threshold for plate detection")
    parser.add_argument("--display-width", type=int, default=960, help="Live dashboard stream width in px (default 960)")
    parser.add_argument("--display-fps", type=float, default=30.0, help="Target smooth display FPS cap (default 30)")
    parser.add_argument("--jpeg-quality", type=int, default=76, help="MJPEG stream quality 50..95 (default 76)")
    parser.add_argument("--dedup-window", type=float, default=45.0, help="Duplicate suppression window in seconds (default 45s)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for SQLite DB, CSV, and crops")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port for the live web dashboard")
    parser.add_argument("--no-web", action="store_true", help="Disable the built-in HTTP web dashboard")
    parser.add_argument("--loop", action="store_true", help="Continuously loop recorded video like a live feed")
    parser.add_argument("--hold-dashboard", action="store_true", help="Keep web dashboard alive after finite video finishes")
    parser.add_argument("--show-window", action="store_true", help="Also open an OpenCV desktop preview window")
    parser.add_argument("--fpo-gpu", action="store_true", help="Use CUDA for fast-plate-ocr (default CPU)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution for YOLO & EasyOCR models")
    return parser.parse_args()


if __name__ == "__main__":
    run_realtime_pipeline(parse_args())
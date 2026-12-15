import os

# Pin native library thread pools BEFORE importing numpy/cv2/torch/onnxruntime
# Prevents 20-thread contention between 4K HEVC decode, RTX 3050 feed, and CPU OCR
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import argparse
import csv
import inspect
import json
import math
import queue
import re
import sqlite3
import statistics
import threading
import time
import traceback
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO

cv2.setNumThreads(2)
torch.set_num_threads(4)

try:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
except Exception:
    ort = None  # type: ignore

try:
    from fast_plate_ocr import LicensePlateRecognizer
    HAS_FAST_PLATE_OCR = True
except ImportError:
    LicensePlateRecognizer = None  # type: ignore
    HAS_FAST_PLATE_OCR = False

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    easyocr = None  # type: ignore
    HAS_EASYOCR = False


# ==============================================================================
# CONFIGURATION & SRI LANKAN DMT / ROAD CONSTANTS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_43_IMG_0146.MOV"
DEFAULT_VEHICLE_MODEL = "yolo26n.pt"          # Ultralytics YOLO26 (auto-falls back to yolo11n.pt if older ultralytics)
FALLBACK_VEHICLE_MODEL = "yolo11n.pt"
DEFAULT_PLATE_MODEL = "finetune_steep_angle_final/weights/best.pt"
DEFAULT_OUTPUT_DIR = BASE_DIR / "anpr_pro_output"

# Standard dashed white lane marking real-world length (meters)
# Typical Sri Lanka RDA / international standard: ~3.0m (editable live in Dashboard)
DEFAULT_DASH_LENGTH_M = 3.0
DEFAULT_SPEED_LIMIT_KMH = 60.0

# COCO vehicle classes: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASSES = [2, 3, 5, 7]
VEHICLE_NAMES = {2: "CAR", 3: "BIKE", 5: "BUS", 7: "TRUCK"}

# Default 4-point road trapezoid (normalized 0..1) — editable live in Web Dashboard
DEFAULT_ZONE_POINTS = [
    [0.18, 0.52],
    [0.82, 0.52],
    [0.95, 0.94],
    [0.05, 0.94],
]

FPO_FAST_MODEL = "cct-xs-v1-global-model"
FPO_ACCURATE_MODEL = "cct-s-v1-global-model"

PROVINCE_CODES = {"WP", "CP", "SP", "NP", "EP", "NW", "NC", "UP", "SG"}
PROVINCE_ALLOWLIST = "CEGNPSUW"
PROVINCE_POS1_ALLOWLIST = "CENSUW"
PROVINCE_POS2_ALLOWLIST = "CGPW"
DARK_PLATE_P75_THRESHOLD = 115.0
PROVINCE_MIN_CONF = 0.58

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
class PlateSample:
    crop_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    sharpness: float
    area: int
    det_conf: float
    quality_score: float
    video_time_sec: float


@dataclass
class OCRCandidate:
    plate: str
    is_valid: bool
    format_type: str       # '3L', '2L', 'OLD_NUM', 'INVALID'
    conf: float            # True mean char_probs
    min_char_conf: float   # Lowest individual char_prob
    score: float
    raw_text: str
    polarity: str          # 'NORM' or 'INV'
    edit_cost: int = 0
    embedded_prov: str = ""
    p75_lum: float = 180.0


@dataclass
class VoteRecord:
    plate: str
    conf: float
    min_char_conf: float
    weight: float
    format_type: str
    edit_cost: int
    embedded_prov: str
    polarity: str
    p75_lum: float
    crop_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    quality_score: float


@dataclass
class DashObservation:
    y_norm: float
    length_px: float
    cx: float
    cy: float
    box_disp: np.ndarray   # 4x2 float32 corners in display coords
    seen_time: float


@dataclass
class VehicleTrack:
    track_id: int
    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    first_cy: float
    first_time_sec: float
    last_time_sec: float
    vx: float = 0.0
    vy: float = 0.0
    det_conf: float = 0.0
    direction: str = "ENTRY"
    frames_seen: int = 1
    in_zone_frames: int = 0
    counted_in_zone: bool = False
    ocr_submitted: int = 0
    last_ocr_submit_sec: float = -999.0
    last_plate_box: Optional[Tuple[float, float, float, float, float]] = None
    best_sample: Optional[PlateSample] = None
    # Perspective-corrected speed tracking fields
    pos_history: deque = field(default_factory=lambda: deque(maxlen=36))
    speed_samples: deque = field(default_factory=lambda: deque(maxlen=15))
    valid_speeds: List[float] = field(default_factory=list)
    speed_kmh: float = 0.0
    max_speed_kmh: float = 0.0
    is_overspeed: bool = False


@dataclass
class OCRFrameJob:
    job_type: str          # 'SAMPLE' or 'FINALIZE'
    track_id: int
    vehicle_type: str
    direction: str
    event_epoch: float
    video_time_sec: float
    speed_kmh: float = 0.0
    is_overspeed: bool = False
    sample: Optional[PlateSample] = None


@dataclass
class OverlayVehicle:
    tid: int
    cls_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    vx: float
    vy: float
    direction: str
    in_zone: bool
    speed_kmh: float = 0.0
    is_overspeed: bool = False
    plate_box: Optional[Tuple[float, float, float, float, float]] = None


@dataclass
class OverlaySnapshot:
    video_time_sec: float = 0.0
    wall_time: float = 0.0
    vehicles: List[OverlayVehicle] = field(default_factory=list)


# ==============================================================================
# HELPERS & 4-POINT ROAD ZONE MANAGER
# ==============================================================================
def is_live_stream_source(source_str: str) -> bool:
    s = source_str.strip().lower()
    return s.isdigit() or s.startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://"))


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


def load_vehicle_yolo(model_arg: str) -> Tuple[YOLO, str]:
    resolved = resolve_model_path(model_arg)
    try:
        model = YOLO(resolved)
        return model, Path(resolved).name
    except Exception as exc:
        if model_arg == DEFAULT_VEHICLE_MODEL:
            print(f"[WARN] Could not load {model_arg} ({exc}).")
            print(f"[WARN] Upgrade Ultralytics (`pip install -U ultralytics`) for YOLO26. Falling back to {FALLBACK_VEHICLE_MODEL}...")
            fb = resolve_model_path(FALLBACK_VEHICLE_MODEL)
            return YOLO(fb), Path(fb).name
        raise


def sort_polygon_points(pts: List[List[float]]) -> List[List[float]]:
    if len(pts) != 4:
        return [list(p) for p in DEFAULT_ZONE_POINTS]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return [[round(float(np.clip(x, 0.0, 1.0)), 4), round(float(np.clip(y, 0.0, 1.0)), 4)] for x, y in ordered]


class RoadZoneManager:
    """Per-camera 4-point road polygon with instant live edits from Web UI."""

    def __init__(self, config_path: Path, source_key: str, start_full_frame: bool = False):
        self.config_path = config_path
        self.source_key = source_key
        self.lock = threading.RLock()
        self.mode = "full" if start_full_frame else "polygon"
        self.points: List[List[float]] = [list(p) for p in DEFAULT_ZONE_POINTS]
        self._load()

    def _load(self):
        if not self.config_path.exists():
            return
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            entry = data.get(self.source_key)
            if isinstance(entry, dict):
                pts = entry.get("points")
                if isinstance(pts, list) and len(pts) == 4:
                    self.points = sort_polygon_points(pts)
                if entry.get("mode") in ("polygon", "full"):
                    self.mode = entry["mode"]
        except Exception:
            pass

    def _save(self):
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            data = {}
            if self.config_path.exists():
                try:
                    data = json.loads(self.config_path.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            data[self.source_key] = {
                "mode": self.mode,
                "points": self.points,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            self.config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[WARN] Could not save road zone config: {exc}")

    def get_config(self) -> dict:
        with self.lock:
            return {"mode": self.mode, "points": [list(p) for p in self.points]}

    def update(self, mode: str, points: Optional[List[List[float]]] = None) -> dict:
        with self.lock:
            if mode == "default":
                self.mode = "polygon"
                self.points = [list(p) for p in DEFAULT_ZONE_POINTS]
            elif mode == "full":
                self.mode = "full"
            elif mode == "polygon":
                self.mode = "polygon"
                if points and len(points) == 4:
                    self.points = sort_polygon_points(points)
            self._save()
            return self.get_config()

    def get_pixel_polygon(self, w: int, h: int) -> Tuple[str, np.ndarray, Tuple[int, int, int, int]]:
        with self.lock:
            mode = self.mode
            pts_norm = [list(p) for p in self.points]

        if mode == "full":
            poly = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int32)
            return mode, poly, (0, 0, w, h)

        poly = np.array(
            [[int(round(px * w)), int(round(py * h))] for px, py in pts_norm],
            dtype=np.int32,
        )
        pad_x = int(round(w * 0.05))
        pad_top = int(round(h * 0.14))
        pad_bot = int(round(h * 0.04))
        rx1 = max(0, int(poly[:, 0].min()) - pad_x)
        ry1 = max(0, int(poly[:, 1].min()) - pad_top)
        rx2 = min(w, int(poly[:, 0].max()) + pad_x)
        ry2 = min(h, int(poly[:, 1].max()) + pad_bot)
        if (rx2 - rx1) < 64 or (ry2 - ry1) < 64:
            return "full", np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int32), (0, 0, w, h)
        return mode, poly, (rx1, ry1, rx2, ry2)


# ==============================================================================
# AUTO-CALIBRATED DASHED WHITE LANE PERSPECTIVE SPEED ESTIMATOR
# (Exact LinkedIn Approach: local px-to-meter curve learned from dashed lanes)
# ==============================================================================
class LaneDashSpeedCalibrator:
    """
    Detects dashed white lane markings inside the road zone, masks out vehicles,
    and fits the perspective scaling curve:
        sqrt(dash_length_px(y)) = a * y_norm + b
    so local px_per_meter(y) = dash_length_px(y) / dash_length_m automatically
    adapts to vehicles near and far from the camera without manual calibration.
    """

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        disp_w: int,
        disp_h: int,
        dash_length_m: float = DEFAULT_DASH_LENGTH_M,
        speed_limit_kmh: float = DEFAULT_SPEED_LIMIT_KMH,
        show_lanes: bool = True,
    ):
        self.frame_w = max(1, frame_w)
        self.frame_h = max(1, frame_h)
        self.disp_w = max(1, disp_w)
        self.disp_h = max(1, disp_h)
        self.inv_disp_scale = float(self.frame_w) / float(self.disp_w)
        self.disp_scale = float(self.disp_w) / float(self.frame_w)

        self.dash_length_m = max(0.5, float(dash_length_m))
        self.speed_limit_kmh = max(10.0, float(speed_limit_kmh))
        self.show_lanes = bool(show_lanes)

        self.lock = threading.RLock()
        self.samples: deque = deque(maxlen=260)
        self.last_visible_dashes: List[Tuple[np.ndarray, float, float]] = []
        self.last_update_time: float = -999.0

        # Fitted perspective model: sqrt(dash_px_native) = a * y_norm + b
        # Sensible initial fallback until real dashes lock in
        self.mode: str = "CALIBRATING"     # CALIBRATING | LANE_LOCKED | LANE_PARTIAL | FALLBACK
        self.a: float = math.sqrt(self.frame_h * 0.20) * 1.15
        self.b: float = -self.a * 0.22
        self.inlier_count: int = 0
        self.total_dashes_seen: int = 0
        self.y_span: float = 0.0
        self.horizon_y_norm: float = 0.22

    def reset(self):
        with self.lock:
            self.samples.clear()
            self.last_visible_dashes.clear()
            self.last_update_time = -999.0
            self.mode = "CALIBRATING"
            self.inlier_count = 0
            self.total_dashes_seen = 0
            self.y_span = 0.0

    def update_config(
        self,
        dash_length_m: Optional[float] = None,
        speed_limit_kmh: Optional[float] = None,
        show_lanes: Optional[bool] = None,
        recalibrate: bool = False,
    ) -> dict:
        with self.lock:
            if dash_length_m is not None:
                self.dash_length_m = float(np.clip(dash_length_m, 0.5, 15.0))
            if speed_limit_kmh is not None:
                self.speed_limit_kmh = float(np.clip(speed_limit_kmh, 10.0, 200.0))
            if show_lanes is not None:
                self.show_lanes = bool(show_lanes)
        if recalibrate:
            self.reset()
        return self.get_status()

    def get_status(self) -> dict:
        with self.lock:
            return {
                "mode": self.mode,
                "dash_length_m": round(self.dash_length_m, 2),
                "speed_limit_kmh": round(self.speed_limit_kmh, 1),
                "show_lanes": self.show_lanes,
                "inlier_count": self.inlier_count,
                "samples_count": len(self.samples),
                "y_span": round(self.y_span, 3),
                "ppm_near": round(self.px_per_m(self.frame_h * 0.85), 1),
                "ppm_far": round(self.px_per_m(self.frame_h * 0.55), 1),
            }

    def get_overlay_dashes(self) -> Tuple[bool, str, List[Tuple[np.ndarray, float, float]]]:
        with self.lock:
            return self.show_lanes, self.mode, list(self.last_visible_dashes)

    def px_per_m(self, y_native: float) -> float:
        """Return perspective-corrected pixels-per-meter at image row y_native."""
        with self.lock:
            y_norm = float(np.clip(y_native / float(self.frame_h), 0.05, 1.0))
            root_dash_px = max(math.sqrt(12.0 * self.inv_disp_scale), self.a * y_norm + self.b)
            dash_px_native = root_dash_px * root_dash_px
            return float(dash_px_native / max(self.dash_length_m, 0.5))

    def update_from_frame(
        self,
        frame_disp: np.ndarray,
        poly_disp: np.ndarray,
        vehicle_boxes_native: List[Tuple[float, float, float, float]],
        video_time_sec: float,
    ):
        """
        Extract dashed white lane markings from the current road frame (excluding vehicles)
        and update the RANSAC perspective scale curve.
        """
        with self.lock:
            # Faster sampling during initial calibration, slower maintenance once locked
            min_interval = 0.12 if self.mode != "LANE_LOCKED" else 0.35
            if (video_time_sec - self.last_update_time) < min_interval:
                return
            self.last_update_time = video_time_sec

        h, w = frame_disp.shape[:2]

        # 1. Road polygon mask (slightly eroded to avoid boundary artifacts)
        road_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(road_mask, [poly_disp.astype(np.int32)], 255)
        road_mask = cv2.erode(road_mask, np.ones((7, 7), np.uint8), iterations=1)

        # 2. Mask out all detected vehicles so bright cars/roofs are never counted as lane lines
        pad = 8
        for vx1, vy1, vx2, vy2 in vehicle_boxes_native:
            dx1 = max(0, int(round(vx1 * self.disp_scale)) - pad)
            dy1 = max(0, int(round(vy1 * self.disp_scale)) - pad)
            dx2 = min(w, int(round(vx2 * self.disp_scale)) + pad)
            dy2 = min(h, int(round(vy2 * self.disp_scale)) + pad)
            cv2.rectangle(road_mask, (dx1, dy1), (dx2, dy2), 0, -1)

        # 3. White road paint detection using HLS + Horizontal Top-Hat contrast
        # Top-Hat isolates narrow bright lane paint against dark asphalt even under shadows
        hls = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2HLS)
        _, l_ch, s_ch = cv2.split(hls)

        kw = max(21, int(round(w * 0.045)) | 1)
        kh = max(5, int(round(h * 0.012)) | 1)
        tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        tophat = cv2.morphologyEx(l_ch, cv2.MORPH_TOPHAT, tophat_kernel)

        white_mask = (
            (tophat >= 20)
            & (l_ch >= 115)
            & (s_ch <= 85)
            & (road_mask > 0)
        ).astype(np.uint8) * 255

        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        # 4. Contour geometry filtering to isolate DASHED lane markings (reject solid lines & crosswalks)
        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_dashes: List[DashObservation] = []
        vis_dashes: List[Tuple[np.ndarray, float, float]] = []

        max_dash_len_disp = h * 0.34
        min_dash_len_disp = max(10.0, h * 0.018)
        max_dash_w_disp = w * 0.065

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 18.0 or area > (w * h * 0.035):
                continue

            rect = cv2.minAreaRect(cnt)
            (rcx, rcy), (rw, rh), _ = rect
            major = float(max(rw, rh))
            minor = float(max(1.0, min(rw, rh)))

            if not (min_dash_len_disp <= major <= max_dash_len_disp):
                continue
            if minor < 1.8 or minor > max_dash_w_disp:
                continue

            aspect = major / minor
            if aspect < 2.0 or aspect > 22.0:
                continue

            rect_fill = area / max(major * minor, 1.0)
            if rect_fill < 0.45:
                continue

            # Orientation check: lane dashes point along road travel direction (not horizontal stop-bars)
            box = cv2.boxPoints(rect).astype(np.float32)
            e0 = box[1] - box[0]
            e1 = box[2] - box[1]
            major_vec = e0 if (np.linalg.norm(e0) >= np.linalg.norm(e1)) else e1
            if abs(float(major_vec[0])) > 2.1 * max(abs(float(major_vec[1])), 1e-3):
                continue

            y_norm = float(rcy / float(h))
            len_native = float(major * self.inv_disp_scale)
            obs = DashObservation(
                y_norm=y_norm,
                length_px=len_native,
                cx=float(rcx * self.inv_disp_scale),
                cy=float(rcy * self.inv_disp_scale),
                box_disp=box,
                seen_time=video_time_sec,
            )
            frame_dashes.append(obs)
            vis_dashes.append((box.astype(np.int32), len_native, y_norm))

        with self.lock:
            self.last_visible_dashes = vis_dashes
            for d in frame_dashes:
                self.samples.append(d)
                self.total_dashes_seen += 1
            if len(self.samples) >= 3:
                self._fit_perspective_ransac()

    def _fit_perspective_ransac(self):
        """
        Robust RANSAC fit for sqrt(dash_px) = a * y_norm + b with physical constraints:
          - a > 0 (dashes closer to camera must be larger in pixels)
          - vanishing point y_h = -b/a above the road dashes
        """
        ys = np.array([s.y_norm for s in self.samples], dtype=np.float64)
        roots = np.sqrt(np.array([s.length_px for s in self.samples], dtype=np.float64))
        n = len(ys)
        y_span = float(ys.max() - ys.min())
        self.y_span = y_span

        # If all observed dashes sit in a very narrow vertical band, anchor a mild perspective curve
        if n < 5 or y_span < 0.055:
            med_y = float(np.median(ys))
            med_root = float(np.median(roots))
            y_h = min(0.25, med_y - 0.15)
            slope = med_root / max(med_y - y_h, 0.12)
            self.a = float(slope)
            self.b = float(-slope * y_h)
            self.horizon_y_norm = float(y_h)
            self.inlier_count = n
            self.mode = "LANE_PARTIAL"
            return

        # Downsample evenly across vertical bins if many samples for ultra-fast deterministic RANSAC
        if n > 90:
            idx = np.linspace(0, n - 1, 90, dtype=int)
            ys_fit, roots_fit = ys[idx], roots[idx]
        else:
            ys_fit, roots_fit = ys, roots

        m = len(ys_fit)
        best_inliers = np.zeros(n, dtype=bool)
        best_count = 0
        best_err = 1e9

        # Deterministic strided pair search (fast, reproducible, <1ms)
        step = max(1, m // 18)
        for i in range(0, m, step):
            for j in range(i + 1, m, step):
                dy = ys_fit[j] - ys_fit[i]
                if abs(dy) < 0.045:
                    continue
                a_cand = (roots_fit[j] - roots_fit[i]) / dy
                if a_cand <= 1.0:
                    continue
                b_cand = roots_fit[i] - a_cand * ys_fit[i]
                y_h = -b_cand / a_cand
                if not (-1.8 <= y_h <= 0.72):
                    continue

                pred = a_cand * ys + b_cand
                if np.any(pred <= 1.0):
                    continue
                rel_err = np.abs((pred * pred) - (roots * roots)) / np.maximum(roots * roots, 1.0)
                inliers = rel_err <= 0.24
                cnt = int(np.sum(inliers))
                if cnt > best_count or (cnt == best_count and cnt > 0 and float(np.mean(rel_err[inliers])) < best_err):
                    best_count = cnt
                    best_inliers = inliers
                    best_err = float(np.mean(rel_err[inliers])) if cnt > 0 else 1e9

        if best_count >= 5 and float(ys[best_inliers].max() - ys[best_inliers].min()) >= 0.055:
            in_y = ys[best_inliers]
            in_r = roots[best_inliers]
            a_fit, b_fit = np.polyfit(in_y, in_r, 1)
            y_h = -b_fit / max(a_fit, 1e-6)
            if a_fit > 1.0 and (-2.0 <= y_h <= 0.75):
                # Smooth transition if already locked to avoid sudden speed jumps
                if self.mode == "LANE_LOCKED":
                    self.a = 0.70 * self.a + 0.30 * float(a_fit)
                    self.b = 0.70 * self.b + 0.30 * float(b_fit)
                else:
                    self.a = float(a_fit)
                    self.b = float(b_fit)
                self.horizon_y_norm = float(-self.b / max(self.a, 1e-6))
                self.inlier_count = best_count
                self.mode = "LANE_LOCKED"
                return

        # Fallback to partial anchor if RANSAC couldn't find clean perspective spread yet
        med_y = float(np.median(ys))
        med_root = float(np.median(roots))
        y_h = min(0.25, med_y - 0.15)
        slope = med_root / max(med_y - y_h, 0.12)
        self.a = float(slope)
        self.b = float(-slope * y_h)
        self.inlier_count = best_count
        self.mode = "LANE_PARTIAL"


# ==============================================================================
# DECOUPLED SMOOTH VIDEO / RTSP DECODER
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

        self._file_queue: "queue.Queue[Optional[Tuple[int, float, np.ndarray]]]" = queue.Queue(maxsize=24)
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

    def read_next_live(self, last_seq: int, timeout: float = 1.0):
        with self._live_cond:
            if self._live_seq == last_seq and not self.ended and not self.stop_event.is_set():
                self._live_cond.wait(timeout=timeout)
            if self._live_seq > last_seq and self._live_item is not None:
                return True, self._live_item, self._live_seq
            if self.ended or self.stop_event.is_set():
                return False, None, last_seq
            return True, None, last_seq

    def read_next_file(self, timeout: float = 1.0):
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
# VELOCITY & PERSPECTIVE-SPEED-AWARE VEHICLE TRACKER
# ==============================================================================
def compute_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


class VelocityVehicleTracker:
    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        speed_calibrator: LaneDashSpeedCalibrator,
        max_missing_sec: float = 0.75,
        invert_direction: bool = False,
    ):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.speed_calibrator = speed_calibrator
        self.max_missing_sec = max_missing_sec
        self.invert_direction = invert_direction
        self.next_id = 1
        self.active: Dict[int, VehicleTrack] = {}

    def _direction_for(self, trk: VehicleTrack) -> str:
        dy = trk.cy - trk.first_cy
        if abs(dy) >= 10.0:
            raw = "ENTRY" if dy > 0 else "EXIT"
        else:
            raw = "ENTRY" if trk.vy >= 0 else "EXIT"
        if self.invert_direction:
            return "EXIT" if raw == "ENTRY" else "ENTRY"
        return raw

    def _update_track_speed(self, trk: VehicleTrack, bx: float, by: float, video_time_sec: float):
        """
        Estimate real-world vehicle speed (km/h) using bottom-center road contact point (bx, by)
        and the local perspective px_per_m(y) derived from dashed white lane markings.
        """
        trk.pos_history.append((video_time_sec, bx, by))
        if len(trk.pos_history) < 2:
            return

        # Find an anchor sample ~0.35s-0.65s ago (suppresses single-frame box jitter)
        anchor = None
        best_dt_diff = 999.0
        for pt_t, pt_x, pt_y in trk.pos_history:
            dt = video_time_sec - pt_t
            if 0.25 <= dt <= 0.85:
                diff = abs(dt - 0.45)
                if diff < best_dt_diff:
                    best_dt_diff = diff
                    anchor = (pt_t, pt_x, pt_y)

        if anchor is None:
            return

        at, ax, ay = anchor
        dt = video_time_sec - at
        if dt <= 0.05:
            return

        dp = math.hypot(bx - ax, by - ay)
        # 3-point Simpson integration of local px/m between ay and by
        ppm1 = self.speed_calibrator.px_per_m(ay)
        ppm_mid = self.speed_calibrator.px_per_m(0.5 * (ay + by))
        ppm2 = self.speed_calibrator.px_per_m(by)
        eff_ppm = (ppm1 + 4.0 * ppm_mid + ppm2) / 6.0

        dist_m = dp / max(eff_ppm, 1e-3)
        raw_kmh = (dist_m / dt) * 3.6

        if raw_kmh < 2.5:
            raw_kmh = 0.0

        if 0.0 <= raw_kmh <= 220.0:
            trk.speed_samples.append(raw_kmh)
            recent = list(trk.speed_samples)[-5:]
            med_spd = float(np.median(recent))
            if trk.speed_kmh <= 0.1:
                trk.speed_kmh = med_spd
            else:
                trk.speed_kmh = 0.65 * trk.speed_kmh + 0.35 * med_spd

            if trk.speed_kmh >= 3.0:
                trk.max_speed_kmh = max(trk.max_speed_kmh, trk.speed_kmh)
                trk.valid_speeds.append(trk.speed_kmh)

            limit = self.speed_calibrator.speed_limit_kmh
            trk.is_overspeed = (trk.speed_kmh > limit)

    @staticmethod
    def get_representative_speed(trk: VehicleTrack) -> float:
        if len(trk.valid_speeds) >= 3:
            return float(np.median(trk.valid_speeds))
        return float(trk.speed_kmh)

    def update(
        self,
        detections: List[Tuple[float, float, float, float, float, int]],
        video_time_sec: float,
    ) -> Tuple[List[VehicleTrack], List[VehicleTrack]]:
        candidate_pairs: List[Tuple[float, int, int]] = []
        base_diag = math.hypot(self.frame_w, self.frame_h)

        for tid, trk in self.active.items():
            dt = max(0.0, min(0.75, video_time_sec - trk.last_time_sec))
            pred_cx = trk.cx + trk.vx * dt
            pred_cy = trk.cy + trk.vy * dt
            vw = trk.x2 - trk.x1
            vh = trk.y2 - trk.y1
            pred_box = (pred_cx - 0.5 * vw, pred_cy - 0.5 * vh, pred_cx + 0.5 * vw, pred_cy + 0.5 * vh)
            max_dist = max(max(vw, vh) * 0.95, base_diag * 0.07) * (1.0 + dt * 2.0)

            for di, (dx1, dy1, dx2, dy2, dconf, dcls) in enumerate(detections):
                dcx = 0.5 * (dx1 + dx2)
                dcy = 0.5 * (dy1 + dy2)
                dist = math.hypot(dcx - pred_cx, dcy - pred_cy)
                iou = compute_iou(pred_box, (dx1, dy1, dx2, dy2))
                if iou >= 0.18 or dist <= max_dist:
                    cost = (dist / max(max_dist, 1.0)) - (0.85 * iou)
                    if dcls != trk.cls_id:
                        cost += 0.12
                    candidate_pairs.append((cost, tid, di))

        candidate_pairs.sort(key=lambda x: x[0])
        matched_tids = set()
        matched_dets = set()
        updated: List[VehicleTrack] = []

        for _, tid, di in candidate_pairs:
            if tid in matched_tids or di in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(di)

            dx1, dy1, dx2, dy2, dconf, dcls = detections[di]
            dcx = 0.5 * (dx1 + dx2)
            dcy = 0.5 * (dy1 + dy2)
            trk = self.active[tid]
            dt = video_time_sec - trk.last_time_sec
            if 0.008 <= dt <= 0.75:
                rvx = (dcx - trk.cx) / dt
                rvy = (dcy - trk.cy) / dt
                trk.vx = 0.55 * trk.vx + 0.45 * float(np.clip(rvx, -2600.0, 2600.0))
                trk.vy = 0.55 * trk.vy + 0.45 * float(np.clip(rvy, -2600.0, 2600.0))
            trk.x1, trk.y1, trk.x2, trk.y2 = dx1, dy1, dx2, dy2
            trk.cx, trk.cy = dcx, dcy
            trk.last_time_sec = video_time_sec
            trk.det_conf = dconf
            trk.frames_seen += 1
            trk.direction = self._direction_for(trk)
            self._update_track_speed(trk, dcx, dy2, video_time_sec)
            updated.append(trk)

        for di, (dx1, dy1, dx2, dy2, dconf, dcls) in enumerate(detections):
            if di in matched_dets:
                continue
            dcx = 0.5 * (dx1 + dx2)
            dcy = 0.5 * (dy1 + dy2)
            tid = self.next_id
            self.next_id += 1
            trk = VehicleTrack(
                track_id=tid,
                cls_id=dcls,
                x1=dx1, y1=dy1, x2=dx2, y2=dy2,
                cx=dcx, cy=dcy,
                first_cy=dcy,
                first_time_sec=video_time_sec,
                last_time_sec=video_time_sec,
                det_conf=dconf,
                direction="EXIT" if self.invert_direction else "ENTRY",
            )
            trk.pos_history.append((video_time_sec, dcx, dy2))
            self.active[tid] = trk
            updated.append(trk)

        expired: List[VehicleTrack] = []
        for tid in list(self.active.keys()):
            trk = self.active[tid]
            if (video_time_sec - trk.last_time_sec) >= self.max_missing_sec:
                expired.append(trk)
                del self.active[tid]

        return updated, expired

    def flush_all(self) -> List[VehicleTrack]:
        rem = list(self.active.values())
        self.active.clear()
        return rem


# ==============================================================================
# PLATE ZOOM, ENHANCEMENT & QUALITY SCORING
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


def compute_quality_score(sharpness: float, area: int, det_conf: float) -> float:
    return min(float(sharpness), 5000.0) * (float(max(1, area)) ** 0.70) * float(det_conf)


def measure_p75_interior_luminance(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    y0, y1 = int(h * 0.18), max(int(h * 0.18) + 1, int(h * 0.82))
    x0, x1 = int(w * 0.14), max(int(w * 0.14) + 1, int(w * 0.86))
    core = gray[y0:y1, x0:x1]
    return float(np.percentile(core, 75)) if core.size > 0 else float(np.percentile(gray, 75))


def estimate_and_deskew(gray_or_bgr: np.ndarray, max_angle: float = 12.0) -> np.ndarray:
    gray = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY) if gray_or_bgr.ndim == 3 else gray_or_bgr
    h, w = gray.shape[:2]
    if h < 16 or w < 24:
        return gray_or_bgr
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180.0, threshold=25,
        minLineLength=max(18, int(w * 0.25)), maxLineGap=10,
    )
    if lines is None:
        return gray_or_bgr
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) >= 10:
            ang = np.degrees(np.arctan2(dy, dx))
            if -max_angle <= ang <= max_angle:
                angles.append(ang)
    if not angles:
        return gray_or_bgr
    med = float(np.median(angles))
    if abs(med) < 1.2:
        return gray_or_bgr
    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), med, 1.0)
    bval = (255, 255, 255) if gray_or_bgr.ndim == 3 else 255
    return cv2.warpAffine(gray_or_bgr, rot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE, borderValue=bval)


def unsharp_mask(img: np.ndarray, sigma: float = 1.0, strength: float = 0.50) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)


def apply_small_crop_sharpening(gray: np.ndarray) -> np.ndarray:
    sharp = cv2.filter2D(gray, -1, SHARPEN_KERNEL_3X3)
    return cv2.addWeighted(sharp, 0.55, gray, 0.45, 0)


def enhance_plate_for_zoom(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(4.0, max(240.0 / max(float(w), 1.0), 1.0))
    up = cv2.resize(bgr, (max(48, int(round(w * scale))), max(24, int(round(h * scale)))), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    merged = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    return unsharp_mask(merged, sigma=0.9, strength=0.45)


def preprocess_plate(bgr: np.ndarray, target_h: int = 96) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float, float]:
    h, w = bgr.shape[:2]
    ar = w / max(float(h), 1.0)
    p75_lum = measure_p75_interior_luminance(bgr)
    is_small = h < 38

    effective_h = (160 if is_small else 144) if ar < 1.85 else (128 if is_small else (112 if h < 42 else target_h))
    scale = effective_h / max(float(h), 1.0)
    resized = cv2.resize(bgr, (max(24, int(round(w * scale))), effective_h), interpolation=cv2.INTER_CUBIC)
    deskewed_bgr = estimate_and_deskew(resized)

    lab = cv2.cvtColor(deskewed_bgr, cv2.COLOR_BGR2LAB)
    l_ch, _, _ = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    norm_gray = apply_small_crop_sharpening(l_eq) if is_small else unsharp_mask(l_eq, sigma=1.0, strength=0.55)

    inv_gray: Optional[np.ndarray] = None
    if p75_lum < DARK_PLATE_P75_THRESHOLD:
        inv_eq = clahe.apply(cv2.bitwise_not(cv2.cvtColor(deskewed_bgr, cv2.COLOR_BGR2GRAY)))
        inv_gray = apply_small_crop_sharpening(inv_eq) if is_small else unsharp_mask(inv_eq, sigma=1.0, strength=0.55)

    return deskewed_bgr, norm_gray, inv_gray, ar, p75_lum


# ==============================================================================
# SRI LANKAN DMT GRAMMAR ENGINE
# ==============================================================================
def clean_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def repair_to_letters(s: str) -> Tuple[str, int]:
    out, edits = [], 0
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
    out, edits = [], 0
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

        has_alpha = any("A" <= ch <= "Z" for ch in raw_pref)
        all_digits = all("0" <= ch <= "9" for ch in raw_pref)

        if has_alpha:
            pref_letters, pref_edits = repair_to_letters(raw_pref)
            if pref_letters and pref_edits <= 1:
                total_edits = base_pen + pref_edits + tail_edits
                if total_edits > 2:
                    continue
                fmt = "3L" if len(pref_letters) == 3 else "2L"
                tier = 30 if total_edits == 0 else 24
                rank_key = (tier, -total_edits, 2 if fmt == "3L" else 1)
                if rank_key > best_rank_key:
                    best_rank_key = rank_key
                    best_tuple = (f"{pref_letters}-{tail_digits}", True, fmt, total_edits, embedded_prov)
        elif all_digits:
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


def compute_candidate_score(is_valid: bool, fmt: str, conf: float, min_char_conf: float, edit_cost: int) -> float:
    if not is_valid:
        return conf * 0.40
    fmt_bonus = {"3L": 1.24, "2L": 1.22, "OLD_NUM": 0.90}.get(fmt, 0.0)
    return fmt_bonus + (0.75 * conf) + (0.25 * min_char_conf) - (0.12 * edit_cost)


# ==============================================================================
# FAST-PLATE-OCR (2-THREAD PINNED CPU) WITH TRUE char_probs EXTRACTION
# ==============================================================================
def init_fast_plate_ocr(preferred_model: str = FPO_FAST_MODEL) -> object:
    if not HAS_FAST_PLATE_OCR or LicensePlateRecognizer is None:
        raise RuntimeError("fast-plate-ocr is required! Install with: pip install fast-plate-ocr")

    sig = inspect.signature(LicensePlateRecognizer.__init__)
    params = sig.parameters

    sess_opts = None
    if ort is not None and "sess_options" in params:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    models_to_try = [preferred_model]
    for m in (FPO_FAST_MODEL, FPO_ACCURATE_MODEL):
        if m not in models_to_try:
            models_to_try.append(m)

    for model_name in models_to_try:
        try:
            kwargs = {}
            if "providers" in params:
                kwargs["providers"] = ["CPUExecutionProvider"]
            if "device" in params:
                kwargs["device"] = "cpu"
            if sess_opts is not None and "sess_options" in params:
                kwargs["sess_options"] = sess_opts

            first_param = next((p for p in params if p != "self"), None)
            if first_param and first_param not in kwargs:
                kwargs[first_param] = model_name
                recognizer = LicensePlateRecognizer(**kwargs)
            else:
                recognizer = LicensePlateRecognizer(model_name, **kwargs)

            dummy = np.full((64, 160, 3), 200, dtype=np.uint8)
            recognizer.run(dummy, return_confidence=True)
            print(f"[INFO] fast-plate-ocr ready ({model_name} | 2-thread CPUExecutionProvider)")
            return recognizer
        except Exception as exc:
            print(f"[WARN] Could not load {model_name}: {exc}")

    raise RuntimeError("Failed to initialize fast-plate-ocr!")


def run_fpo_inference(recognizer: object, img: np.ndarray) -> Tuple[str, float, float]:
    if recognizer is None or img is None or img.size == 0:
        return "", 0.0, 0.0
    try:
        res = recognizer.run(img, return_confidence=True)

        if hasattr(res, "plate"):
            first_item = res
            raw_probs = getattr(res, "char_probs", getattr(res, "charprobs", None))
        elif isinstance(res, list) and len(res) > 0:
            first_item = res[0]
            raw_probs = getattr(first_item, "char_probs", getattr(first_item, "charprobs", None))
        elif isinstance(res, tuple) and len(res) == 2:
            plates, conf_arr = res
            first_item = plates[0] if isinstance(plates, (list, tuple, np.ndarray)) and len(plates) > 0 else plates
            raw_probs = conf_arr[0] if isinstance(conf_arr, (list, tuple, np.ndarray)) and len(conf_arr) > 0 else conf_arr
        else:
            first_item = res
            raw_probs = None

        if hasattr(first_item, "plate"):
            raw_plate = str(getattr(first_item, "plate") or "")
            if raw_probs is None:
                raw_probs = getattr(first_item, "char_probs", getattr(first_item, "charprobs", None))
        elif isinstance(first_item, dict):
            raw_plate = str(first_item.get("plate", ""))
            raw_probs = first_item.get("char_probs", first_item.get("charprobs", raw_probs))
        else:
            raw_plate = str(first_item or "")

        clean_plate = raw_plate.replace("_", "").strip().upper()
        if not clean_plate:
            return "", 0.0, 0.0

        if raw_probs is not None:
            c_flat = np.asarray(raw_probs, dtype=np.float32).reshape(-1)
            if "_" in raw_plate:
                active = [float(c_flat[i]) for i, ch in enumerate(raw_plate) if ch != "_" and i < c_flat.size]
            else:
                n = min(len(clean_plate), c_flat.size)
                active = [float(x) for x in c_flat[:n]]
            if active:
                return clean_plate, float(np.mean(active)), float(np.min(active))

        return clean_plate, 0.0, 0.0
    except Exception:
        return "", 0.0, 0.0


def run_fpo_on_crop(recognizer: object, bgr: np.ndarray) -> Optional[OCRCandidate]:
    if recognizer is None or bgr is None or bgr.size == 0:
        return None

    deskewed_bgr, norm_gray, inv_gray, ar, p75_lum = preprocess_plate(bgr, target_h=96)
    is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)
    cands: List[OCRCandidate] = []

    def eval_img(img_in: np.ndarray, pol: str):
        raw_txt, avg_c, min_c = run_fpo_inference(recognizer, img_in)
        if not raw_txt or avg_c <= 0.0:
            return
        plate, is_valid, fmt, edits, prov = parse_sri_lankan_dmt(raw_txt)
        score = compute_candidate_score(is_valid, fmt, avg_c, min_c, edits)
        cands.append(OCRCandidate(plate, is_valid, fmt, avg_c, min_c, score, raw_txt, pol, edits, prov, p75_lum))

    if is_dark and inv_gray is not None:
        eval_img(inv_gray, "INV")
        best = max(cands, key=lambda c: c.score) if cands else None
        if best is None or (not best.is_valid) or best.conf < 0.78 or best.edit_cost > 0:
            eval_img(deskewed_bgr, "NORM")
    else:
        eval_img(deskewed_bgr, "NORM")
        best = max(cands, key=lambda c: c.score) if cands else None
        if best is None or (not best.is_valid) or best.conf < 0.78 or best.edit_cost > 0:
            eval_img(norm_gray, "NORM")

    best_now = max(cands, key=lambda c: c.score) if cands else None
    if ar < 1.85 and (best_now is None or not best_now.is_valid or best_now.conf < 0.78 or best_now.edit_cost > 0):
        target_vis = inv_gray if (is_dark and inv_gray is not None) else norm_gray
        pol_use = "INV" if is_dark else "NORM"
        th, _ = target_vis.shape[:2]
        top_band = target_vis[0 : int(round(th * 0.58)), :]
        bot_band = target_vis[int(round(th * 0.42)) : th, :]
        band_h = 64
        top_r = cv2.resize(top_band, (max(16, int(round(top_band.shape[1] * band_h / max(top_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        bot_r = cv2.resize(bot_band, (max(16, int(round(bot_band.shape[1] * band_h / max(bot_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        sep = np.full((band_h, 12), int(np.percentile(target_vis, 85)), dtype=np.uint8)
        eval_img(np.hstack([top_r, sep, bot_r]), pol_use)

    return max(cands, key=lambda c: c.score) if cands else None


# ==============================================================================
# OPTIONAL CPU-ONLY PROVINCE STAMP READER (ONLY RUNS ONCE ON LOCKED PLATES)
# ==============================================================================
def pad_for_ocr(img: np.ndarray, pad: int = 10) -> np.ndarray:
    border_val = int(np.percentile(img, 85)) if img.ndim == 2 else tuple(int(np.percentile(img[:, :, c], 85)) for c in range(3))
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=border_val)


def run_recognize(reader, img: np.ndarray, allowlist: str) -> Tuple[str, float]:
    if reader is None or img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        return "", 0.0
    try:
        res = reader.recognize(pad_for_ocr(img, 10), detail=1, allowlist=allowlist, batch_size=1)
        if res:
            return str(res[0][1]).strip(), float(res[0][2])
    except Exception:
        pass
    return "", 0.0


def extract_province_stamp(reader, bgr: np.ndarray, p75_lum: float, polarity: str = "NORM") -> Tuple[str, float]:
    if reader is None or bgr is None or bgr.size == 0:
        return "", 0.0
    h, w = bgr.shape[:2]
    if h < 14 or w < 28:
        return "", 0.0
    ar = w / max(float(h), 1.0)
    if ar < 1.85:
        roi = bgr[max(0, int(h * 0.02)) : max(8, int(h * 0.54)), max(0, int(w * 0.01)) : max(8, int(w * 0.26))]
    else:
        roi = bgr[max(0, int(h * 0.04)) : max(8, int(h * 0.96)), max(0, int(w * 0.01)) : max(8, int(w * 0.19))]
    rh, rw = roi.shape[:2]
    if rh < 8 or rw < 8:
        return "", 0.0
    scale = max(3.0, 72.0 / max(float(rh), 1.0))
    up = cv2.resize(roi, (max(16, int(round(rw * scale))), max(16, int(round(rh * scale)))), interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(4, 4))
    if p75_lum < DARK_PLATE_P75_THRESHOLD and polarity == "INV":
        roi_g = unsharp_mask(clahe.apply(cv2.bitwise_not(cv2.cvtColor(up, cv2.COLOR_BGR2GRAY))), sigma=0.8, strength=0.55)
    else:
        l_ch, _, _ = cv2.split(cv2.cvtColor(up, cv2.COLOR_BGR2LAB))
        roi_g = unsharp_mask(clahe.apply(l_ch), sigma=0.8, strength=0.55)

    _, bin_inv = cv2.threshold(roi_g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bin_inv[:2, :] = 0; bin_inv[-2:, :] = 0; bin_inv[:, :2] = 0; bin_inv[:, -2:] = 0
    ys, xs = np.where(bin_inv > 0)
    if ys.size < 30:
        return "", 0.0
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    ink_h, ink_w = y1 - y0, x1 - x0
    if ink_h < 14 or ink_w < 8:
        return "", 0.0
    ink_g = roi_g[y0:y1, x0:x1]
    ink_m = bin_inv[y0:y1, x0:x1]
    ink_ar = ink_w / float(ink_h)

    row_proj = np.sum(ink_m > 0, axis=1).astype(np.float32)
    mid_lo, mid_hi = max(1, int(ink_h * 0.30)), max(2, int(ink_h * 0.70))
    top_pk = float(np.max(row_proj[:mid_lo])) if mid_lo > 0 else 0.0
    bot_pk = float(np.max(row_proj[mid_hi:])) if mid_hi < ink_h else 0.0
    val_y = mid_lo + int(np.argmin(row_proj[mid_lo:mid_hi])) if mid_hi > mid_lo else ink_h // 2
    has_valley = top_pk > 0 and bot_pk > 0 and float(row_proj[val_y]) <= 0.35 * min(top_pk, bot_pk)

    if ink_ar < 1.15 or has_valley:
        sy = val_y if has_valley else ink_h // 2
        pad_ov = max(1, int(ink_h * 0.04))
        t1, c1 = run_recognize(reader, ink_g[0 : min(ink_h, sy + pad_ov), :], PROVINCE_POS1_ALLOWLIST)
        t2, c2 = run_recognize(reader, ink_g[max(0, sy - pad_ov) : ink_h, :], PROVINCE_POS2_ALLOWLIST)
        code = re.sub(r"[^A-Z]", "", t1.upper())[:1] + re.sub(r"[^A-Z]", "", t2.upper())[:1]
        conf = 0.5 * (c1 + c2)
        if code in PROVINCE_CODES and conf >= (0.76 if code == "EP" else PROVINCE_MIN_CONF):
            return code, conf
    else:
        txt, conf = run_recognize(reader, ink_g, PROVINCE_ALLOWLIST)
        clean = re.sub(r"[^A-Z]", "", txt.upper())
        if len(clean) == 2 and clean in PROVINCE_CODES and conf >= (0.78 if clean == "EP" else PROVINCE_MIN_CONF):
            return clean, conf
    return "", 0.0


# ==============================================================================
# MULTI-FRAME CHARACTER-LEVEL VOTING ENGINE & SQLITE/CSV STATE MANAGER
# ==============================================================================
class ANPRStateManager:
    def __init__(
        self,
        output_dir: Path,
        min_ocr_conf: float = 0.62,
        min_char_conf: float = 0.32,
        min_votes: int = 3,
        dedup_window_sec: float = 30.0,
    ):
        self.output_dir = output_dir
        self.crops_dir = output_dir / "crops"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.output_dir / "anpr_events.db"
        self.csv_path = self.output_dir / "anpr_log.csv"
        self.min_ocr_conf = min_ocr_conf
        self.min_char_conf = min_char_conf
        self.min_votes = min_votes
        self.dedup_window_sec = dedup_window_sec
        self.lock = threading.RLock()

        self.track_votes: Dict[int, List[VoteRecord]] = defaultdict(list)
        self.track_total_reads: Dict[int, int] = defaultdict(int)
        self.track_event_map: Dict[int, dict] = {}
        self.track_live_label: Dict[int, dict] = {}

        self.recent_plate_ts: Dict[str, Tuple[float, int]] = {}
        self.events_history: List[dict] = []
        self.latest_plate_info: Optional[dict] = None
        self.latest_plate_jpeg: Optional[bytes] = None

        self.vehicles_passed = 0
        self.plates_locked = 0
        self.entry_count = 0
        self.exit_count = 0
        self.overspeed_count = 0
        self.recorded_speeds: List[float] = []
        self.rejected_low_conf = 0
        self.suppressed_dup = 0
        self.ocr_latencies_ms: List[float] = []

        self._init_storage()

    def _init_storage(self):
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS anpr_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                video_time_sec REAL NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_type TEXT NOT NULL,
                direction TEXT NOT NULL,
                province TEXT,
                plate_number TEXT NOT NULL,
                full_plate TEXT NOT NULL,
                format_type TEXT NOT NULL,
                ocr_conf REAL NOT NULL,
                votes INTEGER NOT NULL,
                total_reads INTEGER NOT NULL,
                speed_kmh REAL DEFAULT 0.0,
                overspeed INTEGER DEFAULT 0,
                crop_path TEXT
            )
            """
        )
        # Auto-migrate older DBs created before speed estimation was added
        existing_cols = {row[1] for row in self.conn.execute("PRAGMA table_info(anpr_events)").fetchall()}
        if "speed_kmh" not in existing_cols:
            self.conn.execute("ALTER TABLE anpr_events ADD COLUMN speed_kmh REAL DEFAULT 0.0")
        if "overspeed" not in existing_cols:
            self.conn.execute("ALTER TABLE anpr_events ADD COLUMN overspeed INTEGER DEFAULT 0")
        self.conn.commit()

        self.csv_fields = [
            "event_id", "timestamp", "video_time_sec", "track_id", "vehicle_type",
            "direction", "province", "plate_number", "full_plate", "format_type",
            "ocr_conf", "votes", "total_reads", "speed_kmh", "overspeed", "crop_path",
        ]
        self._sync_csv()

    def _sync_csv(self):
        with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_fields)
            writer.writeheader()
            for ev in self.events_history:
                writer.writerow({k: ev.get(k, "") for k in self.csv_fields})

    def increment_vehicle_passed(self):
        with self.lock:
            self.vehicles_passed += 1

    def record_vehicle_speed_stat(self, speed_kmh: float, is_overspeed: bool):
        with self.lock:
            if speed_kmh >= 3.0:
                self.recorded_speeds.append(speed_kmh)
                if len(self.recorded_speeds) > 200:
                    self.recorded_speeds = self.recorded_speeds[-200:]
            if is_overspeed:
                self.overspeed_count += 1

    def _save_zoomed_crop(self, track_id: int, plate: str, enhanced_bgr: np.ndarray) -> str:
        safe = re.sub(r"[^A-Z0-9\-]", "", plate) if plate else "PLATE"
        fname = f"V{track_id:04d}_{safe}.jpg"
        cv2.imwrite(str(self.crops_dir / fname), enhanced_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        ok, enc = cv2.imencode(".jpg", enhanced_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            self.latest_plate_jpeg = enc.tobytes()
        return fname

    def _compute_consensus(self, tid: int) -> Optional[Tuple[str, float, int, int, VoteRecord]]:
        votes = self.track_votes.get(tid, [])
        if not votes:
            return None

        by_shape: Dict[Tuple[str, int], List[VoteRecord]] = defaultdict(list)
        for v in votes:
            by_shape[(v.format_type, len(v.plate))].append(v)

        dom_shape, dom_recs = max(
            by_shape.items(),
            key=lambda kv: (len(kv[1]), sum(r.weight for r in kv[1])),
        )

        plate_len = dom_shape[1]
        voted_chars = []
        for pos in range(plate_len):
            char_weights: Dict[str, float] = defaultdict(float)
            for r in dom_recs:
                char_weights[r.plate[pos]] += r.weight
            best_ch = max(char_weights.items(), key=lambda x: x[1])[0]
            voted_chars.append(best_ch)
        consensus_plate = "".join(voted_chars)

        cons_clean, cons_valid, _, _, _ = parse_sri_lankan_dmt(consensus_plate)
        if not cons_valid:
            grouped: Dict[str, List[VoteRecord]] = defaultdict(list)
            for v in votes:
                grouped[v.plate].append(v)
            cons_clean, exact_recs = max(grouped.items(), key=lambda kv: (len(kv[1]), sum(r.weight for r in kv[1])))
        else:
            exact_recs = [r for r in dom_recs if r.plate == cons_clean]

        exact_cnt = len(exact_recs)
        near_cnt = sum(
            1 for r in dom_recs
            if sum(1 for a, b in zip(r.plate, cons_clean) if a != b) <= 1
        )
        effective_votes = exact_cnt if exact_cnt >= 2 else (near_cnt if len(dom_recs) >= 3 else exact_cnt)

        ref_recs = exact_recs if exact_recs else dom_recs
        total_reads = max(self.track_total_reads.get(tid, len(votes)), len(votes))
        best_conf = max(r.conf for r in ref_recs)
        avg_conf = sum(r.conf for r in ref_recs) / len(ref_recs)
        final_conf = 0.60 * best_conf + 0.40 * avg_conf
        best_rec = max(ref_recs, key=lambda r: (r.quality_score, r.conf))
        return cons_clean, float(final_conf), int(effective_votes), int(total_reads), best_rec

    def record_vote(
        self,
        tid: int,
        vehicle_type: str,
        direction: str,
        event_epoch: float,
        video_time_sec: float,
        speed_kmh: float,
        is_overspeed: bool,
        cand: Optional[OCRCandidate],
        sample: Optional[PlateSample],
        latency_ms: float,
        province_reader,
        is_finalize: bool = False,
    ) -> Optional[dict]:
        with self.lock:
            if not is_finalize:
                self.ocr_latencies_ms.append(latency_ms)
                self.track_total_reads[tid] += 1

                if (
                    cand is not None
                    and sample is not None
                    and cand.is_valid
                    and cand.conf >= self.min_ocr_conf
                    and cand.min_char_conf >= self.min_char_conf
                ):
                    q_w = 1.0 + min(1.4, math.log1p(sample.quality_score) / 14.0)
                    ed_m = 1.0 if cand.edit_cost == 0 else (0.82 if cand.edit_cost == 1 else 0.65)
                    self.track_votes[tid].append(
                        VoteRecord(
                            plate=cand.plate,
                            conf=cand.conf,
                            min_char_conf=cand.min_char_conf,
                            weight=cand.conf * q_w * ed_m,
                            format_type=cand.format_type,
                            edit_cost=cand.edit_cost,
                            embedded_prov=cand.embedded_prov,
                            polarity=cand.polarity,
                            p75_lum=cand.p75_lum,
                            crop_bgr=sample.crop_bgr,
                            enhanced_bgr=sample.enhanced_bgr,
                            quality_score=sample.quality_score,
                        )
                    )

            consensus = self._compute_consensus(tid)
            if consensus is None:
                if is_finalize and self.track_total_reads.get(tid, 0) > 0:
                    self.rejected_low_conf += 1
                return None

            best_plate, final_conf, vote_cnt, total_reads, best_rec = consensus

            self.track_live_label[tid] = {
                "plate": self.track_event_map[tid]["full_plate"] if tid in self.track_event_map else best_plate,
                "conf": final_conf,
                "votes": vote_cnt,
                "total_reads": total_reads,
                "locked": (tid in self.track_event_map),
            }

            if is_finalize:
                ready_to_lock = (
                    (vote_cnt >= 2 and final_conf >= self.min_ocr_conf)
                    or (vote_cnt == 1 and final_conf >= 0.88 and best_rec.min_char_conf >= 0.65 and best_rec.edit_cost == 0)
                )
            else:
                ready_to_lock = (
                    (vote_cnt >= self.min_votes and final_conf >= self.min_ocr_conf)
                    or (vote_cnt >= 2 and final_conf >= 0.82 and best_rec.edit_cost == 0)
                )

            if not ready_to_lock:
                if is_finalize:
                    self.rejected_low_conf += 1
                return None

            spd_rounded = round(float(speed_kmh), 1)
            ov_flag = 1 if is_overspeed else 0

            # Already locked? Upgrade consensus & speed
            if tid in self.track_event_map:
                ev = self.track_event_map[tid]
                self.recent_plate_ts[clean_alnum(best_plate)] = (event_epoch, tid)
                best_spd = spd_rounded if spd_rounded > 0 else ev.get("speed_kmh", 0.0)
                best_ov = 1 if (ov_flag or ev.get("overspeed", 0)) else 0

                if (
                    ev["plate_number"] != best_plate
                    or vote_cnt > ev["votes"]
                    or final_conf > ev["ocr_conf"] + 0.01
                    or abs(best_spd - ev.get("speed_kmh", 0.0)) >= 1.5
                    or is_finalize
                ):
                    province = ev["province"]
                    if not province and is_finalize:
                        province = self._resolve_province(best_rec, province_reader)
                    full_plate = f"{province} {best_plate}".strip() if province else best_plate
                    crop_fname = self._save_zoomed_crop(tid, best_plate, best_rec.enhanced_bgr)

                    ev["province"] = province
                    ev["plate_number"] = best_plate
                    ev["full_plate"] = full_plate
                    ev["ocr_conf"] = round(final_conf, 3)
                    ev["votes"] = vote_cnt
                    ev["total_reads"] = total_reads
                    ev["speed_kmh"] = best_spd
                    ev["overspeed"] = best_ov
                    ev["crop_path"] = crop_fname

                    self.conn.execute(
                        """
                        UPDATE anpr_events
                        SET province=?, plate_number=?, full_plate=?, ocr_conf=?, votes=?, total_reads=?,
                            speed_kmh=?, overspeed=?, crop_path=?
                        WHERE event_id=?
                        """,
                        (
                            province, best_plate, full_plate, ev["ocr_conf"], vote_cnt, total_reads,
                            best_spd, best_ov, crop_fname, ev["event_id"],
                        ),
                    )
                    self.conn.commit()
                    self.latest_plate_info = dict(ev)
                    self.track_live_label[tid] = {
                        "plate": full_plate,
                        "conf": final_conf,
                        "votes": vote_cnt,
                        "total_reads": total_reads,
                        "locked": True,
                    }
                    if is_finalize:
                        self._sync_csv()
                return None

            clean_key = clean_alnum(best_plate)
            prev_rec = self.recent_plate_ts.get(clean_key)
            if prev_rec is not None and prev_rec[1] != tid and abs(event_epoch - prev_rec[0]) < self.dedup_window_sec:
                self.suppressed_dup += 1
                return None
            self.recent_plate_ts[clean_key] = (event_epoch, tid)

            province = self._resolve_province(best_rec, province_reader)
            full_plate = f"{province} {best_plate}".strip() if province else best_plate
            ts_str = datetime.fromtimestamp(event_epoch).strftime("%Y-%m-%d %H:%M:%S")
            crop_fname = self._save_zoomed_crop(tid, best_plate, best_rec.enhanced_bgr)

            cur = self.conn.execute(
                """
                INSERT INTO anpr_events (
                    timestamp, video_time_sec, track_id, vehicle_type, direction,
                    province, plate_number, full_plate, format_type,
                    ocr_conf, votes, total_reads, speed_kmh, overspeed, crop_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_str, round(video_time_sec, 2), tid, vehicle_type, direction,
                    province, best_plate, full_plate, best_rec.format_type,
                    round(final_conf, 3), vote_cnt, total_reads, spd_rounded, ov_flag, crop_fname,
                ),
            )
            self.conn.commit()
            event_id = int(cur.lastrowid)

            self.plates_locked += 1
            if direction == "ENTRY":
                self.entry_count += 1
            else:
                self.exit_count += 1

            ev = {
                "event_id": event_id,
                "timestamp": ts_str,
                "video_time_sec": round(video_time_sec, 2),
                "track_id": tid,
                "vehicle_type": vehicle_type,
                "direction": direction,
                "province": province,
                "plate_number": best_plate,
                "full_plate": full_plate,
                "format_type": best_rec.format_type,
                "ocr_conf": round(final_conf, 3),
                "votes": vote_cnt,
                "total_reads": total_reads,
                "speed_kmh": spd_rounded,
                "overspeed": ov_flag,
                "crop_path": crop_fname,
            }
            self.track_event_map[tid] = ev
            self.events_history.append(ev)
            self.latest_plate_info = dict(ev)
            self.track_live_label[tid] = {
                "plate": full_plate,
                "conf": final_conf,
                "votes": vote_cnt,
                "total_reads": total_reads,
                "locked": True,
            }
            self._sync_csv()
            return ev

    def _resolve_province(self, rec: VoteRecord, province_reader) -> str:
        if rec.embedded_prov in PROVINCE_CODES and rec.embedded_prov != "EP" and rec.conf >= 0.72:
            return rec.embedded_prov
        if province_reader is not None:
            p_code, p_conf = extract_province_stamp(province_reader, rec.crop_bgr, rec.p75_lum, rec.polarity)
            if p_code and p_conf >= PROVINCE_MIN_CONF:
                return p_code
        return ""

    def get_live_labels(self) -> Dict[int, dict]:
        with self.lock:
            return dict(self.track_live_label)

    def get_dashboard_state(self, pipeline_stats: dict, zone_cfg: dict, speed_calib: dict) -> dict:
        with self.lock:
            avg_spd = round(statistics.mean(self.recorded_speeds), 1) if self.recorded_speeds else 0.0
            return {
                "kpis": {
                    "vehicles_passed": self.vehicles_passed,
                    "plates_locked": self.plates_locked,
                    "entry_count": self.entry_count,
                    "exit_count": self.exit_count,
                    "overspeed_count": self.overspeed_count,
                    "avg_speed_kmh": avg_spd,
                    "rejected_low_conf": self.rejected_low_conf,
                },
                "latest_plate": self.latest_plate_info,
                "recent_events": list(reversed(self.events_history[-40:])),
                "pipeline": pipeline_stats,
                "zone": zone_cfg,
                "speed_calib": speed_calib,
            }


# ==============================================================================
# LINKEDIN-STYLE LIVE ANPR + LANE-CALIBRATED SPEED WEB DASHBOARD
# ==============================================================================
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Live ANPR &amp; Lane-Calibrated Speed Estimation — YOLO26</title>
<style>
  :root {
    --bg: #080c14;
    --panel: #111827;
    --panel-alt: #161f33;
    --border: #1f2937;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --emerald: #10b981;
    --emerald-bg: rgba(16, 185, 129, 0.14);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.14);
    --red: #ef4444;
    --red-bg: rgba(239, 68, 68, 0.16);
    --cyan: #06b6d4;
    --cyan-bg: rgba(6, 182, 212, 0.15);
    --blue: #3b82f6;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    padding: 16px;
  }
  .topbar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 12px 18px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 12px; margin-bottom: 14px;
    flex-wrap: wrap; gap: 10px;
  }
  .title-wrap h1 { font-size: 1.15rem; font-weight: 700; letter-spacing: 0.2px; }
  .title-wrap p { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
  .pills-wrap { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .status-pill {
    display: flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px;
    background: var(--emerald-bg); border: 1px solid rgba(16,185,129,0.35);
    color: var(--emerald); font-size: 0.76rem; font-weight: 600;
  }
  .calib-pill {
    padding: 6px 12px; border-radius: 999px;
    background: rgba(168, 85, 247, 0.15); border: 1px solid rgba(168, 85, 247, 0.45);
    color: #d8b4fe; font-size: 0.76rem; font-weight: 600;
  }
  .calib-pill.locked {
    background: var(--cyan-bg); border-color: rgba(6,182,212,0.45); color: #67e8f9;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }

  .main-grid {
    display: grid;
    grid-template-columns: 1.62fr 1fr;
    gap: 16px;
    align-items: start;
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
    gap: 8px; flex-wrap: wrap;
  }
  .card-title { font-size: 0.9rem; font-weight: 600; color: #e5e7eb; }
  .card-meta { font-size: 0.75rem; color: var(--muted); }

  .zone-toolbar {
    display: flex; gap: 7px; align-items: center; flex-wrap: wrap; margin-bottom: 10px;
  }
  .btn {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    padding: 6px 11px; border-radius: 8px; font-size: 0.74rem; font-weight: 600;
    cursor: pointer; transition: 0.15s ease;
  }
  .btn:hover { background: #273549; border-color: #475569; }
  .btn-primary { background: rgba(6,182,212,0.18); border-color: rgba(6,182,212,0.55); color: #67e8f9; }
  .btn-primary.active { background: var(--cyan); color: #06131c; }
  .ctrl-group {
    display: flex; align-items: center; gap: 5px;
    background: #0f172a; border: 1px solid #1e293b; border-radius: 8px;
    padding: 3px 8px; font-size: 0.73rem; color: var(--muted);
  }
  .ctrl-group input {
    width: 48px; background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    border-radius: 5px; padding: 2px 5px; font-size: 0.75rem; font-weight: 700; text-align: center;
  }
  .zone-hint { font-size: 0.73rem; color: #67e8f9; width: 100%; margin-top: 2px; }

  .video-wrap {
    position: relative;
    width: 100%; border-radius: 10px; overflow: hidden;
    background: #04070f; border: 1px solid var(--border);
  }
  .video-wrap img { width: 100%; height: auto; display: block; user-select: none; }
  #zoneCanvas {
    position: absolute; top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none; cursor: crosshair;
  }
  #zoneCanvas.editing { pointer-events: auto; }

  .right-col { display: flex; flex-direction: column; gap: 14px; }

  .kpi-row {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
  }
  .kpi-mini {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 10px 12px;
  }
  .kpi-label { font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .kpi-val { font-size: 1.45rem; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .c-blue .kpi-val { color: var(--blue); }
  .c-cyan .kpi-val { color: var(--cyan); }
  .c-emerald .kpi-val { color: var(--emerald); }
  .c-amber .kpi-val { color: var(--amber); }
  .c-red .kpi-val { color: var(--red); }
  .c-purple .kpi-val { color: var(--purple); }

  .zoom-panel {
    background: var(--panel-alt); border: 1px solid #263244;
    border-radius: 10px; padding: 14px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .zoom-img-box {
    width: 100%; height: 112px; border-radius: 8px; overflow: hidden;
    background: #060a12; border: 1px solid #2d3b50;
    display: flex; align-items: center; justify-content: center;
  }
  .zoom-img-box img { max-width: 96%; max-height: 96%; object-fit: contain; }

  .plate-readout {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
  }
  .plate-number-big {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 1.75rem; font-weight: 900; letter-spacing: 1.5px; color: #ffffff;
  }
  .prov-chip {
    display: inline-block; padding: 3px 8px; border-radius: 6px;
    background: var(--cyan-bg); color: var(--cyan); border: 1px solid rgba(6,182,212,0.45);
    font-size: 0.85rem; font-weight: 800; margin-right: 8px; vertical-align: middle;
  }
  .badge {
    display: inline-block; padding: 3px 8px; border-radius: 999px;
    font-size: 0.69rem; font-weight: 700; letter-spacing: 0.4px;
  }
  .b-entry { background: var(--emerald-bg); color: var(--emerald); border: 1px solid rgba(16,185,129,0.4); }
  .b-exit { background: var(--amber-bg); color: var(--amber); border: 1px solid rgba(245,158,11,0.4); }
  .b-vote { background: var(--cyan-bg); color: #67e8f9; border: 1px solid rgba(6,182,212,0.4); }
  .b-speed { background: rgba(59,130,246,0.16); color: #93c5fd; border: 1px solid rgba(59,130,246,0.4); }
  .b-over { background: var(--red-bg); color: #fca5a5; border: 1px solid rgba(239,68,68,0.55); }

  .conf-bar-wrap { width: 100%; height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .conf-bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #06b6d4, #10b981); transition: width 0.25s ease; }

  .table-wrap { max-height: 340px; overflow-y: auto; border-radius: 8px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
  th {
    position: sticky; top: 0; background: #161f33; color: var(--muted);
    text-align: left; padding: 8px 8px; font-weight: 600; font-size: 0.68rem;
    text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid var(--border);
  }
  td { padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  tr:hover td { background: rgba(255,255,255,0.025); }
  .mono { font-family: "Consolas", "Courier New", monospace; font-weight: 700; font-size: 0.85rem; }
  .thumb-sm { width: 66px; height: 26px; object-fit: contain; border-radius: 4px; background: #070b14; }

  @media (max-width: 1080px) {
    .main-grid { grid-template-columns: 1fr; }
    .kpi-row { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>
  <div class="topbar">
    <div class="title-wrap">
      <h1>Live ANPR + Dashed-Lane Perspective Speed Estimation</h1>
      <p id="pipelineMeta">Initializing YOLO26 + Dashed White Lane Speed Calibrator...</p>
    </div>
    <div class="pills-wrap">
      <div class="calib-pill" id="calibBadge">LANE CALIB: STARTING</div>
      <div class="status-pill">
        <div class="dot"></div>
        <span id="liveStatus">STARTING</span>
      </div>
    </div>
  </div>

  <div class="main-grid">
    <div class="card">
      <div class="card-header">
        <span class="card-title">Live CCTV Stream &amp; Perspective Lane Calibration</span>
        <span class="card-meta" id="fpsBadge">Video: -- FPS | AI: -- FPS</span>
      </div>

      <div class="zone-toolbar">
        <button class="btn btn-primary" id="btnEditZone" onclick="toggleZoneEdit()">Edit 4-Point Zone</button>
        <button class="btn" onclick="applyZoneMode('default')">Reset Zone</button>
        <button class="btn" onclick="applyZoneMode('full')">Full Frame</button>
        <button class="btn" id="btnToggleLanes" onclick="toggleLaneOverlay()">Hide Lane Marks</button>
        <button class="btn" onclick="recalibrateLanes()">Recalibrate Lanes</button>
        <div class="ctrl-group">
          <span>Dash (m):</span>
          <input id="inpDashLen" type="number" step="0.1" min="0.5" max="15" value="3.0" onchange="pushSpeedConfig()">
        </div>
        <div class="ctrl-group">
          <span>Limit (km/h):</span>
          <input id="inpSpeedLim" type="number" step="5" min="10" max="200" value="60" onchange="pushSpeedConfig()">
        </div>
        <span class="zone-hint" id="zoneHint">Include the dashed white lane line inside the 4-point zone for auto perspective speed calibration.</span>
      </div>

      <div class="video-wrap">
        <img id="videoFeed" src="/video_feed" alt="Live ANPR & Speed Stream">
        <canvas id="zoneCanvas"></canvas>
      </div>
    </div>

    <div class="right-col">
      <div class="kpi-row">
        <div class="kpi-mini c-blue">
          <div class="kpi-label">Vehicles</div>
          <div class="kpi-val" id="kpiPassed">0</div>
        </div>
        <div class="kpi-mini c-cyan">
          <div class="kpi-label">Plates Read</div>
          <div class="kpi-val" id="kpiLocked">0</div>
        </div>
        <div class="kpi-mini c-purple">
          <div class="kpi-label">Avg Speed</div>
          <div class="kpi-val" id="kpiAvgSpd">0 <span style="font-size:0.75rem;">km/h</span></div>
        </div>
        <div class="kpi-mini c-red">
          <div class="kpi-label">Overspeed</div>
          <div class="kpi-val" id="kpiOver">0</div>
        </div>
        <div class="kpi-mini c-emerald">
          <div class="kpi-label">Entry</div>
          <div class="kpi-val" id="kpiEntry">0</div>
        </div>
        <div class="kpi-mini c-amber">
          <div class="kpi-label">Exit</div>
          <div class="kpi-val" id="kpiExit">0</div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">Zoomed Plate &amp; Speed Readout</span>
          <span class="card-meta" id="latestTime">Waiting for vehicle in road zone...</span>
        </div>
        <div class="zoom-panel">
          <div class="zoom-img-box">
            <img id="latestCropImg" src="/latest_plate.jpg" alt="Zoomed Plate" onerror="this.style.opacity=0.2">
          </div>
          <div class="plate-readout">
            <div class="plate-number-big" id="latestPlateText">--</div>
            <div id="latestBadges">
              <span class="badge b-vote">READY</span>
            </div>
          </div>
          <div>
            <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:#9ca3af; margin-bottom:5px;">
              <span id="latestConfLabel">Confidence: --</span>
              <span id="latestVoteLabel">Votes: --</span>
            </div>
            <div class="conf-bar-wrap">
              <div class="conf-bar-fill" id="confBarFill"></div>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <span class="card-title">Recent Recognized Vehicles</span>
          <span class="card-meta">ANPR + Speed &bull; SQLite + CSV</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Zoom</th>
                <th>Plate</th>
                <th>Speed</th>
                <th>Conf</th>
                <th>Dir</th>
                <th>Time</th>
              </tr>
            </thead>
            <tbody id="eventsBody">
              <tr><td colspan="6" style="color:#9ca3af;text-align:center;">Waiting for verified vehicles inside the 4-point zone...</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

<script>
let lastCropKey = '';
let isEditingZone = false;
let draftPoints = [];
let showLanesState = true;
let configSyncedOnce = false;

const videoImg = document.getElementById('videoFeed');
const canvas = document.getElementById('zoneCanvas');
const ctx = canvas.getContext('2d');
const btnEdit = document.getElementById('btnEditZone');
const zoneHint = document.getElementById('zoneHint');

function syncCanvasSize() {
  canvas.width = videoImg.clientWidth || 960;
  canvas.height = videoImg.clientHeight || 540;
}

function redrawDraftZone() {
  syncCanvasSize();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!isEditingZone || draftPoints.length === 0) return;

  ctx.strokeStyle = '#06b6d4';
  ctx.fillStyle = 'rgba(6, 182, 212, 0.22)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  draftPoints.forEach((p, idx) => {
    const x = p[0] * canvas.width;
    const y = p[1] * canvas.height;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  if (draftPoints.length === 4) {
    ctx.closePath();
    ctx.fill();
  }
  ctx.stroke();

  draftPoints.forEach((p, idx) => {
    const x = p[0] * canvas.width;
    const y = p[1] * canvas.height;
    ctx.fillStyle = '#22d3ee';
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#082f49';
    ctx.font = 'bold 11px sans-serif';
    ctx.fillText(String(idx + 1), x - 3, y + 4);
  });
}

function toggleZoneEdit() {
  isEditingZone = !isEditingZone;
  draftPoints = [];
  if (isEditingZone) {
    btnEdit.classList.add('active');
    btnEdit.textContent = 'Cancel Drawing';
    canvas.classList.add('editing');
    zoneHint.textContent = 'Click 4 corners around the road & dashed white lane line (0 / 4)';
    redrawDraftZone();
  } else {
    btnEdit.classList.remove('active');
    btnEdit.textContent = 'Edit 4-Point Zone';
    canvas.classList.remove('editing');
    zoneHint.textContent = 'Zone editing cancelled.';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
}

canvas.addEventListener('click', async (ev) => {
  if (!isEditingZone) return;
  const rect = canvas.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  draftPoints.push([nx, ny]);
  redrawDraftZone();

  if (draftPoints.length < 4) {
    zoneHint.textContent = `Click 4 corners around the road & dashed white lane line (${draftPoints.length} / 4)`;
  } else {
    zoneHint.textContent = 'Saving 4-point zone & recalibrating lane dashes...';
    await fetch('/api/zone', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'polygon', points: draftPoints }),
    });
    isEditingZone = false;
    draftPoints = [];
    btnEdit.classList.remove('active');
    btnEdit.textContent = 'Edit 4-Point Zone';
    canvas.classList.remove('editing');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    zoneHint.textContent = '4-point zone saved! Lane markings recalibrating live.';
  }
});

async function applyZoneMode(mode) {
  isEditingZone = false;
  draftPoints = [];
  btnEdit.classList.remove('active');
  btnEdit.textContent = 'Edit 4-Point Zone';
  canvas.classList.remove('editing');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  await fetch('/api/zone', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode }),
  });
  zoneHint.textContent = mode === 'full' ? 'Full-frame mode active (lane calibration reset)' : 'Default 4-point zone restored';
}

async function pushSpeedConfig() {
  const dashLen = parseFloat(document.getElementById('inpDashLen').value);
  const spdLim = parseFloat(document.getElementById('inpSpeedLim').value);
  await fetch('/api/speed_config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dash_length_m: dashLen, speed_limit_kmh: spdLim }),
  });
  zoneHint.textContent = `Updated Dash=${dashLen}m | Speed Limit=${spdLim} km/h`;
}

async function toggleLaneOverlay() {
  showLanesState = !showLanesState;
  document.getElementById('btnToggleLanes').textContent = showLanesState ? 'Hide Lane Marks' : 'Show Lane Marks';
  await fetch('/api/speed_config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ show_lanes: showLanesState }),
  });
}

async function recalibrateLanes() {
  await fetch('/api/speed_config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ recalibrate: true }),
  });
  zoneHint.textContent = 'Lane dash perspective calibration reset — collecting fresh white markings...';
}

async function refreshState() {
  try {
    const resp = await fetch('/api/state', { cache: 'no-store' });
    if (!resp.ok) return;
    const data = await resp.json();

    document.getElementById('kpiPassed').textContent = data.kpis.vehicles_passed;
    document.getElementById('kpiLocked').textContent = data.kpis.plates_locked;
    document.getElementById('kpiAvgSpd').innerHTML = `${data.kpis.avg_speed_kmh} <span style="font-size:0.75rem;">km/h</span>`;
    document.getElementById('kpiOver').textContent = data.kpis.overspeed_count;
    document.getElementById('kpiEntry').textContent = data.kpis.entry_count;
    document.getElementById('kpiExit').textContent = data.kpis.exit_count;

    if (data.speed_calib) {
      const sc = data.speed_calib;
      const badge = document.getElementById('calibBadge');
      if (sc.mode === 'LANE_LOCKED') {
        badge.className = 'calib-pill locked';
        badge.textContent = `LANE LOCKED (${sc.inlier_count} dashes | ${sc.ppm_far}→${sc.ppm_near} px/m)`;
      } else if (sc.mode === 'LANE_PARTIAL') {
        badge.className = 'calib-pill';
        badge.textContent = `LANE PARTIAL (${sc.samples_count} dashes | ${sc.ppm_near} px/m)`;
      } else {
        badge.className = 'calib-pill';
        badge.textContent = `LANE CALIB: SEARCHING DASHES...`;
      }
      if (!configSyncedOnce) {
        configSyncedOnce = true;
        document.getElementById('inpDashLen').value = sc.dash_length_m;
        document.getElementById('inpSpeedLim').value = sc.speed_limit_kmh;
        showLanesState = sc.show_lanes;
        document.getElementById('btnToggleLanes').textContent = showLanesState ? 'Hide Lane Marks' : 'Show Lane Marks';
      }
    }

    if (data.pipeline) {
      const vfps = (data.pipeline.video_fps || 0).toFixed(1);
      const afps = (data.pipeline.ai_fps || 0).toFixed(1);
      const ocrMs = (data.pipeline.ocr_ms || 0).toFixed(0);
      document.getElementById('fpsBadge').textContent =
        `Video: ${vfps} FPS | AI: ${afps} FPS | OCR: ${ocrMs}ms | ${data.pipeline.device}`;
      document.getElementById('pipelineMeta').textContent =
        `Model: ${data.pipeline.veh_model} | Source: ${data.pipeline.source_name} | Zone: ${data.zone.mode.toUpperCase()}`;
      document.getElementById('liveStatus').textContent = data.pipeline.status;
    }

    if (data.latest_plate) {
      const lp = data.latest_plate;
      const provHtml = lp.province ? `<span class="prov-chip">${lp.province}</span>` : '';
      document.getElementById('latestPlateText').innerHTML = `${provHtml}${lp.plate_number}`;
      document.getElementById('latestTime').textContent = `${lp.vehicle_type} • ${lp.timestamp}`;

      const dirCls = lp.direction === 'ENTRY' ? 'b-entry' : 'b-exit';
      const spdCls = lp.overspeed ? 'b-over' : 'b-speed';
      const spdText = lp.speed_kmh > 0 ? `${lp.speed_kmh.toFixed(0)} km/h` : '-- km/h';
      document.getElementById('latestBadges').innerHTML =
        `<span class="badge ${spdCls}">${spdText}${lp.overspeed ? ' OVER!' : ''}</span> ` +
        `<span class="badge ${dirCls}">${lp.direction}</span> ` +
        `<span class="badge b-vote">${lp.votes}/${lp.total_reads}v</span>`;

      const pct = Math.min(100, Math.round(lp.ocr_conf * 100));
      document.getElementById('latestConfLabel').textContent = `True OCR Confidence: ${(lp.ocr_conf * 100).toFixed(1)}%`;
      document.getElementById('latestVoteLabel').textContent = `Consensus Votes: ${lp.votes} / ${lp.total_reads} frames`;
      document.getElementById('confBarFill').style.width = `${pct}%`;

      const cropKey = `${lp.event_id}_${lp.votes}_${lp.plate_number}_${lp.province}`;
      if (cropKey !== lastCropKey) {
        lastCropKey = cropKey;
        const imgEl = document.getElementById('latestCropImg');
        imgEl.style.opacity = 1.0;
        imgEl.src = `/latest_plate.jpg?t=${Date.now()}`;
      }
    }

    const tbody = document.getElementById('eventsBody');
    if (data.recent_events.length > 0) {
      tbody.innerHTML = data.recent_events.map(ev => {
        const dirCls = ev.direction === 'ENTRY' ? 'b-entry' : 'b-exit';
        const spdCls = ev.overspeed ? 'b-over' : 'b-speed';
        const spdTxt = ev.speed_kmh > 0 ? `${ev.speed_kmh.toFixed(0)} km/h` : '--';
        const timeShort = ev.timestamp.split(' ')[1] || ev.timestamp;
        return `
          <tr>
            <td><img class="thumb-sm" src="/crops/${ev.crop_path}" alt=""></td>
            <td class="mono">${ev.full_plate}</td>
            <td><span class="badge ${spdCls}">${spdTxt}</span></td>
            <td>${(ev.ocr_conf * 100).toFixed(0)}%</td>
            <td><span class="badge ${dirCls}">${ev.direction}</span></td>
            <td style="color:#9ca3af;">${timeShort}</td>
          </tr>
        `;
      }).join('');
    }
  } catch (e) {}
}

setInterval(refreshState, 400);
refreshState();
</script>
</body>
</html>
"""


class SharedWebState:
    def __init__(
        self,
        state_manager: ANPRStateManager,
        zone_manager: RoadZoneManager,
        speed_calibrator: LaneDashSpeedCalibrator,
    ):
        self.state_manager = state_manager
        self.zone_manager = zone_manager
        self.speed_calibrator = speed_calibrator
        self.frame_cond = threading.Condition()
        self.latest_mjpeg_frame: Optional[bytes] = None
        self.frame_seq: int = 0
        self.pipeline_stats: dict = {
            "video_fps": 0.0,
            "ai_fps": 0.0,
            "ocr_ms": 0.0,
            "ocr_queue": 0,
            "source_name": "",
            "veh_model": "",
            "device": "CPU",
            "status": "INITIALIZING",
        }

    def publish_frame(self, disp_bgr: np.ndarray, stats: dict, jpeg_quality: int = 78):
        ok, enc = cv2.imencode(".jpg", disp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            return
        frame_bytes = enc.tobytes()
        with self.frame_cond:
            self.latest_mjpeg_frame = frame_bytes
            self.frame_seq += 1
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

        def do_POST(self):
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"

            if parsed.path == "/api/zone":
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    updated = web_state.zone_manager.update(
                        mode=str(payload.get("mode", "polygon")),
                        points=payload.get("points"),
                    )
                    # Reset lane calibration whenever road zone changes
                    web_state.speed_calibrator.reset()
                    body = json.dumps(updated).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    print(f"[INFO] 4-point zone updated live -> mode={updated['mode']} (lane calibration reset)")
                except Exception as exc:
                    self.send_error(400, str(exc))
            elif parsed.path == "/api/speed_config":
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    updated = web_state.speed_calibrator.update_config(
                        dash_length_m=payload.get("dash_length_m"),
                        speed_limit_kmh=payload.get("speed_limit_kmh"),
                        show_lanes=payload.get("show_lanes"),
                        recalibrate=bool(payload.get("recalibrate", False)),
                    )
                    body = json.dumps(updated).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as exc:
                    self.send_error(400, str(exc))
            else:
                self.send_error(404)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/state":
                payload = web_state.state_manager.get_dashboard_state(
                    web_state.pipeline_stats,
                    web_state.zone_manager.get_config(),
                    web_state.speed_calibrator.get_status(),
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
                    blank = np.full((90, 220, 3), 18, dtype=np.uint8)
                    _, enc = cv2.imencode(".jpg", blank)
                    img_bytes = enc.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)
            elif path.startswith("/crops/"):
                fpath = web_state.state_manager.crops_dir / Path(path).name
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
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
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
            threading.Thread(target=server.serve_forever, daemon=True).start()
            return server, port
        except OSError:
            continue
    raise RuntimeError(f"Could not bind web server on ports {preferred_port}..{preferred_port + 9}")


# ==============================================================================
# MAIN SMART 2-STAGE RTX 3050 ANPR + DASHED-LANE SPEED PIPELINE
# ==============================================================================
def run_pipeline(args):
    cuda_ok = (not args.cpu) and torch.cuda.is_available()
    device = "cuda:0" if cuda_ok else "cpu"
    use_half = cuda_ok
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"

    print("=" * 88)
    print(f"[HARDWARE] YOLO Compute Device : {device.upper()} ({device_name}) | FP16={use_half}")
    print(f"[HARDWARE] OCR Compute Device  : Pinned 2-Thread CPU ({args.ocr_model}) — Zero Thrashing")
    print(f"[SPEED]    Calibration Method  : Auto Dashed White Lane Markings (Dash={args.dash_length}m | Limit={args.speed_limit} km/h)")
    print("=" * 88)

    print(f"[INFO] Loading Stage-1 Vehicle Detector : {args.vehicle_model}")
    veh_model, loaded_veh_name = load_vehicle_yolo(args.vehicle_model)

    plate_model_path = resolve_model_path(args.plate_model)
    print(f"[INFO] Loading Stage-2 Plate Detector   : {plate_model_path}")
    plate_model = YOLO(plate_model_path)

    veh_model.predict(np.zeros((args.veh_imgsz, args.veh_imgsz, 3), dtype=np.uint8), imgsz=args.veh_imgsz, device=device, half=use_half, verbose=False)
    plate_model.predict(np.zeros((args.plate_imgsz, args.plate_imgsz, 3), dtype=np.uint8), imgsz=args.plate_imgsz, device=device, half=use_half, verbose=False)

    fpo_recognizer = init_fast_plate_ocr(preferred_model=args.ocr_model)

    province_reader = None
    if not args.no_province and HAS_EASYOCR and easyocr is not None:
        print("[INFO] Loading CPU-only Province Stamp Reader (runs ONLY once per locked plate)...")
        province_reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    src_str = str(args.source)
    source_key = src_str if is_live_stream_source(src_str) else Path(src_str).name

    video_source = SmoothVideoSource(src_str, max_display_fps=args.display_fps, loop_video=args.loop)
    frame_w, frame_h = video_source.frame_w, video_source.frame_h
    src_fps = video_source.src_fps
    is_live = video_source.is_live
    total_duration_sec = (video_source.total_frames / src_fps) if (not is_live and video_source.total_frames > 0) else 0.0

    disp_w = min(args.display_width, frame_w)
    disp_scale = float(disp_w) / float(max(1, frame_w))
    inv_disp_scale = 1.0 / max(disp_scale, 1e-6)
    disp_h = max(1, int(round(frame_h * disp_scale)))

    state_manager = ANPRStateManager(
        output_dir=args.output_dir,
        min_ocr_conf=args.min_ocr_conf,
        min_char_conf=args.min_char_conf,
        min_votes=args.min_votes,
        dedup_window_sec=args.dedup_window,
    )
    zone_manager = RoadZoneManager(
        config_path=args.output_dir / "road_zones.json",
        source_key=source_key,
        start_full_frame=args.full_frame,
    )
    speed_calibrator = LaneDashSpeedCalibrator(
        frame_w=frame_w,
        frame_h=frame_h,
        disp_w=disp_w,
        disp_h=disp_h,
        dash_length_m=args.dash_length,
        speed_limit_kmh=args.speed_limit,
        show_lanes=(not args.hide_lanes),
    )
    web_state = SharedWebState(state_manager, zone_manager, speed_calibrator)

    web_server = None
    bound_port = args.port
    if not args.no_web:
        web_server, bound_port = start_web_server(web_state, preferred_port=args.port)
        print(f"[INFO] Live Dashboard URL : http://127.0.0.1:{bound_port}/")

    print(
        f"[INFO] Source: {source_key} ({frame_w}x{frame_h} @ {src_fps:.1f} FPS"
        f" -> Stage-1 {disp_w}x{disp_h} ({loaded_veh_name}) | Stage-2 Native {frame_w}x{frame_h} Crops)"
    )

    stop_event = threading.Event()
    ocr_queue: "queue.Queue[Optional[OCRFrameJob]]" = queue.Queue()

    ai_slot_cond = threading.Condition()
    ai_slot_data: Optional[Tuple[int, float, float, np.ndarray, np.ndarray]] = None
    ai_slot_seq = 0
    ai_stop_flag = False

    overlay_lock = threading.Lock()
    latest_overlay = OverlaySnapshot()
    ai_stats = {"processed": 0, "ai_fps": 0.0, "ocr_ms": 0.0, "last_video_sec": 0.0, "last_epoch": time.time()}

    veh_tracker = VelocityVehicleTracker(
        frame_w=frame_w,
        frame_h=frame_h,
        speed_calibrator=speed_calibrator,
        max_missing_sec=0.75,
        invert_direction=args.invert_direction,
    )

    # --------------------------------------------------------------------------
    # THREAD 3: PINNED 2-THREAD CPU OCR & MULTI-FRAME VOTING WORKER
    # --------------------------------------------------------------------------
    def ocr_worker_loop():
        ocr_ms_ema = 0.0
        while True:
            job = ocr_queue.get()
            if job is None:
                ocr_queue.task_done()
                break
            try:
                if job.job_type == "SAMPLE" and job.sample is not None:
                    t0 = time.perf_counter()
                    cand = run_fpo_on_crop(fpo_recognizer, job.sample.crop_bgr)
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    ocr_ms_ema = lat_ms if ocr_ms_ema == 0.0 else (0.85 * ocr_ms_ema + 0.15 * lat_ms)
                    ai_stats["ocr_ms"] = ocr_ms_ema

                    ev = state_manager.record_vote(
                        tid=job.track_id,
                        vehicle_type=job.vehicle_type,
                        direction=job.direction,
                        event_epoch=job.event_epoch,
                        video_time_sec=job.video_time_sec,
                        speed_kmh=job.speed_kmh,
                        is_overspeed=job.is_overspeed,
                        cand=cand,
                        sample=job.sample,
                        latency_ms=lat_ms,
                        province_reader=province_reader,
                        is_finalize=False,
                    )
                    if ev is not None:
                        ov_tag = " [OVERSPEED!]" if ev["overspeed"] else ""
                        print(
                            f"[LOCKED] #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
                            f"{ev['speed_kmh']:5.1f} km/h{ov_tag} | conf={ev['ocr_conf']*100:4.1f}% | "
                            f"votes={ev['votes']}/{ev['total_reads']} | {ev['vehicle_type']}"
                        )
                elif job.job_type == "FINALIZE":
                    ev = state_manager.record_vote(
                        tid=job.track_id,
                        vehicle_type=job.vehicle_type,
                        direction=job.direction,
                        event_epoch=job.event_epoch,
                        video_time_sec=job.video_time_sec,
                        speed_kmh=job.speed_kmh,
                        is_overspeed=job.is_overspeed,
                        cand=None,
                        sample=job.sample,
                        latency_ms=0.0,
                        province_reader=province_reader,
                        is_finalize=True,
                    )
                    if ev is not None:
                        ov_tag = " [OVERSPEED!]" if ev["overspeed"] else ""
                        print(
                            f"[LOCKED] #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
                            f"{ev['speed_kmh']:5.1f} km/h{ov_tag} | conf={ev['ocr_conf']*100:4.1f}% | "
                            f"votes={ev['votes']}/{ev['total_reads']} | {ev['vehicle_type']}"
                        )
            except Exception as exc:
                print(f"[WARN] OCR worker error on Track {job.track_id}: {exc}")
            finally:
                ocr_queue.task_done()

    ocr_thread = threading.Thread(target=ocr_worker_loop, daemon=True)
    ocr_thread.start()

    # --------------------------------------------------------------------------
    # THREAD 2: SMART 2-STAGE RTX 3050 DETECTOR + LANE DASH SPEED CALIBRATOR
    # --------------------------------------------------------------------------
    def enqueue_finalize(trk: VehicleTrack, current_epoch: float, video_sec: float):
        rep_spd = veh_tracker.get_representative_speed(trk)
        over_flag = (rep_spd > speed_calibrator.speed_limit_kmh) or trk.is_overspeed
        if trk.counted_in_zone and rep_spd >= 3.0:
            state_manager.record_vehicle_speed_stat(rep_spd, over_flag)
        if trk.ocr_submitted > 0:
            ocr_queue.put(
                OCRFrameJob(
                    job_type="FINALIZE",
                    track_id=trk.track_id,
                    vehicle_type=VEHICLE_NAMES.get(trk.cls_id, "VEHICLE"),
                    direction=trk.direction,
                    event_epoch=current_epoch,
                    video_time_sec=video_sec,
                    speed_kmh=rep_spd,
                    is_overspeed=over_flag,
                    sample=trk.best_sample,
                )
            )

    def ai_worker_loop():
        nonlocal latest_overlay
        last_seen_seq = 0
        ai_fps_ema = 0.0
        ai_step = 0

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

            frame_idx, video_time_sec, current_epoch, frame_4k, frame_disp = packet
            t_start = time.perf_counter()
            ai_step += 1

            try:
                mode, poly_4k, _ = zone_manager.get_pixel_polygon(frame_w, frame_h)
                _, poly_disp, (dx1_roi, dy1_roi, dx2_roi, dy2_roi) = zone_manager.get_pixel_polygon(disp_w, disp_h)
                roi_disp = frame_disp[dy1_roi:dy2_roi, dx1_roi:dx2_roi]

                # STAGE 1: Fast 960p vehicle detection (YOLO26 / YOLO11 FP16)
                veh_preds = veh_model.predict(
                    roi_disp,
                    imgsz=args.veh_imgsz,
                    conf=args.veh_conf,
                    iou=0.50,
                    classes=VEHICLE_CLASSES,
                    device=device,
                    half=use_half,
                    verbose=False,
                )

                veh_dets: List[Tuple[float, float, float, float, float, int]] = []
                veh_boxes_only: List[Tuple[float, float, float, float]] = []
                vres0 = veh_preds[0] if veh_preds else None
                if vres0 is not None and vres0.boxes is not None and len(vres0.boxes) > 0:
                    v_xyxy = vres0.boxes.xyxy.cpu().numpy()
                    v_confs = vres0.boxes.conf.cpu().numpy()
                    v_clss = vres0.boxes.cls.cpu().numpy().astype(int)
                    for box, vconf, vcls in zip(v_xyxy, v_confs, v_clss):
                        gx1 = float((dx1_roi + box[0]) * inv_disp_scale)
                        gy1 = float((dy1_roi + box[1]) * inv_disp_scale)
                        gx2 = float((dx1_roi + box[2]) * inv_disp_scale)
                        gy2 = float((dy1_roi + box[3]) * inv_disp_scale)
                        vw = gx2 - gx1
                        vh = gy2 - gy1
                        min_vw = 55.0 if vcls == 3 else 110.0
                        min_vh = 55.0 if vcls == 3 else 95.0
                        if vw < min_vw or vh < min_vh:
                            continue
                        veh_dets.append((gx1, gy1, gx2, gy2, float(vconf), int(vcls)))
                        veh_boxes_only.append((gx1, gy1, gx2, gy2))

                # Update Dashed White Lane Marking Perspective Calibrator (masking out vehicles!)
                speed_calibrator.update_from_frame(frame_disp, poly_disp, veh_boxes_only, video_time_sec)

                # Update vehicle tracks + compute perspective-corrected real-world speeds
                active_tracks, expired_tracks = veh_tracker.update(veh_dets, video_time_sec)
                for exp_trk in expired_tracks:
                    enqueue_finalize(exp_trk, current_epoch, video_time_sec)

                bumper_crops: List[np.ndarray] = []
                bumper_meta: List[Tuple[VehicleTrack, int, int]] = []
                zone_flags: Dict[int, bool] = {}

                for trk in active_tracks:
                    road_pt = (trk.cx, trk.y1 + 0.78 * (trk.y2 - trk.y1))
                    in_zone = True if mode == "full" else (cv2.pointPolygonTest(poly_4k, road_pt, False) >= 0)
                    zone_flags[trk.track_id] = in_zone

                    if in_zone:
                        trk.in_zone_frames += 1
                        if not trk.counted_in_zone and trk.in_zone_frames >= 2:
                            trk.counted_in_zone = True
                            state_manager.increment_vehicle_passed()

                        vw = trk.x2 - trk.x1
                        vh = trk.y2 - trk.y1
                        top_cut = 0.05 if trk.cls_id == 3 else 0.28
                        bx1 = max(0, int(round(trk.x1 - vw * 0.03)))
                        by1 = max(0, int(round(trk.y1 + vh * top_cut)))
                        bx2 = min(frame_w, int(round(trk.x2 + vw * 0.03)))
                        by2 = min(frame_h, int(round(trk.y2 + vh * 0.04)))
                        if (bx2 - bx1) >= 48 and (by2 - by1) >= 32:
                            bumper_crops.append(frame_4k[by1:by2, bx1:bx2])
                            bumper_meta.append((trk, bx1, by1))
                    else:
                        trk.last_plate_box = None

                # STAGE 2: Batched plate detection on native 4K bumper crops
                if bumper_crops:
                    plate_preds = plate_model.predict(
                        bumper_crops,
                        imgsz=args.plate_imgsz,
                        conf=args.plate_conf,
                        iou=0.45,
                        device=device,
                        half=use_half,
                        verbose=False,
                    )

                    for (trk, bx1, by1), pres in zip(bumper_meta, plate_preds):
                        best_pbox = None
                        best_pscore = -1.0

                        if pres is not None and pres.boxes is not None and len(pres.boxes) > 0:
                            p_xyxy = pres.boxes.xyxy.cpu().numpy()
                            p_confs = pres.boxes.conf.cpu().numpy()
                            for pbox, pconf in zip(p_xyxy, p_confs):
                                px1 = float(bx1 + pbox[0])
                                py1 = float(by1 + pbox[1])
                                px2 = float(bx1 + pbox[2])
                                py2 = float(by1 + pbox[3])
                                pw = px2 - px1
                                ph = py2 - py1
                                ar = pw / max(ph, 1.0)

                                if pw < args.min_plate_w or ph < args.min_plate_h:
                                    continue
                                if pw > 340.0 or ph > 165.0 or not (1.15 <= ar <= 5.5):
                                    continue
                                if px1 < 4 or py1 < 4 or px2 > (frame_w - 4) or py2 > (frame_h - 4):
                                    continue

                                sc = float(pconf) * math.sqrt(pw * ph)
                                if sc > best_pscore:
                                    best_pscore = sc
                                    best_pbox = (px1, py1, px2, py2, float(pconf))

                        trk.last_plate_box = best_pbox

                        if best_pbox is not None:
                            px1, py1, px2, py2, pconf = best_pbox
                            pw, ph = px2 - px1, py2 - py1
                            cx1 = max(0, int(round(px1 - pw * 0.05)))
                            cy1 = max(0, int(round(py1 - ph * 0.06)))
                            cx2 = min(frame_w, int(round(px2 + pw * 0.05)))
                            cy2 = min(frame_h, int(round(py2 + ph * 0.06)))
                            crop_4k = frame_4k[cy1:cy2, cx1:cx2]
                            if crop_4k.size == 0:
                                continue

                            if trk.ocr_submitted < args.max_votes and (video_time_sec - trk.last_ocr_submit_sec) >= 0.04:
                                sharp = compute_plate_sharpness(crop_4k)
                                area = (cx2 - cx1) * (cy2 - cy1)
                                q_score = compute_quality_score(sharp, area, pconf)
                                crop_copy = crop_4k.copy()
                                samp = PlateSample(
                                    crop_bgr=crop_copy,
                                    enhanced_bgr=enhance_plate_for_zoom(crop_copy),
                                    sharpness=sharp,
                                    area=area,
                                    det_conf=pconf,
                                    quality_score=q_score,
                                    video_time_sec=video_time_sec,
                                )
                                if trk.best_sample is None or samp.quality_score > trk.best_sample.quality_score:
                                    trk.best_sample = samp

                                if ocr_queue.qsize() < 40:
                                    trk.ocr_submitted += 1
                                    trk.last_ocr_submit_sec = video_time_sec
                                    rep_spd = veh_tracker.get_representative_speed(trk)
                                    ocr_queue.put(
                                        OCRFrameJob(
                                            job_type="SAMPLE",
                                            track_id=trk.track_id,
                                            vehicle_type=VEHICLE_NAMES.get(trk.cls_id, "VEHICLE"),
                                            direction=trk.direction,
                                            event_epoch=current_epoch,
                                            video_time_sec=video_time_sec,
                                            speed_kmh=rep_spd,
                                            is_overspeed=(rep_spd > speed_calibrator.speed_limit_kmh),
                                            sample=samp,
                                        )
                                    )

                snap_vehicles = [
                    OverlayVehicle(
                        tid=trk.track_id,
                        cls_name=VEHICLE_NAMES.get(trk.cls_id, "VEH"),
                        x1=trk.x1, y1=trk.y1, x2=trk.x2, y2=trk.y2,
                        vx=trk.vx, vy=trk.vy,
                        direction=trk.direction,
                        in_zone=zone_flags.get(trk.track_id, False),
                        speed_kmh=trk.speed_kmh,
                        is_overspeed=trk.is_overspeed,
                        plate_box=trk.last_plate_box,
                    )
                    for trk in active_tracks
                ]

                with overlay_lock:
                    latest_overlay = OverlaySnapshot(
                        video_time_sec=video_time_sec,
                        wall_time=time.perf_counter(),
                        vehicles=snap_vehicles,
                    )

                inst_fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
                ai_fps_ema = inst_fps if ai_fps_ema == 0.0 else (0.85 * ai_fps_ema + 0.15 * inst_fps)
                ai_stats["processed"] = ai_step
                ai_stats["ai_fps"] = ai_fps_ema
                ai_stats["last_video_sec"] = video_time_sec
                ai_stats["last_epoch"] = current_epoch

            except Exception:
                print("[ERROR] AI worker exception:")
                traceback.print_exc()

        for trk in veh_tracker.flush_all():
            enqueue_finalize(trk, ai_stats["last_epoch"], ai_stats["last_video_sec"])

    ai_thread = threading.Thread(target=ai_worker_loop, daemon=True)
    ai_thread.start()

    # --------------------------------------------------------------------------
    # THREAD 1 (MAIN): SMOOTH LIVE VIDEO STREAMER & OVERLAY RENDERER
    # --------------------------------------------------------------------------
    video_source.start()

    base_wall_epoch = time.time()
    t_playback_start = time.perf_counter()
    t_playback_anchor: Optional[float] = None
    last_live_seq = 0
    streamed_frames = 0
    video_fps_ema = 0.0
    prev_disp_ts = time.perf_counter()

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
                    wait_s = (t_playback_anchor + video_time_sec) - time.perf_counter()
                    if wait_s > 0.001:
                        time.sleep(wait_s)
                    elif wait_s < -0.35:
                        t_playback_anchor = time.perf_counter() - video_time_sec

            streamed_frames += 1

            disp_clean = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR) if disp_scale < 0.999 else frame

            with ai_slot_cond:
                ai_slot_data = (frame_idx, video_time_sec, current_epoch, frame, disp_clean)
                ai_slot_seq += 1
                ai_slot_cond.notify()

            if not args.no_web or args.show_window:
                vis = disp_clean.copy()

                # Draw 4-point road zone
                z_mode, z_poly, _ = zone_manager.get_pixel_polygon(disp_w, disp_h)
                if z_mode == "polygon":
                    overlay_fill = vis.copy()
                    cv2.fillPoly(overlay_fill, [z_poly], (180, 210, 10))
                    cv2.addWeighted(overlay_fill, 0.11, vis, 0.89, 0, dst=vis)
                    cv2.polylines(vis, [z_poly], isClosed=True, color=(238, 211, 34), thickness=2, lineType=cv2.LINE_AA)
                    for pt in z_poly:
                        cv2.circle(vis, (int(pt[0]), int(pt[1])), 5, (238, 211, 34), -1, cv2.LINE_AA)
                    top_pt = z_poly[np.argmin(z_poly[:, 1])]
                    cv2.putText(
                        vis, "4-POINT ANPR + SPEED ZONE",
                        (max(10, int(top_pt[0]) - 85), max(22, int(top_pt[1]) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (238, 230, 80), 2, cv2.LINE_AA,
                    )

                # Draw detected dashed white lane markings (LinkedIn visual reference overlay)
                show_lanes, calib_mode, vis_dashes = speed_calibrator.get_overlay_dashes()
                if show_lanes:
                    for box_pts, len_native, _ in vis_dashes:
                        cv2.polylines(vis, [box_pts], isClosed=True, color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)
                        cx_d = int(np.mean(box_pts[:, 0]))
                        cy_d = int(np.mean(box_pts[:, 1]))
                        ppm_local = len_native / max(speed_calibrator.dash_length_m, 0.5)
                        cv2.putText(
                            vis, f"{ppm_local:.0f}px/m",
                            (cx_d + 6, cy_d),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 160, 255), 1, cv2.LINE_AA,
                        )

                    # Subtle top-left calibration status HUD
                    hud_col = (16, 220, 140) if calib_mode == "LANE_LOCKED" else (50, 200, 255)
                    cv2.rectangle(vis, (10, 10), (295, 36), (12, 16, 26), -1)
                    cv2.rectangle(vis, (10, 10), (295, 36), hud_col, 1)
                    cv2.putText(
                        vis, f"LANE PERSPECTIVE: {calib_mode} ({speed_calibrator.dash_length_m:.1f}m)",
                        (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hud_col, 1, cv2.LINE_AA,
                    )

                with overlay_lock:
                    snap = latest_overlay
                live_labels = state_manager.get_live_labels()

                if snap.wall_time > 0.0 and (time.perf_counter() - snap.wall_time) <= 0.60:
                    dt_extrap = float(np.clip(video_time_sec - snap.video_time_sec, 0.0, 0.16))
                    for ov in snap.vehicles:
                        dx, dy = ov.vx * dt_extrap, ov.vy * dt_extrap
                        vx1 = int(round((ov.x1 + dx) * disp_scale))
                        vy1 = int(round((ov.y1 + dy) * disp_scale))
                        vx2 = int(round((ov.x2 + dx) * disp_scale))
                        vy2 = int(round((ov.y2 + dy) * disp_scale))

                        spd_str = f"{ov.speed_kmh:.0f} km/h" if ov.speed_kmh >= 2.5 else "0 km/h"
                        lbl = live_labels.get(ov.tid)

                        if ov.is_overspeed:
                            vcol = (60, 60, 255)  # Red alert for overspeeding
                            plate_part = lbl["plate"] if lbl else f"ID:{ov.tid} {ov.cls_name}"
                            tag = f"{spd_str} OVER! | {plate_part}"
                        elif lbl and lbl["locked"]:
                            vcol = (16, 215, 130)
                            tag = f"{spd_str} | {lbl['plate']} ({lbl['conf']*100:.0f}%)"
                        elif lbl:
                            vcol = (20, 195, 250)
                            tag = f"{spd_str} | {lbl['plate']} ({lbl['votes']}v)"
                        elif ov.in_zone:
                            vcol = (238, 211, 34)
                            tag = f"{spd_str} | ID:{ov.tid} {ov.cls_name}"
                        else:
                            vcol = (120, 130, 150)
                            tag = f"{spd_str} | ID:{ov.tid}"

                        cv2.rectangle(vis, (vx1, vy1), (vx2, vy2), vcol, 3 if ov.is_overspeed else (2 if ov.in_zone else 1))

                        if ov.plate_box is not None:
                            px1 = int(round((ov.plate_box[0] + dx) * disp_scale))
                            py1 = int(round((ov.plate_box[1] + dy) * disp_scale))
                            px2 = int(round((ov.plate_box[2] + dx) * disp_scale))
                            py2 = int(round((ov.plate_box[3] + dy) * disp_scale))
                            cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 255, 160), 2)

                        if ov.in_zone or lbl or ov.speed_kmh >= 3.0:
                            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                            ly1 = max(0, vy1 - th - 9)
                            cv2.rectangle(vis, (vx1, ly1), (vx1 + tw + 10, ly1 + th + 7), vcol, -1)
                            txt_col = (255, 255, 255) if ov.is_overspeed else (8, 12, 20)
                            cv2.putText(vis, tag, (vx1 + 5, ly1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 1, cv2.LINE_AA)

                now_disp = time.perf_counter()
                inst_vfps = 1.0 / max(now_disp - prev_disp_ts, 1e-6)
                prev_disp_ts = now_disp
                video_fps_ema = inst_vfps if video_fps_ema == 0.0 else (0.90 * video_fps_ema + 0.10 * inst_vfps)

                stats_dict = {
                    "video_fps": video_fps_ema,
                    "ai_fps": ai_stats["ai_fps"],
                    "ocr_ms": ai_stats["ocr_ms"],
                    "ocr_queue": ocr_queue.qsize(),
                    "source_name": source_key,
                    "veh_model": loaded_veh_name,
                    "device": "RTX 3050 CUDA" if cuda_ok else "CPU",
                    "status": "LIVE STREAM" if is_live else f"PLAYING 1.0x ({video_time_sec:.1f}s / {total_duration_sec:.1f}s)",
                }
                if not args.no_web:
                    web_state.publish_frame(vis, stats_dict, jpeg_quality=args.jpeg_quality)

                if args.show_window:
                    cv2.imshow("Live ANPR + Lane-Calibrated Speed", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user. Finalizing votes & speeds...")

    finally:
        elapsed_playback = max(time.perf_counter() - t_playback_start, 1e-6)
        stop_event.set()
        video_source.stop()
        if args.show_window:
            cv2.destroyAllWindows()

        with ai_slot_cond:
            ai_stop_flag = True
            ai_slot_cond.notify_all()
        ai_thread.join(timeout=8.0)

        ocr_queue.join()
        ocr_queue.put(None)
        ocr_thread.join(timeout=15.0)
        state_manager._sync_csv()

        web_state.pipeline_stats["status"] = "COMPLETED"
        web_state.pipeline_stats["ocr_queue"] = 0

        if args.hold_dashboard and not args.no_web:
            print(f"\n[INFO] Dashboard kept open at http://127.0.0.1:{bound_port}/ (Ctrl+C to quit)...")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass

        if web_server is not None:
            web_server.shutdown()

    avg_ocr_ms = statistics.mean(state_manager.ocr_latencies_ms) if state_manager.ocr_latencies_ms else 0.0
    sc = speed_calibrator.get_status()
    print("\n" + "=" * 88)
    print("SMART 2-STAGE ANPR + DASHED-LANE SPEED RUN SUMMARY")
    print("=" * 88)
    print(f"Source / Model      : {source_key} | {loaded_veh_name} on {device.upper()} ({device_name})")
    print(f"Lane Calibration    : {sc['mode']} (Inliers={sc['inlier_count']} | Dash={sc['dash_length_m']}m | {sc['ppm_far']}→{sc['ppm_near']} px/m)")
    print(f"Playback / AI Speed : {streamed_frames / elapsed_playback:.1f} FPS video | {ai_stats['processed'] / elapsed_playback:.1f} FPS AI")
    print(f"Avg OCR Latency     : {avg_ocr_ms:.1f} ms/frame ({args.ocr_model}, 2-thread CPU)")
    print(f"Vehicles / Plates   : {state_manager.vehicles_passed} vehicles | {state_manager.plates_locked} plates | {state_manager.overspeed_count} overspeed")
    print("-" * 88)
    for ev in state_manager.events_history:
        ov_txt = "OVER!" if ev.get("overspeed") else "OK   "
        print(
            f"  #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
            f"{ev.get('speed_kmh', 0.0):5.1f} km/h [{ov_txt}] | conf={ev['ocr_conf']*100:4.1f}% | "
            f"votes={ev['votes']}/{ev['total_reads']} | {ev['vehicle_type']:<5s} | t={ev['video_time_sec']:6.1f}s"
        )
    print("-" * 88)
    print(f"SQLite DB : {state_manager.db_path}")
    print(f"CSV Log   : {state_manager.csv_path}")
    print(f"Crops Dir : {state_manager.crops_dir}")
    print("=" * 88)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time ANPR + Dashed-Lane Perspective Speed Estimation (YOLO26)")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE, help="Video path, webcam index (0), or rtsp:// URL")
    parser.add_argument("--vehicle-model", type=str, default=DEFAULT_VEHICLE_MODEL, help="Stage-1 vehicle YOLO weights (default yolo26n.pt)")
    parser.add_argument("--plate-model", type=str, default=DEFAULT_PLATE_MODEL, help="Stage-2 custom plate YOLO weights")
    parser.add_argument("--ocr-model", type=str, default=FPO_FAST_MODEL, help="fast-plate-ocr model")
    parser.add_argument("--dash-length", type=float, default=DEFAULT_DASH_LENGTH_M, help="Real-world length of dashed white lane marking in meters (default 3.0m)")
    parser.add_argument("--speed-limit", type=float, default=DEFAULT_SPEED_LIMIT_KMH, help="Overspeed threshold in km/h (default 60.0)")
    parser.add_argument("--hide-lanes", action="store_true", help="Hide detected lane dash magenta overlays on video")
    parser.add_argument("--veh-imgsz", type=int, default=640, help="Vehicle detector inference size (default 640)")
    parser.add_argument("--plate-imgsz", type=int, default=320, help="Batched plate detector inference size on 4K bumper crops (default 320)")
    parser.add_argument("--veh-conf", type=float, default=0.35, help="Vehicle detection confidence (default 0.35)")
    parser.add_argument("--plate-conf", type=float, default=0.40, help="Plate detection confidence (default 0.40)")
    parser.add_argument("--min-plate-w", type=int, default=48, help="Minimum native plate width in pixels")
    parser.add_argument("--min-plate-h", type=int, default=16, help="Minimum native plate height in pixels")
    parser.add_argument("--min-ocr-conf", type=float, default=0.62, help="Minimum true average char_probs to vote (default 0.62)")
    parser.add_argument("--min-char-conf", type=float, default=0.32, help="Minimum single-character probability (default 0.32)")
    parser.add_argument("--min-votes", type=int, default=3, help="Minimum agreeing frames for live lock (default 3)")
    parser.add_argument("--max-votes", type=int, default=9, help="Max frames sampled per vehicle for voting (default 9)")
    parser.add_argument("--dedup-window", type=float, default=30.0, help="Duplicate suppression window in seconds")
    parser.add_argument("--invert-direction", action="store_true", help="Flip ENTRY/EXIT direction")
    parser.add_argument("--full-frame", action="store_true", help="Start in full-frame mode")
    parser.add_argument("--no-province", action="store_true", help="Skip CPU province stamp reader")
    parser.add_argument("--display-width", type=int, default=960, help="Live stream & Stage-1 width (default 960)")
    parser.add_argument("--display-fps", type=float, default=30.0, help="Display FPS cap (default 30)")
    parser.add_argument("--jpeg-quality", type=int, default=78, help="MJPEG quality (default 78)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--port", type=int, default=8000, help="Web dashboard port")
    parser.add_argument("--loop", action="store_true", help="Loop video continuously like live CCTV")
    parser.add_argument("--hold-dashboard", action="store_true", help="Keep dashboard alive after video ends")
    parser.add_argument("--no-web", action="store_true", help="Disable web dashboard")
    parser.add_argument("--show-window", action="store_true", help="Also open OpenCV desktop window")
    parser.add_argument("--cpu", action="store_true", help="Force CPU for YOLO")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
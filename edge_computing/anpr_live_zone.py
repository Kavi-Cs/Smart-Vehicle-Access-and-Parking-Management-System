import argparse
import csv
import inspect
import json
import math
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
# CONFIGURATION & SRI LANKAN DMT CONSTANTS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_43_IMG_0146.MOV"
DEFAULT_PLATE_MODEL = "finetune_steep_angle_final/weights/best.pt"
DEFAULT_OUTPUT_DIR = BASE_DIR / "anpr_live_output"

# Default 4-point road trapezoid (normalized 0..1) - works out of the box, editable live in Web UI
DEFAULT_ZONE_POINTS = [
    [0.18, 0.54],
    [0.82, 0.54],
    [0.94, 0.92],
    [0.06, 0.92],
]

# OCR Engine Models & Thresholds
FPO_PRIMARY_MODEL = "cct-s-v1-global-model"
FPO_FALLBACK_MODEL = "cct-xs-v1-global-model"

PROVINCE_CODES = {"WP", "CP", "SP", "NP", "EP", "NW", "NC", "UP", "SG"}
PROVINCE_ALLOWLIST = "CEGNPSUW"
PROVINCE_POS1_ALLOWLIST = "CENSUW"
PROVINCE_POS2_ALLOWLIST = "CGPW"

DARK_PLATE_P75_THRESHOLD = 115.0
PROVINCE_MIN_CONF = 0.55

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
    conf: float
    score: float
    raw_text: str
    engine: str            # 'FPO' or 'EASY'
    polarity: str          # 'NORM' or 'INV'
    mode: str
    edit_cost: int = 0
    embedded_prov: str = ""
    p75_lum: float = 180.0


@dataclass
class VoteRecord:
    plate: str
    conf: float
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
class PlateTrack:
    track_id: int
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
    ocr_submitted: int = 0
    last_ocr_submit_sec: float = -999.0
    top_samples: List[PlateSample] = field(default_factory=list)
    finalized: bool = False


@dataclass
class OCRFrameJob:
    job_type: str          # 'SAMPLE' or 'FINALIZE'
    track_id: int
    direction: str
    event_epoch: float
    video_time_sec: float
    sample: Optional[PlateSample] = None
    fallback_samples: List[PlateSample] = field(default_factory=list)


@dataclass
class OverlayPlateBox:
    tid: int
    x1: float
    y1: float
    x2: float
    y2: float
    vx: float
    vy: float
    direction: str
    det_conf: float


@dataclass
class OverlaySnapshot:
    video_time_sec: float = 0.0
    wall_time: float = 0.0
    boxes: List[OverlayPlateBox] = field(default_factory=list)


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


def sort_polygon_points(pts: List[List[float]]) -> List[List[float]]:
    if len(pts) != 4:
        return [list(p) for p in DEFAULT_ZONE_POINTS]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return [[round(float(np.clip(x, 0.0, 1.0)), 4), round(float(np.clip(y, 0.0, 1.0)), 4)] for x, y in ordered]


class RoadZoneManager:
    """Manages per-source 4-point road polygon with instant live updates from the Web Dashboard."""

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
        # Tight bounding box around the 4-point zone with 2% safety margin so plates on edges aren't cut
        pad_x = int(round(w * 0.02))
        pad_y = int(round(h * 0.02))
        rx1 = max(0, int(poly[:, 0].min()) - pad_x)
        ry1 = max(0, int(poly[:, 1].min()) - pad_y)
        rx2 = min(w, int(poly[:, 0].max()) + pad_x)
        ry2 = min(h, int(poly[:, 1].max()) + pad_y)
        if (rx2 - rx1) < 64 or (ry2 - ry1) < 64:
            return "full", np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int32), (0, 0, w, h)
        return mode, poly, (rx1, ry1, rx2, ry2)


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
# VELOCITY-AWARE DIRECT PLATE TRACKER (ZERO BYTETRACK BUGS, FAST TRAFFIC READY)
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


class VelocityPlateTracker:
    """Tracks license plates directly across frames using velocity-predicted center distance + IoU."""

    def __init__(self, frame_w: int, frame_h: int, max_missing_sec: float = 0.65, invert_direction: bool = False):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.max_missing_sec = max_missing_sec
        self.invert_direction = invert_direction
        self.next_id = 1
        self.active: Dict[int, PlateTrack] = {}
        self.total_tracks_created = 0

    def _direction_for(self, trk: PlateTrack) -> str:
        dy = trk.cy - trk.first_cy
        if abs(dy) >= 6.0:
            raw = "ENTRY" if dy > 0 else "EXIT"
        else:
            raw = "ENTRY" if trk.vy >= 0 else "EXIT"
        if self.invert_direction:
            return "EXIT" if raw == "ENTRY" else "ENTRY"
        return raw

    def update(
        self,
        detections: List[Tuple[float, float, float, float, float]],
        video_time_sec: float,
    ) -> Tuple[List[PlateTrack], List[PlateTrack]]:
        """
        detections: list of (x1, y1, x2, y2, det_conf) in full-frame pixels.
        Returns: (matched_or_new_tracks_this_frame, expired_tracks_to_finalize)
        """
        candidate_pairs: List[Tuple[float, int, int]] = []
        base_diag = math.hypot(self.frame_w, self.frame_h)

        for tid, trk in self.active.items():
            dt = max(0.0, min(0.65, video_time_sec - trk.last_time_sec))
            pred_cx = trk.cx + trk.vx * dt
            pred_cy = trk.cy + trk.vy * dt
            pw = trk.x2 - trk.x1
            ph = trk.y2 - trk.y1
            pred_box = (pred_cx - 0.5 * pw, pred_cy - 0.5 * ph, pred_cx + 0.5 * pw, pred_cy + 0.5 * ph)

            # Adaptive search radius based on plate width and elapsed time
            max_dist = max(pw * 2.8, base_diag * 0.055) * (1.0 + dt * 2.5)

            for di, (dx1, dy1, dx2, dy2, dconf) in enumerate(detections):
                dcx = 0.5 * (dx1 + dx2)
                dcy = 0.5 * (dy1 + dy2)
                dist = math.hypot(dcx - pred_cx, dcy - pred_cy)
                iou = compute_iou(pred_box, (dx1, dy1, dx2, dy2))
                if iou >= 0.12 or dist <= max_dist:
                    # Lower score = better match
                    norm_dist = dist / max(max_dist, 1.0)
                    cost = norm_dist - (0.65 * iou)
                    candidate_pairs.append((cost, tid, di))

        candidate_pairs.sort(key=lambda x: x[0])
        matched_tids = set()
        matched_dets = set()
        updated_tracks: List[PlateTrack] = []

        for _, tid, di in candidate_pairs:
            if tid in matched_tids or di in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(di)

            dx1, dy1, dx2, dy2, dconf = detections[di]
            dcx = 0.5 * (dx1 + dx2)
            dcy = 0.5 * (dy1 + dy2)
            trk = self.active[tid]
            dt = video_time_sec - trk.last_time_sec
            if 0.008 <= dt <= 0.65:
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
            updated_tracks.append(trk)

        # Spawn new tracks for unmatched detections
        for di, (dx1, dy1, dx2, dy2, dconf) in enumerate(detections):
            if di in matched_dets:
                continue
            dcx = 0.5 * (dx1 + dx2)
            dcy = 0.5 * (dy1 + dy2)
            tid = self.next_id
            self.next_id += 1
            self.total_tracks_created += 1
            trk = PlateTrack(
                track_id=tid,
                x1=dx1, y1=dy1, x2=dx2, y2=dy2,
                cx=dcx, cy=dcy,
                first_cy=dcy,
                first_time_sec=video_time_sec,
                last_time_sec=video_time_sec,
                det_conf=dconf,
                direction="EXIT" if self.invert_direction else "ENTRY",
            )
            self.active[tid] = trk
            updated_tracks.append(trk)

        # Expire tracks that left the zone / disappeared
        expired: List[PlateTrack] = []
        for tid in list(self.active.keys()):
            trk = self.active[tid]
            if (video_time_sec - trk.last_time_sec) >= self.max_missing_sec:
                trk.finalized = True
                expired.append(trk)
                del self.active[tid]

        return updated_tracks, expired

    def flush_all(self) -> List[PlateTrack]:
        rem = list(self.active.values())
        for trk in rem:
            trk.finalized = True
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
        edges, rho=1, theta=np.pi / 180.0, threshold=25,
        minLineLength=max(18, int(w * 0.25)), maxLineGap=10,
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
        gray_or_bgr, rot_mat, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE, borderValue=border_val,
    )


def unsharp_mask(img: np.ndarray, sigma: float = 1.0, strength: float = 0.55) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)


def apply_small_crop_sharpening(gray: np.ndarray) -> np.ndarray:
    sharp = cv2.filter2D(gray, -1, SHARPEN_KERNEL_3X3)
    return cv2.addWeighted(sharp, 0.55, gray, 0.45, 0)


def enhance_plate_for_zoom(bgr: np.ndarray) -> np.ndarray:
    """Zooms and enhances the plate cleanly for both dashboard preview and OCR."""
    h, w = bgr.shape[:2]
    target_w = max(240, w)
    scale = min(4.0, target_w / max(float(w), 1.0))
    up = cv2.resize(bgr, (max(48, int(round(w * scale))), max(24, int(round(h * scale)))), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    return unsharp_mask(merged, sigma=0.9, strength=0.45)


def pad_for_ocr(img: np.ndarray, pad: int = 14) -> np.ndarray:
    if img is None or img.size == 0:
        return img
    if img.ndim == 2:
        border_val = int(np.percentile(img, 85))
    else:
        border_val = tuple(int(np.percentile(img[:, :, c], 85)) for c in range(3))
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=border_val)


def preprocess_plate(bgr: np.ndarray, target_h: int = 96) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float, float]:
    h, w = bgr.shape[:2]
    ar = w / max(float(h), 1.0)
    p75_lum = measure_p75_interior_luminance(bgr)
    is_small = h < 38

    if ar < 1.85:
        effective_h = 160 if is_small else 144
    elif is_small:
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
    norm_gray = apply_small_crop_sharpening(l_eq) if is_small else unsharp_mask(l_eq, sigma=1.0, strength=0.55)

    inv_gray: Optional[np.ndarray] = None
    if p75_lum < DARK_PLATE_P75_THRESHOLD:
        raw_gray = cv2.cvtColor(deskewed_bgr, cv2.COLOR_BGR2GRAY)
        inv_eq = clahe.apply(cv2.bitwise_not(raw_gray))
        inv_gray = apply_small_crop_sharpening(inv_eq) if is_small else unsharp_mask(inv_eq, sigma=1.0, strength=0.55)

    return deskewed_bgr, norm_gray, inv_gray, ar, p75_lum


# ==============================================================================
# SRI LANKAN DMT GRAMMAR ENGINE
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


def compute_candidate_score(is_valid: bool, fmt: str, conf: float, edit_cost: int, engine: str, mode: str) -> float:
    if not is_valid:
        return conf * 0.45
    fmt_bonus = {"3L": 1.24, "2L": 1.22, "OLD_NUM": 0.92}.get(fmt, 0.0)
    edit_penalty = 0.11 * edit_cost
    engine_bonus = 0.04 if engine == "FPO" else 0.0
    mode_tiebreak = 0.01 if "REC" not in mode else 0.0
    return fmt_bonus + conf - edit_penalty + engine_bonus + mode_tiebreak


# ==============================================================================
# FAST-PLATE-OCR + EASYOCR FALLBACK & PROVINCE EXTRACTOR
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
            print(f"[INFO] fast-plate-ocr ready ({model_name}, device={device_str})")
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
            active_probs = [float(c_flat[i]) for i, ch in enumerate(raw_plate) if ch != "_" and i < c_flat.size]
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


def run_fpo_on_crop(recognizer: object, bgr: np.ndarray) -> Optional[OCRCandidate]:
    if recognizer is None or bgr is None or bgr.size == 0:
        return None

    deskewed_bgr, norm_gray, inv_gray, ar, p75_lum = preprocess_plate(bgr, target_h=96)
    is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)
    cands: List[OCRCandidate] = []

    def eval_img(img_in: np.ndarray, pol: str, mode: str):
        raw_txt, conf = run_fpo_inference(recognizer, img_in)
        if not raw_txt:
            return
        plate, is_valid, fmt, edits, prov = parse_sri_lankan_dmt(raw_txt)
        score = compute_candidate_score(is_valid, fmt, conf, edits, "FPO", mode)
        cands.append(OCRCandidate(plate, is_valid, fmt, conf, score, raw_txt, "FPO", pol, mode, edits, prov, p75_lum))

    if is_dark and inv_gray is not None:
        eval_img(inv_gray, "INV", "FPO-FULL")
        best = max(cands, key=lambda c: c.score) if cands else None
        if best is None or (not best.is_valid) or best.conf < 0.70:
            eval_img(deskewed_bgr, "NORM", "FPO-FULL")
    else:
        eval_img(deskewed_bgr, "NORM", "FPO-FULL")
        best = max(cands, key=lambda c: c.score) if cands else None
        if best is None or (not best.is_valid) or best.conf < 0.70:
            eval_img(norm_gray, "NORM", "FPO-FULL")

    # 2-line plate stitched pass for square/motorcycle plates
    best_now = max(cands, key=lambda c: c.score) if cands else None
    if ar < 1.85 and (best_now is None or not best_now.is_valid or best_now.conf < 0.74 or best_now.edit_cost > 0):
        target_vis = inv_gray if (is_dark and inv_gray is not None) else norm_gray
        pol_use = "INV" if is_dark else "NORM"
        th, _ = target_vis.shape[:2]
        top_band = target_vis[0 : int(round(th * 0.58)), :]
        bot_band = target_vis[int(round(th * 0.42)) : th, :]
        band_h = 64
        top_r = cv2.resize(top_band, (max(16, int(round(top_band.shape[1] * band_h / max(top_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        bot_r = cv2.resize(bot_band, (max(16, int(round(bot_band.shape[1] * band_h / max(bot_band.shape[0], 1)))), band_h), interpolation=cv2.INTER_CUBIC)
        sep = np.full((band_h, 12), int(np.percentile(target_vis, 85)), dtype=np.uint8)
        eval_img(np.hstack([top_r, sep, bot_r]), pol_use, "FPO-2L")

    return max(cands, key=lambda c: c.score) if cands else None


def run_readtext(reader: easyocr.Reader, img: np.ndarray, allowlist: str = ALNUM_ALLOWLIST + "- ") -> Tuple[str, float]:
    if img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        return "", 0.0
    padded = pad_for_ocr(img, pad=14)
    results = reader.readtext(
        padded, detail=1, paragraph=False, allowlist=allowlist,
        text_threshold=0.35, low_text=0.25, link_threshold=0.30,
        mag_ratio=1.5, canvas_size=1280, slope_ths=0.3, width_ths=0.75,
    )
    if not results:
        return "", 0.0
    items = []
    for bbox, txt, conf in results:
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        items.append((sum(xs) / 4.0, sum(ys) / 4.0, max(ys) - min(ys), txt.strip(), float(conf)))
    med_h = statistics.median([it[2] for it in items]) if items else 20.0
    items.sort(key=lambda it: it[1])
    lines: List[List[tuple]] = []
    for it in items:
        if not lines or abs(it[1] - lines[-1][0][1]) > max(12.0, med_h * 0.45):
            lines.append([it])
        else:
            lines[-1].append(it)
    ordered_texts, confs = [], []
    for line in lines:
        line.sort(key=lambda it: it[0])
        for it in line:
            if it[3]:
                ordered_texts.append(it[3])
                confs.append(it[4])
    if not ordered_texts:
        return "", 0.0
    return " ".join(ordered_texts), float(np.mean(confs))


def run_recognize(reader: easyocr.Reader, img: np.ndarray, allowlist: str = ALNUM_ALLOWLIST) -> Tuple[str, float]:
    if img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        return "", 0.0
    padded = pad_for_ocr(img, pad=10)
    try:
        res = reader.recognize(padded, detail=1, allowlist=allowlist, batch_size=1)
    except Exception:
        return "", 0.0
    if not res:
        return "", 0.0
    return str(res[0][1]).strip(), float(res[0][2])


def run_easy_fallback_on_crop(reader: Optional[easyocr.Reader], bgr: np.ndarray) -> Optional[OCRCandidate]:
    if reader is None or bgr is None or bgr.size == 0:
        return None
    _, norm_gray, inv_gray, ar, p75_lum = preprocess_plate(bgr, target_h=96)
    is_dark = (p75_lum < DARK_PLATE_P75_THRESHOLD) and (inv_gray is not None)
    img_g = inv_gray if (is_dark and inv_gray is not None) else norm_gray
    pol = "INV" if is_dark else "NORM"
    cands: List[OCRCandidate] = []

    if ar < 1.85:
        h, w = img_g.shape[:2]
        top_s = img_g[0 : int(round(h * 0.58)), int(w * 0.18) :]
        bot_s = img_g[int(round(h * 0.42)) : h, :]
        t_txt, t_c = run_recognize(reader, top_s, allowlist=ALPHA_ALLOWLIST)
        b_txt, b_c = run_recognize(reader, bot_s, allowlist=DIGIT_ALLOWLIST)
        pref = re.sub(r"[^A-Z]", "", t_txt.upper())
        digs = re.sub(r"[^0-9]", "", b_txt)
        if len(pref) >= 2 and len(digs) >= 4:
            raw = f"{pref[-3:]} {digs[-4:]}"
            plate, valid, fmt, edits, prov = parse_sri_lankan_dmt(raw)
            conf = 0.5 * (t_c + b_c)
            cands.append(OCRCandidate(plate, valid, fmt, conf, compute_candidate_score(valid, fmt, conf, edits, "EASY", "2-LINE"), raw, "EASY", pol, "2-LINE", edits, prov, p75_lum))

    rt_txt, rt_c = run_readtext(reader, img_g)
    if rt_txt:
        plate, valid, fmt, edits, prov = parse_sri_lankan_dmt(rt_txt)
        cands.append(OCRCandidate(plate, valid, fmt, rt_c, compute_candidate_score(valid, fmt, rt_c, edits, "EASY", "1-LINE"), rt_txt, "EASY", pol, "1-LINE", edits, prov, p75_lum))

    rec_txt, rec_c = run_recognize(reader, img_g)
    if rec_txt:
        plate, valid, fmt, edits, prov = parse_sri_lankan_dmt(rec_txt)
        cands.append(OCRCandidate(plate, valid, fmt, rec_c, compute_candidate_score(valid, fmt, rec_c, edits, "EASY", "1-LINE-REC"), rec_txt, "EASY", pol, "1-LINE-REC", edits, prov, p75_lum))

    return max(cands, key=lambda c: c.score) if cands else None


def extract_province_stamp(
    reader: Optional[easyocr.Reader],
    bgr: np.ndarray,
    p75_lum: float,
    preferred_polarity: str = "NORM",
) -> Tuple[str, float]:
    if reader is None or bgr is None or bgr.size == 0:
        return "", 0.0
    h, w = bgr.shape[:2]
    if h < 12 or w < 24:
        return "", 0.0
    ar = w / max(float(h), 1.0)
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
        roi_gray = unsharp_mask(clahe.apply(cv2.bitwise_not(cv2.cvtColor(up, cv2.COLOR_BGR2GRAY))), sigma=0.8, strength=0.55)
    else:
        l_ch, _, _ = cv2.split(cv2.cvtColor(up, cv2.COLOR_BGR2LAB))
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
    ink_h, ink_w = y1 - y0, x1 - x0
    if ink_h < 14 or ink_w < 8:
        return "", 0.0

    ink_gray = roi_gray[y0:y1, x0:x1]
    ink_mask = bin_inv[y0:y1, x0:x1]
    ink_ar = ink_w / float(ink_h)

    row_proj = np.sum(ink_mask > 0, axis=1).astype(np.float32)
    mid_lo = max(1, int(ink_h * 0.30))
    mid_hi = max(mid_lo + 1, int(ink_h * 0.70))
    top_peak = float(np.max(row_proj[:mid_lo])) if mid_lo > 0 else 0.0
    bot_peak = float(np.max(row_proj[mid_hi:])) if mid_hi < ink_h else 0.0
    valley_y = mid_lo + int(np.argmin(row_proj[mid_lo:mid_hi]))
    has_valley = (top_peak > 0 and bot_peak > 0 and float(row_proj[valley_y]) <= 0.35 * min(top_peak, bot_peak))

    if ink_ar < 1.15 or has_valley:
        split_y = valley_y if has_valley else (ink_h // 2)
        pad_ov = max(1, int(ink_h * 0.04))
        t1, c1 = run_recognize(reader, ink_gray[0 : min(ink_h, split_y + pad_ov), :], allowlist=PROVINCE_POS1_ALLOWLIST)
        t2, c2 = run_recognize(reader, ink_gray[max(0, split_y - pad_ov) : ink_h, :], allowlist=PROVINCE_POS2_ALLOWLIST)
        ch1 = re.sub(r"[^A-Z]", "", t1.upper())[:1]
        ch2 = re.sub(r"[^A-Z]", "", t2.upper())[:1]
        code = ch1 + ch2
        conf = 0.5 * (c1 + c2)
        if code in PROVINCE_CODES and conf >= PROVINCE_MIN_CONF and not (code == "EP" and conf < 0.75):
            return code, conf
    else:
        txt, conf = run_recognize(reader, ink_gray, allowlist=PROVINCE_ALLOWLIST)
        clean = re.sub(r"[^A-Z]", "", txt.upper())
        if len(clean) == 2 and clean in PROVINCE_CODES and conf >= (0.78 if clean == "EP" else PROVINCE_MIN_CONF):
            return clean, conf
    return "", 0.0


# ==============================================================================
# MULTI-FRAME VOTING MANAGER & SQLITE / CSV LOGGING
# ==============================================================================
class ANPRStateManager:
    def __init__(self, output_dir: Path, min_ocr_conf: float = 0.45, dedup_window_sec: float = 30.0):
        self.output_dir = output_dir
        self.crops_dir = output_dir / "crops"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.output_dir / "anpr_events.db"
        self.csv_path = self.output_dir / "anpr_log.csv"
        self.min_ocr_conf = min_ocr_conf
        self.dedup_window_sec = dedup_window_sec
        self.lock = threading.RLock()

        # Per-track live vote pool
        self.track_votes: Dict[int, List[VoteRecord]] = defaultdict(list)
        self.track_total_reads: Dict[int, int] = defaultdict(int)
        self.track_event_map: Dict[int, dict] = {}
        self.track_live_label: Dict[int, dict] = {}

        # Logged history & deduplication
        self.recent_plate_ts: Dict[str, Tuple[float, int]] = {}
        self.events_history: List[dict] = []
        self.latest_plate_info: Optional[dict] = None
        self.latest_plate_jpeg: Optional[bytes] = None

        self.total_vehicles = 0
        self.entry_count = 0
        self.exit_count = 0
        self.suppressed_low_conf = 0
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
                direction TEXT NOT NULL,
                province TEXT,
                plate_number TEXT NOT NULL,
                full_plate TEXT NOT NULL,
                format_type TEXT NOT NULL,
                ocr_conf REAL NOT NULL,
                votes INTEGER NOT NULL,
                total_reads INTEGER NOT NULL,
                crop_path TEXT
            )
            """
        )
        self.conn.commit()
        self.csv_fields = [
            "event_id", "timestamp", "video_time_sec", "track_id", "direction",
            "province", "plate_number", "full_plate", "format_type",
            "ocr_conf", "votes", "total_reads", "crop_path",
        ]
        self._sync_csv()

    def _sync_csv(self):
        with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_fields)
            writer.writeheader()
            for ev in self.events_history:
                writer.writerow({k: ev.get(k, "") for k in self.csv_fields})

    def _save_zoomed_crop(self, track_id: int, plate: str, enhanced_bgr: np.ndarray) -> str:
        safe_plate = re.sub(r"[^A-Z0-9\-]", "", plate) if plate else "PLATE"
        fname = f"P{track_id:04d}_{safe_plate}.jpg"
        fpath = self.crops_dir / fname
        cv2.imwrite(str(fpath), enhanced_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        ok, enc = cv2.imencode(".jpg", enhanced_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            self.latest_plate_jpeg = enc.tobytes()
        return fname

    def _select_voted_winner(self, tid: int) -> Optional[Tuple[str, float, int, int, VoteRecord]]:
        votes = self.track_votes.get(tid, [])
        if not votes:
            return None

        grouped: Dict[str, List[VoteRecord]] = defaultdict(list)
        for v in votes:
            grouped[v.plate].append(v)

        # Rank candidate plates by: (vote_count >= 2 priority, total_weight, avg_conf, -edit_cost)
        def plate_rank(item):
            plate_k, recs = item
            cnt = len(recs)
            tot_w = sum(r.weight for r in recs)
            avg_c = sum(r.conf for r in recs) / cnt
            min_ed = min(r.edit_cost for r in recs)
            return (cnt, tot_w, avg_c, -min_ed)

        best_plate, best_recs = max(grouped.items(), key=plate_rank)
        vote_cnt = len(best_recs)
        total_reads = max(self.track_total_reads.get(tid, vote_cnt), vote_cnt)
        # Weighted confidence favors sharp high-conf frames
        best_conf = float(max(r.conf for r in best_recs))
        avg_conf = float(sum(r.conf for r in best_recs) / vote_cnt)
        final_conf = 0.65 * best_conf + 0.35 * avg_conf
        sharpest_rec = max(best_recs, key=lambda r: (r.quality_score, r.conf))
        return best_plate, final_conf, vote_cnt, total_reads, sharpest_rec

    def record_vote(
        self,
        tid: int,
        direction: str,
        event_epoch: float,
        video_time_sec: float,
        cand: Optional[OCRCandidate],
        sample: PlateSample,
        latency_ms: float,
        easy_reader: Optional[easyocr.Reader],
        is_finalize: bool = False,
    ) -> Optional[dict]:
        with self.lock:
            self.ocr_latencies_ms.append(latency_ms)
            self.track_total_reads[tid] += 1

            if cand is not None and cand.is_valid and cand.conf >= (self.min_ocr_conf - 0.08):
                q_weight = 1.0 + min(1.5, math.log1p(sample.quality_score) / 14.0)
                edit_mult = 1.0 if cand.edit_cost == 0 else (0.85 if cand.edit_cost == 1 else 0.70)
                self.track_votes[tid].append(
                    VoteRecord(
                        plate=cand.plate,
                        conf=cand.conf,
                        weight=cand.conf * q_weight * edit_mult,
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

            winner_pack = self._select_voted_winner(tid)
            if winner_pack is None:
                if is_finalize:
                    self.suppressed_low_conf += 1
                return None

            best_plate, final_conf, vote_cnt, total_reads, best_rec = winner_pack

            # Live preview badge on video bounding box even after 1 good read
            if final_conf >= self.min_ocr_conf:
                self.track_live_label[tid] = {
                    "plate": best_plate,
                    "conf": final_conf,
                    "votes": vote_cnt,
                    "total_reads": total_reads,
                    "locked": (tid in self.track_event_map),
                }

            # Commit Gate:
            # - Live commit immediately when >= 2 frames vote for the same plate with conf >= min_ocr_conf
            # - OR single frame with very high confidence >= 0.72 & 0 edits
            # - OR on zone exit (finalize) if conf >= min_ocr_conf
            ready_to_commit = (
                (vote_cnt >= 2 and final_conf >= self.min_ocr_conf)
                or (final_conf >= 0.72 and best_rec.edit_cost == 0)
                or (is_finalize and final_conf >= self.min_ocr_conf)
            )
            if not ready_to_commit:
                if is_finalize:
                    self.suppressed_low_conf += 1
                return None

            # Already committed this track? Upgrade it smoothly with stronger vote/crop without recounting!
            if tid in self.track_event_map:
                ev = self.track_event_map[tid]
                changed = (
                    ev["plate_number"] != best_plate
                    or vote_cnt > ev["votes"]
                    or final_conf > ev["ocr_conf"] + 0.01
                )
                if changed or is_finalize:
                    province = ev["province"]
                    if not province and (is_finalize or vote_cnt == 2):
                        province = self._resolve_province(best_rec, easy_reader)
                    full_plate = f"{province} {best_plate}".strip() if province else best_plate
                    crop_fname = self._save_zoomed_crop(tid, best_plate, best_rec.enhanced_bgr)

                    ev["province"] = province
                    ev["plate_number"] = best_plate
                    ev["full_plate"] = full_plate
                    ev["ocr_conf"] = round(final_conf, 3)
                    ev["votes"] = vote_cnt
                    ev["total_reads"] = total_reads
                    ev["crop_path"] = crop_fname

                    self.conn.execute(
                        """
                        UPDATE anpr_events
                        SET province=?, plate_number=?, full_plate=?, ocr_conf=?, votes=?, total_reads=?, crop_path=?
                        WHERE event_id=?
                        """,
                        (province, best_plate, full_plate, ev["ocr_conf"], vote_cnt, total_reads, crop_fname, ev["event_id"]),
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

            # Deduplication across tracks within dedup_window_sec
            clean_key = clean_alnum(best_plate)
            prev_rec = self.recent_plate_ts.get(clean_key)
            if prev_rec is not None and prev_rec[1] != tid and (event_epoch - prev_rec[0]) < self.dedup_window_sec:
                self.suppressed_dup += 1
                return None
            self.recent_plate_ts[clean_key] = (event_epoch, tid)

            # Extract Sri Lankan province stamp
            province = self._resolve_province(best_rec, easy_reader)
            full_plate = f"{province} {best_plate}".strip() if province else best_plate
            ts_str = datetime.fromtimestamp(event_epoch).strftime("%Y-%m-%d %H:%M:%S")
            crop_fname = self._save_zoomed_crop(tid, best_plate, best_rec.enhanced_bgr)

            cur = self.conn.execute(
                """
                INSERT INTO anpr_events (
                    timestamp, video_time_sec, track_id, direction, province,
                    plate_number, full_plate, format_type, ocr_conf, votes, total_reads, crop_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_str, round(video_time_sec, 2), tid, direction, province,
                    best_plate, full_plate, best_rec.format_type,
                    round(final_conf, 3), vote_cnt, total_reads, crop_fname,
                ),
            )
            self.conn.commit()
            event_id = int(cur.lastrowid)

            self.total_vehicles += 1
            if direction == "ENTRY":
                self.entry_count += 1
            else:
                self.exit_count += 1

            ev = {
                "event_id": event_id,
                "timestamp": ts_str,
                "video_time_sec": round(video_time_sec, 2),
                "track_id": tid,
                "direction": direction,
                "province": province,
                "plate_number": best_plate,
                "full_plate": full_plate,
                "format_type": best_rec.format_type,
                "ocr_conf": round(final_conf, 3),
                "votes": vote_cnt,
                "total_reads": total_reads,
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

    def _resolve_province(self, rec: VoteRecord, easy_reader: Optional[easyocr.Reader]) -> str:
        if rec.embedded_prov in PROVINCE_CODES and rec.embedded_prov != "EP" and rec.conf >= 0.65:
            return rec.embedded_prov
        p_code, p_conf = extract_province_stamp(easy_reader, rec.crop_bgr, rec.p75_lum, rec.polarity)
        return p_code if (p_code and p_conf >= PROVINCE_MIN_CONF) else ""

    def has_locked_track(self, tid: int) -> bool:
        with self.lock:
            return tid in self.track_event_map

    def get_live_labels(self) -> Dict[int, dict]:
        with self.lock:
            return dict(self.track_live_label)

    def get_dashboard_state(self, pipeline_stats: dict, zone_cfg: dict) -> dict:
        with self.lock:
            return {
                "kpis": {
                    "total_vehicles": self.total_vehicles,
                    "entry_count": self.entry_count,
                    "exit_count": self.exit_count,
                    "suppressed_low_conf": self.suppressed_low_conf,
                },
                "latest_plate": self.latest_plate_info,
                "recent_events": list(reversed(self.events_history[-40:])),
                "pipeline": pipeline_stats,
                "zone": zone_cfg,
            }


# ==============================================================================
# LINKEDIN-STYLE LIVE ANPR WEB DASHBOARD (WITH 1-CLICK 4-POINT ZONE EDITOR)
# ==============================================================================
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Live CCTV ANPR Dashboard — Direct Plate Detection & Multi-Frame Voting</title>
<style>
  :root {
    --bg: #090d16;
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
    --cyan-bg: rgba(6, 182, 212, 0.15);
    --blue: #3b82f6;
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
  .status-pill {
    display: flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px;
    background: var(--emerald-bg); border: 1px solid rgba(16,185,129,0.35);
    color: var(--emerald); font-size: 0.78rem; font-weight: 600;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }

  .main-grid {
    display: grid;
    grid-template-columns: 1.65fr 1fr;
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
    display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 10px;
  }
  .btn {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    padding: 6px 12px; border-radius: 8px; font-size: 0.76rem; font-weight: 600;
    cursor: pointer; transition: 0.15s ease;
  }
  .btn:hover { background: #273549; border-color: #475569; }
  .btn-primary { background: rgba(6,182,212,0.18); border-color: rgba(6,182,212,0.55); color: #67e8f9; }
  .btn-primary.active { background: var(--cyan); color: #06131c; }
  .zone-hint { font-size: 0.76rem; color: #67e8f9; margin-left: auto; }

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
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
  }
  .kpi-mini {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 12px 14px;
  }
  .kpi-label { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); }
  .kpi-val { font-size: 1.75rem; font-weight: 800; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .c-cyan .kpi-val { color: var(--cyan); }
  .c-emerald .kpi-val { color: var(--emerald); }
  .c-amber .kpi-val { color: var(--amber); }

  .zoom-panel {
    background: var(--panel-alt); border: 1px solid #263244;
    border-radius: 10px; padding: 14px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .zoom-img-box {
    width: 100%; height: 120px; border-radius: 8px; overflow: hidden;
    background: #060a12; border: 1px solid #2d3b50;
    display: flex; align-items: center; justify-content: center;
  }
  .zoom-img-box img { max-width: 96%; max-height: 96%; object-fit: contain; }

  .plate-readout {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
  }
  .plate-number-big {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 1.85rem; font-weight: 900; letter-spacing: 1.5px; color: #ffffff;
  }
  .prov-chip {
    display: inline-block; padding: 3px 8px; border-radius: 6px;
    background: var(--cyan-bg); color: var(--cyan); border: 1px solid rgba(6,182,212,0.45);
    font-size: 0.85rem; font-weight: 800; margin-right: 8px; vertical-align: middle;
  }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.4px;
  }
  .b-entry { background: var(--emerald-bg); color: var(--emerald); border: 1px solid rgba(16,185,129,0.4); }
  .b-exit { background: var(--amber-bg); color: var(--amber); border: 1px solid rgba(245,158,11,0.4); }
  .b-vote { background: var(--cyan-bg); color: #67e8f9; border: 1px solid rgba(6,182,212,0.4); }

  .conf-bar-wrap { width: 100%; height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .conf-bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #06b6d4, #10b981); transition: width 0.25s ease; }

  .table-wrap { max-height: 370px; overflow-y: auto; border-radius: 8px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
  th {
    position: sticky; top: 0; background: #161f33; color: var(--muted);
    text-align: left; padding: 8px 10px; font-weight: 600; font-size: 0.72rem;
    text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid var(--border);
  }
  td { padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  tr:hover td { background: rgba(255,255,255,0.025); }
  .mono { font-family: "Consolas", "Courier New", monospace; font-weight: 700; font-size: 0.88rem; }
  .thumb-sm { width: 72px; height: 30px; object-fit: contain; border-radius: 4px; background: #070b14; }

  @media (max-width: 1080px) {
    .main-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
  <div class="topbar">
    <div class="title-wrap">
      <h1>Live CCTV ANPR Console — Direct Plate Detection &amp; Multi-Frame Voting</h1>
      <p id="pipelineMeta">Initializing Direct Plate Detector + 4-Point Road Zone...</p>
    </div>
    <div class="status-pill">
      <div class="dot"></div>
      <span id="liveStatus">STARTING</span>
    </div>
  </div>

  <div class="main-grid">
    <div class="card">
      <div class="card-header">
        <span class="card-title">Live Camera Feed &amp; 4-Point Road Detection Zone</span>
        <span class="card-meta" id="fpsBadge">Video: -- FPS | AI: -- FPS</span>
      </div>

      <div class="zone-toolbar">
        <button class="btn btn-primary" id="btnEditZone" onclick="toggleZoneEdit()">Edit 4-Point Zone</button>
        <button class="btn" onclick="applyZoneMode('default')">Reset Default Zone</button>
        <button class="btn" onclick="applyZoneMode('full')">Full Frame</button>
        <span class="zone-hint" id="zoneHint">Zone active — click "Edit 4-Point Zone" anytime to adjust road ROI</span>
      </div>

      <div class="video-wrap">
        <img id="videoFeed" src="/video_feed" alt="Live ANPR Stream">
        <canvas id="zoneCanvas"></canvas>
      </div>
    </div>

    <div class="right-col">
      <div class="kpi-row">
        <div class="kpi-mini c-cyan">
          <div class="kpi-label">Vehicles Read</div>
          <div class="kpi-val" id="kpiTotal">0</div>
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
          <span class="card-title">Plate Zoom &amp; Multi-Frame Vote Lock</span>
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
            <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#9ca3af; margin-bottom:5px;">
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
          <span class="card-title">Recent Recognized Plates</span>
          <span class="card-meta">DMT Verified &bull; SQLite + CSV</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Zoom</th>
                <th>Plate</th>
                <th>Conf</th>
                <th>Votes</th>
                <th>Dir</th>
                <th>Time</th>
              </tr>
            </thead>
            <tbody id="eventsBody">
              <tr><td colspan="6" style="color:#9ca3af;text-align:center;">Waiting for plates inside the 4-point zone...</td></tr>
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
    zoneHint.textContent = 'Click 4 corners around the road lanes on the video (0 / 4)';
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
    zoneHint.textContent = `Click 4 corners around the road lanes (${draftPoints.length} / 4)`;
  } else {
    zoneHint.textContent = 'Saving new 4-point road zone...';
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
    zoneHint.textContent = '4-point road zone saved & applied live!';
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
  zoneHint.textContent = mode === 'full' ? 'Full-frame mode active' : 'Default 4-point road zone restored';
}

async function refreshState() {
  try {
    const resp = await fetch('/api/state', { cache: 'no-store' });
    if (!resp.ok) return;
    const data = await resp.json();

    document.getElementById('kpiTotal').textContent = data.kpis.total_vehicles;
    document.getElementById('kpiEntry').textContent = data.kpis.entry_count;
    document.getElementById('kpiExit').textContent = data.kpis.exit_count;

    if (data.pipeline) {
      const vfps = (data.pipeline.video_fps || 0).toFixed(1);
      const afps = (data.pipeline.ai_fps || 0).toFixed(1);
      document.getElementById('fpsBadge').textContent =
        `Video: ${vfps} FPS | AI: ${afps} FPS | Device: ${data.pipeline.device}`;
      document.getElementById('pipelineMeta').textContent =
        `Source: ${data.pipeline.source_name} | Mode: ${data.zone.mode.toUpperCase()} | OCR Queue: ${data.pipeline.ocr_queue}`;
      document.getElementById('liveStatus').textContent = data.pipeline.status;
    }

    if (data.latest_plate) {
      const lp = data.latest_plate;
      const provHtml = lp.province ? `<span class="prov-chip">${lp.province}</span>` : '';
      document.getElementById('latestPlateText').innerHTML = `${provHtml}${lp.plate_number}`;
      document.getElementById('latestTime').textContent = lp.timestamp;

      const dirCls = lp.direction === 'ENTRY' ? 'b-entry' : 'b-exit';
      document.getElementById('latestBadges').innerHTML =
        `<span class="badge ${dirCls}">${lp.direction}</span> <span class="badge b-vote">${lp.votes}/${lp.total_reads} VOTED</span>`;

      const pct = Math.min(100, Math.round(lp.ocr_conf * 100));
      document.getElementById('latestConfLabel').textContent = `Confidence: ${(lp.ocr_conf * 100).toFixed(1)}%`;
      document.getElementById('latestVoteLabel').textContent = `Stable Votes: ${lp.votes} / ${lp.total_reads} frames`;
      document.getElementById('confBarFill').style.width = `${pct}%`;

      const cropKey = `${lp.event_id}_${lp.votes}_${lp.plate_number}`;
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
        const timeShort = ev.timestamp.split(' ')[1] || ev.timestamp;
        return `
          <tr>
            <td><img class="thumb-sm" src="/crops/${ev.crop_path}" alt=""></td>
            <td class="mono">${ev.full_plate}</td>
            <td>${(ev.ocr_conf * 100).toFixed(1)}%</td>
            <td><span class="badge b-vote">${ev.votes}/${ev.total_reads}</span></td>
            <td><span class="badge ${dirCls}">${ev.direction}</span></td>
            <td style="color:#9ca3af;">${timeShort}</td>
          </tr>
        `;
      }).join('');
    }
  } catch (e) {}
}

setInterval(refreshState, 450);
refreshState();
</script>
</body>
</html>
"""


class SharedWebState:
    def __init__(self, state_manager: ANPRStateManager, zone_manager: RoadZoneManager):
        self.state_manager = state_manager
        self.zone_manager = zone_manager
        self.frame_cond = threading.Condition()
        self.latest_mjpeg_frame: Optional[bytes] = None
        self.frame_seq: int = 0
        self.pipeline_stats: dict = {
            "video_fps": 0.0,
            "ai_fps": 0.0,
            "ocr_queue": 0,
            "source_name": "",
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
            if parsed.path == "/api/zone":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    payload = json.loads(raw.decode("utf-8"))
                    mode = str(payload.get("mode", "polygon"))
                    points = payload.get("points")
                    updated = web_state.zone_manager.update(mode=mode, points=points)
                    body = json.dumps(updated).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    print(f"[INFO] Road zone updated live -> mode={updated['mode']} points={updated['points']}")
                except Exception as exc:
                    self.send_error(400, str(exc))
            else:
                self.send_error(404)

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
                    web_state.pipeline_stats,
                    web_state.zone_manager.get_config(),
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
            threading.Thread(target=server.serve_forever, daemon=True).start()
            return server, port
        except OSError:
            continue

    raise RuntimeError(f"Could not bind web dashboard to ports {preferred_port}..{preferred_port + 9}")


# ==============================================================================
# MAIN REAL-TIME DIRECT-PLATE PIPELINE
# ==============================================================================
def run_pipeline(args):
    cuda_ok = (not args.cpu) and torch.cuda.is_available()
    device = "cuda:0" if cuda_ok else "cpu"
    use_half = cuda_ok
    device_label = torch.cuda.get_device_name(0) if cuda_ok else "CPU"

    print("=" * 84)
    print(f"[HARDWARE] Active Compute Device : {device.upper()} ({device_label})")
    if not cuda_ok and not args.cpu:
        print("[WARNING!] CUDA is FALSE — your RTX 3050 GPU is NOT being used (running on CPU)!")
        print("           Fix with: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
    print("=" * 84)

    plate_model_path = resolve_model_path(args.plate_model)
    print(f"[INFO] Loading Custom Direct Plate Detector : {plate_model_path} ({device})")
    plate_model = YOLO(plate_model_path)

    # Warmup plate detector cleanly on target device
    dummy_p = np.zeros((args.plate_imgsz, args.plate_imgsz, 3), dtype=np.uint8)
    plate_model.predict(dummy_p, imgsz=args.plate_imgsz, device=device, half=use_half, verbose=False)

    fpo_recognizer = init_fast_plate_ocr(use_gpu=args.fpo_gpu)
    easy_reader = None
    if not args.no_easyocr:
        print(f"[INFO] Loading EasyOCR fallback & Province reader (GPU={cuda_ok})...")
        easy_reader = easyocr.Reader(["en"], gpu=cuda_ok, verbose=False)

    src_str = str(args.source)
    source_key = src_str if is_live_stream_source(src_str) else Path(src_str).name

    state_manager = ANPRStateManager(
        output_dir=args.output_dir,
        min_ocr_conf=args.min_ocr_conf,
        dedup_window_sec=args.dedup_window,
    )
    zone_manager = RoadZoneManager(
        config_path=args.output_dir / "road_zones.json",
        source_key=source_key,
        start_full_frame=args.full_frame,
    )
    web_state = SharedWebState(state_manager, zone_manager)

    web_server = None
    bound_port = args.port
    if not args.no_web:
        web_server, bound_port = start_web_server(web_state, preferred_port=args.port)
        print(f"[INFO] Live Dashboard URL : http://127.0.0.1:{bound_port}/")

    video_source = SmoothVideoSource(src_str, max_display_fps=args.display_fps, loop_video=args.loop)
    frame_w, frame_h = video_source.frame_w, video_source.frame_h
    src_fps = video_source.src_fps
    is_live = video_source.is_live
    total_duration_sec = (video_source.total_frames / src_fps) if (not is_live and video_source.total_frames > 0) else 0.0

    disp_w = min(args.display_width, frame_w)
    disp_scale = float(disp_w) / float(max(1, frame_w))
    disp_h = max(1, int(round(frame_h * disp_scale)))

    print(
        f"[INFO] Source: {source_key} ({frame_w}x{frame_h} @ {src_fps:.1f} FPS"
        f" -> Stream {disp_w}x{disp_h} @ {video_source.effective_fps:.1f} FPS)"
    )
    print(f"[INFO] Road Zone Mode: {zone_manager.get_config()['mode'].upper()} | Min OCR Conf: {args.min_ocr_conf:.2f}")

    # Inter-thread synchronization
    stop_event = threading.Event()
    ocr_queue: "queue.Queue[Optional[OCRFrameJob]]" = queue.Queue()

    ai_slot_cond = threading.Condition()
    ai_slot_data: Optional[Tuple[int, float, float, np.ndarray]] = None
    ai_slot_seq = 0
    ai_stop_flag = False

    overlay_lock = threading.Lock()
    latest_overlay = OverlaySnapshot()
    ai_stats = {"processed": 0, "ai_fps": 0.0, "last_video_sec": 0.0, "last_epoch": time.time()}

    plate_tracker = VelocityPlateTracker(
        frame_w=frame_w,
        frame_h=frame_h,
        max_missing_sec=0.65,
        invert_direction=args.invert_direction,
    )

    # --------------------------------------------------------------------------
    # THREAD 3: ASYNC MULTI-FRAME OCR & VOTING WORKER
    # --------------------------------------------------------------------------
    def ocr_worker_loop():
        while True:
            job = ocr_queue.get()
            if job is None:
                ocr_queue.task_done()
                break
            try:
                if job.job_type == "SAMPLE" and job.sample is not None:
                    t0 = time.perf_counter()
                    cand = run_fpo_on_crop(fpo_recognizer, job.sample.crop_bgr)
                    if cand is None and easy_reader is not None:
                        cand = run_easy_fallback_on_crop(easy_reader, job.sample.crop_bgr)
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    ev = state_manager.record_vote(
                        tid=job.track_id,
                        direction=job.direction,
                        event_epoch=job.event_epoch,
                        video_time_sec=job.video_time_sec,
                        cand=cand,
                        sample=job.sample,
                        latency_ms=lat_ms,
                        easy_reader=easy_reader,
                        is_finalize=False,
                    )
                    if ev is not None:
                        print(
                            f"[LOCKED] #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
                            f"conf={ev['ocr_conf']*100:4.1f}% | votes={ev['votes']}/{ev['total_reads']} | ocr={lat_ms:.0f}ms"
                        )

                elif job.job_type == "FINALIZE":
                    # If track exited zone without locking via FPO, try EasyOCR fallback on sharpest 2 crops
                    if not state_manager.has_locked_track(job.track_id) and easy_reader is not None and job.fallback_samples:
                        for samp in job.fallback_samples[:2]:
                            t0 = time.perf_counter()
                            cand = run_easy_fallback_on_crop(easy_reader, samp.crop_bgr)
                            lat_ms = (time.perf_counter() - t0) * 1000.0
                            ev = state_manager.record_vote(
                                tid=job.track_id,
                                direction=job.direction,
                                event_epoch=job.event_epoch,
                                video_time_sec=job.video_time_sec,
                                cand=cand,
                                sample=samp,
                                latency_ms=lat_ms,
                                easy_reader=easy_reader,
                                is_finalize=False,
                            )
                            if ev is not None:
                                print(
                                    f"[LOCKED-FB] #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
                                    f"conf={ev['ocr_conf']*100:4.1f}% | votes={ev['votes']}/{ev['total_reads']}"
                                )
                                break

                    # Trigger final consensus commit / CSV sync
                    if job.fallback_samples:
                        ev = state_manager.record_vote(
                            tid=job.track_id,
                            direction=job.direction,
                            event_epoch=job.event_epoch,
                            video_time_sec=job.video_time_sec,
                            cand=None,
                            sample=job.fallback_samples[0],
                            latency_ms=0.0,
                            easy_reader=easy_reader,
                            is_finalize=True,
                        )
                        if ev is not None:
                            print(
                                f"[LOCKED] #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
                                f"conf={ev['ocr_conf']*100:4.1f}% | votes={ev['votes']}/{ev['total_reads']}"
                            )
            except Exception as exc:
                print(f"[WARN] OCR worker error on Track {job.track_id}: {exc}")
            finally:
                ocr_queue.task_done()

    ocr_thread = threading.Thread(target=ocr_worker_loop, daemon=True)
    ocr_thread.start()

    # --------------------------------------------------------------------------
    # THREAD 2: ASYNC SINGLE-STAGE DIRECT 4K PLATE DETECTOR + TRACKER
    # --------------------------------------------------------------------------
    def enqueue_finalize(trk: PlateTrack, current_epoch: float, video_sec: float):
        if trk.top_samples:
            ocr_queue.put(
                OCRFrameJob(
                    job_type="FINALIZE",
                    track_id=trk.track_id,
                    direction=trk.direction,
                    event_epoch=current_epoch,
                    video_time_sec=video_sec,
                    fallback_samples=list(trk.top_samples[:2]),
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

            frame_idx, video_time_sec, current_epoch, frame_4k = packet
            t_start = time.perf_counter()
            ai_step += 1

            try:
                mode, poly_4k, (rx1, ry1, rx2, ry2) = zone_manager.get_pixel_polygon(frame_w, frame_h)
                roi_4k = frame_4k[ry1:ry2, rx1:rx2]

                # Single-stage direct plate detection ONLY inside the cropped 4K road ROI!
                preds = plate_model.predict(
                    roi_4k,
                    imgsz=args.plate_imgsz,
                    conf=args.plate_conf,
                    iou=0.45,
                    device=device,
                    half=use_half,
                    verbose=False,
                )

                valid_dets: List[Tuple[float, float, float, float, float]] = []
                res0 = preds[0] if preds else None
                if res0 is not None and res0.boxes is not None and len(res0.boxes) > 0:
                    p_xyxy = res0.boxes.xyxy.cpu().numpy()
                    p_confs = res0.boxes.conf.cpu().numpy()

                    for box, pconf in zip(p_xyxy, p_confs):
                        gx1 = float(rx1 + box[0])
                        gy1 = float(ry1 + box[1])
                        gx2 = float(rx1 + box[2])
                        gy2 = float(ry1 + box[3])
                        pw = gx2 - gx1
                        ph = gy2 - gy1

                        # Filter tiny distant plates & clipped frame-border detections
                        if pw < args.min_plate_w or ph < args.min_plate_h:
                            continue
                        if gx1 < 4 or gy1 < 4 or gx2 > (frame_w - 4) or gy2 > (frame_h - 4):
                            continue

                        cx = 0.5 * (gx1 + gx2)
                        cy = 0.5 * (gy1 + gy2)
                        if mode == "polygon":
                            # Strict 4-point zone gate: plate center must be inside the road polygon
                            if cv2.pointPolygonTest(poly_4k, (cx, cy), False) < 0:
                                continue

                        valid_dets.append((gx1, gy1, gx2, gy2, float(pconf)))

                active_tracks, expired_tracks = plate_tracker.update(valid_dets, video_time_sec)

                for exp_trk in expired_tracks:
                    enqueue_finalize(exp_trk, current_epoch, video_time_sec)

                snap_boxes: List[OverlayPlateBox] = []
                for trk in active_tracks:
                    snap_boxes.append(
                        OverlayPlateBox(
                            tid=trk.track_id,
                            x1=trk.x1, y1=trk.y1, x2=trk.x2, y2=trk.y2,
                            vx=trk.vx, vy=trk.vy,
                            direction=trk.direction,
                            det_conf=trk.det_conf,
                        )
                    )

                    # Extract crisp native 4K crop (+4% padding)
                    pw = trk.x2 - trk.x1
                    ph = trk.y2 - trk.y1
                    cx1 = max(0, int(round(trk.x1 - pw * 0.05)))
                    cy1 = max(0, int(round(trk.y1 - ph * 0.06)))
                    cx2 = min(frame_w, int(round(trk.x2 + pw * 0.05)))
                    cy2 = min(frame_h, int(round(trk.y2 + ph * 0.06)))
                    crop_4k = frame_4k[cy1:cy2, cx1:cx2]
                    if crop_4k.size == 0:
                        continue

                    sharp = compute_plate_sharpness(crop_4k)
                    area = (cx2 - cx1) * (cy2 - cy1)
                    q_score = compute_quality_score(sharp, area, trk.det_conf)

                    # Submit up to max_votes frames per tracked plate for multi-frame voting
                    if trk.ocr_submitted < args.max_votes and (video_time_sec - trk.last_ocr_submit_sec) >= 0.06:
                        crop_copy = crop_4k.copy()
                        enhanced = enhance_plate_for_zoom(crop_copy)
                        sample = PlateSample(
                            crop_bgr=crop_copy,
                            enhanced_bgr=enhanced,
                            sharpness=sharp,
                            area=area,
                            det_conf=trk.det_conf,
                            quality_score=q_score,
                            video_time_sec=video_time_sec,
                        )
                        trk.top_samples.append(sample)
                        trk.top_samples.sort(key=lambda s: s.quality_score, reverse=True)
                        trk.top_samples = trk.top_samples[:4]

                        if ocr_queue.qsize() < 24:
                            trk.ocr_submitted += 1
                            trk.last_ocr_submit_sec = video_time_sec
                            ocr_queue.put(
                                OCRFrameJob(
                                    job_type="SAMPLE",
                                    track_id=trk.track_id,
                                    direction=trk.direction,
                                    event_epoch=current_epoch,
                                    video_time_sec=video_time_sec,
                                    sample=sample,
                                )
                            )

                with overlay_lock:
                    latest_overlay = OverlaySnapshot(
                        video_time_sec=video_time_sec,
                        wall_time=time.perf_counter(),
                        boxes=snap_boxes,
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

        for trk in plate_tracker.flush_all():
            enqueue_finalize(trk, ai_stats["last_epoch"], ai_stats["last_video_sec"])

    ai_thread = threading.Thread(target=ai_worker_loop, daemon=True)
    ai_thread.start()

    # --------------------------------------------------------------------------
    # THREAD 1 (MAIN): SMOOTH LIVE VIDEO STREAMER & OVERLAY RENDERER
    # --------------------------------------------------------------------------
    video_source.start()

    base_wall_epoch = time.time()
    t_loop_start = time.perf_counter()
    t_playback_anchor: Optional[float] = None
    last_live_seq = 0
    streamed_frames = 0
    last_video_sec = 0.0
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

            last_video_sec = video_time_sec
            streamed_frames += 1

            # Hand off native 4K frame to Async Direct Plate Detector (ZERO blocking)
            with ai_slot_cond:
                ai_slot_data = (frame_idx, video_time_sec, current_epoch, frame)
                ai_slot_seq += 1
                ai_slot_cond.notify()

            # Render smooth display stream
            if not args.no_web or args.show_window:
                vis = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR) if disp_scale < 0.999 else frame.copy()

                # Draw 4-Point Road Polygon Zone cleanly
                z_mode, z_poly, _ = zone_manager.get_pixel_polygon(disp_w, disp_h)
                if z_mode == "polygon":
                    overlay_fill = vis.copy()
                    cv2.fillPoly(overlay_fill, [z_poly], (180, 210, 10))
                    cv2.addWeighted(overlay_fill, 0.14, vis, 0.86, 0, dst=vis)
                    cv2.polylines(vis, [z_poly], isClosed=True, color=(238, 211, 34), thickness=2, lineType=cv2.LINE_AA)
                    for pt in z_poly:
                        cv2.circle(vis, (int(pt[0]), int(pt[1])), 5, (238, 211, 34), -1, cv2.LINE_AA)
                    top_pt = z_poly[np.argmin(z_poly[:, 1])]
                    cv2.putText(
                        vis, "4-POINT ANPR DETECTION ZONE",
                        (max(10, int(top_pt[0]) - 60), max(22, int(top_pt[1]) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (238, 230, 80), 2, cv2.LINE_AA,
                    )

                with overlay_lock:
                    snap = latest_overlay
                live_labels = state_manager.get_live_labels()

                snap_age = time.perf_counter() - snap.wall_time
                if snap.wall_time > 0.0 and snap_age <= 0.60:
                    dt_extrap = float(np.clip(video_time_sec - snap.video_time_sec, 0.0, 0.18))
                    for ob in snap.boxes:
                        dx = ob.vx * dt_extrap
                        dy = ob.vy * dt_extrap
                        x1 = int(round((ob.x1 + dx) * disp_scale))
                        y1 = int(round((ob.y1 + dy) * disp_scale))
                        x2 = int(round((ob.x2 + dx) * disp_scale))
                        y2 = int(round((ob.y2 + dy) * disp_scale))

                        lbl_info = live_labels.get(ob.tid)
                        if lbl_info and lbl_info["locked"]:
                            col = (16, 215, 130)
                            txt = f"{lbl_info['plate']} ({lbl_info['conf']*100:.0f}% | {lbl_info['votes']}v)"
                        elif lbl_info:
                            col = (245, 190, 20)
                            txt = f"{lbl_info['plate']} ({lbl_info['votes']}v...)"
                        else:
                            col = (238, 211, 34)
                            txt = f"PLATE #{ob.tid} ({ob.det_conf*100:.0f}%)"

                        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
                        ly1 = max(0, y1 - th - 10)
                        cv2.rectangle(vis, (x1, ly1), (x1 + tw + 10, ly1 + th + 8), col, -1)
                        cv2.putText(vis, txt, (x1 + 5, ly1 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (8, 12, 20), 1, cv2.LINE_AA)

                now_disp = time.perf_counter()
                inst_vfps = 1.0 / max(now_disp - prev_disp_ts, 1e-6)
                prev_disp_ts = now_disp
                video_fps_ema = inst_vfps if video_fps_ema == 0.0 else (0.90 * video_fps_ema + 0.10 * inst_vfps)

                stats_dict = {
                    "video_fps": video_fps_ema,
                    "ai_fps": ai_stats["ai_fps"],
                    "ocr_queue": ocr_queue.qsize(),
                    "source_name": source_key,
                    "device": "CUDA RTX 3050" if cuda_ok else "CPU",
                    "status": "LIVE STREAM" if is_live else f"PLAYING 1.0x ({video_time_sec:.1f}s / {total_duration_sec:.1f}s)",
                }
                if not args.no_web:
                    web_state.publish_frame(vis, stats_dict, jpeg_quality=args.jpeg_quality)

                if args.show_window:
                    cv2.imshow("Live ANPR - Direct Plate Detection", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user. Finalizing votes...")

    finally:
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

        elapsed_total = time.perf_counter() - t_loop_start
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

    # End-of-run summary
    avg_ocr_ms = statistics.mean(state_manager.ocr_latencies_ms) if state_manager.ocr_latencies_ms else 0.0
    print("\n" + "=" * 84)
    print("DIRECT-PLATE ANPR RUN SUMMARY")
    print("=" * 84)
    print(f"Source / Device     : {source_key} | {device.upper()} ({device_label})")
    print(f"Display / AI Speed  : {streamed_frames / max(elapsed_total, 1e-6):.1f} FPS video | {ai_stats['processed'] / max(elapsed_total, 1e-6):.1f} FPS AI")
    print(f"Avg OCR Latency     : {avg_ocr_ms:.1f} ms/frame")
    print(f"Verified Plates     : {state_manager.total_vehicles} (Entry={state_manager.entry_count} | Exit={state_manager.exit_count})")
    print(f"Filtered Noise/Dups : {state_manager.suppressed_low_conf} low-conf rejected | {state_manager.suppressed_dup} duplicates")
    print("-" * 84)
    for ev in state_manager.events_history:
        print(
            f"  #{ev['event_id']:02d} [{ev['direction']:<5s}] {ev['full_plate']:<12s} | "
            f"conf={ev['ocr_conf']*100:4.1f}% | votes={ev['votes']}/{ev['total_reads']} | t={ev['video_time_sec']:6.1f}s"
        )
    print("-" * 84)
    print(f"SQLite DB : {state_manager.db_path}")
    print(f"CSV Log   : {state_manager.csv_path}")
    print(f"Crops Dir : {state_manager.crops_dir}")
    print("=" * 84)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Direct-Plate ANPR with 4-Point Road Zone & Multi-Frame Voting")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE, help="Video file path, webcam index (0), or rtsp:// URL")
    parser.add_argument("--plate-model", type=str, default=DEFAULT_PLATE_MODEL, help="Custom YOLO license plate weights")
    parser.add_argument("--plate-imgsz", type=int, default=640, help="Plate YOLO inference resolution on 4K ROI crop (default 640)")
    parser.add_argument("--plate-conf", type=float, default=0.32, help="Plate detection confidence threshold (default 0.32)")
    parser.add_argument("--min-plate-w", type=int, default=52, help="Minimum native plate width in pixels (filters tiny distant plates)")
    parser.add_argument("--min-plate-h", type=int, default=16, help="Minimum native plate height in pixels")
    parser.add_argument("--min-ocr-conf", type=float, default=0.45, help="Minimum OCR confidence to accept a plate (default 0.45)")
    parser.add_argument("--max-votes", type=int, default=7, help="Max frames sampled per plate for multi-frame voting (default 7)")
    parser.add_argument("--dedup-window", type=float, default=30.0, help="Duplicate suppression window in seconds")
    parser.add_argument("--invert-direction", action="store_true", help="Flip ENTRY/EXIT direction mapping")
    parser.add_argument("--full-frame", action="store_true", help="Start in full-frame mode instead of 4-point road zone")
    parser.add_argument("--display-width", type=int, default=960, help="Live dashboard stream width (default 960)")
    parser.add_argument("--display-fps", type=float, default=30.0, help="Target display FPS cap (default 30)")
    parser.add_argument("--jpeg-quality", type=int, default=78, help="MJPEG quality (default 78)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--port", type=int, default=8000, help="Web dashboard port")
    parser.add_argument("--loop", action="store_true", help="Loop recorded video continuously like live CCTV")
    parser.add_argument("--hold-dashboard", action="store_true", help="Keep web dashboard open after video finishes")
    parser.add_argument("--no-web", action="store_true", help="Disable web dashboard")
    parser.add_argument("--no-easyocr", action="store_true", help="Disable EasyOCR fallback/province reader for ultra-light mode")
    parser.add_argument("--show-window", action="store_true", help="Also open OpenCV desktop preview window")
    parser.add_argument("--fpo-gpu", action="store_true", help="Run fast-plate-ocr on CUDA (default CPU is already ~10ms on i9)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
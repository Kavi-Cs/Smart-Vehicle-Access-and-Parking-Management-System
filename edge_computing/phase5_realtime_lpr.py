"""
phase5_realtime_lpr.py
======================
Phase 5 Production Gate & Edge Real-Time Sri Lankan LPR & Dwell-Time System.

Core Architecture:
  - Primary OCR Engine : fast-plate-ocr (LicensePlateRecognizer, cct-s-v1-global-model ONNX)
                         with fixed PlatePrediction NamedTuple charprobs unpacking.
  - Fallback/Tiebreaker: EasyOCR (conditionally invoked only on stage-1 failure/tie,
                         and fully disabled under --disable-easyocr or --profile pi5).
  - 6 Gate & Edge Upgrades:
      1. 5-State VehicleTrackState lifecycle (OUTSIDE_ZONE -> COLLECTING -> OCR_PENDING
         -> LOCKED / EXPIRED), Dual-Trigger Lock (A1 Gate-Stop Early Quorum,
         A2 Barrier Dwell Timeout, B Exit-Gated Fallback), Controlled Single-Retry
         Guardrail (retry_count: 0 -> 1 on < 0.62 rejection), and Stationary Spatial
         Lock Cache (IoU >= 0.60 within 90s).
      2. Bumper-to-bumper tailgating protection via dynamic ROI clamping on overlapping
         vehicles, Plate-to-Vehicle Ownership Scoring, and lower-third anchor point
         (y1 + 0.85 * h).
      3. Bucketed Peak-Picking Top-3 crop buffer (--min-crop-gap) + Upgraded Composite
         Quality Score Q in [0, 1] with anti-glare whiteout penalty (P_glare),
         boundary-clipping penalty (P_edge), and bimodal 1-line/2-line geometry score.
      4. Multi-crop consensus voting across all Top-3 crops (no single-crop early exit)
         + position-wise character alignment tiebreaker + slot-aware Sri Lankan DMT
         repair + 0.62 unverified confidence gate (evaluated AFTER EXIT fuzzy Re-ID).
      5. AdaptiveVideoSource with threaded low-latency RTSPLatestFrameGrabber +
         exponential-backoff auto-reconnect watchdog for live streams and deterministic
         sequential reading for offline video files.
      6. Unified --profile {pc,pi5} preset and full edge CLI flags.
  - Strict Compatibility Contract:
      Preserves GET /api/events, WS /ws (RFC 6455 stdlib WebSocket), GET /video_feed,
      /crops/..., /api/state, /latest_plate.jpg, CORS headers, exact VehicleEvent JSON
      schema, SQLite/CSV logging, and Entry-Exit fuzzy Levenshtein (<= 1) Re-ID.
"""

import argparse
import base64
import csv
import hashlib
import inspect
import json
import math
import os
import queue
import re
import socket
import sqlite3
import statistics
import struct
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO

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
# CONFIGURATION & SRI LANKAN DMT CONSTANTS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_07_58_IMG_0132.MOV"
DEFAULT_VEHICLE_MODEL = "yolo11n.pt"
DEFAULT_PLATE_MODEL = "finetune_steep_angle_final/weights/best.pt"
DEFAULT_TRACKER_CFG = "bytetrack_vehicle.yaml"
DEFAULT_OUTPUT_DIR = BASE_DIR / "phase5_output"

# OCR Engine Models & Thresholds
FPO_PRIMARY_MODEL = "cct-s-v1-global-model"
FPO_FALLBACK_MODEL = "cct-xs-v1-global-model"

PROVINCE_CODES = {"WP", "CP", "SP", "NP", "EP", "NW", "NC", "UP", "SG"}
PROVINCE_ALLOWLIST = "CEGNPSUW"
PROVINCE_POS1_ALLOWLIST = "CENSUW"
PROVINCE_POS2_ALLOWLIST = "CGPW"

DARK_PLATE_P75_THRESHOLD = 115.0
FPO_SUFFICIENT_CONF = 0.70
FAST_CONSENSUS_MIN_CONF = 0.78
PROVINCE_MIN_CONF = 0.55

# 5-State Vehicle Lifecycle Constants
STATE_OUTSIDE_ZONE = "OUTSIDE_ZONE"
STATE_COLLECTING = "COLLECTING"
STATE_OCR_PENDING = "OCR_PENDING"
STATE_LOCKED = "LOCKED"
STATE_EXPIRED = "EXPIRED"

# Stationary Spatial Lock Cache Constants
SPATIAL_LOCK_IOU_THRESH = 0.60
SPATIAL_LOCK_TTL_SEC = 90.0

# Gate-Stop Early Quorum Constants
EARLY_QUORUM_MIN_CROPS = 3
EARLY_QUORUM_MIN_QUALITY = 0.48
EARLY_QUORUM_STOP_SPEED_NORM = 0.055  # normalized frame-height / sec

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

# Unified Edge/PC Profile Presets
PROFILE_PRESETS: Dict[str, dict] = {
    "pc": {
        "plate_every_n": 1,
        "disable_easyocr": False,
        "fast_consensus": False,
        "early_lock_dwell": 2.0,
        "min_crop_gap": 4,
        "unverified_min_conf": 0.62,
        "mjpeg_fps": 15.0,
        "headless": False,
        "vehicle_imgsz": 640,
        "plate_imgsz": 640,
    },
    "pi5": {
        "plate_every_n": 2,
        "disable_easyocr": True,
        "fast_consensus": True,
        "early_lock_dwell": 1.8,
        "min_crop_gap": 4,
        "unverified_min_conf": 0.62,
        "mjpeg_fps": 8.0,
        "headless": True,
        "vehicle_imgsz": 512,
        "plate_imgsz": 512,
    },
}


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
@dataclass
class BufferedCrop:
    rank: int
    quality_score: float       # Composite Q in [0, 1]
    sharpness: float
    area: int
    det_conf: float
    glare_penalty: float
    edge_penalty: float
    geom_score: float
    frame_idx: int
    timestamp_sec: float
    crop_bgr: np.ndarray


@dataclass
class VehicleTrackState:
    track_id: int
    vehicle_class: str
    first_frame: int
    last_frame: int
    first_anchor_y: float
    last_anchor_y: float
    first_ground_y: float
    last_ground_y: float
    first_cy: float
    last_cy: float
    last_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    lifecycle: str = STATE_OUTSIDE_ZONE
    entered_zone: bool = False
    in_zone_now: bool = False
    zone_enter_epoch: Optional[float] = None
    zone_enter_video_sec: Optional[float] = None
    direction: str = "ENTRY"
    top3_crops: List[BufferedCrop] = field(default_factory=list)
    retry_count: int = 0
    locked_plate: str = ""
    locked_conf: float = 0.0
    locked_via_cache: bool = False
    pending_trigger: str = ""
    anchor_history: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=12))


@dataclass
class SpatialLockRecord:
    bbox: Tuple[int, int, int, int]
    plate_number: str
    full_plate: str
    direction: str
    vehicle_class: str
    lock_epoch: float
    source_track_id: int


@dataclass
class OCRJob:
    track_id: int
    vehicle_class: str
    direction: str
    event_epoch: float
    video_time_sec: float
    crops: List[BufferedCrop]
    trigger_reason: str = "B_EXIT_GATED"
    retry_attempt: int = 0
    vehicle_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class OCRFeedback:
    track_id: int
    status: str  # "LOCKED", "SUPPRESSED_DUP", "REJECTED_LOW_CONF", "REJECTED_INVALID"
    plate_number: str
    full_plate: str
    direction: str
    conf: float
    trigger_reason: str
    event_epoch: float
    vehicle_bbox: Tuple[int, int, int, int]
    vehicle_class: str


@dataclass
class OCRCandidate:
    plate: str
    is_valid: bool
    format_type: str       # '3L', '2L', 'OLD_NUM', 'INVALID'
    conf: float
    score: float
    raw_text: str
    engine: str            # 'FPO', 'EASY', 'CONSENSUS'
    polarity: str          # 'NORM' or 'INV'
    mode: str              # 'FPO-FULL', 'FPO-2L-CONCAT', '1-LINE', '1-LINE-REC', '2-LINE', 'POS-ALIGN'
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


# ==============================================================================
# PATH, TRACKER & GEOMETRY HELPERS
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
        "track_high_thresh: 0.45\n"
        "track_low_thresh: 0.15\n"
        "new_track_thresh: 0.38\n"
        "track_buffer: 75\n"
        "match_thresh: 0.80\n"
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


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def compute_inter_area(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    return float(max(0, ix2 - ix1) * max(0, iy2 - iy1))


def lower_third_anchor(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """Lower-third anchor point (cx, y1 + 0.85 * h) resistant to tall truck/bus roofs."""
    x1, y1, x2, y2 = bbox
    h = max(1.0, float(y2 - y1))
    cx = 0.5 * (x1 + x2)
    ay = float(y1) + 0.85 * h
    return cx, ay


# ==============================================================================
# UPGRADE 5: ADAPTIVE VIDEO SOURCE (RTSP LATEST-FRAME GRABBER + FILE READER)
# ==============================================================================
class RTSPLatestFrameGrabber:
    """
    Threaded low-latency grabber for live cameras/RTSP streams.
    Continuously drains the capture buffer so downstream inference always reads
    the freshest frame with zero buffer bloat, paired with an exponential-backoff
    auto-reconnect watchdog.
    """

    def __init__(self, source_str: str, stall_timeout_sec: float = 5.0, max_backoff_sec: float = 30.0):
        self.source_str = source_str
        self.source_open_arg = int(source_str) if source_str.strip().isdigit() else source_str
        self.stall_timeout_sec = stall_timeout_sec
        self.max_backoff_sec = max_backoff_sec

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._last_frame_epoch: float = 0.0
        self._last_returned_seq: int = 0

        self.width: int = 1280
        self.height: int = 720
        self.fps: float = 25.0
        self.status: str = "CONNECTING"
        self.reconnect_count: int = 0
        self.dropped_frames: int = 0

        self._thread = threading.Thread(target=self._grab_loop, name="RTSPGrabber", daemon=True)
        self._thread.start()

        # Wait briefly for initial frame/metadata
        deadline = time.time() + 6.0
        with self._cond:
            while self._latest_frame is None and time.time() < deadline and not self._stop_event.is_set():
                self._cond.wait(timeout=0.25)

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if isinstance(self.source_open_arg, str) and self.source_open_arg.lower().startswith(("rtsp://", "rtsps://")):
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                "rtsp_transport;tcp|stimeout;5000000|max_delay;500000",
            )
            cap = cv2.VideoCapture(self.source_open_arg, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(self.source_open_arg)

        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if w > 0 and h > 0:
            self.width = w
            self.height = h
        if 1.0 <= fps <= 120.0:
            self.fps = fps
        return cap

    def _grab_loop(self):
        backoff = 1.0
        cap: Optional[cv2.VideoCapture] = None
        consecutive_failures = 0

        while not self._stop_event.is_set():
            if cap is None:
                self.status = "RECONNECTING" if self.reconnect_count > 0 else "CONNECTING"
                cap = self._open_capture()
                if cap is None:
                    self.reconnect_count += 1
                    print(f"[WARN] Live stream open failed ({self.source_str}). Retrying in {backoff:.1f}s...")
                    self._stop_event.wait(timeout=backoff)
                    backoff = min(self.max_backoff_sec, backoff * 2.0)
                    continue

                backoff = 1.0
                consecutive_failures = 0
                self.status = "LIVE STREAM ACTIVE"
                print(f"[INFO] Live stream connected: {self.source_str} ({self.width}x{self.height} @ {self.fps:.1f} FPS)")

            ok, frame = cap.read()
            now = time.time()

            if ok and frame is not None and frame.size > 0:
                consecutive_failures = 0
                with self._cond:
                    if self._frame_seq > self._last_returned_seq:
                        self.dropped_frames += 1
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._last_frame_epoch = now
                    if self.height != frame.shape[0] or self.width != frame.shape[1]:
                        self.height, self.width = frame.shape[:2]
                    self.status = "LIVE STREAM ACTIVE"
                    self._cond.notify_all()
            else:
                consecutive_failures += 1
                stalled = (self._last_frame_epoch > 0.0) and ((now - self._last_frame_epoch) >= self.stall_timeout_sec)
                if consecutive_failures >= 15 or stalled:
                    self.reconnect_count += 1
                    self.status = "RECONNECTING"
                    print(f"[WARN] Live stream stalled/dropped (attempt #{self.reconnect_count}). Reconnecting in {backoff:.1f}s...")
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    self._stop_event.wait(timeout=backoff)
                    backoff = min(self.max_backoff_sec, backoff * 2.0)
                else:
                    time.sleep(0.02)

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def read(self, timeout: float = 1.0) -> Tuple[bool, Optional[np.ndarray], float]:
        deadline = time.time() + timeout
        with self._cond:
            while self._frame_seq == self._last_returned_seq and not self._stop_event.is_set():
                rem = deadline - time.time()
                if rem <= 0.0:
                    return False, None, time.time()
                self._cond.wait(timeout=rem)

            if self._latest_frame is None:
                return False, None, time.time()

            self._last_returned_seq = self._frame_seq
            return True, self._latest_frame.copy(), self._last_frame_epoch

    def release(self):
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class AdaptiveVideoSource:
    """
    Unified capture interface:
      - Live streams (RTSP / HTTP / USB camera index): delegates to RTSPLatestFrameGrabber.
      - Offline video files: deterministic sequential cv2.VideoCapture reading (zero dropped frames).
    """

    def __init__(self, source_str: str):
        self.source_str = source_str
        self.is_live = is_live_stream_source(source_str)
        self.grabber: Optional[RTSPLatestFrameGrabber] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.width: int = 1280
        self.height: int = 720
        self.fps: float = 30.0
        self.total_frames: int = 0
        self.frame_idx: int = 0

        if self.is_live:
            self.grabber = RTSPLatestFrameGrabber(source_str)
            self.width = self.grabber.width
            self.height = self.grabber.height
            self.fps = self.grabber.fps
        else:
            self.cap = cv2.VideoCapture(source_str)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open video source: {source_str}")
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
            self.fps = fps if 1.0 <= fps <= 240.0 else 30.0
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def get_status(self) -> str:
        if self.is_live and self.grabber is not None:
            return self.grabber.status
        return "PLAYING VIDEO FILE"

    def read(self) -> Tuple[bool, Optional[np.ndarray], int, float, float]:
        """Returns (ok, frame_bgr, frame_idx, video_time_sec, wall_epoch)."""
        if self.is_live and self.grabber is not None:
            ok, frame, epoch = self.grabber.read(timeout=0.5)
            if ok and frame is not None:
                self.frame_idx += 1
                self.height, self.width = frame.shape[:2]
                return True, frame, self.frame_idx, float(self.frame_idx) / max(self.fps, 1.0), epoch
            return False, None, self.frame_idx, float(self.frame_idx) / max(self.fps, 1.0), time.time()

        assert self.cap is not None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, self.frame_idx, float(self.frame_idx) / max(self.fps, 1.0), time.time()
        self.frame_idx += 1
        return True, frame, self.frame_idx, float(self.frame_idx) / max(self.fps, 1.0), time.time()

    def release(self):
        if self.grabber is not None:
            self.grabber.release()
        if self.cap is not None:
            self.cap.release()


# ==============================================================================
# UPGRADE 2: BUMPER-TO-BUMPER TAILGATING PROTECTION & OWNERSHIP SCORING
# ==============================================================================
def compute_clamped_vehicle_roi(
    veh_id: int,
    veh_boxes: Dict[int, Tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> Tuple[int, int, int, int]:
    """
    Computes a plate-search ROI for veh_id with dynamic vertical clamping when
    another closer/foreground vehicle overlaps its lower bumper region in a
    bumper-to-bumper queue.
    """
    vx1, vy1, vx2, vy2 = veh_boxes[veh_id]
    vw = max(1, vx2 - vx1)
    vh = max(1, vy2 - vy1)

    # Slight padding for tight detections while staying inside frame
    rx1 = max(0, vx1 - int(round(vw * 0.03)))
    ry1 = max(0, vy1)
    rx2 = min(frame_w, vx2 + int(round(vw * 0.03)))
    ry2 = min(frame_h, vy2 + int(round(vh * 0.02)))

    _, my_anchor_y = lower_third_anchor((vx1, vy1, vx2, vy2))

    for other_id, ob in veh_boxes.items():
        if other_id == veh_id:
            continue
        ox1, oy1, ox2, oy2 = ob
        ow = max(1, ox2 - ox1)
        x_inter = max(0, min(vx2, ox2) - max(vx1, ox1))
        if x_inter < 0.25 * min(vw, ow):
            continue

        _, other_anchor_y = lower_third_anchor(ob)

        # If 'other' is foreground (closer to bottom of frame) and overlaps our lower edge,
        # clamp our bottom ROI so we do not crop 'other's upper roof/hood/plate region.
        if other_anchor_y > my_anchor_y and oy1 < ry2 and oy1 > ry1:
            # Allow a small 12% overlap margin for tight bumpers
            clamp_y = min(ry2, oy1 + int(round((oy2 - oy1) * 0.12)))
            if clamp_y - ry1 >= int(vh * 0.35):
                ry2 = clamp_y

    return (int(rx1), int(ry1), int(rx2), int(ry2))


def deduplicate_plate_boxes(
    plate_dets: List[Tuple[int, int, int, int, float]],
    iou_thresh: float = 0.50,
) -> List[Tuple[int, int, int, int, float]]:
    """Class-agnostic NMS on global plate coordinates across overlapping vehicle ROIs."""
    if len(plate_dets) <= 1:
        return plate_dets
    ordered = sorted(plate_dets, key=lambda d: d[4], reverse=True)
    kept: List[Tuple[int, int, int, int, float]] = []
    for det in ordered:
        b = (det[0], det[1], det[2], det[3])
        if all(compute_iou(b, (k[0], k[1], k[2], k[3])) < iou_thresh for k in kept):
            kept.append(det)
    return kept


def assign_plates_to_vehicles(
    plate_dets: List[Tuple[int, int, int, int, float]],
    veh_boxes: Dict[int, Tuple[int, int, int, int]],
) -> Dict[int, List[Tuple[int, int, int, int, float]]]:
    """
    Plate-to-Vehicle Ownership Scoring:
    Assigns every global plate detection exclusively to at most ONE vehicle using:
      - Containment ratio inside vehicle bbox (>= 0.50 required)
      - Horizontal center alignment
      - Lower bumper vertical band prior (rel_y around 0.72)
      - Plate-to-vehicle width scale sanity
      - Foreground occlusion depth tie-breaker (closer vehicle wins overlaps)
    """
    assigned: Dict[int, List[Tuple[int, int, int, int, float]]] = defaultdict(list)
    if not plate_dets or not veh_boxes:
        return assigned

    max_vy2 = max(b[3] for b in veh_boxes.values())
    min_vy2 = min(b[3] for b in veh_boxes.values())
    vy2_span = max(1.0, float(max_vy2 - min_vy2))

    for pdet in plate_dets:
        px1, py1, px2, py2, pconf = pdet
        pbox = (px1, py1, px2, py2)
        pw = max(1.0, float(px2 - px1))
        ph = max(1.0, float(py2 - py1))
        p_area = pw * ph
        pcx = 0.5 * (px1 + px2)
        pcy = 0.5 * (py1 + py2)

        best_vid: Optional[int] = None
        best_score = -1.0

        for vid, vbox in veh_boxes.items():
            vx1, vy1, vx2, vy2 = vbox
            vw = max(1.0, float(vx2 - vx1))
            vh = max(1.0, float(vy2 - vy1))

            inter = compute_inter_area(pbox, vbox)
            containment = inter / p_area
            if containment < 0.50:
                continue

            vcx = 0.5 * (vx1 + vx2)
            dx_norm = abs(pcx - vcx) / max(vw * 0.5, 1.0)
            align_x = max(0.0, 1.0 - 0.55 * dx_norm)

            rel_y = (pcy - vy1) / vh
            # Sri Lankan front/rear plates typically sit in lower 45%-96% of vehicle box
            band_score = max(0.0, 1.0 - abs(rel_y - 0.72) / 0.58)

            w_ratio = pw / vw
            if 0.08 <= w_ratio <= 0.65:
                scale_score = 1.0
            elif w_ratio < 0.08:
                scale_score = max(0.2, w_ratio / 0.08)
            else:
                scale_score = max(0.1, 1.0 - (w_ratio - 0.65))

            # Foreground occlusion priority (higher vy2 = closer to camera)
            depth_norm = (float(vy2) - float(min_vy2)) / vy2_span

            owner_score = (
                0.38 * containment
                + 0.22 * align_x
                + 0.20 * band_score
                + 0.08 * scale_score
                + 0.12 * depth_norm
            )
            if owner_score > best_score:
                best_score = owner_score
                best_vid = vid

        if best_vid is not None:
            assigned[best_vid].append(pdet)

    return assigned


# ==============================================================================
# UPGRADE 3: COMPOSITE QUALITY SCORE Q IN [0, 1] & BUCKETED PEAK-PICKING BUFFER
# ==============================================================================
def compute_plate_sharpness(bgr: np.ndarray) -> float:
    """Laplacian variance sharpness on normalized 128x48 patch."""
    if bgr is None or bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    if h < 8 or w < 12:
        return 0.0
    norm = cv2.resize(gray, (128, 48), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(norm, cv2.CV_64F).var())


def compute_glare_whiteout_penalty(bgr: np.ndarray) -> float:
    """
    Anti-glare whiteout penalty P_glare in [0, 1].
    Detects headlight washout or specular sun glare blowing out interior plate ink.
    """
    if bgr is None or bgr.size == 0:
        return 1.0
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.15), max(int(h * 0.15) + 1, int(h * 0.85))
    x0, x1 = int(w * 0.12), max(int(w * 0.12) + 1, int(w * 0.88))
    core = bgr[y0:y1, x0:x1]
    if core.size == 0:
        core = bgr

    if core.ndim == 3:
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        blown = (v_ch >= 246) & (s_ch <= 28)
        whiteout_frac = float(np.mean(blown))
        # Also detect flat near-white washout where ink contrast vanished
        gray_std = float(np.std(v_ch))
        if whiteout_frac > 0.45 and gray_std < 22.0:
            whiteout_frac = min(1.0, whiteout_frac + 0.25)
    else:
        whiteout_frac = float(np.mean(core >= 246))

    if whiteout_frac <= 0.35:
        return 0.0
    return float(min(1.0, max(0.0, (whiteout_frac - 0.35) / 0.45)))


def compute_boundary_clipping_penalty(
    plate_box: Tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    margin_px: int = 6,
) -> float:
    """
    Boundary-clipping penalty P_edge in [0, 1].
    Penalizes plates touching or truncated by frame borders or clamped ROI edges.
    """
    px1, py1, px2, py2 = plate_box
    clipped_sides = 0
    if px1 <= margin_px:
        clipped_sides += 1
    if py1 <= margin_px:
        clipped_sides += 1
    if px2 >= (frame_w - margin_px):
        clipped_sides += 1
    if py2 >= (frame_h - margin_px):
        clipped_sides += 1

    if roi_box is not None:
        rx1, ry1, rx2, ry2 = roi_box
        # Penalize if plate sits right on a dynamically clamped bottom edge (tailgating cut)
        if ry2 < (frame_h - margin_px) and (ry2 - py2) <= 3:
            clipped_sides += 1

    if clipped_sides == 0:
        return 0.0
    return float(min(1.0, 0.45 * clipped_sides))


def compute_bimodal_geometry_score(w: int, h: int) -> float:
    """
    Bimodal 1-line / 2-line Sri Lankan plate geometry score S_geom in [0.05, 1.0]:
      - Mode 1 (single-line car/van/truck): peak AR ~ 4.0 (sigma = 1.15)
      - Mode 2 (two-line bike/3W/square)  : peak AR ~ 1.45 (sigma = 0.48)
    """
    ar = float(w) / max(float(h), 1.0)
    g1 = math.exp(-0.5 * ((ar - 4.0) / 1.15) ** 2)
    g2 = math.exp(-0.5 * ((ar - 1.45) / 0.48) ** 2)
    return float(max(0.05, min(1.0, max(g1, g2))))


def compute_composite_quality_q(
    crop_bgr: np.ndarray,
    plate_box: Tuple[int, int, int, int],
    det_conf: float,
    frame_w: int,
    frame_h: int,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[float, float, int, float, float, float]:
    """
    Upgraded Phase 5 Composite Quality Score Q in [0, 1].
    Returns: (Q, sharpness, area, glare_penalty, edge_penalty, geom_score)
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0, 0.0, 0, 1.0, 1.0, 0.0

    h, w = crop_bgr.shape[:2]
    area = int(w * h)
    sharpness = compute_plate_sharpness(crop_bgr)

    # Smooth normalized sub-scores in [0, 1]
    s_sharp = 1.0 - math.exp(-sharpness / 650.0)
    s_area = min(1.0, (float(max(1, area)) / 10500.0) ** 0.55)
    s_det = float(min(1.0, max(0.0, det_conf)))
    s_geom = compute_bimodal_geometry_score(w, h)

    p_glare = compute_glare_whiteout_penalty(crop_bgr)
    p_edge = compute_boundary_clipping_penalty(plate_box, frame_w, frame_h, roi_box=roi_box)

    q_base = 0.35 * s_sharp + 0.25 * s_area + 0.20 * s_det + 0.20 * s_geom
    q_final = q_base * (1.0 - 0.55 * p_glare) * (1.0 - 0.65 * p_edge)
    q_final = float(min(1.0, max(0.0, q_final)))
    return q_final, sharpness, area, p_glare, p_edge, s_geom


def update_bucketed_top3_buffer(
    buf: List[BufferedCrop],
    new_crop: BufferedCrop,
    min_crop_gap: int = 4,
    max_size: int = 3,
) -> bool:
    """
    Bucketed Peak-Picking Top-3 Buffer:
      - Ensures temporal diversity by keeping at most one peak crop within any
        `min_crop_gap` frame neighborhood.
      - Replaces an existing nearby crop only if the new crop has higher quality Q.
      - Otherwise inserts into Top-3 if better than the current lowest-quality crop.
    Returns True if buffer was updated.
    """
    min_gap = max(1, int(min_crop_gap))

    # 1. Check if new_crop falls within the temporal bucket of any existing crop
    for idx, existing in enumerate(buf):
        if abs(new_crop.frame_idx - existing.frame_idx) < min_gap:
            if new_crop.quality_score > existing.quality_score:
                buf[idx] = new_crop
                buf.sort(key=lambda c: c.quality_score, reverse=True)
                for r, c in enumerate(buf, 1):
                    c.rank = r
                return True
            return False

    # 2. Independent temporal bucket -> insert or replace weakest slot
    if len(buf) < max_size:
        buf.append(new_crop)
        buf.sort(key=lambda c: c.quality_score, reverse=True)
        for r, c in enumerate(buf, 1):
            c.rank = r
        return True

    if new_crop.quality_score > buf[-1].quality_score:
        buf[-1] = new_crop
        buf.sort(key=lambda c: c.quality_score, reverse=True)
        for r, c in enumerate(buf, 1):
            c.rank = r
        return True

    return False


# ==============================================================================
# STATIONARY SPATIAL LOCK CACHE (IoU >= 0.60 WITHIN 90s)
# ==============================================================================
class StationarySpatialLockCache:
    """
    Prevents duplicate OCR and duplicate logging when a vehicle sits stationary
    at a barrier gate and ByteTrack drops/reassigns a new track_id.
    """

    def __init__(self, iou_thresh: float = SPATIAL_LOCK_IOU_THRESH, ttl_sec: float = SPATIAL_LOCK_TTL_SEC):
        self.iou_thresh = iou_thresh
        self.ttl_sec = ttl_sec
        self.records: List[SpatialLockRecord] = []
        self.cache_hits: int = 0

    def prune(self, now_epoch: float):
        self.records = [r for r in self.records if (now_epoch - r.lock_epoch) <= self.ttl_sec]

    def add(self, rec: SpatialLockRecord):
        self.prune(rec.lock_epoch)
        # Update existing overlapping spatial slot if same plate or high IoU
        for idx, existing in enumerate(self.records):
            if existing.plate_number == rec.plate_number and compute_iou(existing.bbox, rec.bbox) >= 0.40:
                self.records[idx] = rec
                return
        self.records.append(rec)

    def match(self, bbox: Tuple[int, int, int, int], now_epoch: float) -> Optional[SpatialLockRecord]:
        self.prune(now_epoch)
        best_rec: Optional[SpatialLockRecord] = None
        best_iou = 0.0
        for rec in self.records:
            iou = compute_iou(bbox, rec.bbox)
            if iou >= self.iou_thresh and iou > best_iou:
                best_iou = iou
                best_rec = rec
        if best_rec is not None:
            self.cache_hits += 1
        return best_rec


# ==============================================================================
# PREPROCESSING & P75 INTERIOR LUMINANCE GATE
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
# SLOT-AWARE SRI LANKAN DMT GRAMMAR ENGINE & FUZZY LEVENSHTEIN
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


def slot_aware_repair_char(ch: str, expected_kind: str) -> Tuple[str, int]:
    """
    Slot-aware character repair for Sri Lankan DMT slots:
      - expected_kind == 'LETTER': converts digit lookalikes via DIGIT_TO_LETTER
      - expected_kind == 'DIGIT' : converts letter lookalikes via LETTER_TO_DIGIT
    """
    ch = ch.upper()
    if expected_kind == "LETTER":
        if "A" <= ch <= "Z":
            return ch, 0
        if ch in DIGIT_TO_LETTER:
            return DIGIT_TO_LETTER[ch], 1
        return "", 99
    else:
        if "0" <= ch <= "9":
            return ch, 0
        if ch in LETTER_TO_DIGIT:
            return LETTER_TO_DIGIT[ch], 1
        return "", 99


def parse_sri_lankan_dmt(raw_text: str) -> Tuple[str, bool, str, int, str]:
    """
    Slot-Aware Sri Lankan DMT Grammar Parser & Province Stripper:
      - Strips embedded province codes (WP, CP, SP, NP, EP, NW, NC, UP, SG) cleanly
        so 'WPQU2456' becomes embedded_prov='WP', plate='QU-2456'.
      - Modern 3-letter : [A-Z]{3}-\\d{4}
      - Modern 2-letter : [A-Z]{2}-\\d{4}
      - Old numeric     : \\d{2,3}-\\d{4} (1..99 or 100..309)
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
    engine_bonus = 0.04 if engine in ("FPO", "CONSENSUS") else 0.0
    mode_tiebreak = 0.01 if "REC" not in mode else 0.0
    return fmt_bonus + conf - edit_penalty + engine_bonus + mode_tiebreak


# ==============================================================================
# PRIMARY ENGINE: FAST-PLATE-OCR (cct-s-v1-global-model ONNX)
# ==============================================================================
def init_fast_plate_ocr(use_gpu: bool = False) -> Optional[object]:
    if not HAS_FAST_PLATE_OCR or LicensePlateRecognizer is None:
        print("[WARN] fast-plate-ocr is not installed. Primary ONNX OCR unavailable.")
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
    Fixed PlatePrediction NamedTuple unpacking:
    Checks hasattr(res, 'plate') BEFORE isinstance(res, tuple) so true per-character
    mean charprobs are extracted instead of falling back to a static 0.75.
    """
    if recognizer is None or img is None or img.size == 0:
        return "", 0.0
    try:
        res = recognizer.run(img, return_confidence=True)

        # 1. Direct PlatePrediction NamedTuple (MUST precede isinstance(res, tuple)!)
        if hasattr(res, "plate"):
            first_item = res
            first_conf = getattr(res, "charprobs", None)
        # 2. List of PlatePrediction objects
        elif isinstance(res, list) and len(res) > 0:
            first_item = res[0]
            first_conf = getattr(first_item, "charprobs", None)
        # 3. Legacy (plates, confidences) 2-tuple (only when res lacks .plate)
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

    if is_dark and inv_gray is not None:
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
        top_r = cv2.resize(
            top_band,
            (max(16, int(round(top_band.shape[1] * band_h / max(top_band.shape[0], 1)))), band_h),
            interpolation=cv2.INTER_CUBIC,
        )
        bot_r = cv2.resize(
            bot_band,
            (max(16, int(round(bot_band.shape[1] * band_h / max(bot_band.shape[0], 1)))), band_h),
            interpolation=cv2.INTER_CUBIC,
        )
        sep = np.full((band_h, 12), int(np.percentile(target_vis, 85)), dtype=np.uint8)
        stitched = np.hstack([top_r, sep, bot_r])
        eval_fpo_image(stitched, pol_use, "FPO-2L-CONCAT")

    return candidates


# ==============================================================================
# CONDITIONAL FALLBACK / TIEBREAKER ENGINE: EASYOCR (DISABLED UNDER --profile pi5)
# ==============================================================================
def run_readtext(
    reader: object,
    img: np.ndarray,
    allowlist: str = ALNUM_ALLOWLIST + "- ",
) -> Tuple[str, float]:
    if reader is None or img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        return "", 0.0
    padded = pad_for_ocr(img, pad=14)
    results = reader.readtext(  # type: ignore[attr-defined]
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
    reader: object,
    img: np.ndarray,
    allowlist: str = ALNUM_ALLOWLIST,
) -> Tuple[str, float]:
    if reader is None or img is None or img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        return "", 0.0
    padded = pad_for_ocr(img, pad=10)
    try:
        res = reader.recognize(  # type: ignore[attr-defined]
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
    reader: object,
    gray: np.ndarray,
    polarity: str,
    rank: int,
    p75_lum: float,
    crop_bgr: np.ndarray,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    _, w = gray.shape[:2]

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
    reader: object,
    top_strip: np.ndarray,
) -> List[Tuple[str, float, str, str]]:
    _, w = top_strip.shape[:2]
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
    reader: object,
    bot_strip: np.ndarray,
) -> List[Tuple[str, float, str]]:
    _, w = bot_strip.shape[:2]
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
    reader: object,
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
    reader: Optional[object],
    norm_gray: np.ndarray,
    inv_gray: Optional[np.ndarray],
    ar: float,
    p75_lum: float,
    rank: int,
    crop_bgr: np.ndarray,
) -> List[OCRCandidate]:
    candidates: List[OCRCandidate] = []
    if reader is None:
        return candidates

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
# VERTICAL-PROJECTION PROVINCE STAMP EXTRACTOR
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
    reader: Optional[object],
    bgr: np.ndarray,
    ar: float,
    p75_lum: float,
    preferred_polarity: str = "NORM",
) -> Tuple[str, float]:
    if reader is None or bgr is None or bgr.size == 0:
        return "", 0.0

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
# UPGRADE 4: MULTI-CROP CONSENSUS VOTING & POSITION-WISE ALIGNMENT TIEBREAKER
# ==============================================================================
def resolve_position_wise_consensus(
    crop_results: List[Tuple[OCRCandidate, float, np.ndarray, float]],
) -> Optional[Tuple[OCRCandidate, np.ndarray, float]]:
    """
    Position-wise character alignment tiebreaker when Top-3 crops have no exact
    2+ plate majority (e.g., 3 different single-character confusions across crops).
    Aligns prefix & 4-digit tail slots per DMT format group, applies slot-aware
    character voting weighted by (crop_quality * ocr_conf), and validates via
    Sri Lankan DMT grammar.
    """
    # Group valid candidates by (format_type, prefix_length)
    groups: Dict[Tuple[str, int], List[Tuple[OCRCandidate, float, np.ndarray, float]]] = defaultdict(list)
    for item in crop_results:
        cand = item[0]
        if not cand.is_valid or "-" not in cand.plate:
            continue
        pref, tail = cand.plate.split("-", 1)
        if len(tail) == 4 and 2 <= len(pref) <= 3:
            groups[(cand.format_type, len(pref))].append(item)

    if not groups:
        return None

    # Pick dominant format group by (member_count, total weighted score)
    best_group_key = max(
        groups.keys(),
        key=lambda k: (len(groups[k]), sum(c.score * max(0.2, q) for c, q, _, _ in groups[k])),
    )
    members = groups[best_group_key]
    if len(members) < 2:
        return None

    fmt, pref_len = best_group_key
    pref_kind = "DIGIT" if fmt == "OLD_NUM" else "LETTER"

    # Vote per character slot
    aligned_pref_chars: List[str] = []
    aligned_tail_chars: List[str] = []
    slot_agreements: List[float] = []

    for pos in range(pref_len):
        slot_weights: Dict[str, float] = defaultdict(float)
        total_w = 0.0
        for cand, q_score, _, _ in members:
            pref, _ = cand.plate.split("-", 1)
            ch_rep, edit_c = slot_aware_repair_char(pref[pos], pref_kind)
            if not ch_rep:
                continue
            w = max(0.15, q_score) * max(0.15, cand.conf) * (1.05 if cand.engine == "FPO" else 1.0)
            if edit_c > 0:
                w *= 0.85
            slot_weights[ch_rep] += w
            total_w += w
        if not slot_weights:
            return None
        win_ch = max(slot_weights.keys(), key=lambda ch: slot_weights[ch])
        aligned_pref_chars.append(win_ch)
        slot_agreements.append(slot_weights[win_ch] / max(total_w, 1e-6))

    for pos in range(4):
        slot_weights = defaultdict(float)
        total_w = 0.0
        for cand, q_score, _, _ in members:
            _, tail = cand.plate.split("-", 1)
            ch_rep, edit_c = slot_aware_repair_char(tail[pos], "DIGIT")
            if not ch_rep:
                continue
            w = max(0.15, q_score) * max(0.15, cand.conf) * (1.05 if cand.engine == "FPO" else 1.0)
            if edit_c > 0:
                w *= 0.85
            slot_weights[ch_rep] += w
            total_w += w
        if not slot_weights:
            return None
        win_ch = max(slot_weights.keys(), key=lambda ch: slot_weights[ch])
        aligned_tail_chars.append(win_ch)
        slot_agreements.append(slot_weights[win_ch] / max(total_w, 1e-6))

    reconstructed_raw = "".join(aligned_pref_chars) + "".join(aligned_tail_chars)
    plate, is_valid, final_fmt, edits, prov = parse_sri_lankan_dmt(reconstructed_raw)
    if not is_valid:
        return None

    # Use sharpest/highest-scoring supporting crop as visual reference
    ref_cand, _, ref_bgr, ref_ar = max(members, key=lambda it: it[0].score * max(0.2, it[1]))
    mean_agreement = float(np.mean(slot_agreements))
    mean_member_conf = float(np.mean([it[0].conf for it in members]))
    # Blend member confidence with slot agreement
    consensus_conf = float(min(0.99, max(0.0, mean_member_conf * (0.75 + 0.25 * mean_agreement))))
    consensus_score = compute_candidate_score(True, final_fmt, consensus_conf, edits, "CONSENSUS", "POS-ALIGN")

    # Inherit embedded province if any supporting member detected one
    emb_prov = prov or next((it[0].embedded_prov for it in members if it[0].embedded_prov), "")

    consensus_cand = OCRCandidate(
        plate=plate,
        is_valid=True,
        format_type=final_fmt,
        conf=consensus_conf,
        score=consensus_score,
        raw_text=f"ALIGN({','.join(it[0].plate for it in members)})",
        engine="CONSENSUS",
        polarity=ref_cand.polarity,
        mode="POS-ALIGN",
        edit_cost=edits,
        embedded_prov=emb_prov,
        rank=ref_cand.rank,
        p75_lum=ref_cand.p75_lum,
        crop_bgr=ref_bgr,
    )
    return consensus_cand, ref_bgr, ref_ar


def evaluate_vehicle_top3_phase5(
    fpo_recognizer: Optional[object],
    easy_reader: Optional[object],
    job: OCRJob,
    fast_consensus: bool = False,
) -> Tuple[OCRCandidate, str, float, int]:
    """
    Phase 5 Multi-Crop Consensus Evaluator:
      - Stage 1 (Primary): fast-plate-ocr (cct-s-v1-global-model ONNX) across ALL
        Top-3 crops (NO single-crop early exit; --fast-consensus only skips Crop 3
        if Crops 1 & 2 agree identically with high confidence).
      - Stage 2 (Conditional Fallback/Tiebreaker): EasyOCR ONLY if enabled and Stage 1
        failed to reach valid high-confidence consensus.
      - Stage 3 (Consensus & Alignment): Exact multi-crop majority voting, falling back
        to position-wise character alignment tiebreaker with slot-aware DMT repair.
      - Stage 4 (Province): Embedded prefix + EasyOCR vertical-projection ROI stamp
        (gracefully skips ROI EasyOCR stamp when --disable-easyocr / --profile pi5).
    """
    preprocessed_crops = []
    for idx, buf_crop in enumerate(job.crops[:3], 1):
        bgr = buf_crop.crop_bgr
        if bgr is None or bgr.size == 0:
            continue
        deskewed_bgr, norm_gray, inv_gray, ar, p75_lum = preprocess_plate(
            bgr, vehicle_class=job.vehicle_class, target_h=96
        )
        preprocessed_crops.append((idx, buf_crop.quality_score, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum))

    if not preprocessed_crops:
        empty = OCRCandidate("", False, "INVALID", 0.0, 0.0, "", "FPO", "NORM", "NONE", 99, "", 1, 180.0, None)
        return empty, "", 0.0, 0

    per_crop_candidates: Dict[int, List[OCRCandidate]] = defaultdict(list)
    evaluated_indices: List[int] = []

    # STAGE 1: fast-plate-ocr across Top-3 crops (NO single-crop early exit)
    if fpo_recognizer is not None:
        for idx, (rk, q_score, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum) in enumerate(preprocessed_crops):
            evaluated_indices.append(idx)
            fpo_cands = run_fpo_crop_pass(
                fpo_recognizer, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum, rk, bgr
            )
            per_crop_candidates[idx].extend(fpo_cands)

            # Optional Pi 5 speed optimization: still requires 2-crop identical agreement
            if fast_consensus and idx == 1 and len(preprocessed_crops) > 2:
                r1_cands = per_crop_candidates.get(0, [])
                r2_cands = per_crop_candidates.get(1, [])
                r1_best = max(r1_cands, key=lambda c: c.score) if r1_cands else None
                r2_best = max(r2_cands, key=lambda c: c.score) if r2_cands else None
                if (
                    r1_best and r2_best
                    and r1_best.is_valid and r2_best.is_valid
                    and r1_best.plate == r2_best.plate
                    and r1_best.edit_cost == 0 and r2_best.edit_cost == 0
                    and min(r1_best.conf, r2_best.conf) >= FAST_CONSENSUS_MIN_CONF
                ):
                    break

    stage1_best_per_crop = [
        max(per_crop_candidates[i], key=lambda c: c.score)
        for i in evaluated_indices
        if per_crop_candidates[i]
    ]
    stage1_valid_plates = [c.plate for c in stage1_best_per_crop if c.is_valid and c.plate]
    stage1_valid_counts = Counter(stage1_valid_plates)
    stage1_best = max(stage1_best_per_crop, key=lambda c: c.score) if stage1_best_per_crop else None
    has_fpo_consensus = bool(stage1_valid_counts and stage1_valid_counts.most_common(1)[0][1] >= 2)
    has_stage1_disagreement = len(set(stage1_valid_plates)) >= 2 and not has_fpo_consensus

    # STAGE 2: Conditional EasyOCR fallback/tiebreaker (only if EasyOCR is enabled)
    need_easy_fallback = (
        easy_reader is not None
        and (
            fpo_recognizer is None
            or stage1_best is None
            or (not stage1_best.is_valid)
            or has_stage1_disagreement
            or (stage1_best.conf < FPO_SUFFICIENT_CONF and not has_fpo_consensus)
        )
    )

    if need_easy_fallback:
        for idx, (rk, q_score, bgr, deskewed_bgr, norm_gray, inv_gray, ar, p75_lum) in enumerate(preprocessed_crops):
            if idx not in evaluated_indices:
                evaluated_indices.append(idx)
            easy_cands = run_easy_crop_pass(
                easy_reader, norm_gray, inv_gray, ar, p75_lum, rk, bgr
            )
            per_crop_candidates[idx].extend(easy_cands)

    # STAGE 3: Multi-Crop Consensus Voting + Position-Wise Alignment Tiebreaker
    crop_results: List[Tuple[OCRCandidate, float, np.ndarray, float]] = []
    for idx in sorted(evaluated_indices):
        rk, q_score, bgr, _, _, _, ar, p75_lum = preprocessed_crops[idx]
        cands = per_crop_candidates[idx]
        if cands:
            best_c = max(cands, key=lambda c: c.score)
        else:
            best_c = OCRCandidate("", False, "INVALID", 0.0, 0.0, "", "FPO", "NORM", "NONE", 99, "", rk, p75_lum, bgr)
        crop_results.append((best_c, q_score, bgr, ar))

    valid_counts = Counter(c.plate for c, _, _, _ in crop_results if c.is_valid and c.plate)
    top_plate_votes = valid_counts.most_common(1)[0][1] if valid_counts else 0

    if top_plate_votes >= 2:
        # Exact multi-crop consensus majority
        def fused_score(item: Tuple[OCRCandidate, float, np.ndarray, float]) -> float:
            cand, q_s, _, _ = item
            v = valid_counts.get(cand.plate, 0) if cand.is_valid else 0
            return cand.score + 0.35 * max(0, v - 1) + 0.12 * q_s

        winner_idx = max(range(len(crop_results)), key=lambda i: fused_score(crop_results[i]))
        winner, _, win_bgr, win_ar = crop_results[winner_idx]
        votes = valid_counts.get(winner.plate, 1)

        # Calibrate consensus confidence from agreeing crops
        agree_confs = [c.conf for c, _, _, _ in crop_results if c.is_valid and c.plate == winner.plate]
        if len(agree_confs) >= 2:
            calibrated_conf = float(min(0.99, 0.55 * max(agree_confs) + 0.45 * float(np.mean(agree_confs))))
            winner = OCRCandidate(
                plate=winner.plate,
                is_valid=winner.is_valid,
                format_type=winner.format_type,
                conf=calibrated_conf,
                score=winner.score,
                raw_text=winner.raw_text,
                engine=winner.engine,
                polarity=winner.polarity,
                mode=winner.mode,
                edit_cost=winner.edit_cost,
                embedded_prov=winner.embedded_prov,
                rank=winner.rank,
                p75_lum=winner.p75_lum,
                crop_bgr=win_bgr,
            )
    else:
        # No exact 2+ majority -> attempt position-wise character alignment tiebreaker
        aligned_res = resolve_position_wise_consensus(crop_results)

        def single_fused_score(item: Tuple[OCRCandidate, float, np.ndarray, float]) -> float:
            cand, q_s, _, _ = item
            return cand.score + 0.15 * q_s

        best_single_idx = max(range(len(crop_results)), key=lambda i: single_fused_score(crop_results[i]))
        best_single, _, best_single_bgr, best_single_ar = crop_results[best_single_idx]

        if aligned_res is not None and aligned_res[0].is_valid:
            aligned_cand, aligned_bgr, aligned_ar = aligned_res
            # Prefer position-wise consensus when crops disagreed and aligned plate is competitive
            if (not best_single.is_valid) or (aligned_cand.score + 0.08 >= best_single.score):
                winner, win_bgr, win_ar = aligned_cand, aligned_bgr, aligned_ar
                votes = sum(1 for c, _, _, _ in crop_results if c.is_valid)
            else:
                winner, win_bgr, win_ar = best_single, best_single_bgr, best_single_ar
                votes = 1 if winner.is_valid else 0
        else:
            winner, win_bgr, win_ar = best_single, best_single_bgr, best_single_ar
            votes = 1 if winner.is_valid else 0

    # STAGE 4: Province Extraction (embedded prefix + optional EasyOCR ROI stamp)
    prov_votes: Dict[str, List[float]] = defaultdict(list)
    for cand, _, _, _ in crop_results:
        if cand.embedded_prov in PROVINCE_CODES and cand.embedded_prov != "EP" and cand.conf >= 0.65:
            prov_votes[cand.embedded_prov].append(cand.conf * 0.95)
    if winner.embedded_prov in PROVINCE_CODES and winner.embedded_prov != "EP" and winner.conf >= 0.65:
        prov_votes[winner.embedded_prov].append(winner.conf * 0.96)

    if easy_reader is not None:
        p_code, p_conf = extract_province_stamp(
            easy_reader, win_bgr, win_ar, winner.p75_lum, preferred_polarity=winner.polarity
        )
        if p_code and p_conf >= PROVINCE_MIN_CONF:
            prov_votes[p_code].append(p_conf)
        elif len(crop_results) > 1:
            for cand, _, bgr, ar in crop_results:
                if bgr is win_bgr:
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
    """
    Maintains active 'Vehicles Inside' state, Entry-Exit Fuzzy Levenshtein (<=1 edit)
    Re-Identification, Dwell-Time calculation, strict DMT-valid + 0.62 unverified
    confidence gating (evaluated AFTER EXIT fuzzy Re-ID), 45s deduplication,
    and SQLite + CSV logging.
    """

    def __init__(
        self,
        output_dir: Path,
        dedup_window_sec: float = 45.0,
        unverified_min_conf: float = 0.62,
    ):
        self.output_dir = output_dir
        self.crops_dir = output_dir / "crops"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.output_dir / "lpr_events.db"
        self.csv_path = self.output_dir / "live_lpr_log.csv"
        self.dedup_window_sec = dedup_window_sec
        self.unverified_min_conf = unverified_min_conf
        self.lock = threading.RLock()

        # In-memory state
        self.active_inside: Dict[str, InsideVehicle] = {}
        self.recent_plate_dir_ts: Dict[Tuple[str, str], float] = {}
        self.events_history: List[dict] = []
        self.latest_plate_info: Optional[dict] = None
        self.latest_plate_jpeg: Optional[bytes] = None

        # Aggregate metrics
        self.total_entries = 0
        self.total_exits = 0
        self.matched_round_trips = 0
        self.exact_matches = 0
        self.fuzzy_matches = 0
        self.suppressed_invalid_count = 0
        self.suppressed_low_conf_count = 0
        self.suppressed_dup_count = 0
        self.province_count = 0
        self.valid_confs: List[float] = []
        self.dwell_times_sec: List[float] = []
        self.ocr_latencies_ms: List[float] = []

        # Web-layer wiring
        self.bound_port: Optional[int] = None
        self.ws_broadcast_callback: Optional[Callable[[dict], None]] = None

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

    def set_bound_port(self, port: int) -> None:
        self.bound_port = port

    def set_broadcast_callback(self, callback: Optional[Callable[[dict], None]]) -> None:
        self.ws_broadcast_callback = callback

    def map_event_to_api(self, ev: dict) -> dict:
        """
        Maps an internal lpr_events dict into the EXACT VehicleEvent JSON schema
        expected by the frontend (0-100 confidence scale, absolute crop_image URL,
        'Not Registered' / 'Unverified').
        """
        port = self.bound_port if self.bound_port else 8000
        full_plate = ev.get("full_plate") or ev.get("plate_number") or "UNKNOWN"
        timestamp = ev.get("timestamp", "") or ""
        time_only = timestamp.split(" ")[-1] if timestamp else ""
        crop_path = ev.get("crop_path") or ""
        crop_image = f"http://localhost:{port}/crops/{crop_path}" if crop_path else None
        conf = ev.get("ocr_conf", 0.0) or 0.0

        return {
            "id": f"EVT-{int(ev.get('event_id', 0)):04d}",
            "plate": full_plate,
            "time": time_only,
            "camera": "CAM-01 · Main Gate",
            "device": f"Track #{ev.get('track_id')} · {ev.get('vehicle_class')}",
            "confidence": round(float(conf) * 100.0, 1),
            "direction": ev.get("direction", "UNKNOWN"),
            "registration": "Not Registered",
            "authorization": "Unverified",
            "crop_image": crop_image,
        }

    def get_events_api_list(self) -> List[dict]:
        with self.lock:
            snapshot = list(reversed(self.events_history))
        return [self.map_event_to_api(ev) for ev in snapshot]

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
        """
        Matches EXIT plate against active_inside vehicles:
          1. Exact match (edit_distance = 0)
          2. Fuzzy Levenshtein match (edit_distance <= 1) on alphanumeric string
        """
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
    ) -> Tuple[Optional[dict], str]:
        """
        Returns (event_dict_or_None, status_tag):
          - ("LOCKED")            : Validated, persisted, and broadcast.
          - ("SUPPRESSED_DUP")    : Deduplicated within dedup_window_sec.
          - ("REJECTED_INVALID")  : Failed strict Sri Lankan DMT grammar gate.
          - ("REJECTED_LOW_CONF") : Unverified read below unverified_min_conf (0.62).
        Note: The 0.62 unverified confidence gate is evaluated strictly AFTER
        EXIT fuzzy Re-ID so known inside vehicles are never dropped on exit.
        """
        with self.lock:
            self.ocr_latencies_ms.append(latency_ms)

            plate_str = winner.plate if winner.plate else clean_alnum(winner.raw_text)
            matched_inside: Optional[InsideVehicle] = None
            fuzzy_matched = False
            edit_dist = 0

            # 1. EXIT fuzzy Levenshtein (<= 1 edit) Re-ID evaluated FIRST
            if job.direction == "EXIT" and len(clean_alnum(plate_str)) >= 6:
                matched_inside, fuzzy_matched, edit_dist = self._find_matching_entry(plate_str)
                if matched_inside is not None:
                    plate_str = matched_inside.plate_number
                    if not province and matched_inside.province:
                        province = matched_inside.province

            # 2. STRICT DMT-VALID GATE (bypassed only if matched to an active inside vehicle)
            if not winner.is_valid and matched_inside is None:
                self.suppressed_invalid_count += 1
                return None, "REJECTED_INVALID"

            # 3. 0.62 UNVERIFIED CONFIDENCE GATE (evaluated AFTER EXIT fuzzy Re-ID)
            if matched_inside is None and winner.conf < self.unverified_min_conf:
                self.suppressed_low_conf_count += 1
                return None, "REJECTED_LOW_CONF"

            # 4. 45-SECOND TEMPORAL DEDUPLICATION
            dedup_key = (clean_alnum(plate_str), job.direction)
            last_seen_ts = self.recent_plate_dir_ts.get(dedup_key)
            if last_seen_ts is not None and (job.event_epoch - last_seen_ts) < self.dedup_window_sec:
                self.suppressed_dup_count += 1
                return None, "SUPPRESSED_DUP"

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

            if self.ws_broadcast_callback is not None:
                try:
                    self.ws_broadcast_callback(self.map_event_to_api(event_dict))
                except Exception as exc:
                    print(f"[WARN] WebSocket broadcast failed: {exc}")

            return event_dict, "LOCKED"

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
# LIVE DARK-MODE WEB DASHBOARD (MJPEG /video_feed + JSON /api/state)
# ==============================================================================
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EdgeAI Sri Lankan LPR & Dwell-Time Console (Phase 5)</title>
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
      <h1>EdgeAI Sri Lankan ANPR &amp; Dwell-Time Console (Phase 5)</h1>
      <p id="pipelineMeta">Initializing Phase 5 Gate &amp; Edge Consensus Pipeline...</p>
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
        <span class="card-title">Foreground Focal Zone &amp; Dual-Trigger Barrier Locking</span>
        <span class="card-meta" id="fpsBadge">FPS: --</span>
      </div>
      <div class="video-box">
        <img src="/video_feed" alt="Live ANPR Stream">
      </div>
    </div>

    <div class="right-col">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Latest Locked Plate (DMT-Verified)</span>
          <span class="card-meta" id="latestTime">Waiting for plate lock...</span>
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
      document.getElementById('fpsBadge').textContent =
        `FPS: ${data.pipeline.fps.toFixed(1)} | OCR Queue: ${data.pipeline.ocr_queue}`;
      document.getElementById('pipelineMeta').textContent =
        `Source: ${data.pipeline.source_name} | Profile: ${data.pipeline.profile || 'pc'} | Zone: Y=${data.pipeline.zone_min.toFixed(3)}..${data.pipeline.zone_max.toFixed(3)}`;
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


# ==============================================================================
# MINIMAL RFC 6455 WEBSOCKET FRAMING (STANDARD LIBRARY ONLY)
# ==============================================================================
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _compute_ws_accept_key(sec_websocket_key: str) -> str:
    digest = hashlib.sha1((sec_websocket_key + _WS_GUID).encode("utf-8")).digest()
    return base64.b64encode(digest).decode("utf-8")


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = b""
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except (ConnectionResetError, OSError):
            return None
        if not chunk:
            return None
        buf += chunk
    return buf


def _read_ws_frame(sock: socket.socket) -> Optional[Tuple[int, bytes]]:
    header = _recv_exact(sock, 2)
    if header is None:
        return None

    b0, b1 = header[0], header[1]
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    payload_len = b1 & 0x7F

    if payload_len == 126:
        ext = _recv_exact(sock, 2)
        if ext is None:
            return None
        payload_len = struct.unpack(">H", ext)[0]
    elif payload_len == 127:
        ext = _recv_exact(sock, 8)
        if ext is None:
            return None
        payload_len = struct.unpack(">Q", ext)[0]

    mask_key = None
    if masked:
        mask_key = _recv_exact(sock, 4)
        if mask_key is None:
            return None

    payload = b""
    if payload_len > 0:
        payload = _recv_exact(sock, payload_len)
        if payload is None:
            return None
        if masked and mask_key:
            payload = bytes(byte ^ mask_key[i % 4] for i, byte in enumerate(payload))

    return opcode, payload


def _build_ws_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    if isinstance(payload, str):
        payload = payload.encode("utf-8")

    header = bytes([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header += bytes([length])
    elif length < 65536:
        header += bytes([126]) + struct.pack(">H", length)
    else:
        header += bytes([127]) + struct.pack(">Q", length)
    return header + payload


class SharedWebState:
    def __init__(self, state_manager: EventStateManager, mjpeg_fps: float = 15.0):
        self.state_manager = state_manager
        self.mjpeg_fps = max(1.0, float(mjpeg_fps))
        self.frame_lock = threading.Lock()
        self.latest_mjpeg_frame: Optional[bytes] = None
        self.last_encode_ts: float = 0.0
        self.current_epoch: float = time.time()
        self.pipeline_stats: dict = {
            "fps": 0.0,
            "ocr_queue": 0,
            "source_name": "",
            "profile": "pc",
            "zone_min": 0.580,
            "zone_max": 0.880,
            "status": "INITIALIZING",
        }

        # RFC 6455 WebSocket clients: {raw socket -> per-socket send lock}
        self.ws_clients: Dict[socket.socket, threading.Lock] = {}
        self.ws_clients_lock = threading.Lock()

    def update_frame(self, bgr_frame: np.ndarray, current_epoch: float, stats: dict):
        now = time.time()
        min_interval = 1.0 / self.mjpeg_fps
        should_encode = (now - self.last_encode_ts) >= min_interval or self.latest_mjpeg_frame is None

        encoded_bytes: Optional[bytes] = None
        if should_encode:
            h, w = bgr_frame.shape[:2]
            if w > 1280:
                scale = 1280.0 / float(w)
                disp = cv2.resize(bgr_frame, (1280, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            else:
                disp = bgr_frame

            ok, enc = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                encoded_bytes = enc.tobytes()

        with self.frame_lock:
            if encoded_bytes is not None:
                self.latest_mjpeg_frame = encoded_bytes
                self.last_encode_ts = now
            self.current_epoch = current_epoch
            self.pipeline_stats = stats

    def get_frame(self) -> Optional[bytes]:
        with self.frame_lock:
            return self.latest_mjpeg_frame

    def add_ws_client(self, sock: socket.socket, send_lock: threading.Lock) -> None:
        with self.ws_clients_lock:
            self.ws_clients[sock] = send_lock

    def remove_ws_client(self, sock: socket.socket) -> None:
        with self.ws_clients_lock:
            self.ws_clients.pop(sock, None)

    def ws_client_count(self) -> int:
        with self.ws_clients_lock:
            return len(self.ws_clients)

    def broadcast_event(self, event_payload: dict) -> None:
        try:
            frame = _build_ws_frame(json.dumps(event_payload).encode("utf-8"), opcode=0x1)
        except (TypeError, ValueError):
            return

        with self.ws_clients_lock:
            clients_snapshot = list(self.ws_clients.items())

        dead_sockets = []
        for sock, send_lock in clients_snapshot:
            try:
                with send_lock:
                    sock.sendall(frame)
            except OSError:
                dead_sockets.append(sock)

        if dead_sockets:
            with self.ws_clients_lock:
                for sock in dead_sockets:
                    self.ws_clients.pop(sock, None)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_web_server(web_state: SharedWebState, preferred_port: int = 8000) -> Tuple[ThreadingHTTPServer, int]:
    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _handle_websocket(self):
            upgrade_hdr = (self.headers.get("Upgrade") or "").strip().lower()
            ws_key = (self.headers.get("Sec-WebSocket-Key") or "").strip()
            if upgrade_hdr != "websocket" or not ws_key:
                self.send_error(400, "Invalid WebSocket handshake")
                return

            accept_key = _compute_ws_accept_key(ws_key)
            handshake = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept_key}\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "\r\n"
            ).encode("utf-8")

            sock = self.connection
            send_lock = threading.Lock()
            try:
                with send_lock:
                    sock.sendall(handshake)
            except OSError:
                return

            web_state.add_ws_client(sock, send_lock)
            try:
                while True:
                    res = _read_ws_frame(sock)
                    if res is None:
                        break
                    opcode, payload = res
                    if opcode == 0x8:  # Close
                        try:
                            with send_lock:
                                sock.sendall(_build_ws_frame(b"", opcode=0x8))
                        except OSError:
                            pass
                        break
                    elif opcode == 0x9:  # Ping -> Pong
                        try:
                            with send_lock:
                                sock.sendall(_build_ws_frame(payload, opcode=0xA))
                        except OSError:
                            break
            finally:
                web_state.remove_ws_client(sock)
                self.close_connection = True

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/ws":
                self._handle_websocket()
                return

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

            elif path == "/api/events":
                payload = web_state.state_manager.get_events_api_list()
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
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_error(404, "Crop image not found")

            elif path == "/video_feed":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                frame_interval = 1.0 / max(1.0, web_state.mjpeg_fps)
                try:
                    while True:
                        t0 = time.time()
                        jpg = web_state.get_frame()
                        if jpg is not None:
                            chunk = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        elapsed = time.time() - t0
                        sleep_s = frame_interval - elapsed
                        if sleep_s > 0.005:
                            time.sleep(sleep_s)
                        else:
                            time.sleep(0.005)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass

            else:
                self.send_error(404, "Endpoint not found")

    server: Optional[ThreadingHTTPServer] = None
    bound_port = preferred_port
    for port_try in range(preferred_port, preferred_port + 15):
        try:
            server = ReusableThreadingHTTPServer(("0.0.0.0", port_try), DashboardHandler)
            bound_port = port_try
            break
        except OSError:
            continue

    if server is None:
        raise RuntimeError(f"Unable to bind web server on ports {preferred_port}..{preferred_port + 14}")

    t = threading.Thread(target=server.serve_forever, name="LPRWebServer", daemon=True)
    t.start()
    return server, bound_port


# ==============================================================================
# ASYNC OCR WORKER THREAD
# ==============================================================================
class AsyncOCRWorker:
    """
    Runs Phase 5 Multi-Crop Consensus OCR (fast-plate-ocr primary + conditional
    EasyOCR fallback/tiebreaker) off the video thread so detection & tracking
    stay real-time. Posts OCRFeedback back to the main tracking loop to drive
    the 5-state lifecycle & Controlled Single-Retry Guardrail.
    """

    def __init__(
        self,
        fpo_recognizer: Optional[object],
        easy_reader: Optional[object],
        state_manager: EventStateManager,
        fast_consensus: bool = False,
        max_queue_size: int = 32,
    ):
        self.fpo_recognizer = fpo_recognizer
        self.easy_reader = easy_reader
        self.state_manager = state_manager
        self.fast_consensus = fast_consensus

        self.job_queue: queue.Queue[Optional[OCRJob]] = queue.Queue(maxsize=max_queue_size)
        self.feedback_queue: queue.Queue[OCRFeedback] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker_loop, name="AsyncOCRWorker", daemon=True)
        self._thread.start()

        # Counters for summary diagnostics
        self.jobs_processed = 0
        self.retry_rescues = 0

    def submit(self, job: OCRJob) -> bool:
        try:
            self.job_queue.put_nowait(job)
            return True
        except queue.Full:
            print(f"[WARN] OCR queue full; dropping job for Track #{job.track_id}")
            return False

    def qsize(self) -> int:
        return self.job_queue.qsize()

    def drain_feedback(self) -> List[OCRFeedback]:
        items: List[OCRFeedback] = []
        while True:
            try:
                items.append(self.feedback_queue.get_nowait())
            except queue.Empty:
                break
        return items

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                job = self.job_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if job is None:
                self.job_queue.task_done()
                break

            t0 = time.perf_counter()
            try:
                winner, province, _, votes = evaluate_vehicle_top3_phase5(
                    self.fpo_recognizer,
                    self.easy_reader,
                    job,
                    fast_consensus=self.fast_consensus,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                event_dict, status_tag = self.state_manager.register_ocr_result(
                    job, winner, province, latency_ms
                )
                self.jobs_processed += 1

                if status_tag == "LOCKED" and event_dict is not None:
                    if job.retry_attempt > 0:
                        self.retry_rescues += 1
                    fuzzy_str = f" [FUZZY d={event_dict['edit_distance']}]" if event_dict["fuzzy_matched"] else ""
                    dwell_str = f" | Dwell={event_dict['dwell_time_fmt']}" if event_dict["dwell_time_fmt"] != "--" else ""
                    print(
                        f"[LOCK] Track #{job.track_id:03d} ({job.trigger_reason}, retry={job.retry_attempt}) "
                        f"-> {event_dict['direction']:<5s} | {event_dict['full_plate']:<12s} "
                        f"| Conf={event_dict['ocr_conf']*100:5.1f}% | Votes={votes} "
                        f"| Eng={winner.engine}/{winner.mode} | {latency_ms:.0f}ms{fuzzy_str}{dwell_str}"
                    )
                    self.feedback_queue.put(
                        OCRFeedback(
                            track_id=job.track_id,
                            status="LOCKED",
                            plate_number=event_dict["plate_number"],
                            full_plate=event_dict["full_plate"],
                            direction=job.direction,
                            conf=float(event_dict["ocr_conf"]),
                            trigger_reason=job.trigger_reason,
                            event_epoch=job.event_epoch,
                            vehicle_bbox=job.vehicle_bbox,
                            vehicle_class=job.vehicle_class,
                        )
                    )
                elif status_tag == "SUPPRESSED_DUP":
                    plate_clean = winner.plate if winner.plate else clean_alnum(winner.raw_text)
                    self.feedback_queue.put(
                        OCRFeedback(
                            track_id=job.track_id,
                            status="SUPPRESSED_DUP",
                            plate_number=plate_clean,
                            full_plate=f"{province} {plate_clean}".strip(),
                            direction=job.direction,
                            conf=winner.conf,
                            trigger_reason=job.trigger_reason,
                            event_epoch=job.event_epoch,
                            vehicle_bbox=job.vehicle_bbox,
                            vehicle_class=job.vehicle_class,
                        )
                    )
                else:
                    print(
                        f"[{status_tag}] Track #{job.track_id:03d} ({job.trigger_reason}, retry={job.retry_attempt}) "
                        f"| raw='{winner.raw_text}' parsed='{winner.plate}' conf={winner.conf*100:.1f}% ({latency_ms:.0f}ms)"
                    )
                    self.feedback_queue.put(
                        OCRFeedback(
                            track_id=job.track_id,
                            status=status_tag,
                            plate_number=winner.plate,
                            full_plate=winner.plate,
                            direction=job.direction,
                            conf=winner.conf,
                            trigger_reason=job.trigger_reason,
                            event_epoch=job.event_epoch,
                            vehicle_bbox=job.vehicle_bbox,
                            vehicle_class=job.vehicle_class,
                        )
                    )
            except Exception as exc:
                print(f"[ERROR] OCR worker failed on Track #{job.track_id}: {exc}")
                self.feedback_queue.put(
                    OCRFeedback(
                        track_id=job.track_id,
                        status="REJECTED_INVALID",
                        plate_number="",
                        full_plate="",
                        direction=job.direction,
                        conf=0.0,
                        trigger_reason=job.trigger_reason,
                        event_epoch=job.event_epoch,
                        vehicle_bbox=job.vehicle_bbox,
                        vehicle_class=job.vehicle_class,
                    )
                )
            finally:
                self.job_queue.task_done()

    def stop_and_drain(self):
        self.job_queue.join()
        self._stop_event.set()
        try:
            self.job_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


# ==============================================================================
# HUD & VISUALIZATION OVERLAY
# ==============================================================================
def draw_phase5_overlay(
    frame: np.ndarray,
    zone_min: float,
    zone_max: float,
    active_tracks: Dict[int, VehicleTrackState],
    visible_tids: List[int],
    frame_plates: Dict[int, List[Tuple[int, int, int, int, float, float]]],
    fps: float,
    profile: str,
    inside_count: int,
    ocr_qsize: int,
    status_str: str,
) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]

    zy1 = int(round(h * zone_min))
    zy2 = int(round(h * zone_max))

    # Subtle focal zone tint
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, zy1), (w, zy2), (240, 180, 30), -1)
    cv2.addWeighted(overlay, 0.08, vis, 0.92, 0, vis)
    cv2.line(vis, (0, zy1), (w, zy1), (0, 220, 255), 2)
    cv2.line(vis, (0, zy2), (w, zy2), (0, 220, 255), 2)
    cv2.putText(
        vis,
        f"FOCAL ZONE ({zone_min:.2f}..{zone_max:.2f})",
        (14, max(24, zy1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )

    state_colors = {
        STATE_OUTSIDE_ZONE: (150, 150, 150),
        STATE_COLLECTING: (0, 215, 255),
        STATE_OCR_PENDING: (0, 140, 255),
        STATE_LOCKED: (80, 220, 80),
        STATE_EXPIRED: (90, 90, 200),
    }

    for tid in visible_tids:
        st = active_tracks.get(tid)
        if st is None:
            continue
        x1, y1, x2, y2 = st.last_bbox
        color = state_colors.get(st.lifecycle, (200, 200, 200))
        thickness = 3 if st.lifecycle in (STATE_COLLECTING, STATE_LOCKED) else 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        # Lower-third anchor point (y1 + 0.85 * h)
        ax, ay = lower_third_anchor(st.last_bbox)
        cv2.circle(vis, (int(round(ax)), int(round(ay))), 5, color, -1)

        if st.lifecycle == STATE_LOCKED and st.locked_plate:
            cache_tag = " [CACHE]" if st.locked_via_cache else ""
            label = f"#{tid} {st.vehicle_class} | {st.locked_plate} ({st.direction}){cache_tag}"
        elif st.lifecycle == STATE_COLLECTING:
            best_q = st.top3_crops[0].quality_score if st.top3_crops else 0.0
            r_tag = f" R{st.retry_count}" if st.retry_count > 0 else ""
            label = f"#{tid} {st.vehicle_class} [COLL {len(st.top3_crops)}/3 Q={best_q:.2f}{r_tag}]"
        elif st.lifecycle == STATE_OCR_PENDING:
            label = f"#{tid} {st.vehicle_class} [OCR_PENDING]"
        else:
            label = f"#{tid} {st.vehicle_class} [{st.lifecycle}]"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(th + 8, y1 - 6)
        cv2.rectangle(vis, (x1, ly - th - 6), (x1 + tw + 8, ly + 4), (15, 20, 30), -1)
        cv2.putText(vis, label, (x1 + 4, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        # Draw assigned plate boxes + Q score
        for px1, py1, px2, py2, pconf, q_val in frame_plates.get(tid, []):
            cv2.rectangle(vis, (px1, py1), (px2, py2), (50, 255, 180), 2)
            cv2.putText(
                vis,
                f"Q={q_val:.2f}",
                (px1, max(18, py1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (50, 255, 180),
                1,
                cv2.LINE_AA,
            )

    # Top HUD bar
    hud_text = (
        f"PHASE 5 [{profile.upper()}] | FPS: {fps:4.1f} | INSIDE: {inside_count} "
        f"| OCR_Q: {ocr_qsize} | {status_str}"
    )
    cv2.rectangle(vis, (0, 0), (w, 34), (12, 17, 28), -1)
    cv2.putText(vis, hud_text, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 245, 255), 2, cv2.LINE_AA)
    return vis


# ==============================================================================
# MAIN PHASE 5 REAL-TIME GATE & EDGE PIPELINE
# ==============================================================================
def compute_track_speed_norm(st: VehicleTrackState, frame_h: int) -> float:
    """Computes recent normalized vertical anchor speed (fraction of frame height / sec)."""
    if len(st.anchor_history) < 3:
        return 1.0  # unknown/moving until enough samples exist
    t0, y0 = st.anchor_history[0]
    t1, y1 = st.anchor_history[-1]
    dt = max(1e-3, t1 - t0)
    return abs(y1 - y0) / (max(float(frame_h), 1.0) * dt)


def run_realtime_pipeline(args: argparse.Namespace):
    # Resolve unified profile preset + explicit CLI overrides
    preset = PROFILE_PRESETS[args.profile]
    plate_every_n = args.plate_every_n if args.plate_every_n is not None else preset["plate_every_n"]
    disable_easyocr = True if args.disable_easyocr else preset["disable_easyocr"]
    fast_consensus = True if args.fast_consensus else preset["fast_consensus"]
    early_lock_dwell = args.early_lock_dwell if args.early_lock_dwell is not None else preset["early_lock_dwell"]
    min_crop_gap = args.min_crop_gap if args.min_crop_gap is not None else preset["min_crop_gap"]
    unverified_min_conf = args.unverified_min_conf if args.unverified_min_conf is not None else preset["unverified_min_conf"]
    mjpeg_fps = args.mjpeg_fps if args.mjpeg_fps is not None else preset["mjpeg_fps"]
    headless = True if (args.headless or args.no_display) else preset["headless"]
    vehicle_imgsz = preset["vehicle_imgsz"]
    plate_imgsz = preset["plate_imgsz"]

    plate_every_n = max(1, int(plate_every_n))
    min_crop_gap = max(1, int(min_crop_gap))
    early_lock_dwell = max(0.4, float(early_lock_dwell))
    unverified_min_conf = float(min(0.99, max(0.0, unverified_min_conf)))

    use_gpu = torch.cuda.is_available() and (args.profile != "pi5")
    yolo_device = 0 if use_gpu else "cpu"

    print("=" * 78)
    print(f" PHASE 5 REAL-TIME SRI LANKAN LPR & EDGE GATE SYSTEM  [profile={args.profile}]")
    print("=" * 78)
    print(f" Source              : {args.source}")
    print(f" Device              : {'CUDA GPU' if use_gpu else 'CPU'}")
    print(f" Plate Every N       : {plate_every_n} | Min Crop Gap : {min_crop_gap} frames")
    print(f" Early Lock Dwell    : {early_lock_dwell:.2f}s | Unverified Min Conf : {unverified_min_conf:.2f}")
    print(f" Primary OCR         : fast-plate-ocr ({FPO_PRIMARY_MODEL} ONNX)")
    print(f" EasyOCR Fallback    : {'DISABLED' if disable_easyocr else 'ENABLED (conditional tiebreaker)'}")
    print(f" Fast Consensus      : {'ON (2-crop early stop)' if fast_consensus else 'OFF (full Top-3 consensus)'}")
    print(f" MJPEG FPS / Headless: {mjpeg_fps:.1f} FPS | headless={headless}")
    print("=" * 78)

    # 1. Load YOLO models & tracker config
    veh_model_path = resolve_model_path(args.vehicle_model)
    plate_model_path = resolve_model_path(args.plate_model)
    tracker_cfg = ensure_tracker_yaml(args.tracker)

    print(f"[INFO] Loading Vehicle YOLO: {veh_model_path}")
    veh_model = YOLO(veh_model_path)
    print(f"[INFO] Loading Plate YOLO  : {plate_model_path}")
    plate_model = YOLO(plate_model_path)

    # 2. Initialize Primary fast-plate-ocr + Conditional EasyOCR
    fpo_recognizer = init_fast_plate_ocr(use_gpu=use_gpu)
    easy_reader: Optional[object] = None
    if not disable_easyocr:
        if HAS_EASYOCR and easyocr is not None:
            print(f"[INFO] Initializing EasyOCR fallback/tiebreaker (gpu={use_gpu})...")
            easy_reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        else:
            print("[WARN] EasyOCR is not installed; continuing with fast-plate-ocr only.")
    else:
        print("[INFO] EasyOCR disabled (--disable-easyocr / --profile pi5). Running fast-plate-ocr ONNX only.")

    if fpo_recognizer is None and easy_reader is None:
        raise RuntimeError("No OCR engine available! Install fast-plate-ocr or enable EasyOCR.")

    # 3. Initialize State Manager, Spatial Lock Cache, Async OCR Worker, and Web Server
    output_dir = Path(args.output_dir)
    state_manager = EventStateManager(
        output_dir=output_dir,
        dedup_window_sec=args.dedup_window,
        unverified_min_conf=unverified_min_conf,
    )
    spatial_cache = StationarySpatialLockCache(
        iou_thresh=SPATIAL_LOCK_IOU_THRESH,
        ttl_sec=SPATIAL_LOCK_TTL_SEC,
    )
    web_state = SharedWebState(state_manager=state_manager, mjpeg_fps=mjpeg_fps)
    http_server, bound_port = start_web_server(web_state, preferred_port=args.port)
    state_manager.set_bound_port(bound_port)
    state_manager.set_broadcast_callback(web_state.broadcast_event)

    print(f"[INFO] Dashboard & API Server listening on http://localhost:{bound_port}")
    print(f"       - Live MJPEG Stream : http://localhost:{bound_port}/video_feed")
    print(f"       - Events REST API   : http://localhost:{bound_port}/api/events")
    print(f"       - Live WebSocket    : ws://localhost:{bound_port}/ws")
    print(f"       - Dashboard State   : http://localhost:{bound_port}/api/state")

    ocr_worker = AsyncOCRWorker(
        fpo_recognizer=fpo_recognizer,
        easy_reader=easy_reader,
        state_manager=state_manager,
        fast_consensus=fast_consensus,
    )

    # 4. Initialize AdaptiveVideoSource
    video_src = AdaptiveVideoSource(args.source)
    source_name = Path(args.source).name if not video_src.is_live else args.source

    writer: Optional[cv2.VideoWriter] = None
    if args.save_video:
        out_vid_path = output_dir / "phase5_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid_path), fourcc, video_src.fps, (video_src.width, video_src.height))
        print(f"[INFO] Saving annotated video to {out_vid_path}")

    # Track storage & runtime timing
    tracks: Dict[int, VehicleTrackState] = {}
    stale_frames_limit = max(12, int(round(video_src.fps * 0.85)))
    prune_frames_limit = stale_frames_limit * 5

    fps_window: Deque[float] = deque(maxlen=30)
    prev_loop_ts = time.perf_counter()
    start_wall = time.time()
    processed_frames = 0
    trigger_counts: Counter = Counter()

    def dispatch_track_to_ocr(
        st: VehicleTrackState,
        trigger_reason: str,
        current_epoch: float,
        video_time_sec: float,
    ):
        if not st.top3_crops:
            st.lifecycle = STATE_EXPIRED
            return

        dy = st.last_anchor_y - st.first_anchor_y
        if args.invert_direction:
            st.direction = "EXIT" if dy >= 0.0 else "ENTRY"
        else:
            st.direction = "ENTRY" if dy >= 0.0 else "EXIT"

        crops_snapshot = list(st.top3_crops[:3])
        job = OCRJob(
            track_id=st.track_id,
            vehicle_class=st.vehicle_class,
            direction=st.direction,
            event_epoch=current_epoch,
            video_time_sec=video_time_sec,
            crops=crops_snapshot,
            trigger_reason=trigger_reason,
            retry_attempt=st.retry_count,
            vehicle_bbox=st.last_bbox,
        )
        if ocr_worker.submit(job):
            st.lifecycle = STATE_OCR_PENDING
            st.pending_trigger = trigger_reason
            trigger_counts[trigger_reason] += 1

    try:
        while True:
            ok, frame, frame_idx, video_time_sec, frame_epoch = video_src.read()
            if not ok or frame is None:
                if video_src.is_live:
                    # Live stream reconnecting; keep server responsive
                    time.sleep(0.05)
                    continue
                else:
                    print("[INFO] End of offline video file reached.")
                    break

            processed_frames += 1
            frame_h, frame_w = frame.shape[:2]
            current_epoch = frame_epoch if video_src.is_live else (start_wall + video_time_sec)

            # A. Process OCR Worker Feedback (5-State transitions + Controlled Single-Retry Guardrail)
            for fb in ocr_worker.drain_feedback():
                st = tracks.get(fb.track_id)
                if fb.status in ("LOCKED", "SUPPRESSED_DUP"):
                    if st is not None:
                        st.lifecycle = STATE_LOCKED
                        st.locked_plate = fb.full_plate or fb.plate_number
                        st.locked_conf = fb.conf
                    if fb.plate_number:
                        spatial_cache.add(
                            SpatialLockRecord(
                                bbox=fb.vehicle_bbox,
                                plate_number=fb.plate_number,
                                full_plate=fb.full_plate or fb.plate_number,
                                direction=fb.direction,
                                vehicle_class=fb.vehicle_class,
                                lock_epoch=fb.event_epoch,
                                source_track_id=fb.track_id,
                            )
                        )
                else:
                    # REJECTED_LOW_CONF or REJECTED_INVALID
                    if st is not None:
                        can_retry = (
                            st.retry_count == 0
                            and fb.trigger_reason in ("A1_EARLY_QUORUM", "A2_DWELL_TIMEOUT")
                            and (frame_idx - st.last_frame) <= stale_frames_limit
                            and st.in_zone_now
                        )
                        if can_retry:
                            # Controlled Single-Retry Guardrail: retry_count 0 -> 1
                            st.retry_count = 1
                            st.lifecycle = STATE_COLLECTING
                            st.zone_enter_epoch = current_epoch
                            st.zone_enter_video_sec = video_time_sec
                            # Retain only strong crop if any; clear weak ones so fresh frames win
                            st.top3_crops = [c for c in st.top3_crops[:1] if c.quality_score >= 0.50]
                            print(
                                f"[RETRY] Track #{st.track_id:03d} rejected ({fb.status}, conf={fb.conf*100:.1f}%); "
                                f"granting single retry (0 -> 1)."
                            )
                        else:
                            st.lifecycle = STATE_EXPIRED

            # B. Vehicle Detection + ByteTrack
            results = veh_model.track(
                frame,
                persist=True,
                tracker=tracker_cfg,
                classes=list(COCO_VEHICLE_MAP.keys()),
                conf=args.veh_conf,
                imgsz=vehicle_imgsz,
                device=yolo_device,
                verbose=False,
            )

            visible_veh_boxes: Dict[int, Tuple[int, int, int, int]] = {}
            visible_tids: List[int] = []

            if results and len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                cls_ids = results[0].boxes.cls.int().cpu().tolist()

                for xyxy, tid, cid in zip(boxes_xyxy, track_ids, cls_ids):
                    x1 = max(0, int(round(xyxy[0])))
                    y1 = max(0, int(round(xyxy[1])))
                    x2 = min(frame_w - 1, int(round(xyxy[2])))
                    y2 = min(frame_h - 1, int(round(xyxy[3])))
                    if (x2 - x1) < 28 or (y2 - y1) < 28:
                        continue

                    bbox = (x1, y1, x2, y2)
                    v_cls = COCO_VEHICLE_MAP.get(cid, "CAR")
                    _, anchor_y = lower_third_anchor(bbox)
                    cy = 0.5 * (y1 + y2)
                    anchor_y_norm = anchor_y / max(float(frame_h), 1.0)
                    in_zone = (args.zone_min <= anchor_y_norm <= args.zone_max)

                    visible_veh_boxes[tid] = bbox
                    visible_tids.append(tid)

                    if tid not in tracks:
                        st = VehicleTrackState(
                            track_id=tid,
                            vehicle_class=v_cls,
                            first_frame=frame_idx,
                            last_frame=frame_idx,
                            first_anchor_y=anchor_y,
                            last_anchor_y=anchor_y,
                            first_ground_y=float(y2),
                            last_ground_y=float(y2),
                            first_cy=cy,
                            last_cy=cy,
                            last_bbox=bbox,
                            lifecycle=STATE_OUTSIDE_ZONE,
                        )
                        # Check Stationary Spatial Lock Cache (IoU >= 0.60 within 90s)
                        cached = spatial_cache.match(bbox, current_epoch)
                        if cached is not None:
                            st.lifecycle = STATE_LOCKED
                            st.locked_plate = cached.full_plate
                            st.direction = cached.direction
                            st.locked_via_cache = True
                            print(
                                f"[CACHE-HIT] New Track #{tid:03d} matched stationary lock "
                                f"{cached.full_plate} (from Track #{cached.source_track_id:03d})."
                            )
                        tracks[tid] = st
                    else:
                        st = tracks[tid]
                        st.last_frame = frame_idx
                        st.last_anchor_y = anchor_y
                        st.last_ground_y = float(y2)
                        st.last_cy = cy
                        st.last_bbox = bbox

                    st.in_zone_now = in_zone
                    st.anchor_history.append((video_time_sec if not video_src.is_live else current_epoch, anchor_y))

                    # Lifecycle transition: OUTSIDE_ZONE -> COLLECTING
                    if in_zone:
                        st.entered_zone = True
                        if st.lifecycle == STATE_OUTSIDE_ZONE:
                            # Double check spatial cache at zone entry too
                            cached = spatial_cache.match(bbox, current_epoch)
                            if cached is not None:
                                st.lifecycle = STATE_LOCKED
                                st.locked_plate = cached.full_plate
                                st.direction = cached.direction
                                st.locked_via_cache = True
                            else:
                                st.lifecycle = STATE_COLLECTING
                                st.zone_enter_epoch = current_epoch
                                st.zone_enter_video_sec = video_time_sec

            # Mark tracks not seen this frame as not in_zone_now
            visible_set = set(visible_tids)
            for tid, st in tracks.items():
                if tid not in visible_set:
                    st.in_zone_now = False

            # C. Plate Detection on Clamped ROIs + Ownership Scoring (every N frames)
            collecting_tids = [
                tid for tid in visible_tids
                if tracks[tid].lifecycle == STATE_COLLECTING and tracks[tid].in_zone_now
            ]
            frame_plates_draw: Dict[int, List[Tuple[int, int, int, int, float, float]]] = defaultdict(list)

            if collecting_tids and (frame_idx % plate_every_n == 0):
                # 1. Compute dynamically clamped ROIs for bumper-to-bumper protection
                clamped_rois: Dict[int, Tuple[int, int, int, int]] = {}
                global_plate_dets: List[Tuple[int, int, int, int, float]] = []

                for tid in collecting_tids:
                    roi_box = compute_clamped_vehicle_roi(tid, visible_veh_boxes, frame_w, frame_h)
                    clamped_rois[tid] = roi_box
                    rx1, ry1, rx2, ry2 = roi_box
                    if (rx2 - rx1) < 24 or (ry2 - ry1) < 20:
                        continue
                    roi_img = frame[ry1:ry2, rx1:rx2]
                    pres = plate_model.predict(
                        roi_img,
                        conf=args.plate_conf,
                        imgsz=plate_imgsz,
                        device=yolo_device,
                        verbose=False,
                    )
                    if pres and len(pres) > 0 and pres[0].boxes is not None and len(pres[0].boxes) > 0:
                        p_xyxy = pres[0].boxes.xyxy.cpu().numpy()
                        p_confs = pres[0].boxes.conf.cpu().numpy()
                        for pb, pc in zip(p_xyxy, p_confs):
                            gx1 = max(0, rx1 + int(round(pb[0])))
                            gy1 = max(0, ry1 + int(round(pb[1])))
                            gx2 = min(frame_w - 1, rx1 + int(round(pb[2])))
                            gy2 = min(frame_h - 1, ry1 + int(round(pb[3])))
                            if (gx2 - gx1) >= 16 and (gy2 - gy1) >= 8:
                                global_plate_dets.append((gx1, gy1, gx2, gy2, float(pc)))

                # 2. NMS deduplicate global plates & run Plate-to-Vehicle Ownership Scoring
                dedup_plates = deduplicate_plate_boxes(global_plate_dets, iou_thresh=0.50)
                owned_plates = assign_plates_to_vehicles(dedup_plates, visible_veh_boxes)

                # 3. Compute Composite Quality Score Q in [0, 1] & update Bucketed Top-3 Buffer
                for tid in collecting_tids:
                    st = tracks[tid]
                    roi_box = clamped_rois.get(tid)
                    for px1, py1, px2, py2, pconf in owned_plates.get(tid, []):
                        # Slight padding around tight YOLO plate box for clean OCR margins
                        pw = px2 - px1
                        ph = py2 - py1
                        pad_x = max(2, int(round(pw * 0.05)))
                        pad_y = max(2, int(round(ph * 0.08)))
                        cx1 = max(0, px1 - pad_x)
                        cy1 = max(0, py1 - pad_y)
                        cx2 = min(frame_w, px2 + pad_x)
                        cy2 = min(frame_h, py2 + pad_y)
                        crop_bgr = frame[cy1:cy2, cx1:cx2]
                        if crop_bgr.size == 0:
                            continue

                        q_val, sharp, area, p_glare, p_edge, s_geom = compute_composite_quality_q(
                            crop_bgr=crop_bgr,
                            plate_box=(px1, py1, px2, py2),
                            det_conf=pconf,
                            frame_w=frame_w,
                            frame_h=frame_h,
                            roi_box=roi_box,
                        )
                        frame_plates_draw[tid].append((px1, py1, px2, py2, pconf, q_val))

                        buf_crop = BufferedCrop(
                            rank=1,
                            quality_score=q_val,
                            sharpness=sharp,
                            area=area,
                            det_conf=pconf,
                            glare_penalty=p_glare,
                            edge_penalty=p_edge,
                            geom_score=s_geom,
                            frame_idx=frame_idx,
                            timestamp_sec=video_time_sec,
                            crop_bgr=crop_bgr.copy(),
                        )
                        update_bucketed_top3_buffer(st.top3_crops, buf_crop, min_crop_gap=min_crop_gap, max_size=3)

            # D. Dual-Trigger Lock Evaluation (A1 Early Quorum, A2 Dwell Timeout, B Exit-Gated Fallback)
            stale_prune_ids: List[int] = []
            for tid, st in tracks.items():
                age_since_seen = frame_idx - st.last_frame

                if st.lifecycle == STATE_COLLECTING:
                    dwell_sec = 0.0
                    if st.zone_enter_epoch is not None:
                        if video_src.is_live:
                            dwell_sec = max(0.0, current_epoch - st.zone_enter_epoch)
                        else:
                            dwell_sec = max(0.0, video_time_sec - (st.zone_enter_video_sec or video_time_sec))

                    if st.in_zone_now:
                        speed_norm = compute_track_speed_norm(st, frame_h)
                        has_full_quorum = (
                            len(st.top3_crops) >= EARLY_QUORUM_MIN_CROPS
                            and st.top3_crops[0].quality_score >= EARLY_QUORUM_MIN_QUALITY
                        )
                        is_slowing_or_stopped = (
                            speed_norm <= EARLY_QUORUM_STOP_SPEED_NORM
                            or dwell_sec >= max(0.75, early_lock_dwell * 0.45)
                        )

                        # Trigger A1: Gate-Stop Early Quorum
                        if has_full_quorum and is_slowing_or_stopped:
                            dispatch_track_to_ocr(st, "A1_EARLY_QUORUM", current_epoch, video_time_sec)
                        # Trigger A2: Barrier Dwell Timeout
                        elif len(st.top3_crops) >= 1 and dwell_sec >= early_lock_dwell:
                            dispatch_track_to_ocr(st, "A2_DWELL_TIMEOUT", current_epoch, video_time_sec)
                    else:
                        # Trigger B: Exit-Gated Fallback (left focal zone or track went stale)
                        left_zone_cleanly = st.entered_zone and (tid in visible_set)
                        went_stale = age_since_seen >= stale_frames_limit
                        if left_zone_cleanly or went_stale:
                            if len(st.top3_crops) >= 1:
                                dispatch_track_to_ocr(st, "B_EXIT_GATED", current_epoch, video_time_sec)
                            elif went_stale:
                                st.lifecycle = STATE_EXPIRED

                elif st.lifecycle in (STATE_OUTSIDE_ZONE, STATE_EXPIRED, STATE_LOCKED):
                    if age_since_seen >= prune_frames_limit:
                        stale_prune_ids.append(tid)

            for tid in stale_prune_ids:
                tracks.pop(tid, None)

            # E. Compute FPS, Draw Overlay, Update MJPEG Stream & Optional Local Window
            now_perf = time.perf_counter()
            dt = max(1e-4, now_perf - prev_loop_ts)
            prev_loop_ts = now_perf
            fps_window.append(1.0 / dt)
            avg_fps = float(np.mean(fps_window)) if fps_window else 0.0

            status_str = video_src.get_status()
            annotated = draw_phase5_overlay(
                frame=frame,
                zone_min=args.zone_min,
                zone_max=args.zone_max,
                active_tracks=tracks,
                visible_tids=visible_tids,
                frame_plates=frame_plates_draw,
                fps=avg_fps,
                profile=args.profile,
                inside_count=len(state_manager.active_inside),
                ocr_qsize=ocr_worker.qsize(),
                status_str=status_str,
            )

            pipeline_stats = {
                "fps": avg_fps,
                "ocr_queue": ocr_worker.qsize(),
                "source_name": source_name,
                "profile": args.profile,
                "zone_min": args.zone_min,
                "zone_max": args.zone_max,
                "status": status_str,
                "ws_clients": web_state.ws_client_count(),
                "spatial_cache_hits": spatial_cache.cache_hits,
            }
            web_state.update_frame(annotated, current_epoch, pipeline_stats)

            if writer is not None:
                writer.write(annotated)

            if not headless:
                disp = annotated
                if disp.shape[1] > 1280:
                    sc = 1280.0 / float(disp.shape[1])
                    disp = cv2.resize(disp, (1280, int(round(disp.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                cv2.imshow("Phase 5 Real-Time Sri Lankan LPR", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("[INFO] Quit key pressed by user.")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt received; shutting down gracefully...")

    finally:
        # Flush any remaining active COLLECTING tracks on EOF so no vehicle is lost
        eof_epoch = time.time()
        eof_vsec = float(video_src.frame_idx) / max(video_src.fps, 1.0)
        for st in tracks.values():
            if st.lifecycle == STATE_COLLECTING and len(st.top3_crops) >= 1:
                dispatch_track_to_ocr(st, "B_EOF_FLUSH", eof_epoch, eof_vsec)

        print("[INFO] Waiting for pending async OCR jobs to complete...")
        ocr_worker.stop_and_drain()

        # Drain any final feedback
        for fb in ocr_worker.drain_feedback():
            if fb.status == "LOCKED" and fb.plate_number:
                spatial_cache.add(
                    SpatialLockRecord(
                        bbox=fb.vehicle_bbox,
                        plate_number=fb.plate_number,
                        full_plate=fb.full_plate or fb.plate_number,
                        direction=fb.direction,
                        vehicle_class=fb.vehicle_class,
                        lock_epoch=fb.event_epoch,
                        source_track_id=fb.track_id,
                    )
                )

        video_src.release()
        if writer is not None:
            writer.release()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        # Print comprehensive Phase 5 summary
        mean_conf = float(np.mean(state_manager.valid_confs)) * 100.0 if state_manager.valid_confs else 0.0
        mean_lat = float(np.mean(state_manager.ocr_latencies_ms)) if state_manager.ocr_latencies_ms else 0.0
        mean_dwell = float(np.mean(state_manager.dwell_times_sec)) if state_manager.dwell_times_sec else 0.0

        print("\n" + "=" * 78)
        print(" PHASE 5 EXECUTION SUMMARY")
        print("=" * 78)
        print(f" Frames Processed       : {processed_frames}")
        print(f" Total Entries / Exits  : {state_manager.total_entries} / {state_manager.total_exits}")
        print(f" Active Inside          : {len(state_manager.active_inside)}")
        print(f" Matched Round-Trips    : {state_manager.matched_round_trips} "
              f"(Exact={state_manager.exact_matches}, Fuzzy<=1={state_manager.fuzzy_matches})")
        print(f" Avg Dwell Time         : {format_dwell_time(mean_dwell) if state_manager.dwell_times_sec else '--'}")
        print(f" Province Tags Captured : {state_manager.province_count}")
        print(f" Trigger Breakdown      : A1={trigger_counts['A1_EARLY_QUORUM']} | "
              f"A2={trigger_counts['A2_DWELL_TIMEOUT']} | "
              f"B_EXIT={trigger_counts['B_EXIT_GATED']} | B_EOF={trigger_counts['B_EOF_FLUSH']}")
        print(f" Guardrail & Cache      : Retry Rescues={ocr_worker.retry_rescues} | "
              f"Spatial Lock Cache Hits={spatial_cache.cache_hits}")
        print(f" Suppressed Reads       : Invalid={state_manager.suppressed_invalid_count} | "
              f"LowConf(<{unverified_min_conf:.2f})={state_manager.suppressed_low_conf_count} | "
              f"Dedup={state_manager.suppressed_dup_count}")
        print(f" Mean Valid OCR Conf    : {mean_conf:.1f}% | Mean OCR Latency: {mean_lat:.1f} ms")
        print(f" SQLite Database        : {state_manager.db_path}")
        print(f" CSV Event Log          : {state_manager.csv_path}")
        print("=" * 78)

        if args.hold_server and not video_src.is_live:
            print(f"[INFO] --hold-server active. Keeping HTTP/WS server alive on port {bound_port}. Press Ctrl+C to exit.")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass

        http_server.shutdown()
        http_server.server_close()
        state_manager.conn.close()


# ==============================================================================
# CLI ARGUMENT PARSER
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 5 Real-Time Sri Lankan LPR & Edge Gate System (fast-plate-ocr ONNX primary)"
    )
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE, help="Video file path, RTSP URL, or camera index")
    parser.add_argument("--vehicle-model", type=str, default=DEFAULT_VEHICLE_MODEL, help="YOLO vehicle detector weights")
    parser.add_argument("--plate-model", type=str, default=DEFAULT_PLATE_MODEL, help="Fine-tuned YOLO plate detector weights")
    parser.add_argument("--tracker", type=str, default=DEFAULT_TRACKER_CFG, help="ByteTrack YAML config path")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Directory for SQLite, CSV, and crops")
    parser.add_argument("--port", type=int, default=8000, help="Preferred HTTP/WebSocket server port")

    # Unified Edge/PC Profile Preset & Phase 5 Tuning Flags
    parser.add_argument(
        "--profile",
        type=str,
        choices=("pc", "pi5"),
        default="pc",
        help="Preset profile ('pc' or 'pi5'). Explicit flags override profile defaults.",
    )
    parser.add_argument(
        "--plate-every-n",
        type=int,
        default=None,
        help="Run plate YOLO every N frames for collecting vehicles (default: pc=1, pi5=2)",
    )
    parser.add_argument(
        "--disable-easyocr",
        action="store_true",
        help="Disable EasyOCR fallback/tiebreaker and run fast-plate-ocr ONNX only",
    )
    parser.add_argument(
        "--fast-consensus",
        action="store_true",
        help="Allow skipping Crop 3 only when Crops 1 & 2 agree identically at high confidence",
    )
    parser.add_argument(
        "--early-lock-dwell",
        type=float,
        default=None,
        help="Trigger A2 barrier dwell timeout in seconds (default: pc=2.0, pi5=1.8)",
    )
    parser.add_argument(
        "--min-crop-gap",
        type=int,
        default=None,
        help="Minimum frame separation between bucketed Top-3 plate crops (default: 4)",
    )
    parser.add_argument(
        "--unverified-min-conf",
        type=float,
        default=None,
        help="Minimum OCR confidence gate for unverified reads evaluated AFTER EXIT fuzzy Re-ID (default: 0.62)",
    )
    parser.add_argument(
        "--mjpeg-fps",
        type=float,
        default=None,
        help="Max MJPEG encoding/streaming FPS for /video_feed (default: pc=15.0, pi5=8.0)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without local OpenCV GUI window (HTTP/WS dashboard stays active)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Alias for --headless",
    )

    # Geometry, Threshold & Runtime Options
    parser.add_argument("--zone-min", type=float, default=0.580, help="Focal zone upper Y normalized bound")
    parser.add_argument("--zone-max", type=float, default=0.880, help="Focal zone lower Y normalized bound")
    parser.add_argument("--veh-conf", type=float, default=0.35, help="Vehicle YOLO confidence threshold")
    parser.add_argument("--plate-conf", type=float, default=0.28, help="Plate YOLO confidence threshold")
    parser.add_argument("--dedup-window", type=float, default=45.0, help="Temporal deduplication window in seconds")
    parser.add_argument("--invert-direction", action="store_true", help="Swap ENTRY/EXIT vertical movement mapping")
    parser.add_argument("--save-video", action="store_true", help="Save annotated output MP4 to output directory")
    parser.add_argument("--hold-server", action="store_true", help="Keep HTTP/WS server running after offline video ends")
    return parser


if __name__ == "__main__":
    cli_parser = build_arg_parser()
    cli_args = cli_parser.parse_args()
    run_realtime_pipeline(cli_args)
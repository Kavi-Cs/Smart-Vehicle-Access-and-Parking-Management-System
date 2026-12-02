#!/usr/bin/env python3
"""
Phase 1.5 Vehicle Zone Calibrator & Focal-Plane Verification
- Dedicated 60-FPS ByteTrack config (bytetrack_vehicle.yaml) + agnostic_nms=True
- Locked focal zone default: Y=0.740 +/- 0.030 (~130px band on 4K)
- Calibrator floor lowered to 190px (~0.05 * fw) & capped at Y <= 0.85
- Stationary & <5-frame fragment filtering on untriggered crossings (logged separately)
- Strict 1-to-1 clamped ID-switch detector (<= 140px / 0.032 * 4K diagonal)
- FPS-aware dwell gate evaluated in seconds (0.18s - 0.50s)
- 1280x720 proxy frame for grayscale + Laplacian sharpness & optional --stride
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ==============================================================================
# CONFIGURATION DEFAULTS
# ==============================================================================
DEFAULT_VIDEO = r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_43_IMG_0146.MOV"
DEFAULT_TRACKER = r"C:\Users\kavee\EdgeAI_Project\edge_computing\bytetrack_vehicle.yaml"
DEFAULT_OUT_DIR = r"C:\Users\kavee\EdgeAI_Project\edge_computing\phase1_5_output"
DEFAULT_MODEL = "yolo11n.pt"

# Locked Phase 1.5 focal-plane zone
INIT_ZONE_CENTER_RATIO = 0.740
INIT_ZONE_HALF_HEIGHT_RATIO = 0.030

# Road ROI (ignores sky/horizon above Y=35%)
ROI_Y_MIN_RATIO = 0.35
ROI_Y_MAX_RATIO = 1.00

# 720p proxy dimensions for fast grayscale + Laplacian sharpness computation
PROXY_W = 1280
PROXY_H = 720

# Tracking & State Machine Thresholds
SHORT_TRACK_FRAME_LIMIT = 5
MIN_TRIGGER_FRAMES = 3
MIN_DIR_DISP_RATIO = 0.020          # ~43px vertical displacement on 4K (2160px)

# 1-to-1 Clamped Switch Detector Thresholds
ID_SWITCH_MAX_DIST_RATIO = 0.032    # ~141px on 4K diagonal (4406px)
ID_SWITCH_MAX_DIST_CAP_PX = 140.0   # Hard spatial clamp to prevent cross-lane mismatches
ID_SWITCH_MAX_FRAME_GAP = 15        # Max temporal gap (in source frames) for a handoff

# Empirical Y-Band Calibration Thresholds
BAND_START_Y = 0.35
BAND_END_Y = 1.00
BAND_STEP_Y = 0.05
MIN_USABLE_WIDTH_RATIO = 190.0 / 3840.0  # 190px on 4K (~0.0495 * fw)
MAX_RECOMMENDED_Y_RATIO = 0.85           # Never recommend Y > 85% (bottom edge clipping)
MIN_BAND_SAMPLES = 150
MIN_BAND_VEHS = 15

# Pre-Gate Thresholds (FPS-aware dwell in seconds)
CONTINUITY_TARGET_PCT = 95.0
DWELL_MIN_SEC = 0.18
DWELL_MAX_SEC = 0.50

# COCO Vehicle Class Mapping
VEHICLE_CLASS_MAP: Dict[int, str] = {
    2: "CAR",
    3: "BIKE/3W",
    5: "TRUCK",
    7: "TRUCK",
}
VEHICLE_CLASS_IDS = sorted(VEHICLE_CLASS_MAP.keys())


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
@dataclass
class TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    first_pt: Tuple[float, float]
    last_pt: Tuple[float, float]
    frames_seen: int = 1
    zone_frames: int = 0
    class_conf_votes: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    raw_classes_seen: Set[str] = field(default_factory=set)
    triggered: bool = False
    direction: Optional[str] = None
    best_zone_sharpness: float = -1.0
    best_zone_frame: int = -1
    best_zone_crop: Optional[np.ndarray] = None

    def update_class(self, cls_name: str, conf: float) -> None:
        self.raw_classes_seen.add(cls_name)
        self.class_conf_votes[cls_name] += float(conf)

    @property
    def resolved_class(self) -> str:
        if not self.class_conf_votes:
            return "CAR"
        return max(self.class_conf_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def has_class_flicker(self) -> bool:
        return len(self.raw_classes_seen) > 1

    @property
    def net_dy(self) -> float:
        return self.last_pt[1] - self.first_pt[1]


@dataclass
class SwitchEvent:
    frame_idx: int
    old_id: int
    new_id: int
    dist_px: float
    frame_gap: int


# ==============================================================================
# CORE HELPERS
# ==============================================================================
def compute_proxy_sharpness(
    proxy_gray: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    sx: float,
    sy: float,
) -> float:
    """Compute Laplacian variance on the downscaled 1280x720 proxy frame."""
    ph, pw = proxy_gray.shape[:2]
    px1 = max(0, min(pw - 1, int(round(x1 * sx))))
    py1 = max(0, min(ph - 1, int(round(y1 * sy))))
    px2 = max(0, min(pw, int(round(x2 * sx))))
    py2 = max(0, min(ph, int(round(y2 * sy))))

    if (px2 - px1) < 4 or (py2 - py1) < 4:
        return 0.0

    roi = proxy_gray[py1:py2, px1:px2]
    return float(cv2.Laplacian(roi, cv2.CV_64F).var())


def extract_native_crop(
    frame: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    pad_ratio: float = 0.04,
) -> Optional[np.ndarray]:
    """Extract a native-resolution 4K crop with light padding for visual verification."""
    fh, fw = frame.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio

    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(fw, int(math.ceil(x2 + pad_x)))
    cy2 = min(fh, int(math.ceil(y2 + pad_y)))

    if (cx2 - cx1) < 8 or (cy2 - cy1) < 8:
        return None
    return frame[cy1:cy2, cx1:cx2].copy()


def detect_suspected_id_switches(
    tracks: Dict[int, TrackState],
    fw: int,
    fh: int,
    stride: int = 1,
) -> List[SwitchEvent]:
    """
    Strict 1-to-1 spatially clamped ID-switch detector.
    - Enforces 1-to-1 handoff via used_old_ids and used_new_ids so one lost ID
      cannot be double-counted across multiple lanes.
    - Clamps max handoff radius to min(140px, 0.032 * frame_diagonal).
    """
    diag = math.hypot(fw, fh)
    max_dist_px = min(ID_SWITCH_MAX_DIST_CAP_PX, diag * ID_SWITCH_MAX_DIST_RATIO)
    max_frame_gap = max(ID_SWITCH_MAX_FRAME_GAP, stride * 8)

    track_list = list(tracks.values())
    candidates: List[Tuple[float, int, int, int, int]] = []

    for old_t in track_list:
        for new_t in track_list:
            if old_t.track_id == new_t.track_id:
                continue
            frame_gap = new_t.first_frame - old_t.last_frame
            # Require strict non-overlap in time within handoff window
            if frame_gap < 1 or frame_gap > max_frame_gap:
                continue

            dist = math.hypot(
                new_t.first_pt[0] - old_t.last_pt[0],
                new_t.first_pt[1] - old_t.last_pt[1],
            )
            if dist <= max_dist_px:
                candidates.append(
                    (dist, new_t.first_frame, frame_gap, old_t.track_id, new_t.track_id)
                )

    # Greedy 1-to-1 matching prioritizing closest spatial handoff
    candidates.sort(key=lambda item: (item[0], item[2], item[1]))
    used_old_ids: Set[int] = set()
    used_new_ids: Set[int] = set()
    switches: List[SwitchEvent] = []

    for dist, frame_idx, frame_gap, old_id, new_id in candidates:
        if old_id in used_old_ids or new_id in used_new_ids:
            continue
        used_old_ids.add(old_id)
        used_new_ids.add(new_id)
        switches.append(
            SwitchEvent(
                frame_idx=frame_idx,
                old_id=old_id,
                new_id=new_id,
                dist_px=dist,
                frame_gap=frame_gap,
            )
        )

    switches.sort(key=lambda ev: (ev.frame_idx, ev.old_id))
    return switches


def build_band_edges() -> List[Tuple[float, float]]:
    edges: List[Tuple[float, float]] = []
    cur = BAND_START_Y
    while cur < BAND_END_Y - 1e-6:
        nxt = min(BAND_END_Y, round(cur + BAND_STEP_Y, 4))
        edges.append((round(cur, 4), nxt))
        cur = nxt
    return edges


def draw_preview(
    frame: np.ndarray,
    zone_center_ratio: float,
    zone_half_ratio: float,
    tracks: Dict[int, TrackState],
    active_boxes: List[Tuple[int, str, float, float, float, float, float]],
    frame_idx: int,
    total_frames: int,
    fps_now: float,
) -> np.ndarray:
    """Render a 1280x720 preview overlay for interactive calibration mode."""
    fh, fw = frame.shape[:2]
    vis = cv2.resize(frame, (PROXY_W, PROXY_H), interpolation=cv2.INTER_LINEAR)
    sx = PROXY_W / float(fw)
    sy = PROXY_H / float(fh)

    roi_y = int(round(ROI_Y_MIN_RATIO * PROXY_H))
    z_top = int(round((zone_center_ratio - zone_half_ratio) * PROXY_H))
    z_mid = int(round(zone_center_ratio * PROXY_H))
    z_bot = int(round((zone_center_ratio + zone_half_ratio) * PROXY_H))

    cv2.line(vis, (0, roi_y), (PROXY_W, roi_y), (180, 180, 0), 1)
    cv2.rectangle(vis, (0, z_top), (PROXY_W, z_bot), (0, 255, 255), 2)
    cv2.line(vis, (0, z_mid), (PROXY_W, z_mid), (0, 200, 255), 1)

    for tid, cls_name, x1, y1, x2, y2, sharp in active_boxes:
        px1, py1 = int(x1 * sx), int(y1 * sy)
        px2, py2 = int(x2 * sx), int(y2 * sy)
        t = tracks.get(tid)
        color = (0, 255, 0) if (t and t.triggered) else (255, 160, 0)
        tag = f"ID:{tid} {cls_name}"
        if t and t.direction:
            tag += f" {t.direction}"
        tag += f" sh:{int(round(sharp))}"

        cv2.rectangle(vis, (px1, py1), (px2, py2), color, 2)
        cv2.putText(
            vis,
            tag,
            (px1, max(16, py1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    hud = (
        f"Frame {frame_idx}/{total_frames} | {fps_now:.1f} FPS | "
        f"Zone Y={zone_center_ratio:.3f} +/-{zone_half_ratio:.3f} | "
        f"[W/S: Move, +/-: Height, P: Pause, Q: Quit]"
    )
    cv2.rectangle(vis, (0, 0), (PROXY_W, 28), (0, 0, 0), -1)
    cv2.putText(
        vis, hud, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )
    return vis


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1.5 Vehicle Zone Calibrator & Focal-Plane Verification"
    )
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO, help="Path to input video")
    parser.add_argument("--tracker", type=str, default=DEFAULT_TRACKER, help="Path to ByteTrack YAML")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="YOLO weights path/name")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument(
        "--zone-center",
        type=float,
        default=INIT_ZONE_CENTER_RATIO,
        help="Initial focal zone center Y ratio (default: 0.740)",
    )
    parser.add_argument(
        "--zone-half",
        type=float,
        default=INIT_ZONE_HALF_HEIGHT_RATIO,
        help="Initial focal zone half-height Y ratio (default: 0.030)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Temporal frame stride (1=zero-skip audit, 2=fast iteration)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without OpenCV GUI preview window for maximum throughput",
    )
    parser.add_argument(
        "--no-snapshots",
        action="store_true",
        help="Skip writing triggered vehicle snapshot JPEGs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stride < 1:
        print("[ERROR] --stride must be >= 1", file=sys.stderr)
        sys.exit(1)

    video_path = Path(args.video)
    tracker_path = Path(args.tracker)
    out_dir = Path(args.out_dir)
    snap_dir = out_dir / "snapshots"

    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}", file=sys.stderr)
        sys.exit(1)
    if not tracker_path.exists():
        print(f"[ERROR] Tracker config not found: {tracker_path}", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_snapshots:
        snap_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}", file=sys.stderr)
        sys.exit(1)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    meta_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    effective_fps = src_fps / float(args.stride)

    sx = PROXY_W / float(fw)
    sy = PROXY_H / float(fh)

    zone_center_ratio = float(args.zone_center)
    zone_half_ratio = float(args.zone_half)
    min_dir_disp_px = max(40.0, MIN_DIR_DISP_RATIO * fh)
    min_usable_width = int(round(max(95.0, MIN_USABLE_WIDTH_RATIO * fw)))
    roi_y_min_px = ROI_Y_MIN_RATIO * fh
    roi_y_max_px = ROI_Y_MAX_RATIO * fh

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_half = device.startswith("cuda")

    print(f"[INFO] Loading YOLO model: {args.model} on {device} (FP16={use_half})")
    model = YOLO(args.model)

    band_edges = build_band_edges()
    band_sharpness: List[List[float]] = [[] for _ in band_edges]
    band_widths: List[List[float]] = [[] for _ in band_edges]
    band_vehs: List[Set[int]] = [set() for _ in band_edges]

    tracks: Dict[int, TrackState] = {}
    untracked_roi_dets = 0
    frames_processed = 0
    frames_stride_skipped = 0
    raw_frame_idx = 0

    active_time_sec = 0.0
    paused = False
    last_log_t = time.perf_counter()

    print(
        f"[INFO] Processing {video_path.name} ({fw}x{fh} @ {src_fps:.2f} FPS, "
        f"stride={args.stride}, headless={args.headless})..."
    )

    try:
        while True:
            if not args.headless and paused:
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("p"), ord("P")):
                    paused = False
                elif key in (ord("q"), ord("Q"), 27):
                    break
                continue

            # Deterministic playback with fast grab() skip when --stride > 1
            if args.stride > 1 and (raw_frame_idx % args.stride != 0):
                grabbed = cap.grab()
                if not grabbed:
                    break
                raw_frame_idx += 1
                frames_stride_skipped += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            raw_frame_idx += 1
            frames_processed += 1
            t0 = time.perf_counter()

            # Compute current zone pixel bounds
            zone_top_px = (zone_center_ratio - zone_half_ratio) * fh
            zone_bot_px = (zone_center_ratio + zone_half_ratio) * fh

            # 1) Downscaled 1280x720 proxy for fast grayscale + Laplacian sharpness
            proxy_bgr = cv2.resize(frame, (PROXY_W, PROXY_H), interpolation=cv2.INTER_LINEAR)
            proxy_gray = cv2.cvtColor(proxy_bgr, cv2.COLOR_BGR2GRAY)

            # 2) Native 4K tracking with agnostic_nms=True to prevent CAR<->TRUCK/3W dual boxes
            results = model.track(
                frame,
                persist=True,
                tracker=str(tracker_path),
                classes=VEHICLE_CLASS_IDS,
                conf=args.conf,
                imgsz=args.imgsz,
                agnostic_nms=True,
                device=device,
                half=use_half,
                verbose=False,
            )

            active_boxes_vis: List[Tuple[int, str, float, float, float, float, float]] = []

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_np = boxes.xyxy.cpu().numpy()
                cls_np = boxes.cls.cpu().numpy().astype(int)
                conf_np = boxes.conf.cpu().numpy()
                ids_np = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                for i in range(len(xyxy_np)):
                    x1, y1, x2, y2 = map(float, xyxy_np[i])
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)

                    # Road ROI filter
                    if cy < roi_y_min_px or cy > roi_y_max_px:
                        continue

                    if ids_np is None:
                        untracked_roi_dets += 1
                        continue

                    tid = int(ids_np[i])
                    cls_id = int(cls_np[i])
                    cls_name = VEHICLE_CLASS_MAP.get(cls_id, "CAR")
                    conf = float(conf_np[i])
                    bw = x2 - x1

                    sharp = compute_proxy_sharpness(proxy_gray, x1, y1, x2, y2, sx, sy)

                    # Empirical sharpness per 5% Y-band
                    y_ratio = cy / float(fh)
                    if BAND_START_Y <= y_ratio <= BAND_END_Y:
                        b_idx = min(
                            len(band_edges) - 1,
                            max(0, int((y_ratio - BAND_START_Y) / BAND_STEP_Y)),
                        )
                        band_sharpness[b_idx].append(sharp)
                        band_widths[b_idx].append(bw)
                        band_vehs[b_idx].add(tid)

                    # Update Track State Machine
                    t = tracks.get(tid)
                    if t is None:
                        t = TrackState(
                            track_id=tid,
                            first_frame=raw_frame_idx,
                            last_frame=raw_frame_idx,
                            first_pt=(cx, cy),
                            last_pt=(cx, cy),
                            frames_seen=1,
                        )
                        tracks[tid] = t
                    else:
                        t.last_frame = raw_frame_idx
                        t.last_pt = (cx, cy)
                        t.frames_seen += 1

                    t.update_class(cls_name, conf)

                    in_zone = zone_top_px <= cy <= zone_bot_px
                    if in_zone:
                        t.zone_frames += 1
                        if sharp > t.best_zone_sharpness:
                            t.best_zone_sharpness = sharp
                            t.best_zone_frame = raw_frame_idx
                            if not args.no_snapshots:
                                t.best_zone_crop = extract_native_crop(frame, x1, y1, x2, y2)

                    # Lock ENTRY / EXIT direction once vehicle has engaged zone and moved enough
                    if not t.triggered and t.zone_frames > 0 and t.frames_seen >= MIN_TRIGGER_FRAMES:
                        dy = t.net_dy
                        if abs(dy) >= min_dir_disp_px:
                            t.direction = "ENTRY" if dy > 0 else "EXIT"
                            t.triggered = True

                    if not args.headless:
                        active_boxes_vis.append(
                            (tid, t.resolved_class, x1, y1, x2, y2, sharp)
                        )

            active_time_sec += time.perf_counter() - t0
            avg_fps = frames_processed / max(active_time_sec, 1e-6)

            if args.headless:
                now = time.perf_counter()
                if (now - last_log_t) >= 5.0:
                    pct = (100.0 * raw_frame_idx / meta_frames) if meta_frames > 0 else 0.0
                    print(
                        f"  [PROGRESS] Frame {raw_frame_idx}/{meta_frames} ({pct:.1f}%) | "
                        f"Active Speed: {avg_fps:.2f} FPS | Tracks: {len(tracks)}"
                    )
                    last_log_t = now
            else:
                vis = draw_preview(
                    frame,
                    zone_center_ratio,
                    zone_half_ratio,
                    tracks,
                    active_boxes_vis,
                    raw_frame_idx,
                    meta_frames,
                    avg_fps,
                )
                cv2.imshow("Phase 1.5 Vehicle Zone Calibrator", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("p"), ord("P")):
                    paused = True
                elif key in (ord("w"), ord("W")):
                    zone_center_ratio = max(0.40, round(zone_center_ratio - 0.01, 3))
                elif key in (ord("s"), ord("S")):
                    zone_center_ratio = min(0.90, round(zone_center_ratio + 0.01, 3))
                elif key in (ord("+"), ord("=")):
                    zone_half_ratio = min(0.10, round(zone_half_ratio + 0.005, 3))
                elif key in (ord("-"), ord("_")):
                    zone_half_ratio = max(0.01, round(zone_half_ratio - 0.005, 3))
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    # ==========================================================================
    # SAVE BEST IN-ZONE NATIVE 4K SNAPSHOTS FOR TRIGGERED VEHICLES
    # ==========================================================================
    if not args.no_snapshots:
        for t in tracks.values():
            if t.triggered and t.best_zone_crop is not None:
                safe_cls = t.resolved_class.replace("/", "-")
                fname = (
                    f"f{t.best_zone_frame:05d}_ID{t.track_id}_{safe_cls}_"
                    f"{t.direction}_sh{int(round(t.best_zone_sharpness))}.jpg"
                )
                cv2.imwrite(str(snap_dir / fname), t.best_zone_crop)

    # ==========================================================================
    # COMPUTE VERIFICATION & CALIBRATION METRICS
    # ==========================================================================
    total_unique_ids = len(tracks)
    short_fragments = [t for t in tracks.values() if t.frames_seen < SHORT_TRACK_FRAME_LIMIT]
    valid_track_count = max(0, total_unique_ids - len(short_fragments))
    class_flicker_count = sum(1 for t in tracks.values() if t.has_class_flicker)

    triggered_tracks = [t for t in tracks.values() if t.triggered]
    entry_count = sum(1 for t in triggered_tracks if t.direction == "ENTRY")
    exit_count = sum(1 for t in triggered_tracks if t.direction == "EXIT")

    class_breakdown: Dict[str, int] = {"CAR": 0, "BIKE/3W": 0, "TRUCK": 0}
    for t in triggered_tracks:
        cls_key = t.resolved_class
        class_breakdown[cls_key] = class_breakdown.get(cls_key, 0) + 1

    # Stationary & fragment filtering on untriggered zone crossings
    untriggered_moving: List[TrackState] = []
    stationary_zone_tracks: List[TrackState] = []
    fragment_zone_tracks: List[TrackState] = []

    for t in tracks.values():
        if t.zone_frames <= 0 or t.triggered:
            continue
        if t.frames_seen < SHORT_TRACK_FRAME_LIMIT:
            fragment_zone_tracks.append(t)
        elif abs(t.net_dy) < min_dir_disp_px:
            stationary_zone_tracks.append(t)
        else:
            untriggered_moving.append(t)

    # 1-to-1 Clamped ID-Switch Detection
    switches = detect_suspected_id_switches(tracks, fw, fh, stride=args.stride)
    if valid_track_count > 0:
        est_continuity_pct = max(0.0, (1.0 - (len(switches) / float(valid_track_count))) * 100.0)
    else:
        est_continuity_pct = 100.0

    # FPS-Aware Dwell Statistics
    dwell_frames = [t.zone_frames for t in triggered_tracks if t.zone_frames > 0]
    if dwell_frames:
        dwell_min = min(dwell_frames)
        dwell_med = float(statistics.median(dwell_frames))
        dwell_max = max(dwell_frames)
        dwell_med_sec = dwell_med / effective_fps
    else:
        dwell_min = 0
        dwell_med = 0.0
        dwell_max = 0
        dwell_med_sec = 0.0

    target_frames_lo = int(round(DWELL_MIN_SEC * effective_fps))
    target_frames_hi = int(round(DWELL_MAX_SEC * effective_fps))

    # Empirical Sharpness Band Evaluation (capped at Y <= 0.85, min width >= 190px on 4K)
    band_rows: List[str] = []
    best_band_info: Optional[Tuple[float, float, float, float]] = None  # (y_lo, y_hi, center, med_sharp)

    for idx, (y_lo, y_hi) in enumerate(band_edges):
        sh_vals = band_sharpness[idx]
        w_vals = band_widths[idx]
        n_samples = len(sh_vals)
        n_vehs = len(band_vehs[idx])

        if n_samples > 0:
            med_sh = float(np.median(sh_vals))
            p75_sh = float(np.percentile(sh_vals, 75))
            med_w = float(np.median(w_vals))
        else:
            med_sh, p75_sh, med_w = 0.0, 0.0, 0.0

        if y_hi > MAX_RECOMMENDED_Y_RATIO + 1e-6:
            status = "EDGE_CLIP_RISK"
        elif med_w < min_usable_width or n_samples < MIN_BAND_SAMPLES or n_vehs < MIN_BAND_VEHS:
            status = "TOO_SMALL/SPARSE"
        else:
            status = "OK"
            if best_band_info is None or med_sh > best_band_info[3]:
                best_band_info = (y_lo, y_hi, round(0.5 * (y_lo + y_hi), 3), med_sh)

        band_rows.append(
            f"  Y {int(round(y_lo * 100)):2d}%-{int(round(y_hi * 100)):3d}% | "
            f"MedSharp={med_sh:7.1f} | P75={p75_sh:7.1f} | MedVehW={med_w:5.0f}px | "
            f"Samples={n_samples:4d} | Vehs={n_vehs:2d} | {status}"
        )

    # Pre-Gate Checks
    expected_processed = (
        meta_frames if args.stride == 1 else math.ceil(meta_frames / float(args.stride))
    )
    unintended_skips = max(0, expected_processed - frames_processed) if meta_frames > 0 else 0

    gate_zero_skip = (unintended_skips == 0) and (args.stride == 1)
    gate_continuity = est_continuity_pct >= CONTINUITY_TARGET_PCT
    gate_untriggered = len(untriggered_moving) == 0
    gate_dwell = (DWELL_MIN_SEC <= dwell_med_sec <= DWELL_MAX_SEC) and (len(dwell_frames) > 0)

    def tag(ok: bool) -> str:
        return "PASS" if ok else "WARN"

    # ==========================================================================
    # FORMAT & PRINT FULL REPORT
    # ==========================================================================
    zone_top_px_final = int(round((zone_center_ratio - zone_half_ratio) * fh))
    zone_bot_px_final = int(round((zone_center_ratio + zone_half_ratio) * fh))
    active_fps = frames_processed / max(active_time_sec, 1e-6)
    max_dist_used = min(ID_SWITCH_MAX_DIST_CAP_PX, math.hypot(fw, fh) * ID_SWITCH_MAX_DIST_RATIO)

    lines: List[str] = [
        "=" * 80,
        "PHASE 1.5 VERIFICATION & FOCAL-PLANE CALIBRATION REPORT",
        "=" * 80,
        f"Video Source             : {video_path}",
        f"Resolution / Source FPS  : {fw}x{fh} @ {src_fps:.2f} FPS (Stride={args.stride}, Eff={effective_fps:.2f} FPS)",
        f"Model / Device / ImgSz   : {args.model} | {device} (FP16={use_half}) | imgsz={args.imgsz} | agnostic_nms=True",
        f"Tracker Config           : {tracker_path}",
        f"Final Zone Setting       : Y={zone_center_ratio:.3f} +/-{zone_half_ratio:.3f} [{zone_top_px_final}-{zone_bot_px_final}px]",
        f"Proxy Sharpness Grid     : {PROXY_W}x{PROXY_H} (Native 4K for tracking & crops)",
        "-" * 80,
        "1. DETERMINISTIC PLAYBACK & SPEED",
        f"  Frames Processed       : {frames_processed} (Container metadata: {meta_frames}) | "
        f"Unintended Skips: {unintended_skips} | Stride Skipped: {frames_stride_skipped}",
        f"  Active Processing Speed: {active_fps:.2f} FPS (active time {active_time_sec:.2f}s)",
        "-" * 80,
        "2. VEHICLE TRACKING & STATE MACHINE HEALTH",
        f"  Total Unique Track IDs : {total_unique_ids}",
        f"  Short Fragment Tracks  : {len(short_fragments)} (< {SHORT_TRACK_FRAME_LIMIT} frames)",
        f"  Untracked ROI Dets     : {untracked_roi_dets}",
        f"  Suspected ID Switches  : {len(switches)} (Est. Continuity: {est_continuity_pct:.1f}% | 1-to-1 clamp<={max_dist_used:.0f}px)",
        f"  Class-Flicker Tracks   : {class_flicker_count} (resolved via conf-weighted vote)",
        f"  Triggered Vehicles     : {len(triggered_tracks)} (ENTRY={entry_count}, EXIT={exit_count})",
        f"  Class Breakdown        : {class_breakdown}",
        f"  Zone-Cross Untriggered : {len(untriggered_moving)} (moving tracks >= {SHORT_TRACK_FRAME_LIMIT}f & |dy|>={min_dir_disp_px:.0f}px)",
        f"  Stationary Zone Tracks : {len(stationary_zone_tracks)} (excluded static boundary objects; fragments excluded={len(fragment_zone_tracks)})",
        f"  Zone Dwell (FPS-Aware) : min={dwell_min}f, median={dwell_med:.1f}f ({dwell_med_sec:.2f}s), max={dwell_max}f "
        f"(target: {DWELL_MIN_SEC:.2f}s-{DWELL_MAX_SEC:.2f}s / ~{target_frames_lo}-{target_frames_hi}f)",
    ]

    if switches:
        lines.append("  Suspected Switch Log   :")
        for ev in switches[:20]:
            lines.append(
                f"- Frame {ev.frame_idx:05d}: ID:{ev.old_id} -> ID:{ev.new_id} "
                f"(gap dist={ev.dist_px:.1f}px, dt={ev.frame_gap}f)"
            )
        if len(switches) > 20:
            lines.append(f"  ... ({len(switches) - 20} more switches omitted)")
    else:
        lines.append("  Suspected Switch Log   : None")

    if untriggered_moving:
        fmt_u = ", ".join(
            f"ID:{t.track_id}(f{t.first_frame}-{t.last_frame},zf={t.zone_frames},dy={t.net_dy:+.0f}px)"
            for t in sorted(untriggered_moving, key=lambda x: x.first_frame)[:15]
        )
        lines.append(f"  Untriggered Crossings  : {fmt_u}")
    else:
        lines.append("  Untriggered Crossings  : None")

    if stationary_zone_tracks:
        fmt_s = ", ".join(
            f"ID:{t.track_id}(f{t.first_frame}-{t.last_frame},zf={t.zone_frames},dy={t.net_dy:+.0f}px)"
            for t in sorted(stationary_zone_tracks, key=lambda x: x.first_frame)[:15]
        )
        lines.append(f"  Stationary Log         : {fmt_s}")
    else:
        lines.append("  Stationary Log         : None")

    lines.extend(
        [
            "-" * 80,
            f"3. EMPIRICAL SHARPNESS BY 5% VERTICAL Y-BAND (Proxy 720p | MinW>={min_usable_width}px | Cap Y<={int(MAX_RECOMMENDED_Y_RATIO*100)}%)",
            *band_rows,
            "-" * 80,
        ]
    )

    if best_band_info is not None:
        b_lo, b_hi, b_center, b_sh = best_band_info
        lines.append(
            f"RECOMMENDED PHASE 2 FOCAL BAND : {int(round(b_lo*100))}%-{int(round(b_hi*100))}% "
            f"(Set ZONE_CENTER_RATIO = {b_center:.3f}, MedSharp = {b_sh:.1f})"
        )
    else:
        lines.append(
            f"RECOMMENDED PHASE 2 FOCAL BAND : Keep locked Y={zone_center_ratio:.3f} (no band met all thresholds)"
        )

    lines.extend(
        [
            "-" * 80,
            "4. PHASE 1.5 AUTOMATED PRE-GATE CHECKS (Confirm visually before Phase 2)",
            f"  [ {tag(gate_zero_skip)} ] Zero Skipped Frames (unintended={unintended_skips}, stride={args.stride})",
            f"  [ {tag(gate_continuity)} ] Auto Continuity Estimate >= {CONTINUITY_TARGET_PCT:.0f}% ({est_continuity_pct:.1f}%)",
            f"  [ {tag(gate_untriggered)} ] Zero Untriggered Moving Zone Crossings ({len(untriggered_moving)})",
            f"  [ {tag(gate_dwell)} ] Healthy Zone Dwell for Phase 2 Top-3 Buffer (median={dwell_med_sec:.2f}s / {dwell_med:.1f}f)",
            "=" * 80,
        ]
    )

    report_text = "\n".join(lines)
    print("\n" + report_text)

    report_file = out_dir / "phase1_5_verification_report.txt"
    report_file.write_text(report_text + "\n", encoding="utf-8")
    print(f"\n[INFO] Report saved to   : {report_file}")
    if not args.no_snapshots:
        print(f"[INFO] Snapshots saved to: {snap_dir}")


if __name__ == "__main__":
    main()
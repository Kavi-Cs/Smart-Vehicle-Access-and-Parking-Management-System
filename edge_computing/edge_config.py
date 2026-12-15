import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv

    # 1. Load edge_computing/.env first (highest .env priority)
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    # 2. Fallback to backend/.env for shared values like CAMERA_API_KEY
    load_dotenv(dotenv_path=BASE_DIR.parent / "backend" / ".env", override=False)
except ImportError:
    pass


def _env_str(key: str, default: str) -> str:
    val = os.getenv(key)
    return val.strip() if val is not None and val.strip() != "" else default


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    return float(val.strip())


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def apply_thread_env() -> None:
    """Pin native library thread pools BEFORE importing numpy/cv2/torch/onnxruntime."""
    threads = str(_env_int("ANPR_NATIVE_THREADS", 2))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, threads)


@dataclass(frozen=True)
class EdgeSettings:
    base_dir: Path
    source: str
    vehicle_model: str
    plate_model: str
    ocr_model: str
    output_dir: Path

    # Threading & Compute
    cv2_threads: int
    torch_threads: int
    force_cpu: bool

    # Detection & OCR Thresholds
    veh_imgsz: int
    plate_imgsz: int
    veh_conf: float
    plate_conf: float
    min_plate_w: int
    min_plate_h: int
    min_ocr_conf: float
    min_char_conf: float
    min_votes: int
    max_votes: int
    dedup_window: float

    # Stream & Web Dashboard
    web_host: str
    port: int
    cors_allow_origin: str
    display_width: int
    display_fps: float
    jpeg_quality: int

    # Behavior Flags
    invert_direction: bool
    full_frame: bool
    no_province: bool
    loop: bool
    hold_dashboard: bool
    no_web: bool
    show_window: bool

    # Backend Integration
    backend_url: str
    api_key: str
    no_backend: bool
    sync_mode: str


EDGE_CFG = EdgeSettings(
    base_dir=BASE_DIR,
    source=_env_str("ANPR_SOURCE", ""),
    vehicle_model=_env_str("ANPR_VEHICLE_MODEL", "yolo11n.pt"),
    plate_model=_env_str("ANPR_PLATE_MODEL", "finetune_steep_angle_final/weights/best.pt"),
    ocr_model=_env_str("ANPR_OCR_MODEL", "cct-xs-v1-global-model"),
    output_dir=Path(_env_str("ANPR_OUTPUT_DIR", str(BASE_DIR / "anpr_pro_output"))),
    cv2_threads=_env_int("ANPR_CV2_THREADS", 2),
    torch_threads=_env_int("ANPR_TORCH_THREADS", 4),
    force_cpu=_env_bool("ANPR_FORCE_CPU", False),
    veh_imgsz=_env_int("ANPR_VEH_IMGSZ", 640),
    plate_imgsz=_env_int("ANPR_PLATE_IMGSZ", 320),
    veh_conf=_env_float("ANPR_VEH_CONF", 0.35),
    plate_conf=_env_float("ANPR_PLATE_CONF", 0.40),
    min_plate_w=_env_int("ANPR_MIN_PLATE_W", 48),
    min_plate_h=_env_int("ANPR_MIN_PLATE_H", 16),
    min_ocr_conf=_env_float("ANPR_MIN_OCR_CONF", 0.62),
    min_char_conf=_env_float("ANPR_MIN_CHAR_CONF", 0.32),
    min_votes=_env_int("ANPR_MIN_VOTES", 3),
    max_votes=_env_int("ANPR_MAX_VOTES", 9),
    dedup_window=_env_float("ANPR_DEDUP_WINDOW", 30.0),
    web_host=_env_str("ANPR_WEB_HOST", "0.0.0.0"),
    port=_env_int("ANPR_PORT", 8001),
    cors_allow_origin=_env_str("ANPR_CORS_ORIGIN", "*"),
    display_width=_env_int("ANPR_DISPLAY_WIDTH", 960),
    display_fps=_env_float("ANPR_DISPLAY_FPS", 30.0),
    jpeg_quality=_env_int("ANPR_JPEG_QUALITY", 78),
    invert_direction=_env_bool("ANPR_INVERT_DIRECTION", False),
    full_frame=_env_bool("ANPR_FULL_FRAME", False),
    no_province=_env_bool("ANPR_NO_PROVINCE", False),
    loop=_env_bool("ANPR_LOOP", False),
    hold_dashboard=_env_bool("ANPR_HOLD_DASHBOARD", False),
    no_web=_env_bool("ANPR_NO_WEB", False),
    show_window=_env_bool("ANPR_SHOW_WINDOW", False),
    backend_url=_env_str("BACKEND_API_URL", "http://127.0.0.1:8000"),
    api_key=_env_str("CAMERA_API_KEY", ""),
    no_backend=_env_bool("ANPR_NO_BACKEND", False),
    sync_mode=_env_str("ANPR_SYNC_MODE", "final"),
)
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv

# Load backend/.env if present without overriding OS-level environment variables
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)


def _get_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _get_int(key: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError as exc:
        raise RuntimeError(f"Environment variable {key} must be an integer.") from exc


def _get_csv(key: str, default: str) -> Tuple[str, ...]:
    raw = os.getenv(key, default)
    items = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not items:
        return tuple(item.strip() for item in default.split(",") if item.strip())
    return items


@dataclass(frozen=True)
class Settings:
    # Application Metadata
    app_title: str
    app_version: str
    app_timezone: str

    # Database & Connection Pool
    database_url: str
    db_pool_size: int
    db_max_overflow: int
    db_pool_timeout: int
    db_pool_recycle: int
    db_echo: bool
    db_auto_create_tables: bool

    # Security & JWT
    jwt_secret_key: str
    jwt_algorithm: str
    access_token_expire_minutes: int
    camera_api_key: str

    # CORS & Gate Camera Mapping
    cors_allow_origins: Tuple[str, ...]
    entry_camera_ids: Tuple[str, ...]
    exit_camera_ids: Tuple[str, ...]

    # Query Defaults
    default_events_limit: int
    default_alerts_limit: int

    @property
    def access_token_expire_seconds(self) -> int:
        return self.access_token_expire_minutes * 60

    @property
    def all_camera_ids(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys((*self.entry_camera_ids, *self.exit_camera_ids)))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL is missing from environment / backend/.env")

    jwt_secret_key = os.getenv("JWT_SECRET_KEY", "").strip()
    if not jwt_secret_key:
        raise RuntimeError("JWT_SECRET_KEY is missing from environment / backend/.env")

    return Settings(
        app_title=os.getenv("APP_TITLE", "SmartVehicle API").strip(),
        app_version=os.getenv("APP_VERSION", "1.0.0").strip(),
        app_timezone=os.getenv("APP_TIMEZONE", "Asia/Colombo").strip(),
        database_url=database_url,
        db_pool_size=_get_int("DB_POOL_SIZE", 10, minimum=1),
        db_max_overflow=_get_int("DB_MAX_OVERFLOW", 20, minimum=0),
        db_pool_timeout=_get_int("DB_POOL_TIMEOUT", 30, minimum=1),
        db_pool_recycle=_get_int("DB_POOL_RECYCLE", 1800, minimum=60),
        db_echo=_get_bool("DB_ECHO", False),
        db_auto_create_tables=_get_bool("DB_AUTO_CREATE_TABLES", True),
        jwt_secret_key=jwt_secret_key,
        jwt_algorithm=os.getenv("JWT_ALGORITHM", "HS256").strip(),
        access_token_expire_minutes=_get_int("ACCESS_TOKEN_EXPIRE_MINUTES", 30, minimum=1),
        camera_api_key=os.getenv("CAMERA_API_KEY", "").strip(),
        cors_allow_origins=_get_csv(
            "CORS_ALLOW_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ),
        entry_camera_ids=_get_csv("ENTRY_CAMERA_IDS", "ENTRY_CAM_01"),
        exit_camera_ids=_get_csv("EXIT_CAMERA_IDS", "EXIT_CAM_01"),
        default_events_limit=_get_int("DEFAULT_EVENTS_LIMIT", 100, minimum=1),
        default_alerts_limit=_get_int("DEFAULT_ALERTS_LIMIT", 100, minimum=1),
    )


settings = get_settings()
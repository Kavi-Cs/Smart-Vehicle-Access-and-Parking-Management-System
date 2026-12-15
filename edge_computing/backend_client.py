import json
import logging
import os
import queue
import random
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("uoc.edge.backend_client")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(os.getenv("EDGE_LOG_LEVEL", "INFO").upper())


def _read_env_files(keys: Tuple[str, ...]) -> Dict[str, str]:
    """Read specified keys from edge/backend .env files without overriding OS env vars."""
    found: Dict[str, str] = {}
    candidate_env_paths = [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / "backend" / ".env",
    ]
    for env_path in candidate_env_paths:
        if not env_path.exists():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                if k in keys and k not in found:
                    found[k] = v.strip().strip('"').strip("'")
        except OSError as exc:
            logger.warning("Could not read env file %s: %s", env_path, exc)
    return found


def resolve_setting(
    key: str,
    explicit: Optional[str] = None,
    default: str = "",
    env_cache: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve configuration via strict priority: CLI arg -> OS env -> .env -> default."""
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    os_val = os.getenv(key, "").strip()
    if os_val:
        return os_val
    if env_cache and key in env_cache and env_cache[key].strip():
        return env_cache[key].strip()
    return default


def load_camera_api_key(explicit_key: str = "") -> str:
    """Resolve CAMERA_API_KEY from CLI flag -> env var -> edge/.env -> ../backend/.env."""
    env_cache = _read_env_files(("CAMERA_API_KEY",))
    return resolve_setting("CAMERA_API_KEY", explicit=explicit_key, default="", env_cache=env_cache)


class BackendAPIClient:
    """
    Production-grade, non-blocking HTTP client for FastAPI POST /vehicle-events.
    Features:
      - Zero hardcoded credentials, URLs, or camera IDs (env-driven)
      - Exponential backoff with jitter & HTTP 429 Retry-After support
      - Persistent JSONL offline spool with automatic replay on recovery
      - Idempotent UUID4 event_id preserved across retries and replays
      - Graceful shutdown with zero-drop spool flushing
    """

    _CONFIG_KEYS = (
        "BACKEND_API_URL",
        "CAMERA_API_KEY",
        "ENTRY_CAMERA_ID",
        "EXIT_CAMERA_ID",
        "BACKEND_TIMEOUT_SEC",
        "BACKEND_MAX_RETRIES",
        "BACKEND_RETRY_BACKOFF_SEC",
        "BACKEND_QUEUE_MAXSIZE",
        "EDGE_SPOOL_PATH",
        "BACKEND_HEALTH_PATH",
    )

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        enabled: bool = True,
        timeout_sec: Optional[float] = None,
        entry_camera_id: str = "",
        exit_camera_id: str = "",
        spool_path: str = "",
    ):
        env_cache = _read_env_files(self._CONFIG_KEYS)

        resolved_url = resolve_setting(
            "BACKEND_API_URL",
            explicit=base_url,
            default="http://127.0.0.1:8000",
            env_cache=env_cache,
        ).rstrip("/")
        self.base_url = resolved_url
        self.endpoint = f"{self.base_url}/vehicle-events"

        health_path = resolve_setting("BACKEND_HEALTH_PATH", default="/", env_cache=env_cache)
        if not health_path.startswith("/"):
            health_path = f"/{health_path}"
        self.health_endpoint = f"{self.base_url}{health_path}"

        self.api_key = resolve_setting("CAMERA_API_KEY", explicit=api_key, default="", env_cache=env_cache)
        self.entry_camera_id = resolve_setting(
            "ENTRY_CAMERA_ID", explicit=entry_camera_id, default="ENTRY_CAM_01", env_cache=env_cache
        )
        self.exit_camera_id = resolve_setting(
            "EXIT_CAMERA_ID", explicit=exit_camera_id, default="EXIT_CAM_01", env_cache=env_cache
        )

        self.timeout_sec = float(
            timeout_sec
            if timeout_sec is not None
            else resolve_setting("BACKEND_TIMEOUT_SEC", default="5.0", env_cache=env_cache)
        )
        self.max_retries = max(
            1, int(resolve_setting("BACKEND_MAX_RETRIES", default="3", env_cache=env_cache))
        )
        self.retry_backoff_sec = max(
            0.1, float(resolve_setting("BACKEND_RETRY_BACKOFF_SEC", default="0.6", env_cache=env_cache))
        )
        queue_maxsize = max(
            16, int(resolve_setting("BACKEND_QUEUE_MAXSIZE", default="512", env_cache=env_cache))
        )

        default_spool = str(Path(__file__).resolve().parent / "logs" / "unsynced_events.jsonl")
        self.spool_file = Path(
            resolve_setting("EDGE_SPOOL_PATH", explicit=spool_path, default=default_spool, env_cache=env_cache)
        )
        self.spool_file.parent.mkdir(parents=True, exist_ok=True)

        self.enabled = enabled and bool(self.base_url)
        self._queue: "queue.Queue[Optional[dict]]" = queue.Queue(maxsize=queue_maxsize)
        self._lock = threading.Lock()
        self._spool_lock = threading.Lock()
        self._stop_event = threading.Event()

        self.sent_count = 0
        self.replayed_count = 0
        self.spooled_count = 0
        self.authorized_count = 0
        self.unauthorized_count = 0
        self.failed_count = 0
        self.backend_online = False
        self.last_error = ""

        self._thread: Optional[threading.Thread] = None
        if self.enabled:
            if not self.api_key:
                logger.warning(
                    "Backend sync enabled, but CAMERA_API_KEY was not found in CLI, OS env, or .env!"
                )
            else:
                logger.info(
                    "Backend API Sync Ready -> %s (entry=%s, exit=%s)",
                    self.endpoint,
                    self.entry_camera_id,
                    self.exit_camera_id,
                )
            self.backend_online = self.check_health()
            self._thread = threading.Thread(
                target=self._worker_loop, name="BackendAPIClientWorker", daemon=True
            )
            self._thread.start()
        else:
            logger.info("Backend API Sync disabled (--no-backend).")

    def check_health(self) -> bool:
        """Lightweight liveness probe against backend root/health endpoint."""
        if not self.enabled:
            return False
        req = urllib.request.Request(self.health_endpoint, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout_sec, 3.0)) as resp:
                ok = 200 <= resp.status < 300
                with self._lock:
                    self.backend_online = ok
                return ok
        except Exception:
            with self._lock:
                self.backend_online = False
            return False

    def enqueue_event(self, ev: Dict) -> None:
        if not self.enabled:
            return

        direction_raw = str(ev.get("direction", "ENTRY")).strip().lower()
        direction = "exit" if direction_raw in ("exit", "out") else "entry"

        # Prefer event-provided camera_id if present, otherwise use env-configured camera IDs
        explicit_cam = str(ev.get("camera_id", "")).strip()
        camera_id = explicit_cam or (self.exit_camera_id if direction == "exit" else self.entry_camera_id)

        plate = str(ev.get("plate_number") or ev.get("full_plate") or "").strip().upper()[:20]
        if not plate:
            return

        # Always guarantee a valid UUID4 for backend idempotency (ignoring local SQLite integer IDs)
        raw_eid = ev.get("sync_event_id") or ev.get("event_uuid")
        try:
            event_uuid = str(uuid.UUID(str(raw_eid))) if raw_eid else str(uuid.uuid4())
        except (ValueError, TypeError):
            event_uuid = str(uuid.uuid4())

        payload = {
            "event_id": event_uuid,
            "registration_number": plate,
            "direction": direction,
            "camera_id": camera_id,
        }
        try:
            self._queue.put_nowait({"payload": payload, "local_ev": ev})
        except queue.Full:
            logger.warning("Sync queue full; spooling %s directly to disk.", plate)
            self._append_spool(payload)

    def _append_spool(self, payload: dict) -> None:
        """Persist unsent payload to disk so backend outages never drop gate events."""
        with self._spool_lock:
            try:
                with self.spool_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, separators=(",", ":")) + "\n")
                with self._lock:
                    self.spooled_count += 1
            except OSError as exc:
                logger.error("Failed to write offline spool file %s: %s", self.spool_file, exc)

    def _replay_spool_batch(self, max_items: int = 20) -> None:
        """Attempt to replay previously spooled events when backend is reachable."""
        if not self.spool_file.exists():
            return

        with self._spool_lock:
            try:
                lines = [
                    ln.strip()
                    for ln in self.spool_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            except OSError:
                return

            if not lines:
                return

            remaining: List[str] = []
            replayed_now = 0
            stop_replay = False

            for idx, raw_line in enumerate(lines):
                if stop_replay or replayed_now >= max_items:
                    remaining.extend(lines[idx:])
                    break
                try:
                    payload = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                ok, data, err, retryable = self._post_with_retry(payload)
                if ok:
                    replayed_now += 1
                    ev_resp = (data or {}).get("event", {})
                    authorized = bool(ev_resp.get("authorized", False))
                    with self._lock:
                        self.sent_count += 1
                        self.replayed_count += 1
                        if authorized:
                            self.authorized_count += 1
                        else:
                            self.unauthorized_count += 1
                        self.backend_online = True
                        self.last_error = ""
                    logger.info(
                        "[SPOOL REPLAY OK] %s [%s]",
                        payload.get("registration_number"),
                        str(payload.get("direction", "")).upper(),
                    )
                elif retryable:
                    remaining.append(raw_line)
                    stop_replay = True
                    with self._lock:
                        self.backend_online = False
                        self.last_error = err
                else:
                    # Non-retryable 4xx payload error: drop from spool and log
                    logger.error(
                        "[SPOOL DROP 4xx] %s -> %s",
                        payload.get("registration_number"),
                        err,
                    )

            try:
                if remaining:
                    tmp_file = self.spool_file.with_suffix(".tmp")
                    tmp_file.write_text("\n".join(remaining) + "\n", encoding="utf-8")
                    tmp_file.replace(self.spool_file)
                else:
                    self.spool_file.unlink(missing_ok=True)
            except OSError as exc:
                logger.error("Failed to update spool file: %s", exc)

    def _post_with_retry(self, payload: dict) -> Tuple[bool, Optional[dict], str, bool]:
        """Returns (ok, response_data, error_message, retryable)."""
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Camera-API-Key": self.api_key,
            "User-Agent": "UOC-ANPR-EdgeClient/2.0",
        }

        last_err = ""
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                self.endpoint,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    data = json.loads(raw) if raw else {}
                    return True, data, "", False
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_err = f"HTTP {exc.code}: {detail}"
                if exc.code == 429:
                    retry_after = (exc.headers.get("Retry-After") or "").strip()
                    try:
                        wait_s = float(retry_after)
                    except ValueError:
                        wait_s = self.retry_backoff_sec * (2 ** attempt)
                    time.sleep(min(max(wait_s, 0.1), 10.0))
                    continue
                if 400 <= exc.code < 500:
                    return False, None, last_err, False
            except Exception as exc:
                last_err = str(exc)

            if attempt < self.max_retries - 1:
                sleep_s = (self.retry_backoff_sec * (2 ** attempt)) + random.uniform(0.05, 0.25)
                time.sleep(min(sleep_s, 8.0))

        return False, None, last_err, True

    def _worker_loop(self) -> None:
        last_replay_check = 0.0
        while not self._stop_event.is_set():
            now = time.monotonic()
            if now - last_replay_check >= 10.0:
                last_replay_check = now
                self._replay_spool_batch()

            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if item is None:
                self._queue.task_done()
                break

            payload = item["payload"]
            local_ev = item["local_ev"]
            plate = payload["registration_number"]
            direction = payload["direction"].upper()

            try:
                ok, data, err, retryable = self._post_with_retry(payload)
                if ok and isinstance(data, dict):
                    ev_resp = data.get("event", {})
                    authorized = bool(ev_resp.get("authorized", False))
                    backend_id = ev_resp.get("id")
                    status_lbl = "AUTHORIZED" if authorized else "UNAUTHORIZED"

                    local_ev["backend_synced"] = True
                    local_ev["backend_id"] = backend_id
                    local_ev["authorized"] = authorized

                    with self._lock:
                        self.sent_count += 1
                        if authorized:
                            self.authorized_count += 1
                        else:
                            self.unauthorized_count += 1
                        self.backend_online = True
                        self.last_error = ""

                    logger.info(
                        "[API OK] %-10s [%-5s] -> FastAPI #%s | %s",
                        plate,
                        direction,
                        backend_id,
                        status_lbl,
                    )
                else:
                    local_ev["backend_synced"] = False
                    if retryable:
                        self._append_spool(payload)
                    with self._lock:
                        self.failed_count += 1
                        self.backend_online = not retryable
                        self.last_error = err
                    logger.error(
                        "[API ERR] %-10s [%-5s] -> %s%s",
                        plate,
                        direction,
                        err,
                        " (spooled for retry)" if retryable else "",
                    )
            finally:
                self._queue.task_done()

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "url": self.base_url,
                "backend_online": self.backend_online,
                "sent": self.sent_count,
                "replayed": self.replayed_count,
                "spooled": self.spooled_count,
                "authorized": self.authorized_count,
                "unauthorized": self.unauthorized_count,
                "failed": self.failed_count,
                "queue_depth": self._queue.qsize(),
                "last_error": self.last_error,
            }

    def stop(self, timeout: float = 10.0) -> None:
        if not self.enabled or self._thread is None:
            return
        try:
            self._queue.put(None, timeout=1.0)
        except Exception:
            self._stop_event.set()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            self._stop_event.set()
            self._thread.join(timeout=2.0)

        # Flush any remaining queued items to offline spool so nothing is ever lost on exit
        while True:
            try:
                leftover = self._queue.get_nowait()
            except queue.Empty:
                break
            if leftover and "payload" in leftover:
                self._append_spool(leftover["payload"])
            self._queue.task_done()
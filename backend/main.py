import logging
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

import models
from auth import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from config import settings
from database import Base, SessionLocal, engine

logger = logging.getLogger("smartvehicle.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.db_auto_create_tables:
        Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_allow_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- CAMERA SERVICE AUTHENTICATION ----------

def verify_camera_api_key(
    x_camera_api_key: str | None = Header(default=None, alias="X-Camera-API-Key"),
):
    if not settings.camera_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Camera API authentication is not configured.",
        )

    if not x_camera_api_key or not secrets.compare_digest(
        x_camera_api_key,
        settings.camera_api_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing camera API key.",
        )

    return True


# ---------- DATABASE SESSION ----------

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------- AUTHENTICATION & RBAC ----------

bearer_scheme = HTTPBearer()


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> models.User:
    token = credentials.credentials

    try:
        payload = decode_access_token(token)
        user_id = int(payload["sub"])
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.get(models.User, user_id)

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or inactive.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


def require_admin(
    current_user: models.User = Depends(get_current_user),
) -> models.User:
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator permissions required.",
        )
    return current_user


# ---------- REQUEST SCHEMAS ----------

class VehicleCreate(BaseModel):
    registration_number: str = Field(min_length=1, max_length=20)
    vehicle_type: str = Field(min_length=1, max_length=30)


class VehicleApproval(BaseModel):
    approval_status: Literal["approved", "rejected"]


class UserRegister(BaseModel):
    full_name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    role: Literal["student", "staff"]

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Full name cannot be blank.")
        return value


class UserLogin(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class AlertStatusUpdate(BaseModel):
    status: Literal["acknowledged", "resolved"]


class VehicleEventCreate(BaseModel):
    event_id: str = Field(min_length=36, max_length=36)
    registration_number: str = Field(min_length=1, max_length=20)
    direction: Literal["entry", "exit"]
    camera_id: str = Field(min_length=1, max_length=30)

    @field_validator("event_id")
    @classmethod
    def validate_event_id(cls, value: str) -> str:
        try:
            parsed = uuid.UUID(value)
        except ValueError:
            raise ValueError("event_id must be a valid UUID.")
        if str(parsed) != value.lower():
            raise ValueError("event_id must be a canonical UUID.")
        return str(parsed)

    @field_validator("registration_number")
    @classmethod
    def normalize_registration_number(cls, value: str) -> str:
        value = value.strip().upper()
        if not value:
            raise ValueError("Registration number cannot be blank.")
        return value

    @field_validator("camera_id")
    @classmethod
    def validate_camera_direction(cls, value: str, info) -> str:
        cam = value.strip()
        direction = info.data.get("direction")

        if cam not in settings.all_camera_ids:
            raise ValueError(f"Unknown camera_id '{cam}'.")

        allowed_for_direction = (
            settings.entry_camera_ids
            if direction == "entry"
            else settings.exit_camera_ids
        )
        if direction and cam not in allowed_for_direction:
            raise ValueError(f"Camera {cam} cannot report a {direction} event.")

        return cam


# ---------- INTERNAL HELPERS ----------

def _compute_occupancy(db: Session) -> dict:
    """Compute vehicles currently inside campus using a single SQL window query + batched lookup."""
    normalized_reg = func.upper(func.trim(models.VehicleLog.registration_number))
    ranked_subq = (
        select(
            models.VehicleLog.id.label("log_id"),
            func.row_number()
            .over(
                partition_by=normalized_reg,
                order_by=(
                    models.VehicleLog.timestamp.desc(),
                    models.VehicleLog.id.desc(),
                ),
            )
            .label("rn"),
        )
        .subquery()
    )

    latest_logs = (
        db.query(models.VehicleLog)
        .join(ranked_subq, models.VehicleLog.id == ranked_subq.c.log_id)
        .filter(ranked_subq.c.rn == 1, models.VehicleLog.direction == "entry")
        .all()
    )

    vehicle_ids = {log.vehicle_id for log in latest_logs if log.vehicle_id is not None}
    vehicles_by_id = {}
    if vehicle_ids:
        vehicles_by_id = {
            v.id: v
            for v in db.query(models.Vehicle)
            .filter(models.Vehicle.id.in_(vehicle_ids))
            .all()
        }

    inside_vehicles = []
    for event in latest_logs:
        reg_num = event.registration_number.strip().upper()
        vehicle = vehicles_by_id.get(event.vehicle_id) if event.vehicle_id is not None else None
        inside_vehicles.append(
            {
                "vehicle_id": event.vehicle_id,
                "registration_number": reg_num,
                "vehicle_type": vehicle.vehicle_type if vehicle else "unknown",
                "approval_status": vehicle.approval_status if vehicle else "unknown",
                "authorized": event.authorized,
                "last_event": event.direction,
                "last_event_time": event.timestamp,
            }
        )

    # Put unauthorized vehicles first for easier security monitoring
    inside_vehicles.sort(key=lambda v: (v["authorized"], v["registration_number"]))

    authorized_count = sum(1 for v in inside_vehicles if v["authorized"])
    return {
        "vehicles_inside": len(inside_vehicles),
        "authorized_vehicles_inside": authorized_count,
        "unauthorized_vehicles_inside": len(inside_vehicles) - authorized_count,
        "vehicles": inside_vehicles,
    }


# ---------- BASIC & HEALTH ROUTES ----------

@app.get("/")
def home():
    return {
        "service": settings.app_title,
        "version": settings.app_version,
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/health/database")
def database_health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection unavailable.",
        )

    return {"status": "healthy", "database": "connected"}


# ---------- AUTHENTICATION ROUTES ----------

@app.post("/auth/register", status_code=201)
def register_user(user_data: UserRegister, db: Session = Depends(get_db)):
    email = str(user_data.email).strip().lower()

    new_user = models.User(
        full_name=user_data.full_name,
        email=email,
        password_hash=hash_password(user_data.password),
        role=user_data.role,
        is_active=True,
    )

    db.add(new_user)

    try:
        db.commit()
        db.refresh(new_user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    return {
        "message": "Account created successfully.",
        "user": {
            "id": new_user.id,
            "full_name": new_user.full_name,
            "email": new_user.email,
            "role": new_user.role,
        },
    }


@app.post("/auth/login")
def login_user(login_data: UserLogin, db: Session = Depends(get_db)):
    email = str(login_data.email).strip().lower()
    user = db.query(models.User).filter(models.User.email == email).first()

    if user is None or not verify_password(login_data.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account is inactive.",
        )

    access_token = create_access_token(user_id=user.id, role=user.role)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": settings.access_token_expire_seconds,
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": user.role,
        },
    }


@app.get("/auth/me")
def get_my_profile(current_user: models.User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "full_name": current_user.full_name,
        "email": current_user.email,
        "role": current_user.role,
    }


# ---------- VEHICLES ROUTES ----------

@app.get("/vehicles")
def list_vehicles(
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    vehicles = db.query(models.Vehicle).order_by(models.Vehicle.id).all()
    return [
        {
            "id": vehicle.id,
            "registration_number": vehicle.registration_number,
            "vehicle_type": vehicle.vehicle_type,
            "approval_status": vehicle.approval_status,
        }
        for vehicle in vehicles
    ]


@app.post("/vehicles", status_code=201)
def register_vehicle(
    vehicle: VehicleCreate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    registration_number = vehicle.registration_number.strip().upper()
    vehicle_type = vehicle.vehicle_type.strip().lower()

    if not registration_number or not vehicle_type:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Registration number and vehicle type cannot be blank.",
        )

    new_vehicle = models.Vehicle(
        registration_number=registration_number,
        vehicle_type=vehicle_type,
        approval_status="pending",
        owner_id=current_user.id,
    )

    db.add(new_vehicle)

    try:
        db.commit()
        db.refresh(new_vehicle)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This vehicle registration number is already registered.",
        )

    return {
        "message": "Vehicle registered successfully. Awaiting administrator approval.",
        "vehicle": {
            "id": new_vehicle.id,
            "registration_number": new_vehicle.registration_number,
            "vehicle_type": new_vehicle.vehicle_type,
            "approval_status": new_vehicle.approval_status,
            "owner_id": new_vehicle.owner_id,
        },
    }


@app.get("/vehicles/pending")
def list_pending_vehicles(
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    vehicles = (
        db.query(models.Vehicle)
        .filter(models.Vehicle.approval_status == "pending")
        .order_by(models.Vehicle.id)
        .all()
    )
    return [
        {
            "id": vehicle.id,
            "registration_number": vehicle.registration_number,
            "vehicle_type": vehicle.vehicle_type,
            "approval_status": vehicle.approval_status,
        }
        for vehicle in vehicles
    ]


@app.patch("/vehicles/{vehicle_id}/approval")
def approve_or_reject_vehicle(
    approval: VehicleApproval,
    vehicle_id: int = Path(gt=0),
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    vehicle = db.get(models.Vehicle, vehicle_id)

    if vehicle is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Vehicle not found.")

    if vehicle.approval_status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only pending registrations can be approved or rejected.",
        )

    vehicle.approval_status = approval.approval_status
    db.commit()
    db.refresh(vehicle)

    return {
        "message": f"Vehicle {approval.approval_status} successfully.",
        "vehicle": {
            "id": vehicle.id,
            "registration_number": vehicle.registration_number,
            "vehicle_type": vehicle.vehicle_type,
            "approval_status": vehicle.approval_status,
        },
    }


@app.get("/my-vehicles")
def list_my_vehicles(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    vehicles = (
        db.query(models.Vehicle)
        .filter(models.Vehicle.owner_id == current_user.id)
        .order_by(models.Vehicle.id)
        .all()
    )
    return [
        {
            "id": vehicle.id,
            "registration_number": vehicle.registration_number,
            "vehicle_type": vehicle.vehicle_type,
            "approval_status": vehicle.approval_status,
        }
        for vehicle in vehicles
    ]


@app.get("/my-vehicles/{vehicle_id}")
def get_my_vehicle(
    vehicle_id: int = Path(gt=0),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    vehicle = (
        db.query(models.Vehicle)
        .filter(
            models.Vehicle.id == vehicle_id,
            models.Vehicle.owner_id == current_user.id,
        )
        .first()
    )
    if vehicle is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Vehicle not found.")

    return {
        "id": vehicle.id,
        "registration_number": vehicle.registration_number,
        "vehicle_type": vehicle.vehicle_type,
        "approval_status": vehicle.approval_status,
    }


# ---------- VEHICLE EVENTS & HISTORY ----------

@app.get("/vehicle-events")
def list_vehicle_events(
    limit: int = Query(default=settings.default_events_limit, ge=1, le=500),
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    logs = (
        db.query(models.VehicleLog)
        .order_by(models.VehicleLog.timestamp.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": log.id,
            "registration_number": log.registration_number,
            "direction": log.direction,
            "camera_id": log.camera_id,
            "authorized": log.authorized,
            "timestamp": log.timestamp,
            "vehicle_id": log.vehicle_id,
        }
        for log in logs
    ]


@app.get("/vehicle-history/{registration_number}")
def get_vehicle_history(
    registration_number: str,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    normalized_number = registration_number.strip().upper()
    logs = (
        db.query(models.VehicleLog)
        .filter(models.VehicleLog.registration_number == normalized_number)
        .order_by(models.VehicleLog.timestamp.desc())
        .all()
    )
    return {
        "registration_number": normalized_number,
        "total_events": len(logs),
        "history": [
            {
                "id": log.id,
                "registration_number": log.registration_number,
                "direction": log.direction,
                "camera_id": log.camera_id,
                "authorized": log.authorized,
                "timestamp": log.timestamp,
                "vehicle_id": log.vehicle_id,
            }
            for log in logs
        ],
    }


@app.post("/vehicle-events", status_code=201)
def record_vehicle_event(
    event: VehicleEventCreate,
    db: Session = Depends(get_db),
    camera_authenticated: bool = Depends(verify_camera_api_key),
):
    vehicle = (
        db.query(models.Vehicle)
        .filter(models.Vehicle.registration_number == event.registration_number)
        .first()
    )

    authorized = vehicle is not None and vehicle.approval_status == "approved"

    log = models.VehicleLog(
        event_id=event.event_id,
        vehicle_id=vehicle.id if vehicle else None,
        registration_number=event.registration_number,
        direction=event.direction,
        camera_id=event.camera_id,
        authorized=authorized,
    )

    db.add(log)

    try:
        db.commit()
        db.refresh(log)
    except IntegrityError:
        db.rollback()
        existing_event = (
            db.query(models.VehicleLog)
            .filter(models.VehicleLog.event_id == event.event_id)
            .first()
        )
        if existing_event is not None:
            same_event = (
                existing_event.registration_number == event.registration_number
                and existing_event.direction == event.direction
                and existing_event.camera_id == event.camera_id
            )
            if not same_event:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="event_id was already used for a different event.",
                )
            return {
                "message": "Duplicate event ignored.",
                "event": {
                    "id": existing_event.id,
                    "event_id": existing_event.event_id,
                    "registration_number": existing_event.registration_number,
                    "direction": existing_event.direction,
                    "camera_id": existing_event.camera_id,
                    "authorized": existing_event.authorized,
                    "timestamp": existing_event.timestamp,
                    "vehicle_id": existing_event.vehicle_id,
                },
            }
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Event could not be recorded because of a database conflict.",
        )

    return {
        "message": "Vehicle event recorded.",
        "event": {
            "id": log.id,
            "event_id": log.event_id,
            "registration_number": log.registration_number,
            "direction": log.direction,
            "camera_id": log.camera_id,
            "authorized": log.authorized,
            "timestamp": log.timestamp,
            "vehicle_id": log.vehicle_id,
        },
    }


# ---------- OCCUPANCY, ALERTS & DASHBOARD STATS ----------

@app.get("/occupancy")
def get_occupancy(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    return _compute_occupancy(db)


@app.get("/security-alerts")
def get_security_alerts(
    limit: int = Query(default=settings.default_alerts_limit, ge=1, le=500),
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    alerts = (
        db.query(models.VehicleLog)
        .filter(models.VehicleLog.authorized.is_(False))
        .order_by(models.VehicleLog.timestamp.desc(), models.VehicleLog.id.desc())
        .limit(limit)
        .all()
    )

    return {
        "total_alerts": len(alerts),
        "unresolved_alerts": sum(1 for a in alerts if a.alert_status != "resolved"),
        "alerts": [
            {
                "id": alert.id,
                "registration_number": alert.registration_number,
                "direction": alert.direction,
                "timestamp": alert.timestamp,
                "vehicle_id": alert.vehicle_id,
                "status": alert.alert_status,
                "acknowledged_at": alert.acknowledged_at,
                "resolved_at": alert.resolved_at,
                "message": "Vehicle is not registered or has not been approved.",
            }
            for alert in alerts
        ],
    }


@app.patch("/security-alerts/{alert_id}")
def update_security_alert(
    alert_id: int,
    update: AlertStatusUpdate,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    alert = (
        db.query(models.VehicleLog)
        .filter(
            models.VehicleLog.id == alert_id,
            models.VehicleLog.authorized.is_(False),
        )
        .first()
    )

    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Security alert not found.",
        )

    if alert.alert_status == "resolved":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This alert has already been resolved.",
        )

    now_utc = datetime.now(timezone.utc)
    if update.status == "acknowledged":
        alert.alert_status = "acknowledged"
        alert.acknowledged_at = now_utc
    elif update.status == "resolved":
        alert.alert_status = "resolved"
        alert.resolved_at = now_utc

    db.commit()
    db.refresh(alert)

    return {
        "message": "Security alert updated successfully.",
        "alert": {
            "id": alert.id,
            "status": alert.alert_status,
            "acknowledged_at": alert.acknowledged_at,
            "resolved_at": alert.resolved_at,
        },
    }


@app.get("/dashboard/stats")
def get_dashboard_stats(
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_admin),
):
    total_vehicles = db.query(models.Vehicle).count()
    pending_vehicles = (
        db.query(models.Vehicle)
        .filter(models.Vehicle.approval_status == "pending")
        .count()
    )
    approved_vehicles = (
        db.query(models.Vehicle)
        .filter(models.Vehicle.approval_status == "approved")
        .count()
    )
    rejected_vehicles = (
        db.query(models.Vehicle)
        .filter(models.Vehicle.approval_status == "rejected")
        .count()
    )
    unauthorized_events = (
        db.query(models.VehicleLog)
        .filter(models.VehicleLog.authorized.is_(False))
        .count()
    )

    local_now = datetime.now(ZoneInfo(settings.app_timezone))
    local_midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    next_midnight = local_midnight + timedelta(days=1)

    start_utc = local_midnight.astimezone(timezone.utc)
    end_utc = next_midnight.astimezone(timezone.utc)

    entries_today = (
        db.query(models.VehicleLog)
        .filter(
            models.VehicleLog.direction == "entry",
            models.VehicleLog.timestamp >= start_utc,
            models.VehicleLog.timestamp < end_utc,
        )
        .count()
    )
    exits_today = (
        db.query(models.VehicleLog)
        .filter(
            models.VehicleLog.direction == "exit",
            models.VehicleLog.timestamp >= start_utc,
            models.VehicleLog.timestamp < end_utc,
        )
        .count()
    )

    occupancy = _compute_occupancy(db)

    return {
        "total_registered_vehicles": total_vehicles,
        "pending_approvals": pending_vehicles,
        "approved_vehicles": approved_vehicles,
        "rejected_vehicles": rejected_vehicles,
        "vehicles_inside": occupancy["vehicles_inside"],
        "unauthorized_events": unauthorized_events,
        "entries_today": entries_today,
        "exits_today": exits_today,
    }
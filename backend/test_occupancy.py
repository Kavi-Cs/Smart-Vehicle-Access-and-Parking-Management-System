import os
import uuid

import requests

from config import settings

API_BASE_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_URL = f"{API_BASE_URL}/vehicle-events"
TIMEOUT_SEC = float(os.getenv("TEST_TIMEOUT_SEC", "10"))
CAMERA_ID = settings.entry_camera_ids[0]

if not settings.camera_api_key:
    raise RuntimeError("CAMERA_API_KEY is missing from environment / .env")

payload = {
    "event_id": str(uuid.uuid4()),
    "registration_number": f"UNREG-{uuid.uuid4().hex[:4].upper()}",
    "direction": "entry",
    "camera_id": CAMERA_ID,
}
headers = {"X-Camera-API-Key": settings.camera_api_key}

response = requests.post(API_URL, json=payload, headers=headers, timeout=TIMEOUT_SEC)
print("UNREGISTERED VEHICLE TEST")
print("Status:", response.status_code)
print("Response:", response.text)

if response.status_code != 201:
    raise RuntimeError("Event recording failed.")

event = response.json()["event"]
assert event["authorized"] is False
assert event["vehicle_id"] is None

print("\nSUCCESS: Unregistered vehicle recorded as unauthorized.")
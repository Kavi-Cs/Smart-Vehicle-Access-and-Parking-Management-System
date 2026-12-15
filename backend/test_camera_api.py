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

event_id = str(uuid.uuid4())
payload = {
    "event_id": event_id,
    "registration_number": f"TST-{uuid.uuid4().hex[:4].upper()}",
    "direction": "entry",
    "camera_id": CAMERA_ID,
}
headers = {"X-Camera-API-Key": settings.camera_api_key}

first_response = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_SEC)
print("\nTEST 1 — First submission")
print("Status:", first_response.status_code)
print("Response:", first_response.text)
if first_response.status_code != 201:
    raise SystemExit("Test 1 failed. Fix this before continuing.")

second_response = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_SEC)
print("\nTEST 2 — Duplicate submission")
print("Status:", second_response.status_code)
print("Response:", second_response.text)
if second_response.status_code != 201:
    raise SystemExit("Test 2 failed: expected HTTP 201 for duplicate submission.")

first_event = first_response.json()["event"]
second_event = second_response.json()["event"]
if first_event["id"] != second_event["id"]:
    raise SystemExit("FAILED: duplicate created a different database event.")

print("\nSUCCESS: Both requests returned the same event ID:", first_event["id"])
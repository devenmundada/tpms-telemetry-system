from __future__ import annotations

import csv
import glob
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import serial
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
BASE_DIR = Path(__file__).resolve().parent

# Backend mock telemetry: 1 Hz synthetic USB-free rows. Override with env USE_MOCK_DATA=0 for real ESP32.
USE_MOCK_DATA = False
_m = os.environ.get("USE_MOCK_DATA")
if _m is not None and str(_m).strip() != "":
    USE_MOCK_DATA = str(_m).strip().lower() not in ("0", "false", "no", "off")

# Load best model + metadata (v2)
with open("model_meta_v2.json", "r", encoding="utf-8") as f:
    meta = json.load(f)


def resolve_model_file(best_model_name: str) -> str:
    normalized = best_model_name.strip().lower().replace("-", " ").replace("_", " ")
    # Accept common names from training metadata.
    aliases = {
        "xgboost": "xgb_model",
        "xgb": "xgb_model",
        "xgb model": "xgb_model",
        "random forest": "rf_model",
        "randomforest": "rf_model",
        "rf": "rf_model",
        "rf model": "rf_model",
    }
    key = aliases.get(normalized, normalized.replace(" ", "_"))

    candidates = [
        f"tpms_{key}_v2.pkl",
        f"tpms_{normalized.replace(' ', '_')}_v2.pkl",
        "tpms_xgb_model_v2.pkl",
    ]
    for candidate in candidates:
        if (BASE_DIR / candidate).exists():
            return candidate
    raise FileNotFoundError(
        f"Could not resolve model file from best_model='{best_model_name}'. "
        f"Tried: {', '.join(candidates)}"
    )


MODEL_FILE = resolve_model_file(meta.get("best_model", "XGBoost"))
model = joblib.load(BASE_DIR / MODEL_FILE)
FEATURES = meta["features"]

WEAR_WEIGHTS = meta["wear_weights"]
WINDOW = 5

# Rolling history buffer (mirrors TyreHealthPredictor class) — protected by state_lock
history: List[Dict[str, Any]] = []
cum_braking = 0
cum_turning = 0
cum_pothole = 0
cum_wear = 0.0
MAX_SPEED = 80.0
MAX_AZ = 16.0

# Thread-safe live telemetry + predictions
state_lock = threading.Lock()
latest_telemetry: Optional[Dict[str, Any]] = None
latest_prediction: Optional[Dict[str, Any]] = None

serial_status_lock = threading.Lock()
serial_status: Dict[str, Any] = {
    "connected": False,
    "port": None,
    "baud": int(os.environ.get("SERIAL_BAUD", "115200")),
    "last_error": None,
    "last_processing_error": None,
    "lines_ok": 0,
    "lines_skipped": 0,
    "last_line_time": None,
    "mock": False,
}

_WIFI_TIMEOUT_S = 10.0

wifi_status_lock = threading.Lock()
wifi_status: Dict[str, Any] = {
    "connected": False,
    "last_packet_time": None,
    "packets_received": 0,
    "packets_malformed": 0,
    "last_client_ip": None,
}

TELEMETRY_CSV_PATH = BASE_DIR / "live_telematics.csv"
TELEMETRY_COLUMNS = [
    "time_ms",
    "ax",
    "ay",
    "az",
    "gx",
    "speed_kmph",
    "steering_angle",
    "distance_cm",
    "gps_lat",
    "gps_lng",
    "gps_speed_kmph",
    "braking",
    "turning",
    "pothole",
    "wear_index",
    "total_dist_km",
]

_serial_boot_lock = threading.Lock()
_serial_daemon_spawned = False
_shutdown_serial = threading.Event()

_mock_boot_lock = threading.Lock()
_mock_daemon_spawned = False
_shutdown_mock = threading.Event()
_mock_state_lock = threading.Lock()
_mock_drive: Dict[str, Any] = {
    "time_ms": 0,
    "speed_kmph": 42.0,
    "steering_angle": 248.0,
    "total_dist_km": 0.0,
    "wear_index": 0.0,
    "brake_ticks": 0,
    "turn_ticks": 0,
    "pothole_ticks": 0,
    "gps_lat": 19.0760,
    "gps_lng": 72.8777,
}


def detect_serial_port() -> Optional[str]:
    """Prefer SERIAL_PORT env; otherwise pick first plausible macOS USB serial device."""
    env_port = os.environ.get("SERIAL_PORT")
    if env_port and Path(env_port).exists():
        return env_port
    if env_port:
        return env_port
    patterns = [
        "/dev/cu.usbserial*",
        "/dev/cu.usbmodem*",
        "/dev/cu.SLAB_*",
        "/dev/cu.wchusbserial*",
        "/dev/cu.usbserial-*",
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    return None


def parse_esp_csv_row(line: str) -> Optional[Dict[str, Any]]:
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    parts = s.split(",")
    if len(parts) != len(TELEMETRY_COLUMNS):
        return None
    try:
        return {
            "time_ms": int(float(parts[0])),
            "ax": float(parts[1]),
            "ay": float(parts[2]),
            "az": float(parts[3]),
            "gx": float(parts[4]),
            "speed_kmph": float(parts[5]),
            "steering_angle": float(parts[6]),
            "distance_cm": float(parts[7]),
            "gps_lat": float(parts[8]),
            "gps_lng": float(parts[9]),
            "gps_speed_kmph": float(parts[10]),
            "braking": float(parts[11]),
            "turning": float(parts[12]),
            "pothole": float(parts[13]),
            "wear_index": float(parts[14]),
            "total_dist_km": float(parts[15]),
        }
    except (ValueError, TypeError):
        return None


def row_for_ml(full: Dict[str, Any]) -> Dict[str, Any]:
    """Subset required by the existing feature pipeline."""
    return {
        "ax": full["ax"],
        "ay": full["ay"],
        "az": full["az"],
        "gx": full["gx"],
        "speed_kmph": full["speed_kmph"],
        "steering_angle": full["steering_angle"],
        "distance_cm": full["distance_cm"],
        "gps_speed_kmph": full["gps_speed_kmph"],
        "braking": full["braking"],
        "turning": full["turning"],
        "pothole": full["pothole"],
    }


def _compute_prediction(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run the ML pipeline for one logical sample. Mutates global history / cumulative counters.
    Caller must hold state_lock.
    """
    global history, cum_braking, cum_turning, cum_pothole, cum_wear

    ax, ay, az = row["ax"], row["ay"], row["az"]
    sp = row["speed_kmph"]

    cum_braking += row["braking"]
    cum_turning += row["turning"]
    cum_pothole += row["pothole"]

    wear_now = (
        WEAR_WEIGHTS["braking"] * row["braking"]
        + WEAR_WEIGHTS["turning"] * row["turning"]
        + WEAR_WEIGHTS["pothole"] * row["pothole"]
        + WEAR_WEIGHTS["speed"] * (sp / MAX_SPEED)
        + WEAR_WEIGHTS["vibration"] * (abs(az) / MAX_AZ)
    )
    cum_wear += wear_now

    prev = history[-1] if history else row
    history.append(row)
    if len(history) > WINDOW:
        history.pop(0)

    speeds = [h["speed_kmph"] for h in history]
    dists = [h["distance_cm"] for h in history]
    axes_x = [h["ax"] for h in history]
    axes_y = [h["ay"] for h in history]
    axes_z = [h["az"] for h in history]

    ax_diff = ax - prev["ax"]
    ay_diff = ay - prev["ay"]
    az_diff = az - prev["az"]
    jerk = np.sqrt(ax_diff**2 + ay_diff**2 + az_diff**2)

    fv = {
        "ax": ax,
        "ay": ay,
        "az": az,
        "gx": row["gx"],
        "speed_kmph": sp,
        "steering_angle": row["steering_angle"],
        "distance_cm": row["distance_cm"],
        "gps_speed_kmph": row["gps_speed_kmph"],
        "braking": row["braking"],
        "turning": row["turning"],
        "pothole": row["pothole"],
        "acc_magnitude": np.sqrt(ax**2 + ay**2 + az**2),
        "ax_diff": ax_diff,
        "ay_diff": ay_diff,
        "az_diff": az_diff,
        "jerk": jerk,
        "ax_rmean": np.mean(axes_x),
        "ax_rstd": np.std(axes_x),
        "ay_rmean": np.mean(axes_y),
        "ay_rstd": np.std(axes_y),
        "az_rmean": np.mean(axes_z),
        "az_rstd": np.std(axes_z),
        "speed_kmph_rmean": np.mean(speeds),
        "speed_kmph_rstd": np.std(speeds),
        "distance_cm_rmean": np.mean(dists),
        "distance_cm_rstd": np.std(dists),
        "speed_sq": sp**2,
        "speed_norm": sp / MAX_SPEED,
        "lateral_g": abs(ay),
        "suspension_dev": abs(row["distance_cm"] - np.mean(dists)),
        "event_intensity": row["braking"] * 2 + row["turning"] * 1.5 + row["pothole"] * 3,
        "cum_braking": cum_braking,
        "cum_turning": cum_turning,
        "cum_pothole": cum_pothole,
        "cum_events": cum_braking + cum_turning + cum_pothole,
        "cum_wear_actual": cum_wear,
        "speed_accel_interact": sp * abs(ax),
        "speed_event": sp * (row["braking"] + row["turning"] + row["pothole"]),
        "brake_speed": row["braking"] * sp,
        "pothole_az": row["pothole"] * az,
    }

    fv_df = pd.DataFrame([fv])[FEATURES].fillna(0)
    health = float(np.clip(model.predict(fv_df)[0], 0, 100))

    if health >= 75:
        status = "GOOD"
    elif health >= 50:
        status = "MODERATE"
    elif health >= 25:
        status = "WARNING"
    else:
        status = "CRITICAL"

    return {
        "health": round(health, 2),
        "status": status,
        "remaining_km": round((health / 100) * 50000, 1),
        "wear_rate": round(
            WEAR_WEIGHTS["speed"] * sp / MAX_SPEED
            + row["braking"] * 0.05
            + row["turning"] * 0.03
            + row["pothole"] * 0.08,
            5,
        ),
        "event_impact": round(
            row["braking"] * 0.4 + row["turning"] * 0.3 + row["pothole"] * 0.3, 3
        ),
    }


def _append_live_telematics_csv(row: Dict[str, Any]) -> None:
    """Append one parsed row (single-writer threads: serial or mock)."""
    new_file = not TELEMETRY_CSV_PATH.exists() or TELEMETRY_CSV_PATH.stat().st_size == 0
    with open(TELEMETRY_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(TELEMETRY_COLUMNS)
        w.writerow([row[c] for c in TELEMETRY_COLUMNS])


def ingest_live_telemetry_row(
    parsed: Dict[str, Any], *, append_csv: bool = True, source: str = "unknown"
) -> Dict[str, Any]:
    """
    Single ingestion path for hardware CSV rows, mock rows, and WiFi rows.
    optional CSV log, then latest_telemetry + ML prediction (under state_lock).
    source: "serial" | "mock" | "wifi" | "unknown"
    """
    global latest_telemetry, latest_prediction
    if append_csv:
        _append_live_telematics_csv(parsed)
    ml_row = row_for_ml(parsed)
    with state_lock:
        latest_telemetry = {**parsed, "source": source}
        latest_prediction = _compute_prediction(ml_row)
        return dict(latest_prediction)


def _reset_mock_drive_locked() -> None:
    """Reset mock vehicle state (caller holds _mock_state_lock)."""
    _mock_drive.clear()
    _mock_drive.update(
        {
            "time_ms": 0,
            "speed_kmph": 42.0,
            "steering_angle": 248.0,
            "total_dist_km": 0.0,
            "wear_index": 0.0,
            "brake_ticks": 0,
            "turn_ticks": 0,
            "pothole_ticks": 0,
            "gps_lat": 19.0760,
            "gps_lng": 72.8777,
        }
    )


def _build_mock_telemetry_row() -> Tuple[Dict[str, Any], List[str]]:
    """Produce one full TELEMETRY_COLUMNS row; mutates _mock_drive under _mock_state_lock."""
    with _mock_state_lock:
        d = _mock_drive
        d["time_ms"] = int(d["time_ms"]) + 1000
        km_step = (float(d["speed_kmph"]) / 3600.0) * 1.0
        d["total_dist_km"] = float(d["total_dist_km"]) + km_step

        if d["brake_ticks"] > 0:
            d["brake_ticks"] -= 1
        if d["turn_ticks"] > 0:
            d["turn_ticks"] -= 1
        if d["pothole_ticks"] > 0:
            d["pothole_ticks"] -= 1

        if d["brake_ticks"] == 0 and random.random() < 0.06:
            d["brake_ticks"] = random.randint(2, 5)
        if d["turn_ticks"] == 0 and random.random() < 0.08:
            d["turn_ticks"] = random.randint(3, 8)
        if d["pothole_ticks"] == 0 and random.random() < 0.035:
            d["pothole_ticks"] = random.randint(1, 2)

        braking = 1.0 if d["brake_ticks"] > 0 else 0.0
        turning = 1.0 if d["turn_ticks"] > 0 else 0.0
        pothole = 1.0 if d["pothole_ticks"] > 0 else 0.0

        sp = float(d["speed_kmph"])
        if braking:
            sp = max(6.0, sp - random.uniform(3.5, 9.0))
        else:
            sp += random.gauss(0.4, 1.1)
        sp = max(10.0, min(105.0, sp))
        d["speed_kmph"] = sp

        steer = float(d["steering_angle"])
        steer += random.gauss(0.0, 2.5) + (12.0 if turning else 0.0) * random.choice([-1.0, 1.0])
        steer = steer % 360.0
        d["steering_angle"] = steer

        ax = -0.45 + random.gauss(0.0, 0.12) + (-3.2 if braking else 0.0)
        ay = 0.08 + random.gauss(0.0, 0.15) + (2.4 if turning else 0.0) * random.uniform(0.6, 1.0)
        az = 9.78 + random.gauss(0.0, 0.08) + (3.2 if pothole else 0.0)
        gx = 0.02 + random.gauss(0.0, 0.06) + (0.55 if turning else 0.0)

        dist = 25.0 + random.gauss(0.0, 0.35)
        if pothole:
            dist -= random.uniform(4.0, 9.0)
        dist = max(11.0, min(38.0, dist))

        gps_sp = sp + random.gauss(0.0, 0.9)
        gps_sp = max(0.0, min(120.0, gps_sp))

        d["gps_lat"] = float(d["gps_lat"]) + random.gauss(0.0, 1.2e-5)
        d["gps_lng"] = float(d["gps_lng"]) + random.gauss(0.0, 1.2e-5)

        ev_w = braking * 2.2 + turning * 1.1 + pothole * 3.5 + (sp / MAX_SPEED) * 0.08
        d["wear_index"] = float(d["wear_index"]) + ev_w * 0.01

        events_note: List[str] = []
        if braking:
            events_note.append("BRAKE")
        if turning:
            events_note.append("TURN")
        if pothole:
            events_note.append("POTHOLE")

        row = {
            "time_ms": int(d["time_ms"]),
            "ax": round(ax, 4),
            "ay": round(ay, 4),
            "az": round(az, 4),
            "gx": round(gx, 4),
            "speed_kmph": round(sp, 2),
            "steering_angle": round(steer, 2),
            "distance_cm": round(dist, 2),
            "gps_lat": round(float(d["gps_lat"]), 6),
            "gps_lng": round(float(d["gps_lng"]), 6),
            "gps_speed_kmph": round(gps_sp, 2),
            "braking": braking,
            "turning": turning,
            "pothole": pothole,
            "wear_index": round(float(d["wear_index"]), 4),
            "total_dist_km": round(float(d["total_dist_km"]), 5),
        }
        return row, events_note


def _mock_telemetry_loop() -> None:
    with serial_status_lock:
        serial_status["connected"] = True
        serial_status["port"] = "MOCK_TELEMETRY"
        serial_status["mock"] = True
        serial_status["last_error"] = None
        serial_status["baud"] = 0

    while not _shutdown_mock.is_set():
        try:
            parsed, events_note = _build_mock_telemetry_row()
            pred = ingest_live_telemetry_row(parsed, append_csv=True, source="mock")
            _bump_serial_stat(True)
            with serial_status_lock:
                serial_status["last_processing_error"] = None
            tag = "|".join(events_note) if events_note else "cruise"
            app.logger.info(
                "[MOCK TELEMETRY] %s | speed=%.1f km/h | health=%.1f | status=%s",
                tag,
                parsed["speed_kmph"],
                pred["health"],
                pred["status"],
            )
        except Exception:
            app.logger.exception("[MOCK TELEMETRY] ingest failed")
            _bump_serial_stat(False)
            with serial_status_lock:
                serial_status["last_processing_error"] = "mock tick error (see logs)"
        time.sleep(1.0)


def start_mock_telemetry_daemon() -> None:
    global _mock_daemon_spawned
    with _mock_boot_lock:
        if _mock_daemon_spawned:
            return
        _mock_daemon_spawned = True
    threading.Thread(target=_mock_telemetry_loop, name="mock-telemetry", daemon=True).start()
    app.logger.info("[MOCK TELEMETRY] daemon started (1 Hz → ingest_live_telemetry_row)")


def _bump_serial_stat(ok: bool) -> None:
    with serial_status_lock:
        if ok:
            serial_status["lines_ok"] = int(serial_status.get("lines_ok", 0)) + 1
        else:
            serial_status["lines_skipped"] = int(serial_status.get("lines_skipped", 0)) + 1
        serial_status["last_line_time"] = time.time()


def _serial_reader_loop() -> None:
    baud = int(os.environ.get("SERIAL_BAUD", "115200"))
    with serial_status_lock:
        serial_status["baud"] = baud
        serial_status["mock"] = False

    while not _shutdown_serial.is_set():
        port = detect_serial_port()
        if not port:
            with serial_status_lock:
                serial_status["connected"] = False
                serial_status["port"] = None
                serial_status["last_error"] = "No serial port (set SERIAL_PORT or connect ESP32)"
            time.sleep(2.0)
            continue

        ser = None
        try:
            ser = serial.Serial(port, baud, timeout=1.0)
        except serial.SerialException as e:
            with serial_status_lock:
                serial_status["connected"] = False
                serial_status["port"] = port
                serial_status["last_error"] = str(e)
            time.sleep(2.0)
            continue

        with serial_status_lock:
            serial_status["connected"] = True
            serial_status["port"] = port
            serial_status["last_error"] = None
            serial_status["last_processing_error"] = None

        try:
            while not _shutdown_serial.is_set():
                raw = ser.readline()
                if not raw:
                    continue
                try:
                    line = raw.decode("utf-8", errors="ignore")
                except Exception:
                    _bump_serial_stat(False)
                    continue

                parsed = parse_esp_csv_row(line)
                if parsed is None:
                    _bump_serial_stat(False)
                    continue

                try:
                    ingest_live_telemetry_row(parsed, append_csv=True, source="serial")
                    _bump_serial_stat(True)
                except Exception as e:
                    _bump_serial_stat(False)
                    with serial_status_lock:
                        serial_status["last_processing_error"] = repr(e)[:300]
        except serial.SerialException as e:
            with serial_status_lock:
                serial_status["connected"] = False
                serial_status["last_error"] = str(e)
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
            time.sleep(1.0)


def start_serial_reader_daemon() -> None:
    """Start a single daemon thread (idempotent)."""
    global _serial_daemon_spawned
    with _serial_boot_lock:
        if _serial_daemon_spawned:
            return
        _serial_daemon_spawned = True
    threading.Thread(target=_serial_reader_loop, name="esp32-serial", daemon=True).start()


@app.route("/", methods=["GET"])
def home():
    # Serve the dashboard directly when opening Flask URL.
    return send_from_directory(BASE_DIR, "tpms_dashboard.html")


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    # Avoid noisy 404s from browser favicon checks.
    return ("", 204)


@app.route("/predict", methods=["POST"])
def predict():
    global latest_telemetry, latest_prediction
    row = request.get_json(silent=True)
    if not isinstance(row, dict):
        return jsonify({"error": "Invalid JSON body"}), 400

    required_fields = [
        "ax",
        "ay",
        "az",
        "gx",
        "speed_kmph",
        "steering_angle",
        "distance_cm",
        "gps_speed_kmph",
        "braking",
        "turning",
        "pothole",
    ]
    missing = [f for f in required_fields if f not in row]
    if missing:
        return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

    with state_lock:
        out = _compute_prediction(row)
        latest_telemetry = dict(row)
        latest_prediction = dict(out)

    return jsonify(
        {
            **out,
            "meta": meta,
        }
    )


@app.route("/live_data", methods=["GET"])
def live_data():
    with state_lock:
        tel = dict(latest_telemetry) if latest_telemetry is not None else None
        pred = dict(latest_prediction) if latest_prediction is not None else None
    with serial_status_lock:
        ser = dict(serial_status)
    with wifi_status_lock:
        wfi = dict(wifi_status)

    # Recompute wifi connected based on recency so stale connections self-clear.
    if wfi["last_packet_time"] is not None:
        wfi["connected"] = (time.time() - wfi["last_packet_time"]) < _WIFI_TIMEOUT_S
    else:
        wfi["connected"] = False

    any_connected = ser.get("connected") or wfi["connected"]

    if pred is not None:
        tyre_status = pred["status"]
        wear_rate = pred["wear_rate"]
        remaining_km = pred["remaining_km"]
    elif any_connected:
        tyre_status = "WAITING_FOR_TELEMETRY"
        wear_rate = None
        remaining_km = None
    else:
        tyre_status = "SERIAL_DISCONNECTED"
        wear_rate = None
        remaining_km = None

    return jsonify(
        {
            "raw_telemetry": tel,
            "tyre_health_prediction": pred,
            "status": tyre_status,
            "wear_rate": wear_rate,
            "remaining_km": remaining_km,
            "serial": ser,
            "wifi": wfi,
        }
    )


@app.route("/esp32_telemetry", methods=["POST"])
def esp32_telemetry():
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        with wifi_status_lock:
            wifi_status["packets_malformed"] += 1
        return jsonify({"error": "Invalid JSON body"}), 400

    required_fields = [
        "ax", "ay", "az", "gx",
        "speed_kmph", "steering_angle", "distance_cm",
        "gps_speed_kmph", "braking", "turning", "pothole",
    ]
    missing = [f for f in required_fields if f not in payload]
    if missing:
        with wifi_status_lock:
            wifi_status["packets_malformed"] += 1
        return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

    try:
        parsed: Dict[str, Any] = {
            "time_ms": int(float(payload.get("time_ms", int(time.time() * 1000)))),
            "ax": float(payload["ax"]),
            "ay": float(payload["ay"]),
            "az": float(payload["az"]),
            "gx": float(payload["gx"]),
            "speed_kmph": float(payload["speed_kmph"]),
            "steering_angle": float(payload["steering_angle"]),
            "distance_cm": float(payload["distance_cm"]),
            "gps_lat": float(payload.get("gps_lat", 0.0)),
            "gps_lng": float(payload.get("gps_lng", 0.0)),
            "gps_speed_kmph": float(payload["gps_speed_kmph"]),
            "braking": float(payload["braking"]),
            "turning": float(payload["turning"]),
            "pothole": float(payload["pothole"]),
            "wear_index": float(payload.get("wear_index", 0.0)),
            "total_dist_km": float(payload.get("total_dist_km", 0.0)),
        }
    except (ValueError, TypeError) as e:
        with wifi_status_lock:
            wifi_status["packets_malformed"] += 1
        return jsonify({"error": f"Type conversion failed: {e}"}), 400

    with wifi_status_lock:
        wifi_status["packets_received"] += 1
        wifi_status["last_packet_time"] = time.time()
        wifi_status["connected"] = True
        wifi_status["last_client_ip"] = request.remote_addr

    try:
        pred = ingest_live_telemetry_row(parsed, append_csv=True, source="wifi")
    except Exception as e:
        app.logger.exception("[WIFI TELEMETRY] ingest failed")
        return jsonify({"error": "Ingest failed", "detail": repr(e)[:200]}), 500

    app.logger.info(
        "[WIFI TELEMETRY] %s | speed=%.1f km/h | health=%.1f | status=%s",
        request.remote_addr,
        parsed["speed_kmph"],
        pred["health"],
        pred["status"],
    )
    return jsonify({"status": "ok", "prediction": pred})


@app.route("/reset", methods=["POST"])
def reset():
    global history, cum_braking, cum_turning, cum_pothole, cum_wear, latest_telemetry, latest_prediction
    with state_lock:
        history = []
        cum_braking = cum_turning = cum_pothole = 0
        cum_wear = 0.0
        latest_telemetry = None
        latest_prediction = None
    if USE_MOCK_DATA:
        with _mock_state_lock:
            _reset_mock_drive_locked()
    return jsonify({"status": "reset ok"})


if __name__ == "__main__":
    _debug = True
    # Werkzeug reloader: parent process must not open the serial port; only the worker does.
    if (not _debug) or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        if USE_MOCK_DATA:
            start_mock_telemetry_daemon()
        else:
            start_serial_reader_daemon()
    app.run(host="0.0.0.0", port=5000, debug=_debug)

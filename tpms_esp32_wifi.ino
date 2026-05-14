/*
 * TPMS ESP32 Firmware — WiFi + Serial transport
 * ─────────────────────────────────────────────────────────────────────────────
 * Hardware assumed (adjust pins below if different):
 *   • MPU6050   — I2C (SDA=21, SCL=22)
 *   • HC-SR04   — TRIG=5, ECHO=18
 *   • NEO-6M    — UART1 RX=16, TX=17 @ 9600
 *   • Steering  — 10 kΩ pot wiper on GPIO 34 (ADC)
 *
 * Libraries required (install via Arduino Library Manager):
 *   • MPU6050 by Electronic Cats   (or jrowberg I2Cdev suite)
 *   • TinyGPS++ by Mikal Hart
 *   • ArduinoJson by Benoit Blanchon  (v6)
 *   • WiFi, HTTPClient — bundled with ESP32 board package
 * ─────────────────────────────────────────────────────────────────────────────
 */

#include <ArduinoJson.h>
#include <HTTPClient.h>
#include <HardwareSerial.h>
#include <MPU6050.h>
#include <TinyGPS++.h>
#include <WiFi.h>
#include <Wire.h>

// ═══════════════════════════════════════════════════════════════════════════════
//  CONFIGURATION — edit this block only
// ═══════════════════════════════════════════════════════════════════════════════

const char *WIFI_SSID = "Realme 11 Pro";
const char *WIFI_PASSWORD = "deven123";
const char *SERVER_URL = "http://10.66.6.204:5000/esp32_telemetry";

// Pins
#define TRIG_PIN 5
#define ECHO_PIN 18
#define STEERING_ADC_PIN 34 // ADC1 — do NOT use ADC2 pins when WiFi is active

// GPS (UART1)
#define GPS_RX_PIN 16
#define GPS_TX_PIN 17
#define GPS_BAUD 9600

// Timing
#define TELEMETRY_MS 1000     // Hz rate
#define WIFI_WATCHDOG_MS 5000 // reconnect check interval
#define HTTP_TIMEOUT_MS 3000  // avoids blocking next cycle

// Event-detection thresholds
#define BRAKE_AX_THRESH                                                        \
  -2.0f // m/s²  longitudinal decel (negative = forward braking)
#define TURN_ANGLE_THRESH 30.0f // deg   deviation from neutral steering
#define POTHOLE_AZ_THRESH                                                      \
  12.5f // m/s²  vertical spike (above ~1.27 g over gravity)
#define STEERING_NEUTRAL 180.0f // deg   straight-ahead (calibrate to your pot)

// Wear weights — kept in sync with model_meta_v2.json
#define WEAR_W_BRAKING 0.32f
#define WEAR_W_TURNING 0.20f
#define WEAR_W_POTHOLE 0.30f
#define WEAR_W_SPEED 0.10f
#define WEAR_W_VIBRATION 0.08f
#define MAX_SPEED_KMH 80.0f
#define MAX_AZ 16.0f

// ═══════════════════════════════════════════════════════════════════════════════
//  OBJECTS
// ═══════════════════════════════════════════════════════════════════════════════

MPU6050 mpu;
TinyGPSPlus gps;
HardwareSerial gpsSerial(1); // UART1

// ═══════════════════════════════════════════════════════════════════════════════
//  STATE
// ═══════════════════════════════════════════════════════════════════════════════

static float wear_index = 0.0f;
static float total_dist_km = 0.0f;
static float gps_lat = 0.0f;
static float gps_lng = 0.0f;
static float gps_speed_kmph = 0.0f;

static uint32_t last_telemetry_ms = 0;
static uint32_t last_wifi_check_ms = 0;

// ═══════════════════════════════════════════════════════════════════════════════
//  WIFI HELPERS
// ═══════════════════════════════════════════════════════════════════════════════

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED)
    return;

  Serial.print(F("[WiFi] Connecting to "));
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 10000) {
    delay(200);
    Serial.print('.');
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print(F("[WiFi] Connected — IP: "));
    Serial.println(WiFi.localIP());
  } else {
    Serial.println(F("[WiFi] Timeout — will retry in next watchdog cycle"));
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  SENSOR HELPERS
// ═══════════════════════════════════════════════════════════════════════════════

float readDistanceCM() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  long us = pulseIn(ECHO_PIN, HIGH, 25000UL); // 25 ms cap ≈ 4.3 m max
  if (us == 0)
    return 25.0f;           // default mid-suspension
  float cm = us * 0.01715f; // (us * 0.0343) / 2
  return constrain(cm, 5.0f, 50.0f);
}

float readSteeringAngleDeg() {
  // 12-bit ADC on ESP32: 0–4095 → 0–360°
  // Smooth with a lightweight 4-sample average to reduce pot noise.
  int32_t sum = 0;
  for (int i = 0; i < 4; i++)
    sum += analogRead(STEERING_ADC_PIN);
  return (sum / 4.0f / 4095.0f) * 360.0f;
}

void feedGPS() {
  while (gpsSerial.available()) {
    gps.encode(gpsSerial.read());
  }
  if (gps.location.isValid() && gps.location.isUpdated()) {
    gps_lat = (float)gps.location.lat();
    gps_lng = (float)gps.location.lng();
  }
  if (gps.speed.isValid() && gps.speed.isUpdated()) {
    gps_speed_kmph = (float)gps.speed.kmph();
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
//  SETUP
// ═══════════════════════════════════════════════════════════════════════════════

void setup() {
  Serial.begin(115200);
  while (!Serial) {
  }

  // IMU
  Wire.begin();
  mpu.initialize();
  if (!mpu.testConnection()) {
    Serial.println(F("[IMU] MPU6050 not found — check wiring/I2C address"));
  } else {
    // ±2 g / ±250 °/s  (default; matches scaling constants below)
    mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_2);
    mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_250);
    Serial.println(F("[IMU] MPU6050 OK"));
  }

  // Ultrasonic
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  // Steering ADC — set attenuation for 0–3.3 V full range
  analogSetPinAttenuation(STEERING_ADC_PIN, ADC_11db);

  // GPS
  gpsSerial.begin(GPS_BAUD, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);
  Serial.println(F("[GPS] UART1 started"));

  // WiFi (blocking on first boot; subsequent reconnects are non-blocking)
  connectWiFi();

  // Serial CSV header — preserved for debug / existing tooling
  Serial.println(F("time_ms,ax,ay,az,gx,speed_kmph,steering_angle,distance_cm,"
                   "gps_lat,gps_lng,gps_speed_kmph,braking,turning,pothole,"
                   "wear_index,total_dist_km"));

  last_telemetry_ms = millis();
  last_wifi_check_ms = millis();
}

// ═══════════════════════════════════════════════════════════════════════════════
//  LOOP
// ═══════════════════════════════════════════════════════════════════════════════

void loop() {
  const uint32_t now = millis();

  // Feed GPS parser every loop iteration (non-blocking character drain)
  feedGPS();

  // ── WiFi watchdog (non-blocking) ─────────────────────────────────────────
  if (now - last_wifi_check_ms >= WIFI_WATCHDOG_MS) {
    last_wifi_check_ms = now;
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println(F("[WiFi] Lost connection — attempting reconnect"));
      WiFi.disconnect(true);
      delay(100);
      connectWiFi();
    }
  }

  // ── Telemetry cycle ──────────────────────────────────────────────────────
  if (now - last_telemetry_ms < TELEMETRY_MS)
    return;
  last_telemetry_ms = now;

  // ── IMU ──────────────────────────────────────────────────────────────────
  int16_t rAx, rAy, rAz, rGx, rGy, rGz;
  mpu.getMotion6(&rAx, &rAy, &rAz, &rGx, &rGy, &rGz);

  // ±2 g range  →  16384 LSB/g  →  convert to m/s²
  const float ax = rAx / 16384.0f * 9.81f;
  const float ay = rAy / 16384.0f * 9.81f;
  const float az = rAz / 16384.0f * 9.81f;
  // ±250 °/s range  →  131 LSB/(°/s)
  const float gx = rGx / 131.0f;

  // ── Other sensors ────────────────────────────────────────────────────────
  const float distance_cm = readDistanceCM();
  const float steering_angle = readSteeringAngleDeg();

  // ── Speed / position from GPS (fallback 0 before fix) ───────────────────
  const float speed_kmph = gps_speed_kmph;

  // ── Odometry update ──────────────────────────────────────────────────────
  const float km_step = (speed_kmph / 3600.0f) * (TELEMETRY_MS / 1000.0f);
  total_dist_km += km_step;

  // ── Event detection ──────────────────────────────────────────────────────
  const float braking = (ax < BRAKE_AX_THRESH) ? 1.0f : 0.0f;
  const float turning =
      (fabsf(steering_angle - STEERING_NEUTRAL) > TURN_ANGLE_THRESH) ? 1.0f
                                                                     : 0.0f;
  const float pothole = (fabsf(az) > POTHOLE_AZ_THRESH) ? 1.0f : 0.0f;

  // ── Wear index — mirrors Python _compute_prediction() ───────────────────
  const float wear_delta = WEAR_W_BRAKING * braking + WEAR_W_TURNING * turning +
                           WEAR_W_POTHOLE * pothole +
                           WEAR_W_SPEED * (speed_kmph / MAX_SPEED_KMH) +
                           WEAR_W_VIBRATION * (fabsf(az) / MAX_AZ);
  wear_index += wear_delta * 0.01f;

  // ── Serial CSV output (unchanged — existing tooling reads this) ──────────
  Serial.printf("%lu,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,"
                "%.6f,%.6f,%.2f,%.1f,%.1f,%.1f,%.4f,%.5f\n",
                (unsigned long)now, ax, ay, az, gx, speed_kmph, steering_angle,
                distance_cm, gps_lat, gps_lng, gps_speed_kmph, braking, turning,
                pothole, wear_index, total_dist_km);

  // ── HTTP POST over WiFi ──────────────────────────────────────────────────
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println(F("[HTTP] Skipping POST — WiFi not connected"));
    return;
  }

  // Build JSON — StaticJsonDocument on stack (no heap fragmentation)
  StaticJsonDocument<512> doc;
  doc["time_ms"] = (unsigned long)now;
  doc["ax"] = ax;
  doc["ay"] = ay;
  doc["az"] = az;
  doc["gx"] = gx;
  doc["speed_kmph"] = speed_kmph;
  doc["steering_angle"] = steering_angle;
  doc["distance_cm"] = distance_cm;
  doc["gps_lat"] = gps_lat;
  doc["gps_lng"] = gps_lng;
  doc["gps_speed_kmph"] = gps_speed_kmph;
  doc["braking"] = braking;
  doc["turning"] = turning;
  doc["pothole"] = pothole;
  doc["wear_index"] = wear_index;
  doc["total_dist_km"] = total_dist_km;
  doc["source"] = "wifi_esp32";

  String payload;
  serializeJson(doc, payload);

  HTTPClient http;
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(HTTP_TIMEOUT_MS);

  int httpCode = http.POST(payload);
  Serial.printf("[HTTP] POST → %d\n", httpCode);

  if (httpCode > 0 && httpCode != HTTP_CODE_OK) {
    // Print truncated response body on non-200 for debugging
    String body = http.getString();
    body = body.substring(0, 120);
    Serial.print(F("[HTTP] Response: "));
    Serial.println(body);
  } else if (httpCode < 0) {
    Serial.print(F("[HTTP] Error: "));
    Serial.println(http.errorToString(httpCode));
  }

  http.end();
}

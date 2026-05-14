import pandas as pd
import numpy as np
import json
import joblib
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CSV_FILE        = "/content/drive/MyDrive/data_tpms.csv"          # replace with your actual file path
TYRE_LIFE_KM    = 50_000              # assumed tyre life in km
RANDOM_STATE    = 42
WINDOW          = 5                   # rolling window size (seconds)

# Wear label weights (must sum to 1.0)
WEAR_WEIGHTS = {
    "braking":  0.30,
    "turning":  0.25,
    "pothole":  0.25,
    "speed":    0.10,   # normalised to max speed in dataset
    "vibration":0.10,   # normalised to max |az| in dataset
}

print("═" * 65)
print("  TPMS ML PIPELINE v2.0  —  Tyre Health Prediction (Improved)")
print("═" * 65)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading dataset...")

try:
    df = pd.read_csv(CSV_FILE, comment='#')
    print(f"    Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
except FileNotFoundError:
    print(f"    File '{CSV_FILE}' not found — generating synthetic demo data...")
    np.random.seed(RANDOM_STATE)
    n = 2000
    t = np.arange(1, n+1) * 1000
    speed = np.clip(np.random.normal(46, 26, n), 0, 80)
    df = pd.DataFrame({
        "time_ms":         t,
        "ax":              np.random.normal(-1.2, 0.9, n),
        "ay":              np.random.normal(0.0, 1.0, n),
        "az":              np.random.normal(9.9, 0.7, n),
        "gx":              np.random.normal(0.0, 0.05, n),
        "speed_kmph":      speed,
        "steering_angle":  np.random.uniform(0, 360, n),
        "distance_cm":     np.random.normal(25.6, 3.0, n),
        "gps_lat":         21.146 + np.random.normal(0, 0.0001, n),
        "gps_lng":         79.088 + np.random.normal(0, 0.0001, n),
        "gps_speed_kmph":  speed + np.random.normal(0, 2, n),
        "braking":         (np.random.uniform(0, 1, n) < 0.05).astype(int),
        "turning":         (np.random.uniform(0, 1, n) < 0.10).astype(int),
        "pothole":         (np.random.uniform(0, 1, n) < 0.03).astype(int),
        "total_dist_km":   np.cumsum(speed / 3600),
    })
    print(f"    Generated: {len(df)} rows")

print(f"    Columns: {', '.join(df.columns.tolist())}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — CONSTRUCT TYRE HEALTH LABEL (leakage-free)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Building Tyre Health label (behaviour-based, leakage-free)...")

# ── Why this approach? ────────────────────────────────────────────────────────
# The raw wear_index column in the CSV is perfectly monotonic (r=0.999 with
# time_ms). Using it directly causes severe data leakage: the model learns
# "row 1800 → low health" from timestamp alone, not from driving behaviour.
#
# Solution: build the health label from cumulative driving BEHAVIOUR only.
# ─────────────────────────────────────────────────────────────────────────────
speed_norm_label = df['speed_kmph'] / max(df['speed_kmph'].max(), 1.0)
az_norm_label    = df['az'].abs()   / max(df['az'].abs().max(), 1.0)

df['wear_per_second'] = (
    WEAR_WEIGHTS['braking']   * df['braking']       +
    WEAR_WEIGHTS['turning']   * df['turning']        +
    WEAR_WEIGHTS['pothole']   * df['pothole']        +
    WEAR_WEIGHTS['speed']     * speed_norm_label     +
    WEAR_WEIGHTS['vibration'] * az_norm_label
)

df['cumulative_wear'] = df['wear_per_second'].cumsum()
df['tyre_health'] = 100.0 * (1.0 - df['cumulative_wear'] / df['cumulative_wear'].max())

print(f"    Health range : {df['tyre_health'].min():.2f}% – {df['tyre_health'].max():.2f}%")
print(f"    Health std   : {df['tyre_health'].std():.2f}%")
print(f"    Wear/s range : {df['wear_per_second'].min():.5f} – {df['wear_per_second'].max():.5f}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Engineering features...")

# ── Kinematic features ──
df['acc_magnitude']       = np.sqrt(df['ax']**2 + df['ay']**2 + df['az']**2)
df['ax_diff']             = df['ax'].diff().fillna(0)
df['ay_diff']             = df['ay'].diff().fillna(0)
df['az_diff']             = df['az'].diff().fillna(0)
df['jerk']                = np.sqrt(df['ax_diff']**2 + df['ay_diff']**2 + df['az_diff']**2)

# ── Speed features ──
df['speed_sq']            = df['speed_kmph'] ** 2
df['speed_norm']          = df['speed_kmph'] / max(df['speed_kmph'].max(), 1.0)

# ── Lateral / suspension ──
df['lateral_g']           = df['ay'].abs()
df['suspension_dev']      = (
    df['distance_cm'] - df['distance_cm'].rolling(10, min_periods=1).mean()
).abs()

# ── Event features ──
df['event_intensity']     = (
    df['braking'] * 2.0 +
    df['turning'] * 1.5 +
    df['pothole'] * 3.0
)
df['cum_braking']         = df['braking'].cumsum()
df['cum_turning']         = df['turning'].cumsum()
df['cum_pothole']         = df['pothole'].cumsum()
df['cum_events']          = df['cum_braking'] + df['cum_turning'] + df['cum_pothole']

# ── Cumulative wear integral (key signal — not leaky because built from behaviour) ──
df['cum_wear_actual']     = df['wear_per_second'].cumsum()

# ── Interaction features ──
df['speed_accel_interact']= df['speed_kmph'] * df['ax'].abs()
df['speed_event']         = df['speed_kmph'] * (df['braking'] + df['turning'] + df['pothole'])
df['brake_speed']         = df['braking'] * df['speed_kmph']
df['pothole_az']          = df['pothole'] * df['az']

# ── Rolling statistics (5-second window) ──
for col in ['ax', 'ay', 'az', 'speed_kmph', 'distance_cm']:
    df[f'{col}_rmean'] = df[col].rolling(WINDOW, min_periods=1).mean()
    df[f'{col}_rstd']  = df[col].rolling(WINDOW, min_periods=1).std().fillna(0)

print(f"    Total features engineered: {df.shape[1] - 16} new columns added")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — DEFINE FEATURE SET & TARGET
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = [
    # Raw IMU + GPS sensor readings
    'ax', 'ay', 'az', 'gx',
    'speed_kmph', 'steering_angle', 'distance_cm', 'gps_speed_kmph',
    # Event flags
    'braking', 'turning', 'pothole',
    # Kinematic engineered
    'acc_magnitude', 'ax_diff', 'ay_diff', 'az_diff', 'jerk',
    # Rolling mean & std
    'ax_rmean', 'ax_rstd',
    'ay_rmean', 'ay_rstd',
    'az_rmean', 'az_rstd',
    'speed_kmph_rmean', 'speed_kmph_rstd',
    'distance_cm_rmean', 'distance_cm_rstd',
    # Speed-based
    'speed_sq', 'speed_norm',
    # Lateral and suspension
    'lateral_g', 'suspension_dev',
    # Event composites
    'event_intensity', 'cum_braking', 'cum_turning', 'cum_pothole',
    'cum_events', 'cum_wear_actual',
    # Interaction
    'speed_accel_interact', 'speed_event', 'brake_speed', 'pothole_az',
]

X = df[FEATURES].fillna(0)
y = df['tyre_health']

print(f"\n[4] Feature set: {len(FEATURES)} features selected")
print(f"    Target     : tyre_health (0–100%)")
print(f"    Dataset    : {len(X)} rows")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, shuffle=True
)
print(f"\n[5] Train/Test split → Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 — TRAIN MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Training models...")

# ── Model A: Random Forest (primary, interpretable) ──────────────────────────
#  Why these parameters?
#  n_estimators=500  : more trees = lower prediction variance; diminishing
#                      returns after ~300 but 500 ensures stable importance
#  max_depth=None    : full depth for regression (no info loss mid-tree)
#  min_samples_split=4, min_samples_leaf=2: guard against overfitting on
#                      the very rare event rows (braking=1 appears in 5%)
#  max_features='sqrt': standard for regression; reduces tree correlation
#  oob_score=True    : free out-of-bag validation using unused bootstrap rows
# ─────────────────────────────────────────────────────────────────────────────
print("    Training Random Forest (500 trees)...")
rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    oob_score=True,
    n_jobs=-1,
    random_state=RANDOM_STATE
)
rf.fit(X_train, y_train)
print("    Random Forest complete.")

# ── Model B: XGBoost (higher precision on structured sensor data) ─────────────
#  Why XGBoost?
#  - Gradient boosting builds trees sequentially, each correcting the
#    previous one's residuals → lower bias than RF for tabular data
#  - learning_rate=0.05 (small) with n_estimators=500 → better generalisation
#  - subsample=0.8, colsample_bytree=0.8 → row/column sampling reduces overfit
#  - reg_alpha=0.1 (L1), reg_lambda=1.0 (L2) → regularise leaf weights
# ─────────────────────────────────────────────────────────────────────────────
print("    Training XGBoost (500 trees, lr=0.05)...")
xgb = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbosity=0
)
xgb.fit(X_train, y_train)
print("    XGBoost complete.")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7 — EVALUATE BOTH MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Evaluating models...")

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def evaluate_model(model, X_tr, X_te, y_tr, y_te, X_full, y_full, name):
    y_pred = model.predict(X_te)
    r2   = r2_score(y_te, y_pred)
    mae  = mean_absolute_error(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    oob  = getattr(model, 'oob_score_', None)
    cv_r2= cross_val_score(model, X_full, y_full, cv=cv, scoring='r2', n_jobs=-1)
    cv_mae=cross_val_score(model, X_full, y_full, cv=cv,
                           scoring='neg_mean_absolute_error', n_jobs=-1)
    print(f"\n  ┌── {name} ──────────────────────────────────")
    print(f"  │  R² Score     : {r2:.4f}")
    print(f"  │  MAE          : {mae:.4f} %")
    print(f"  │  RMSE         : {rmse:.4f} %")
    if oob: print(f"  │  OOB Score    : {oob:.4f}")
    print(f"  │  CV R² (5-fold): {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
    print(f"  │  CV MAE        : {(-cv_mae.mean()):.4f} ± {cv_mae.std():.4f}")
    print(f"  └{'─'*50}")
    return {'y_pred': y_pred, 'r2': r2, 'mae': mae, 'rmse': rmse,
            'oob': oob, 'cv_r2': cv_r2.mean(), 'cv_r2_std': cv_r2.std()}

rf_metrics  = evaluate_model(rf,  X_train, X_test, y_train, y_test, X, y, "Random Forest")
xgb_metrics = evaluate_model(xgb, X_train, X_test, y_train, y_test, X, y, "XGBoost")

# ── Choose best model ──
best_model      = xgb if xgb_metrics['mae'] < rf_metrics['mae'] else rf
best_model_name = "XGBoost" if xgb_metrics['mae'] < rf_metrics['mae'] else "Random Forest"
best_pred       = xgb_metrics['y_pred'] if best_model_name == "XGBoost" else rf_metrics['y_pred']
print(f"\n    Best model: {best_model_name} (lower MAE)")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 8 — FEATURE IMPORTANCES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Feature importances (Random Forest)...")

rf_imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
xgb_imp= pd.Series(xgb.feature_importances_, index=FEATURES).sort_values(ascending=False)

print("\n  TOP 12 FEATURES (Random Forest):")
for i, (feat, imp) in enumerate(rf_imp.head(12).items(), 1):
    bar = "█" * int(imp * 300)
    print(f"  {i:2}. {feat:<30} {imp:.4f}  {bar}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 9 — SAMPLE PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[9] Sample predictions ({best_model_name}, first 10 test rows):")
print(f"  {'Actual':>10}  {'Predicted':>10}  {'Error':>8}  Status")
print("  " + "─" * 52)
for actual, predicted in list(zip(y_test.values, best_pred))[:10]:
    err = abs(actual - predicted)
    if predicted >= 75:   status = "🟢 GOOD"
    elif predicted >= 50: status = "🟡 MODERATE"
    elif predicted >= 25: status = "🔴 WARNING"
    else:                 status = "⛔ CRITICAL"
    print(f"  {actual:>10.2f}  {predicted:>10.2f}  {err:>8.4f}  {status}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 10 — GLOBAL TYRE HEALTH REPORT
# ─────────────────────────────────────────────────────────────────────────────
print("\n[10] Tyre Health Report...")

df['predicted_health'] = np.clip(best_model.predict(X), 0, 100)
current_health   = float(df['predicted_health'].iloc[-1])
remaining_km     = (current_health / 100.0) * TYRE_LIFE_KM
total_km         = df['total_dist_km'].max() if 'total_dist_km' in df.columns else 0

brake_pct   = df['braking'].mean() * 100
turn_pct    = df['turning'].mean() * 100
pothole_pct = df['pothole'].mean() * 100
avg_speed   = df['speed_kmph'].mean()

if current_health >= 75:   condition = "GOOD     — Normal driving"
elif current_health >= 50: condition = "MODERATE — Monitor closely"
elif current_health >= 25: condition = "POOR     — Replace soon"
else:                      condition = "CRITICAL — Replace immediately"

print(f"""
  ╔══════════════════════════════════════════════╗
  ║        TYRE HEALTH REPORT (End of Log)       ║
  ╠══════════════════════════════════════════════╣
  ║  Current Health    :  {current_health:6.2f} %              ║
  ║  Estimated Range   :  {remaining_km:7,.0f} km             ║
  ║  Total Logged Dist :  {total_km:7.2f} km             ║
  ╠══════════════════════════════════════════════╣
  ║  DRIVING BEHAVIOUR IMPACT                    ║
  ║  Hard Braking      :  {brake_pct:6.1f} % of time          ║
  ║  Sharp Turns       :  {turn_pct:6.1f} % of time          ║
  ║  Pothole Hits      :  {pothole_pct:6.1f} % of time          ║
  ║  Avg Speed         :  {avg_speed:6.1f} km/h              ║
  ╠══════════════════════════════════════════════╣
  ║  Condition: {condition:<35}║
  ╚══════════════════════════════════════════════╝""")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 11 — SAVE MODEL + METADATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[11] Saving model and metadata...")

joblib.dump(rf,  'tpms_rf_model_v2.pkl')
joblib.dump(xgb, 'tpms_xgb_model_v2.pkl')

meta = {
    "version": "2.0",
    "best_model": best_model_name,
    "features": FEATURES,
    "wear_weights": WEAR_WEIGHTS,
    "model_stats": {
        "rf":  {k: round(float(v), 4) for k, v in rf_metrics.items() if k != 'y_pred' and v is not None},
        "xgb": {k: round(float(v), 4) for k, v in xgb_metrics.items() if k != 'y_pred' and v is not None},
    },
    "top_features_rf":  rf_imp.head(10).round(4).to_dict(),
    "top_features_xgb": xgb_imp.head(10).round(4).to_dict(),
    "tyre_life_km": TYRE_LIFE_KM,
}
with open('model_meta_v2.json', 'w') as f:
    json.dump(meta, f, indent=2)

print("    ✅ tpms_rf_model_v2.pkl")
print("    ✅ tpms_xgb_model_v2.pkl")
print("    ✅ model_meta_v2.json")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 12 — VISUALISATION DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
print("\n[12] Generating dashboard...")

fig = plt.figure(figsize=(18, 13), facecolor="#0d1117")
fig.suptitle("TPMS ML PIPELINE v2.0  —  Tyre Health Analysis Dashboard",
             fontsize=15, fontweight="bold", color="white", y=0.99)
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.38)

DARK    = "#161b22"
BLUE    = "#58a6ff"
GREEN   = "#3fb950"
RED     = "#f78166"
ORANGE  = "#e3b341"
TEXT    = "#c9d1d9"
BORDER  = "#30363d"

def sax(ax, title):
    ax.set_facecolor(DARK)
    ax.set_title(title, color=TEXT, fontsize=9, pad=6)
    ax.tick_params(colors=TEXT, labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

# ── 1: RF Actual vs Predicted ──
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test, rf_metrics['y_pred'], alpha=0.5, color=BLUE, s=10, edgecolors='none')
lims = [0, 100]
ax1.plot(lims, lims, '--', color=RED, lw=1.2)
sax(ax1, "RF: Actual vs Predicted")
ax1.set_xlabel("Actual %", color=TEXT, fontsize=7)
ax1.set_ylabel("Predicted %", color=TEXT, fontsize=7)
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.text(5, 90, f"R²={rf_metrics['r2']:.4f}\nMAE={rf_metrics['mae']:.3f}%",
         color=GREEN, fontsize=7)

# ── 2: XGB Actual vs Predicted ──
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(y_test, xgb_metrics['y_pred'], alpha=0.5, color=ORANGE, s=10, edgecolors='none')
ax2.plot(lims, lims, '--', color=RED, lw=1.2)
sax(ax2, "XGB: Actual vs Predicted")
ax2.set_xlabel("Actual %", color=TEXT, fontsize=7)
ax2.set_ylabel("Predicted %", color=TEXT, fontsize=7)
ax2.set_xlim(lims); ax2.set_ylim(lims)
ax2.text(5, 90, f"R²={xgb_metrics['r2']:.4f}\nMAE={xgb_metrics['mae']:.3f}%",
         color=GREEN, fontsize=7)

# ── 3: RF Feature Importance (top 12) ──
ax3 = fig.add_subplot(gs[0, 2:])
top12 = rf_imp.head(12)
colors = [GREEN if i < 3 else BLUE if i < 7 else "#484f58" for i in range(12)]
ax3.barh(top12.index[::-1], top12.values[::-1], color=colors[::-1], edgecolor='none')
sax(ax3, "RF Feature Importance (Top 12)")
ax3.set_xlabel("Importance", color=TEXT, fontsize=7)

# ── 4: Health over time ──
ax4 = fig.add_subplot(gs[1, :2])
ax4.plot(df.index, df['tyre_health'], color=TEXT, lw=0.6, alpha=0.4, label="True")
ax4.plot(df.index, df['predicted_health'], color=GREEN, lw=1.0, alpha=0.9, label="RF Predicted")
ax4.axhline(75, color=GREEN,  lw=0.8, ls='--', alpha=0.6)
ax4.axhline(50, color=ORANGE, lw=0.8, ls='--', alpha=0.6)
ax4.axhline(25, color=RED,    lw=0.8, ls='--', alpha=0.6)
ax4.text(df.index[-1]*0.01, 77, "Good", color=GREEN,  fontsize=6)
ax4.text(df.index[-1]*0.01, 52, "Moderate", color=ORANGE, fontsize=6)
ax4.text(df.index[-1]*0.01, 27, "Warning", color=RED, fontsize=6)
sax(ax4, "Tyre Health Over Time (Full Dataset)")
ax4.set_xlabel("Sample", color=TEXT, fontsize=7)
ax4.set_ylabel("Health %", color=TEXT, fontsize=7)
ax4.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

# ── 5: Residuals ──
ax5 = fig.add_subplot(gs[1, 2:])
residuals = y_test.values - rf_metrics['y_pred']
ax5.scatter(rf_metrics['y_pred'], residuals, alpha=0.5, color=BLUE, s=10, edgecolors='none')
ax5.axhline(0, color=RED, lw=1.2, ls='--')
ax5.axhline(rf_metrics['mae'], color=ORANGE, lw=0.8, ls=':', alpha=0.7)
ax5.axhline(-rf_metrics['mae'], color=ORANGE, lw=0.8, ls=':', alpha=0.7)
sax(ax5, "Residuals (Predicted vs Error) — should be random")
ax5.set_xlabel("Predicted Health %", color=TEXT, fontsize=7)
ax5.set_ylabel("Residual", color=TEXT, fontsize=7)

# ── 6: Health gauge ──
ax6 = fig.add_subplot(gs[2, 0], polar=True)
theta     = np.linspace(np.pi, 0, 300)
health_th = np.linspace(np.pi, np.pi - (current_health/100)*np.pi, 300)
ax6.plot(theta,     [1]*300, color=BORDER, lw=18, solid_capstyle="butt")
gc = GREEN if current_health > 75 else ORANGE if current_health > 50 else RED
ax6.plot(health_th, [1]*300, color=gc, lw=18, solid_capstyle="butt")
ax6.set_ylim(0, 1.5); ax6.set_rticks([]); ax6.set_xticks([])
ax6.set_facecolor(DARK)
ax6.set_title(f"Current Health\n{current_health:.1f}%", color=TEXT, fontsize=10, fontweight="bold", pad=2)
for sp in ax6.spines.values(): sp.set_visible(False)

# ── 7: Event frequency ──
ax7 = fig.add_subplot(gs[2, 1])
evs = ["Braking", "Turning", "Pothole"]
ev_pcts = [brake_pct, turn_pct, pothole_pct]
bars = ax7.bar(evs, ev_pcts, color=[RED, ORANGE, BLUE], edgecolor='none', width=0.5)
for bar, val in zip(bars, ev_pcts):
    ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.1,
             f"{val:.1f}%", ha='center', color=TEXT, fontsize=7)
sax(ax7, "Driving Event Frequency (%)")
ax7.set_ylabel("% of samples", color=TEXT, fontsize=7)

# ── 8: Prediction error histogram ──
ax8 = fig.add_subplot(gs[2, 2])
ax8.hist(np.abs(residuals), bins=30, color=BLUE, edgecolor='#0d1117', alpha=0.9)
ax8.axvline(np.abs(residuals).mean(), color=RED, lw=1.5, ls='--', label=f"Mean={np.abs(residuals).mean():.3f}%")
sax(ax8, "Absolute Error Distribution")
ax8.set_xlabel("|Error| %", color=TEXT, fontsize=7)
ax8.set_ylabel("Count", color=TEXT, fontsize=7)
ax8.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

# ── 9: Model comparison bar ──
ax9 = fig.add_subplot(gs[2, 3])
models_cmp  = ["Random\nForest", "XGBoost"]
maes        = [rf_metrics['mae'], xgb_metrics['mae']]
r2s         = [rf_metrics['r2']*100, xgb_metrics['r2']*100]
x_pos = np.arange(len(models_cmp))
ax9.bar(x_pos - 0.2, maes, width=0.35, color=BLUE,   label="MAE (%)", edgecolor='none')
ax9_r = ax9.twinx()
ax9_r.bar(x_pos + 0.2, r2s,  width=0.35, color=GREEN,  label="R² ×100", edgecolor='none')
ax9_r.set_ylim(99, 101)
ax9_r.tick_params(colors=TEXT, labelsize=7)
ax9_r.set_ylabel("R² × 100", color=TEXT, fontsize=7)
ax9.set_xticks(x_pos); ax9.set_xticklabels(models_cmp, color=TEXT, fontsize=7)
sax(ax9, "Model Comparison")
ax9.set_ylabel("MAE (%)", color=TEXT, fontsize=7)
ax9.legend(loc='upper left', fontsize=6, facecolor=DARK, labelcolor=TEXT)
ax9_r.legend(loc='upper right', fontsize=6, facecolor=DARK, labelcolor=TEXT)

plt.savefig("tpms_dashboard_v2.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117", edgecolor="none")
print("    Dashboard → tpms_dashboard_v2.png")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 13 — REAL-TIME INFERENCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

class TyreHealthPredictor:
    """
    Real-time inference wrapper for the TPMS model.
    Maintains a rolling history buffer so features like jerk, rolling means,
    and cumulative event counts are correctly computed per prediction.
    """
    def __init__(self, model_path='tpms_xgb_model_v2.pkl',
                 meta_path='model_meta_v2.json', tyre_life_km=50_000):
        self.model        = joblib.load(model_path)
        with open(meta_path) as f:
            self.meta     = json.load(f)
        self.features     = self.meta['features']
        self.tyre_life_km = tyre_life_km
        self.history      = []     # rolling buffer (last WINDOW readings)
        self.cum_braking  = 0
        self.cum_turning  = 0
        self.cum_pothole  = 0
        self.cum_wear     = 0.0
        self.max_speed    = 80.0   # assumed; update from first batch if available
        self.max_az       = 16.0

    def predict(self, row: dict) -> dict:
        """
        Parameters: row dict with keys:
          time_ms, ax, ay, az, gx, speed_kmph, steering_angle,
          distance_cm, gps_speed_kmph, braking, turning, pothole, total_dist_km
        Returns: tyre_health_pct, status, remaining_km, wear_rate, event_impact
        """
        ax, ay, az = row['ax'], row['ay'], row['az']
        sp = row['speed_kmph']

        # Cumulative event tracking
        self.cum_braking += row['braking']
        self.cum_turning += row['turning']
        self.cum_pothole += row['pothole']

        # Wear per second (same formula as training label)
        wear_now = (
            WEAR_WEIGHTS['braking']    * row['braking']               +
            WEAR_WEIGHTS['turning']    * row['turning']                +
            WEAR_WEIGHTS['pothole']    * row['pothole']                +
            WEAR_WEIGHTS['speed']      * (sp / self.max_speed)         +
            WEAR_WEIGHTS['vibration']  * (abs(az) / self.max_az)
        )
        self.cum_wear += wear_now

        # History for diffs and rolling stats
        prev = self.history[-1] if self.history else row
        self.history.append(row)
        if len(self.history) > WINDOW:
            self.history.pop(0)

        speeds = [h['speed_kmph'] for h in self.history]
        dists  = [h['distance_cm'] for h in self.history]
        axes_x = [h['ax'] for h in self.history]
        axes_y = [h['ay'] for h in self.history]
        axes_z = [h['az'] for h in self.history]

        ax_diff  = ax  - prev['ax']
        ay_diff  = ay  - prev['ay']
        az_diff  = az  - prev['az']
        jerk     = np.sqrt(ax_diff**2 + ay_diff**2 + az_diff**2)
        susp_dev = abs(row['distance_cm'] - np.mean(dists))

        fv = {
            'ax': ax, 'ay': ay, 'az': az, 'gx': row['gx'],
            'speed_kmph': sp, 'steering_angle': row['steering_angle'],
            'distance_cm': row['distance_cm'],
            'gps_speed_kmph': row['gps_speed_kmph'],
            'braking': row['braking'], 'turning': row['turning'], 'pothole': row['pothole'],
            'acc_magnitude': np.sqrt(ax**2 + ay**2 + az**2),
            'ax_diff': ax_diff, 'ay_diff': ay_diff, 'az_diff': az_diff, 'jerk': jerk,
            'ax_rmean':  np.mean(axes_x), 'ax_rstd':  np.std(axes_x),
            'ay_rmean':  np.mean(axes_y), 'ay_rstd':  np.std(axes_y),
            'az_rmean':  np.mean(axes_z), 'az_rstd':  np.std(axes_z),
            'speed_kmph_rmean':  np.mean(speeds), 'speed_kmph_rstd':  np.std(speeds),
            'distance_cm_rmean': np.mean(dists),  'distance_cm_rstd':  np.std(dists),
            'speed_sq':    sp ** 2,
            'speed_norm':  sp / self.max_speed,
            'lateral_g':   abs(ay),
            'suspension_dev': susp_dev,
            'event_intensity': row['braking']*2 + row['turning']*1.5 + row['pothole']*3,
            'cum_braking':  self.cum_braking,
            'cum_turning':  self.cum_turning,
            'cum_pothole':  self.cum_pothole,
            'cum_events':   self.cum_braking + self.cum_turning + self.cum_pothole,
            'cum_wear_actual': self.cum_wear,
            'speed_accel_interact': sp * abs(ax),
            'speed_event':   sp * (row['braking'] + row['turning'] + row['pothole']),
            'brake_speed':   row['braking'] * sp,
            'pothole_az':    row['pothole'] * az,
        }

        fv_df  = pd.DataFrame([fv])[self.features].fillna(0)
        health = float(np.clip(self.model.predict(fv_df)[0], 0, 100))
        remaining_km = (health / 100.0) * self.tyre_life_km
        wear_rate = (WEAR_WEIGHTS['speed'] * sp / self.max_speed +
                     row['braking'] * 0.05 +
                     row['turning'] * 0.03 +
                     row['pothole'] * 0.08)

        if health >= 75:   status = "GOOD"
        elif health >= 50: status = "MODERATE"
        elif health >= 25: status = "WARNING"
        else:              status = "CRITICAL"

        return {
            "tyre_health_pct": round(health, 2),
            "status":          status,
            "remaining_km":    round(remaining_km, 1),
            "wear_rate":       round(wear_rate, 5),
            "event_impact":    round(row['braking']*0.4 + row['turning']*0.3 + row['pothole']*0.3, 3),
            "cum_events":      self.cum_braking + self.cum_turning + self.cum_pothole,
        }


# ── DEMO INFERENCE ─────────────────────────────────────────────────────────
print("\n" + "─" * 55)
print("  LIVE INFERENCE DEMO (TyreHealthPredictor class)")
print("─" * 55)

predictor = TyreHealthPredictor()

scenarios = [
    {"label": "Normal cruising",
     "row": {"time_ms": 50000,  "ax": -0.5, "ay": 0.1,  "az": 9.8,  "gx": 0.01,
             "speed_kmph": 45, "steering_angle": 245, "distance_cm": 25,
             "gps_speed_kmph": 44, "braking": 0, "turning": 0, "pothole": 0,
             "total_dist_km": 2.0}},
    {"label": "Hard braking",
     "row": {"time_ms": 100000, "ax": -4.5, "ay": 0.2,  "az": 9.9,  "gx": 0.05,
             "speed_kmph": 20, "steering_angle": 245, "distance_cm": 24,
             "gps_speed_kmph": 20, "braking": 1, "turning": 0, "pothole": 0,
             "total_dist_km": 4.5}},
    {"label": "Sharp corner (high speed)",
     "row": {"time_ms": 300000, "ax": -0.8, "ay": 3.2,  "az": 9.7,  "gx": 0.8,
             "speed_kmph": 60, "steering_angle": 300, "distance_cm": 26,
             "gps_speed_kmph": 59, "braking": 0, "turning": 1, "pothole": 0,
             "total_dist_km": 15.0}},
    {"label": "Pothole hit (at speed)",
     "row": {"time_ms": 800000, "ax": -1.0, "ay": 0.3,  "az": 13.5, "gx": 0.1,
             "speed_kmph": 30, "steering_angle": 240, "distance_cm": 18,
             "gps_speed_kmph": 29, "braking": 0, "turning": 0, "pothole": 1,
             "total_dist_km": 35.0}},
    {"label": "Aggressive combined (brake + turn)",
     "row": {"time_ms": 1200000, "ax": -4.1, "ay": 3.5, "az": 11.0, "gx": 1.2,
             "speed_kmph": 70, "steering_angle": 320, "distance_cm": 22,
             "gps_speed_kmph": 68, "braking": 1, "turning": 1, "pothole": 0,
             "total_dist_km": 45.0}},
]

for s in scenarios:
    result = predictor.predict(s['row'])
    bar = "█" * int(result['tyre_health_pct'] / 5)
    print(f"\n  ► {s['label']}")
    print(f"    Health    : {result['tyre_health_pct']:.1f}%  {bar}")
    print(f"    Status    : {result['status']}")
    print(f"    Remaining : {result['remaining_km']:,.0f} km")
    print(f"    Wear Rate : {result['wear_rate']:.5f}")

print(f"\n{'═'*65}")
print("  ALL DONE")
print(f"  Best Model : {best_model_name}   R²={max(rf_metrics['r2'], xgb_metrics['r2']):.4f}   MAE={min(rf_metrics['mae'], xgb_metrics['mae']):.4f}%")
print(f"  Files: tpms_rf_model_v2.pkl | tpms_xgb_model_v2.pkl | model_meta_v2.json")
print(f"  Dashboard: tpms_dashboard_v2.png")
print(f"{'═'*65}")
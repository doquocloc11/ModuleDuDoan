import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.linear_model import ElasticNetCV, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import requests

try:
    import ruptures as rpt
    HAS_RUPTURES = True
except ImportError:
    HAS_RUPTURES = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False


FILE        = r"C:\Users\asus\OneDrive - Yuanta Viet Nam\4R_Coffee_Orders.xlsx"
DENSE_START = "2025-11-20"
DENSE_END   = "2026-06-25"

WX_LAT, WX_LON, WX_TZ = 10.8231, 106.6297, "Asia/Ho_Chi_Minh"

CP_PEN_CASCADE = [1.0, 1.5, 2.0, 0.5]
CP_MIN_SIZE    = 14
CP_MODEL       = "rbf"
CP_SMOOTH_DAYS = 7

WF_N_FOLDS    = 4
WF_TEST_SIZE  = 2
WF_MIN_TRAIN  = 8
WF_MAPE_ALERT = 50.0
FORECAST_WEEKS = 4

PROPHET_MIN_WEEKS  = 24
PROPHET_INTERVAL_W = 0.80
TIME_DECAY_RATE    = 0.05
BIAS_WINDOW        = 4
MAX_FEATURES_RATIO = 0.30
SMALL_SKU_THRESH   = 0.10

C = dict(
    blue="#1A73E8", orange="#E8430A", green="#1DB954",
    purple="#9B59B6", gold="#F39C12", teal="#00B4A2",
    red="#E74C3C", gray="#888888", bg="#F8F9FA", panel="#FAFAFA",
    rain="#4A90D9", heat="#E67E22", cp="#C0392B", peak="#8E44AD"
)

VN_HOLIDAY_TYPES = {
    "quoc_gia": pd.to_datetime([
        "2026-01-01", "2026-04-16", "2026-04-30", "2026-05-01",
        "2025-04-30", "2025-05-01",
    ]),
    "tet": pd.to_datetime([
        "2026-01-26", "2026-01-27", "2026-01-28", "2026-01-29",
        "2026-01-30", "2026-01-31", "2026-02-01", "2026-02-02",
    ]),
}

REGIME_COLORS = ["#3498DB", "#E74C3C", "#2ECC71", "#9B59B6", "#F39C12", "#1ABC9C"]
WX_FEATURES   = ["temp_mean", "precip_sum", "humid_mean", "rain_day", "heat_index"]


def wmape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-9) * 100


def calc_metrics(name, y_true, y_pred, baseline_mae=None):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    mape  = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    wm    = wmape(y_true, y_pred)
    r2    = r2_score(y_true, y_pred)
    skill = (1 - mae / baseline_mae) * 100 if baseline_mae else 0.0
    print(f"  {name}  MAE={mae:,.0f}  RMSE={rmse:,.0f}  MAPE={mape:.2f}%  WMAPE={wm:.2f}%  R2={r2:.4f}  Skill={skill:.1f}%")
    return dict(name=name, mae=mae, rmse=rmse, mape=mape, wmape=wm, r2=r2, skill=skill)


def bootstrap_ci(resid, horizon=1, n_boot=500, ci=0.80):
    n     = len(resid)
    boots = [np.random.choice(resid, size=n, replace=True).mean() for _ in range(n_boot)]
    base  = np.percentile(np.abs(boots), (1 + ci) / 2 * 100) * np.sqrt(n)
    return base * np.sqrt(horizon)


def clip_iqr(series, k=2.0):
    q1, q3  = series.quantile(0.25), series.quantile(0.75)
    iqr     = q3 - q1
    clipped = series.clip(lower=max(0, q1 - k * iqr), upper=q3 + k * iqr)
    return clipped, int((series != clipped).sum())


def make_sample_weights(n, decay=TIME_DECAY_RATE):
    idx = np.arange(n)
    w   = np.exp(decay * (idx - (n - 1)))
    return w / w.sum() * n


def add_lag_features(df):
    df  = df.sort_values("week_start").copy()
    rev = df["rev_per_day"]
    df["lag_1w"]       = rev.shift(1)
    df["lag_2w"]       = rev.shift(2)
    df["roll_mean_4w"] = rev.shift(1).rolling(4, min_periods=2).mean()
    return df


def dynamic_bias_correction(y_train, pred_train, pred_future, window=BIAS_WINDOW):
    n    = len(y_train)
    w    = min(window, n)
    bias = float(np.mean(pred_train[-w:] - y_train[-w:]))
    return np.asarray(pred_future, dtype=float) - bias, bias


def build_seasonal_dummies(df_col):
    month = df_col.dt.month
    return pd.DataFrame({
        "is_summer":     month.isin([4, 5, 6]).astype(int),
        "is_tet_season": month.isin([1, 2]).astype(int),
        "is_peak_q1":    month.isin([3, 4]).astype(int),
    }, index=df_col.index)


def compute_heat_index(temp, humid):
    return (
        -8.78469475556
        + 1.61139411    * temp
        + 2.33854883889 * humid
        - 0.14611605    * temp * humid
        - 0.01230809037 * temp**2
        - 0.01642482777 * humid**2
        + 0.00221173    * temp**2 * humid
        + 0.00072546    * temp * humid**2
        - 0.00000358578 * temp**2 * humid**2
    )


def select_top_features(features, weekly_df, target, n_weeks, max_ratio=MAX_FEATURES_RATIO):
    max_n = max(5, int(n_weeks * max_ratio))
    if len(features) <= max_n:
        return features
    corr_abs = [(f, abs(weekly_df[f].corr(weekly_df[target]))) for f in features]
    corr_abs.sort(key=lambda x: x[1], reverse=True)
    selected = [f for f, _ in corr_abs[:max_n]]
    print(f"  [feature selection] {len(features)} -> {len(selected)} features (gioi han {max_ratio*100:.0f}% x {n_weeks}w)")
    return selected


def compute_dynamic_weights(mape_a, mape_b, min_weight=0.10):
    inv_a = 1.0 / max(mape_a, 0.1)
    inv_b = 1.0 / max(mape_b, 0.1)
    total = inv_a + inv_b
    w_a   = max(min_weight, inv_a / total)
    w_b   = max(min_weight, inv_b / total)
    norm  = w_a + w_b
    return round(w_a / norm, 3), round(w_b / norm, 3)


def fit_elasticnet(X_tr, y_tr, sw=None):
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_tr)
    sw_arr = sw if sw is not None else make_sample_weights(len(y_tr))
    y_log  = np.log1p(y_tr)
    enet   = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        alphas=np.logspace(-2, 2, 40),
        cv=min(5, len(y_tr) // 3),
        max_iter=2000,
        random_state=42
    )
    enet.fit(X_sc, y_log, sample_weight=sw_arr)
    log_std = np.std(y_log - enet.predict(X_sc))
    return enet, scaler, log_std


def enet_predict(model, X_scaled, log_std=0.0):
    pred_log = model.predict(X_scaled)
    result   = np.expm1(pred_log + 0.5 * log_std**2)
    return result.item() if result.size == 1 else result


def fit_ets(y_tr, forecast_n):
    """
    ETS Holt-Winters. Fix loi numpy.ndarray: dam bao input la pd.Series voi DatetimeIndex.
    Neu fail thi fallback ve Naive (trung binh 4 ky gan nhat).
    """
    try:
        # Buoc quan trong: phai la pd.Series co index de statsmodels xu ly dung
        if not isinstance(y_tr, pd.Series):
            y_ser = pd.Series(
                y_tr,
                index=pd.date_range("2020-01-06", periods=len(y_tr), freq="W-MON")
            )
        else:
            y_ser = y_tr.copy()

        model = ExponentialSmoothing(
            y_ser,
            trend="add",
            seasonal=None,
            damped_trend=True,
            initialization_method="estimated"
        )
        fit   = model.fit(optimized=True)
        pred  = fit.forecast(forecast_n)
        resid = y_ser - fit.fittedvalues
        return np.clip(pred.values, 0, None), resid.values, fit
    except Exception as e:
        print(f"    ETS that bai: {e}")
        fallback = np.full(forecast_n, float(np.mean(y_tr[-4:])))
        return fallback, np.zeros(len(y_tr)), None


def clamp_ci_growth(ci_half_arr, max_growth_per_week=0.20):
    clamped = [ci_half_arr[0]]
    for i in range(1, len(ci_half_arr)):
        max_val = clamped[i - 1] * (1 + max_growth_per_week)
        clamped.append(min(ci_half_arr[i], max_val))
    return np.array(clamped)


def fetch_weather(lat, lon, start, end, tz=WX_TZ):
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat, "longitude": lon,
            "start_date": str(start)[:10], "end_date": str(end)[:10],
            "daily": "temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean",
            "timezone": tz,
        }, timeout=30
    )
    resp.raise_for_status()
    d  = resp.json()["daily"]
    df = pd.DataFrame({
        "date":       pd.to_datetime(d["time"]).normalize(),
        "temp_mean":  pd.Series(d["temperature_2m_mean"]).fillna(
                          pd.Series(d["temperature_2m_mean"]).median()),
        "precip_sum": pd.Series(d["precipitation_sum"]).fillna(0),
        "humid_mean": pd.Series(d["relative_humidity_2m_mean"]).fillna(
                          pd.Series(d["relative_humidity_2m_mean"]).median()),
    })
    df["rain_day"]   = (df["precip_sum"] > 5.0).astype(int)
    df["heat_index"] = compute_heat_index(df["temp_mean"], df["humid_mean"])
    return df


print("Nap du lieu...")

orders = pd.read_excel(FILE, sheet_name="Orders")
orders["dt"]       = pd.to_datetime(orders["Thoi_gian_order"], errors="coerce")
orders["date"]     = orders["dt"].dt.normalize()
orders["hour"]     = orders["dt"].dt.hour
orders["dow"]      = orders["dt"].dt.dayofweek
orders["dow_name"] = orders["dt"].dt.day_name()

daily_raw = (
    orders.groupby("date")
    .agg(revenue=("Thanh_tien", "sum"), n_orders=("Order_ID", "nunique"))
    .reset_index().sort_values("date").reset_index(drop=True)
)

daily = daily_raw[
    (daily_raw["date"] >= DENSE_START) &
    (daily_raw["date"] <= DENSE_END)
].copy()

full_idx = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
daily = (
    daily.set_index("date").reindex(full_idx)
    .rename_axis("date").reset_index()
)
daily["revenue"]  = daily["revenue"].ffill(limit=3)
daily["n_orders"] = daily["n_orders"].ffill(limit=3)
daily             = daily.dropna(subset=["revenue"]).reset_index(drop=True)

daily["is_tet_holiday"]      = daily["date"].isin(VN_HOLIDAY_TYPES["tet"]).astype(int)
daily["is_national_holiday"] = daily["date"].isin(VN_HOLIDAY_TYPES["quoc_gia"]).astype(int)
daily["is_holiday"]          = (daily["is_tet_holiday"] | daily["is_national_holiday"]).astype(int)

n_days_total = len(daily)
print(f"  {n_days_total} ngay: {daily['date'].min().date()} -> {daily['date'].max().date()}")


print("\nPhat hien diem gay...")

daily["log_rev"]    = np.log1p(daily["revenue"])
cp_dates, cp_indices = [], []
regime_col = np.zeros(len(daily), dtype=int)
cp_pen_used = None

if HAS_RUPTURES:
    daily["log_rev_smooth"] = (
        daily["log_rev"]
        .rolling(CP_SMOOTH_DAYS, min_periods=3, center=True)
        .mean().fillna(daily["log_rev"])
    )
    signal_cp   = daily["log_rev_smooth"].values
    breaks_real = []

    for pen_try in CP_PEN_CASCADE:
        breaks_raw  = rpt.Pelt(model=CP_MODEL, min_size=CP_MIN_SIZE, jump=1).fit(signal_cp).predict(pen=pen_try)
        breaks_real = breaks_raw[:-1]
        print(f"  pen={pen_try}: {len(breaks_real)} diem gay")
        if len(breaks_real) <= 5:
            cp_pen_used = pen_try
            break
    else:
        cp_pen_used = CP_PEN_CASCADE[-1]

    for i, idx in enumerate(breaks_real):
        d      = daily["date"].iloc[min(idx, len(daily) - 1)]
        before = daily.iloc[max(0, idx - 14):idx]["revenue"]
        after  = daily.iloc[idx:min(len(daily), idx + 14)]["revenue"]
        delta  = (after.mean() - before.mean()) / (before.mean() + 1e-9) * 100
        cp_dates.append(d)
        cp_indices.append(idx)
        print(f"  [{i+1}] {d.date()}  {before.mean()/1e3:.0f}K -> {after.mean()/1e3:.0f}K  ({delta:+.1f}%)")

    boundaries = [0] + list(cp_indices) + [len(daily)]
    for r_id in range(len(boundaries) - 1):
        regime_col[boundaries[r_id]:boundaries[r_id + 1]] = r_id

    daily["regime"]     = regime_col
    daily["post_break"] = 0
    for d_cp in cp_dates:
        mask = (daily["date"] >= d_cp) & (daily["date"] < d_cp + pd.Timedelta(days=7))
        daily.loc[mask, "post_break"] = 1

    daily["days_since_break"] = 0
    last_break_date = None
    for i, row in daily.iterrows():
        if row["post_break"] == 1:
            last_break_date = row["date"]
        if last_break_date is not None:
            daily.at[i, "days_since_break"] = (row["date"] - last_break_date).days
else:
    daily["regime"] = 0
    daily["post_break"] = 0
    daily["days_since_break"] = 0


print("\nLay du lieu thoi tiet...")
HAS_WEATHER = False

try:
    today       = pd.Timestamp.now().normalize()
    archive_end = min(daily["date"].max(), today - pd.Timedelta(days=6))
    weather_dfs = []

    if archive_end >= daily["date"].min():
        weather_dfs.append(fetch_weather(WX_LAT, WX_LON, daily["date"].min(), archive_end))

    forecast_start = archive_end + pd.Timedelta(days=1)
    if forecast_start <= daily["date"].max():
        resp_fc = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": WX_LAT, "longitude": WX_LON,
                "daily": "temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean",
                "timezone": WX_TZ,
                "forecast_days": min(16, (daily["date"].max() - forecast_start).days + 2),
            }, timeout=20
        )
        resp_fc.raise_for_status()
        df_fc = pd.DataFrame(resp_fc.json()["daily"])
        df_fc["date"]     = pd.to_datetime(df_fc["time"]).dt.normalize()
        df_fc             = df_fc.rename(columns={
            "temperature_2m_mean":       "temp_mean",
            "precipitation_sum":         "precip_sum",
            "relative_humidity_2m_mean": "humid_mean",
        })
        df_fc["rain_day"]   = (df_fc["precip_sum"].fillna(0) > 5.0).astype(int)
        df_fc["heat_index"] = compute_heat_index(
            df_fc["temp_mean"].fillna(30), df_fc["humid_mean"].fillna(75)
        )
        weather_dfs.append(
            df_fc[df_fc["date"].between(forecast_start, daily["date"].max())]
        )

    if weather_dfs:
        weather_daily = pd.concat(weather_dfs, ignore_index=True).drop_duplicates("date")
        daily = daily.merge(weather_daily[["date"] + WX_FEATURES], on="date", how="left")
        for f in WX_FEATURES:
            if f == "rain_day":
                daily[f] = daily[f].fillna(0).astype(int)
            elif f == "precip_sum":
                daily[f] = daily[f].fillna(0)
            else:
                daily[f] = daily[f].fillna(daily[f].median())
        HAS_WEATHER = True
        print("  Tuong quan Pearson:")
        for f in WX_FEATURES:
            r = daily[f].corr(daily["revenue"])
            print(f"    {f:15s}: r={r:+.4f}")
except Exception as e:
    print(f"  Khong lay duoc thoi tiet: {e}")
    for f in WX_FEATURES:
        daily[f] = 0.0


print("\nTong hop tuan...")

daily["week_start"] = daily["date"] - pd.to_timedelta(daily["date"].dt.dayofweek, unit="D")

agg_dict = dict(
    revenue             = ("revenue",             "sum"),
    n_orders            = ("n_orders",            "sum"),
    n_days              = ("revenue",             "count"),
    n_tet_holidays      = ("is_tet_holiday",      "sum"),
    n_national_holidays = ("is_national_holiday", "sum"),
    regime_mode         = ("regime",              lambda x: x.mode()[0] if len(x) > 0 else 0),
    post_break_w        = ("post_break",          "max"),
    days_since_break_w  = ("days_since_break",    "max"),
)
if HAS_WEATHER:
    agg_dict.update(dict(
        temp_mean_w  = ("temp_mean",  "mean"),
        precip_sum_w = ("precip_sum", "sum"),
        humid_mean_w = ("humid_mean", "mean"),
        rain_days_w  = ("rain_day",   "sum"),
        heat_index_w = ("heat_index", "mean"),
    ))

weekly = (
    daily.groupby("week_start").agg(**agg_dict)
    .reset_index()
)
weekly = weekly[weekly["n_days"] >= 5].copy().reset_index(drop=True)

weekly["rev_per_day"]         = weekly["revenue"] / weekly["n_days"]
weekly["tet_weight"]          = weekly["n_tet_holidays"] / weekly["n_days"]
weekly["national_hol_weight"] = weekly["n_national_holidays"] / weekly["n_days"]
weekly["month"]               = weekly["week_start"].dt.month

seas_dummies = build_seasonal_dummies(weekly["week_start"])
weekly       = pd.concat([weekly, seas_dummies], axis=1)

max_dsb = weekly["days_since_break_w"].max()
weekly["days_since_break_norm"] = weekly["days_since_break_w"] / max(max_dsb, 1.0)

if HAS_WEATHER:
    weekly["rain_ratio"]   = weekly["rain_days_w"] / 7.0
    weekly["precip_log"]   = np.log1p(weekly["precip_sum_w"])
    weekly["temp_mean_w"]  = weekly["temp_mean_w"].fillna(weekly["temp_mean_w"].median())
    weekly["heat_index_w"] = weekly["heat_index_w"].fillna(weekly["heat_index_w"].median())

prod_rev = orders.groupby("Menu")["Thanh_tien"].sum().sort_values(ascending=False)
TOP3     = prod_rev.index[:3].tolist()
print(f"  {len(weekly)} tuan | Top 3 san pham: {TOP3}")

prod_weekly = {}
for prod in TOP3:
    p = (
        orders[orders["Menu"] == prod]
        .groupby("date")["Thanh_tien"].sum()
        .reset_index().rename(columns={"Thanh_tien": "revenue"})
    )
    p = p.set_index("date").reindex(full_idx).rename_axis("date").reset_index()
    p["revenue"]    = p["revenue"].fillna(0)
    p["week_start"] = p["date"] - pd.to_timedelta(p["date"].dt.dayofweek, unit="D")
    pw = p.groupby("week_start")["revenue"].sum().reset_index()
    pw = pw[pw["week_start"].isin(weekly["week_start"])].reset_index(drop=True)

    base_cols = [
        "week_start", "n_days", "tet_weight", "national_hol_weight",
        "is_summer", "is_tet_season", "is_peak_q1",
        "regime_mode", "post_break_w", "days_since_break_norm",
    ]
    if HAS_WEATHER:
        base_cols += ["rain_ratio", "precip_log", "temp_mean_w", "heat_index_w"]
    pw = pw.merge(weekly[base_cols], on="week_start", how="left")
    pw["rev_per_day"] = pw["revenue"] / pw["n_days"]
    prod_weekly[prod] = pw


print("\nXay dung dac trung...")

weekly = add_lag_features(weekly)

FEATURES_BASE = [
    "lag_1w", "lag_2w", "roll_mean_4w",
    "is_summer", "is_tet_season", "is_peak_q1",
    "tet_weight", "national_hol_weight",
]

FEATURES_CP = []
if HAS_RUPTURES and cp_indices:
    FEATURES_CP = ["post_break_w", "days_since_break_norm"]

FEATURES_WX = []
if HAS_WEATHER:
    candidates = [
        ("temp_mean_w",  weekly["temp_mean_w"].corr(weekly["rev_per_day"])),
        ("heat_index_w", weekly["heat_index_w"].corr(weekly["rev_per_day"])),
        ("rain_ratio",   weekly["rain_ratio"].corr(weekly["rev_per_day"])),
        ("precip_log",   weekly["precip_log"].corr(weekly["rev_per_day"])),
    ]
    for f, r in candidates:
        if abs(r) > 0.15:
            FEATURES_WX.append(f)
            print(f"  Them thoi tiet: {f} (r={r:+.4f})")

if HAS_WEATHER and "temp_mean_w" in FEATURES_WX:
    weekly["temp_x_peak"] = weekly["temp_mean_w"] * weekly["is_peak_q1"]
    FEATURES_WX.append("temp_x_peak")
    print("  Them interaction: temp_x_peak")

FEATURES_ALL = FEATURES_BASE + FEATURES_CP + FEATURES_WX
TARGET = "rev_per_day"

wm   = weekly.dropna(subset=FEATURES_ALL + [TARGET]).reset_index(drop=True)
n_w  = len(wm)
sp_w = int(n_w * 0.80)
tr_w = wm.iloc[:sp_w].copy()
te_w = wm.iloc[sp_w:].copy()

FEATURES = select_top_features(FEATURES_ALL, wm, TARGET, n_w)
print(f"  Tong cong: {len(FEATURES)} features su dung")

X_tr, y_tr = tr_w[FEATURES].values, tr_w[TARGET].values
X_te, y_te = te_w[FEATURES].values, te_w[TARGET].values

# So sanh 2 naive: lag1w va seasonal (trung binh 4 tuan gan nhat)
pred_naive_lag  = X_te[:, FEATURES.index("lag_1w")]
pred_naive_seas = np.array([float(np.mean(y_tr[-4:])) if len(y_tr) >= 4 else float(y_tr[-1])] * len(y_te))
naive_mae_lag   = mean_absolute_error(y_te, pred_naive_lag)
naive_mae_seas  = mean_absolute_error(y_te, pred_naive_seas)

if naive_mae_seas < naive_mae_lag:
    pred_naive, naive_mae, naive_label = pred_naive_seas, naive_mae_seas, "Naive_seasonal"
else:
    pred_naive, naive_mae, naive_label = pred_naive_lag, naive_mae_lag, "Naive_lag1w"

naive_mape = np.mean(np.abs((y_te - pred_naive) / (y_te + 1e-9))) * 100
naive_r2   = r2_score(y_te, pred_naive)
naive_wm   = wmape(y_te, pred_naive)
print(f"  {naive_label}: MAE={naive_mae:,.0f}  MAPE={naive_mape:.1f}%  WMAPE={naive_wm:.1f}%  R2={naive_r2:.4f}")


print("\nHoi quy ElasticNet (co sample weighting theo thoi gian)...")

sw_tr = make_sample_weights(len(y_tr))
enet_cv, scaler_X, log_resid_std = fit_elasticnet(X_tr, y_tr, sw_tr)
X_tr_sc = scaler_X.transform(X_tr)
X_te_sc = scaler_X.transform(X_te)
print(f"  Alpha={enet_cv.alpha_:.4f}  L1_ratio={enet_cv.l1_ratio_:.2f}")

coef_df = pd.DataFrame({
    "feature":  FEATURES,
    "coef_std": enet_cv.coef_,
    "abs_coef": np.abs(enet_cv.coef_)
}).sort_values("abs_coef", ascending=False).reset_index(drop=True)

active = coef_df[coef_df["abs_coef"] > 1e-6]
print(f"  Features hoat dong: {len(active)}/{len(FEATURES)}")
for _, row in active.iterrows():
    tag = " [diem gay]" if row["feature"] in FEATURES_CP else \
          " [thoi tiet]" if row["feature"] in FEATURES_WX else ""
    print(f"    {row['feature']:22s} = {row['coef_std']:+.4f}{tag}")

pred_enet_tr  = enet_predict(enet_cv, X_tr_sc, log_resid_std)
pred_enet_raw = enet_predict(enet_cv, X_te_sc, log_resid_std)

pred_enet, bias_enet        = dynamic_bias_correction(y_tr, pred_enet_tr, pred_enet_raw)
pred_enet_tr_adj, _         = dynamic_bias_correction(y_tr, pred_enet_tr, pred_enet_tr)
print(f"    Bias correction (rolling {BIAS_WINDOW}w): {bias_enet:+.0f} VND/ngay")

res_enet = calc_metrics("ElasticNet", y_te, pred_enet, naive_mae)

tr_mae        = mean_absolute_error(y_tr, pred_enet_tr_adj)
overfit_ratio = res_enet["mae"] / max(tr_mae, 1)
print(f"    Overfit ratio: {overfit_ratio:.2f}x")

np.random.seed(42)
resid_tr     = y_tr - pred_enet_tr_adj
margin_base  = bootstrap_ci(resid_tr, horizon=1, ci=0.80)
pred_enet_lo = np.clip(pred_enet - margin_base, 0, None)
pred_enet_hi = pred_enet + margin_base
coverage_enet = np.mean((y_te >= pred_enet_lo) & (y_te <= pred_enet_hi)) * 100
print(f"    Bootstrap CI 80%: +/-{margin_base/1e3:.0f}K  do phu={coverage_enet:.0f}%")


print("\nETS (Holt-Winters)...")

# Truyen vao pd.Series voi DatetimeIndex de tranh loi .values
y_tr_series = pd.Series(y_tr, index=pd.DatetimeIndex(tr_w["week_start"].values))
pred_ets_te, resid_ets_tr, ets_fit = fit_ets(y_tr_series, len(y_te))

if ets_fit is not None:
    fv = ets_fit.fittedvalues.values
else:
    fv = np.zeros(len(y_tr))

pred_ets, bias_ets = dynamic_bias_correction(y_tr, fv, pred_ets_te)
pred_ets = np.clip(pred_ets, 0, None)
res_ets  = calc_metrics("ETS", y_te, pred_ets, naive_mae)

margin_ets   = bootstrap_ci(resid_ets_tr, horizon=1, ci=0.80)
pred_ets_lo  = np.clip(pred_ets - margin_ets, 0, None)
pred_ets_hi  = pred_ets + margin_ets
coverage_ets = np.mean((y_te >= pred_ets_lo) & (y_te <= pred_ets_hi)) * 100
print(f"    CI 80% coverage: {coverage_ets:.0f}%")


print("\nProphet...")
USE_PROPHET  = False
pred_prophet = None
pred_p_lo    = None
pred_p_hi    = None
res_prophet  = dict(name="Prophet", mae=0, rmse=0, mape=float("nan"),
                    wmape=float("nan"), r2=0, skill=0)

prophet_eligible = HAS_PROPHET and n_w >= PROPHET_MIN_WEEKS
if not prophet_eligible and HAS_PROPHET:
    print(f"  Bo qua Prophet: {n_w} tuan < {PROPHET_MIN_WEEKS}")

if prophet_eligible:
    try:
        holidays_df = pd.concat([
            pd.DataFrame({
                "ds": VN_HOLIDAY_TYPES["tet"],
                "holiday": "tet",
                "lower_window": -2,
                "upper_window": 2,
            }),
            pd.DataFrame({
                "ds": VN_HOLIDAY_TYPES["quoc_gia"],
                "holiday": "quoc_gia",
                "lower_window": -1,
                "upper_window": 1,
            }),
        ], ignore_index=True)

        prophet_df = tr_w[["week_start", "rev_per_day"]].rename(
            columns={"week_start": "ds", "rev_per_day": "y"}
        ).copy()

        train_max = tr_w["week_start"].max()
        prophet_changepoints = [
            d.strftime("%Y-%m-%d") for d in cp_dates if d <= train_max
        ] or None

        m_prophet = Prophet(
            changepoint_prior_scale=0.3,
            seasonality_prior_scale=10,
            changepoint_range=0.85,
            changepoints=prophet_changepoints,
            holidays=holidays_df,
            interval_width=PROPHET_INTERVAL_W,
            weekly_seasonality=True,
            yearly_seasonality=False,
            daily_seasonality=False,
        )

        if HAS_WEATHER and "temp_mean_w" in FEATURES_WX:
            m_prophet.add_regressor("temp_mean_w")
            prophet_df["temp_mean_w"] = tr_w["temp_mean_w"].values

        m_prophet.fit(prophet_df)

        future_p = m_prophet.make_future_dataframe(periods=len(y_te), freq="W")
        if HAS_WEATHER and "temp_mean_w" in FEATURES_WX:
            all_temp = wm["temp_mean_w"].values
            future_p["temp_mean_w"] = np.concatenate([
                all_temp[:sp_w],
                np.full(len(y_te), all_temp[-1])
            ])[:len(future_p)]

        forecast_p   = m_prophet.predict(future_p)
        pred_prophet = np.clip(forecast_p["yhat"].values[-len(y_te):], 0, None)
        pred_p_lo    = np.clip(forecast_p["yhat_lower"].values[-len(y_te):], 0, None)
        pred_p_hi    = forecast_p["yhat_upper"].values[-len(y_te):]

        res_prophet  = calc_metrics("Prophet", y_te, pred_prophet, naive_mae)
        cov_prophet  = np.mean((y_te >= pred_p_lo) & (y_te <= pred_p_hi)) * 100
        print(f"    CI {PROPHET_INTERVAL_W*100:.0f}% coverage: {cov_prophet:.0f}%  Skill vs Naive: {res_prophet['skill']:.1f}%")

        USE_PROPHET = True
        print("    Prophet dua vao ensemble")

    except Exception as e:
        print(f"    Prophet that bai: {e}")


print(f"\nKiem dinh cheo tuan tu ({WF_N_FOLDS} fold)...")

wf_records     = []
fold_positions = []
n_total        = len(wm)
for f in range(WF_N_FOLDS, 0, -1):
    test_end   = n_total - (f - 1) * WF_TEST_SIZE
    test_start = test_end - WF_TEST_SIZE
    if test_start >= WF_MIN_TRAIN and test_end <= n_total:
        fold_positions.append((test_start, test_start, test_end))

print(f"  {len(fold_positions)} fold hop le | min_train={WF_MIN_TRAIN} | test={WF_TEST_SIZE}w/fold")

for fold_i, (train_end, test_start, test_end) in enumerate(fold_positions):
    fold_tr = wm.iloc[:train_end].copy()
    fold_te = wm.iloc[test_start:test_end].copy()
    Xf_tr, yf_tr = fold_tr[FEATURES].values, fold_tr[TARGET].values
    Xf_te, yf_te = fold_te[FEATURES].values, fold_te[TARGET].values

    if not len(Xf_te) or np.any(yf_te <= 0) or np.any(np.isnan(yf_te)):
        continue

    sw_f = make_sample_weights(len(yf_tr))

    ec_f, sc_f, ls_f = fit_elasticnet(Xf_tr, yf_tr, sw_f)
    pred_fr_raw = enet_predict(ec_f, sc_f.transform(Xf_te), ls_f)
    pred_fr_tr  = enet_predict(ec_f, sc_f.transform(Xf_tr), ls_f)
    pred_fr, _  = dynamic_bias_correction(yf_tr, pred_fr_tr, pred_fr_raw)
    mae_fr  = mean_absolute_error(yf_te, pred_fr)
    mape_fr = np.mean(np.abs((yf_te - pred_fr) / (yf_te + 1e-9))) * 100

    if mape_fr > WF_MAPE_ALERT:
        print(f"  [canh bao] Fold {fold_i+1}: ElasticNet MAPE={mape_fr:.1f}% - kiem tra actual vs predicted:")
        for wk, act, pv in zip(fold_te["week_start"].values, yf_te, pred_fr):
            print(f"    {str(wk)[:10]}  actual={act/1e3:.0f}K  pred={pv/1e3:.0f}K  err={abs(act-pv)/1e3:.0f}K")

    # ETS tren fold - truyen pd.Series
    yf_tr_series = pd.Series(
        yf_tr,
        index=pd.DatetimeIndex(fold_tr["week_start"].values)
    )
    pred_ets_f_arr, _, _ = fit_ets(yf_tr_series, len(yf_te))
    mae_ets_f  = mean_absolute_error(yf_te, pred_ets_f_arr)
    mape_ets_f = np.mean(np.abs((yf_te - pred_ets_f_arr) / (yf_te + 1e-9))) * 100

    pred_fp, mae_fp, mape_fp = pred_fr.copy(), mae_fr, mape_fr
    if prophet_eligible:
        try:
            pf_df = fold_tr[["week_start", "rev_per_day"]].rename(
                columns={"week_start": "ds", "rev_per_day": "y"}
            ).copy()
            if HAS_WEATHER and "temp_mean_w" in FEATURES_WX:
                pf_df["temp_mean_w"] = fold_tr["temp_mean_w"].values

            fold_train_max = fold_tr["week_start"].max()
            fold_cps = [
                d.strftime("%Y-%m-%d") for d in cp_dates if d <= fold_train_max
            ] or None

            mf = Prophet(
                changepoint_prior_scale=0.3,
                changepoint_range=0.85,
                changepoints=fold_cps,
                holidays=holidays_df,
                interval_width=PROPHET_INTERVAL_W,
                weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False,
            )
            if HAS_WEATHER and "temp_mean_w" in FEATURES_WX:
                mf.add_regressor("temp_mean_w")
            mf.fit(pf_df)
            fut_f = mf.make_future_dataframe(periods=len(yf_te), freq="W")
            if HAS_WEATHER and "temp_mean_w" in FEATURES_WX:
                all_t = wm["temp_mean_w"].values[:test_end]
                fut_f["temp_mean_w"] = np.concatenate([
                    all_t[:train_end], np.full(len(yf_te), all_t[-1])
                ])[:len(fut_f)]
            pred_fp  = np.clip(mf.predict(fut_f)["yhat"].values[-len(yf_te):], 0, None)
            mae_fp   = mean_absolute_error(yf_te, pred_fp)
            mape_fp  = np.mean(np.abs((yf_te - pred_fp) / (yf_te + 1e-9))) * 100
        except Exception:
            pass

    # Ensemble 3 models khi ETS hoat dong
    if prophet_eligible:
        # Tinh trong so dong cho ca 3 model
        mapes_3 = [mape_fr, mape_ets_f, mape_fp]
        inv_3   = [1.0 / max(m, 0.1) for m in mapes_3]
        total_3 = sum(inv_3)
        w3      = [max(0.05, v / total_3) for v in inv_3]
        norm_3  = sum(w3)
        w3      = [v / norm_3 for v in w3]
        w_e_f, w_t_f, w_p_f = w3
        pred_fe = w_e_f * pred_fr + w_t_f * pred_ets_f_arr + w_p_f * pred_fp
    else:
        # Ensemble ElasticNet + ETS
        w_e_f, w_t_f = compute_dynamic_weights(mape_fr, mape_ets_f)
        w_p_f = 0.0
        pred_fe = w_e_f * pred_fr + w_t_f * pred_ets_f_arr

    mae_fe  = mean_absolute_error(yf_te, pred_fe)
    mape_fe = np.mean(np.abs((yf_te - pred_fe) / (yf_te + 1e-9))) * 100

    d_tr = f"{fold_tr['week_start'].min().strftime('%m/%d')}->{fold_tr['week_start'].max().strftime('%m/%d')}"
    d_te = f"{fold_te['week_start'].min().strftime('%m/%d')}->{fold_te['week_start'].max().strftime('%m/%d')}"
    print(f"  Fold {fold_i+1}: train={d_tr}  test={d_te}")
    print(f"    ElasticNet: MAE={mae_fr:>8,.0f}  MAPE={mape_fr:.1f}%")
    print(f"    ETS       : MAE={mae_ets_f:>8,.0f}  MAPE={mape_ets_f:.1f}%")
    print(f"    Prophet   : MAE={mae_fp:>8,.0f}  MAPE={mape_fp:.1f}%")
    print(f"    Ens (w={w_e_f:.2f}/{w_t_f:.2f}/{w_p_f:.2f}): MAE={mae_fe:>8,.0f}  MAPE={mape_fe:.1f}%\n")

    wf_records.append(dict(
        fold=fold_i+1, n_train=len(fold_tr), n_test=len(fold_te),
        d_te_start=fold_te["week_start"].min(),
        d_te_end=fold_te["week_start"].max(),
        mae_enet=mae_fr,     mape_enet=mape_fr,
        mae_ets=mae_ets_f,   mape_ets=mape_ets_f,
        mae_prophet=mae_fp,  mape_prophet=mape_fp,
        mae_ens=mae_fe,      mape_ens=mape_fe,
        w_enet=w_e_f, w_ets=w_t_f, w_prophet=w_p_f,
        pred_enet=pred_fr, pred_ets=pred_ets_f_arr, pred_prophet=pred_fp,
        pred_ens=pred_fe,
        y_te=yf_te, test_weeks=fold_te["week_start"].values,
    ))

if wf_records:
    vdf = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in wf_records])
    print("  Tom tat walk-forward:")
    for key, nm in [("enet", "ElasticNet"), ("ets", "ETS"), ("prophet", "Prophet"), ("ens", "Ensemble")]:
        col = f"mape_{key}"
        if col in vdf and vdf[col].notna().any():
            print(f"    {nm:12s}: WF-MAPE={vdf[col].mean():.2f}%  std={vdf[col].std():.1f}%")


print("\nEnsemble (trong so dong)...")

if wf_records:
    recent_folds = wf_records[-2:]
    avg_mape_e   = np.mean([r["mape_enet"]    for r in recent_folds])
    avg_mape_t   = np.mean([r["mape_ets"]     for r in recent_folds])
    avg_mape_p   = np.mean([r["mape_prophet"] for r in recent_folds])

    if USE_PROPHET:
        mapes_all = [avg_mape_e, avg_mape_t, avg_mape_p]
        inv_all   = [1.0 / max(m, 0.1) for m in mapes_all]
        tot       = sum(inv_all)
        w_all     = [max(0.05, v / tot) for v in inv_all]
        norm_all  = sum(w_all)
        W_ENET, W_ETS, W_PROPHET = [v / norm_all for v in w_all]
        print(f"  Trong so dong (tu 2 fold cuoi): ElasticNet={W_ENET:.2f}  ETS={W_ETS:.2f}  Prophet={W_PROPHET:.2f}")
        print(f"    (MAPE rolling: ElasticNet={avg_mape_e:.1f}%  ETS={avg_mape_t:.1f}%  Prophet={avg_mape_p:.1f}%)")
        pred_ens = W_ENET * pred_enet + W_ETS * pred_ets + W_PROPHET * pred_prophet
    else:
        W_ENET, W_ETS = compute_dynamic_weights(avg_mape_e, avg_mape_t)
        W_PROPHET = 0.0
        print(f"  Trong so dong: ElasticNet={W_ENET:.2f}  ETS={W_ETS:.2f}")
        pred_ens = W_ENET * pred_enet + W_ETS * pred_ets
else:
    W_ENET, W_ETS, W_PROPHET = 0.5, 0.5, 0.0
    pred_ens = 0.5 * pred_enet + 0.5 * pred_ets

pred_ens_lo  = np.clip(pred_ens - margin_base, 0, None)
pred_ens_hi  = pred_ens + margin_base
coverage_ens = np.mean((y_te >= pred_ens_lo) & (y_te <= pred_ens_hi)) * 100
res_ens      = calc_metrics("Ensemble", y_te, pred_ens, naive_mae)
print(f"    CI 80% coverage: {coverage_ens:.0f}%")

if USE_PROPHET:
    ens_label = f"Ensemble (E{W_ENET:.2f}+T{W_ETS:.2f}+P{W_PROPHET:.2f})"
else:
    ens_label = f"Ensemble (E{W_ENET:.2f}+T{W_ETS:.2f})"


print(f"\nDu bao {FORECAST_WEEKS} tuan toi...")

last_week    = wm["week_start"].max()
future_weeks = [last_week + pd.Timedelta(weeks=i + 1) for i in range(FORECAST_WEEKS)]

rev_recent     = wm["rev_per_day"].values[-8:]
regime_mean    = rev_recent.mean()
regime_std     = rev_recent.std()
forecast_floor = max(regime_mean - 1.5 * regime_std, wm["rev_per_day"].min() * 0.7)
forecast_cap   = regime_mean + 2.5 * regime_std
print(f"  Floor={forecast_floor/1e3:.0f}K  Cap={forecast_cap/1e3:.0f}K  (mean={regime_mean/1e3:.0f}K +/- {regime_std/1e3:.0f}K)")

future_rows = []
wm_ext      = wm.copy()
for fw in future_weeks:
    rev_history = wm_ext["rev_per_day"].values
    row = {
        "week_start":             fw,
        "lag_1w":                 rev_history[-1],
        "lag_2w":                 rev_history[-2] if len(rev_history) >= 2 else rev_history[-1],
        "roll_mean_4w":           np.mean(rev_history[-4:]) if len(rev_history) >= 4 else rev_history[-1],
        "is_summer":              int(fw.month in [4, 5, 6]),
        "is_tet_season":          int(fw.month in [1, 2]),
        "is_peak_q1":             int(fw.month in [3, 4]),
        "tet_weight":             0.0,
        "national_hol_weight":    0.0,
        "days_since_break_norm":  min(1.0, (
            wm_ext["days_since_break_w"].values[-1] + (len(future_rows) + 1) * 7
        ) / max(max_dsb, 1.0)),
    }
    if "post_break_w" in FEATURES_CP:
        row["post_break_w"] = 0
    for f in FEATURES_WX:
        if f == "temp_x_peak":
            row[f] = wm_ext["temp_mean_w"].median() * row.get("is_peak_q1", 0) if "temp_mean_w" in wm_ext else 0.0
        else:
            row[f] = wm_ext[f].median() if f in wm_ext.columns else 0.0

    future_rows.append(row)
    tmp_sc       = scaler_X.transform([[row[f] for f in FEATURES]])
    tmp_pred_raw = float(enet_predict(enet_cv, tmp_sc, log_resid_std))
    tmp_pred     = float(np.clip(tmp_pred_raw - bias_enet, forecast_floor, forecast_cap))
    wm_ext = pd.concat([wm_ext, pd.DataFrame([{
        **row, "rev_per_day": tmp_pred, "n_days": 7,
        "days_since_break_w": wm_ext["days_since_break_w"].values[-1] + (len(future_rows)) * 7
    }])], ignore_index=True)

future_df           = pd.DataFrame(future_rows)
X_future_sc         = scaler_X.transform(future_df[FEATURES].values)
pred_future_raw     = enet_predict(enet_cv, X_future_sc, log_resid_std)
pred_future_enet, _ = dynamic_bias_correction(y_tr, pred_enet_tr, pred_future_raw)
pred_future_enet    = np.clip(pred_future_enet, forecast_floor, forecast_cap)

# ETS forecast: truyen pd.Series
wm_series = pd.Series(
    wm["rev_per_day"].values,
    index=pd.DatetimeIndex(wm["week_start"].values)
)
pred_future_ets_arr, _, _ = fit_ets(wm_series, FORECAST_WEEKS)
pred_future_ets = np.clip(pred_future_ets_arr, forecast_floor, forecast_cap)

pred_future_prophet = pred_future_enet.copy()
if USE_PROPHET:
    try:
        future_p2 = m_prophet.make_future_dataframe(periods=FORECAST_WEEKS, freq="W")
        if HAS_WEATHER and "temp_mean_w" in FEATURES_WX:
            future_p2["temp_mean_w"] = (
                list(wm["temp_mean_w"].values[:sp_w]) +
                list(te_w["temp_mean_w"].values) +
                [wm["temp_mean_w"].median()] * FORECAST_WEEKS
            )[:len(future_p2)]
        fc2 = m_prophet.predict(future_p2)
        pred_future_prophet = np.clip(fc2["yhat"].values[-FORECAST_WEEKS:], forecast_floor, forecast_cap)
    except Exception:
        pass

if USE_PROPHET:
    pred_future_ens = W_ENET * pred_future_enet + W_ETS * pred_future_ets + W_PROPHET * pred_future_prophet
else:
    pred_future_ens = W_ENET * pred_future_enet + W_ETS * pred_future_ets

ci_half_raw    = np.array([bootstrap_ci(resid_tr, horizon=i+1, ci=0.80) for i in range(FORECAST_WEEKS)])
ci_half_future = clamp_ci_growth(ci_half_raw, max_growth_per_week=0.20)

pred_future_ens_lo = np.clip(pred_future_ens - ci_half_future, 0, None)
pred_future_ens_hi = pred_future_ens + ci_half_future

for i, fw in enumerate(future_weeks):
    print(f"  {fw.date()} : Ens={pred_future_ens[i]/1e3:.0f}K  "
          f"CI=[{pred_future_ens_lo[i]/1e3:.0f}K, {pred_future_ens_hi[i]/1e3:.0f}K]")


print("\nDu bao cap san pham...")

PROD_FEATURES = [f for f in [
    "lag_1w", "lag_2w", "roll_mean_4w",
    "is_summer", "is_tet_season", "is_peak_q1",
    "tet_weight", "national_hol_weight", "days_since_break_norm",
    "post_break_w", "temp_mean_w",
] if f in FEATURES]

total_revenue = prod_rev.sum()
prod_results  = {}

for prod in TOP3:
    pw = prod_weekly[prod].copy()
    pw["rev_per_day"], n_clip = clip_iqr(pw["rev_per_day"])
    pw = add_lag_features(pw)
    pw = pw.dropna(subset=PROD_FEATURES + ["rev_per_day"]).reset_index(drop=True)
    if n_clip:
        print(f"  [{prod[:22]}] Loai bo {n_clip} ngoai le")
    if len(pw) < 8:
        continue

    prod_share = prod_rev.get(prod, 0) / total_revenue
    sp_p  = int(len(pw) * 0.80)
    pw_tr = pw.iloc[:sp_p].copy()
    pw_te = pw.iloc[sp_p:].copy()
    yp_te = pw_te["rev_per_day"].values

    if prod_share < SMALL_SKU_THRESH:
        print(f"  [{prod[:22]}] SKU nho ({prod_share:.1%}): dung proportion-based")
        share_train = pw_tr["rev_per_day"].values[-8:].mean() / \
                      max(wm.iloc[sp_p - min(8, sp_p):sp_p]["rev_per_day"].mean(), 1)
        pred_p    = y_te * share_train
        resid_p   = pw_tr["rev_per_day"].values - (pw_tr["rev_per_day"].values * share_train)
        margin_p  = bootstrap_ci(resid_p, horizon=1, ci=0.80)
        pred_p_lo = np.clip(pred_p - margin_p, 0, None)
        pred_p_hi = pred_p + margin_p
        method    = "proportion"
    else:
        Xp_tr = pw_tr[PROD_FEATURES].values
        yp_tr = pw_tr["rev_per_day"].values
        Xp_te = pw_te[PROD_FEATURES].values
        sw_p  = make_sample_weights(len(yp_tr))

        p_sc     = StandardScaler()
        Xp_tr_sc = p_sc.fit_transform(Xp_tr)
        Xp_te_sc = p_sc.transform(Xp_te)

        huber = HuberRegressor(epsilon=1.35, max_iter=300)
        huber.fit(Xp_tr_sc, yp_tr, sample_weight=sw_p)
        pred_p_raw = np.clip(huber.predict(Xp_te_sc), 0, None)
        pred_p_tr  = np.clip(huber.predict(Xp_tr_sc), 0, None)

        pred_p, _ = dynamic_bias_correction(yp_tr, pred_p_tr, pred_p_raw)
        pred_p    = np.clip(pred_p, 0, None)
        pred_p_tr_adj, _ = dynamic_bias_correction(yp_tr, pred_p_tr, pred_p_tr)
        resid_p   = yp_tr - pred_p_tr_adj

        # Top-down fallback neu R2 am: dung ty trong lich su
        r2_huber = r2_score(yp_te, pred_p)
        if r2_huber < 0:
            share_hist = pw_tr["rev_per_day"].values.mean() / \
                         max(wm.iloc[:sp_p]["rev_per_day"].mean(), 1)
            pred_p_td = y_te * share_hist
            r2_td     = r2_score(yp_te, pred_p_td)
            if r2_td > r2_huber:
                print(f"    [{prod[:20]}] Top-down fallback (R2 Huber={r2_huber:.3f} -> TD={r2_td:.3f})")
                pred_p    = pred_p_td
                resid_p   = yp_tr - yp_tr.mean()
                method    = "top-down"
            else:
                method = "huber"
        else:
            method = "huber"

        margin_p  = bootstrap_ci(resid_p, horizon=1, ci=0.80)
        pred_p_lo = np.clip(pred_p - margin_p, 0, None)
        pred_p_hi = pred_p + margin_p

    mae_p  = mean_absolute_error(yp_te, pred_p)
    mape_p = np.mean(np.abs((yp_te - pred_p) / (yp_te.clip(min=1) + 1e-9))) * 100
    wm_p   = wmape(yp_te, pred_p)
    r2_p   = r2_score(yp_te, pred_p)
    cov_p  = np.mean((yp_te >= pred_p_lo) & (yp_te <= pred_p_hi)) * 100

    prod_results[prod] = dict(
        pw_tr=pw_tr, pw_te=pw_te,
        pred=pred_p, lo=pred_p_lo, hi=pred_p_hi,
        mae=mae_p, mape=mape_p, wmape=wm_p, r2=r2_p, coverage=cov_p, margin=margin_p,
        method=method
    )
    print(f"  [{prod[:22]}]  MAE={mae_p:>7,.0f}  MAPE={mape_p:.1f}%  WMAPE={wm_p:.1f}%  R2={r2_p:.4f}  CI={cov_p:.0f}%")


print("\nPhan tich kich ban...")

hourly = (
    orders.groupby("hour")
    .agg(revenue=("Thanh_tien", "sum"), n_orders=("Order_ID", "nunique"),
         n_days_act=("date", "nunique"))
    .reset_index()
)
hourly["avg_per_day"] = hourly["revenue"] / n_days_total

afternoon_rev  = hourly[hourly["hour"].between(12, 17)]["avg_per_day"].sum()
evening_actual = hourly[hourly["hour"].between(18, 22)]["avg_per_day"].sum()
leisure_ref    = hourly[hourly["hour"].between(10, 12)]["avg_per_day"].mean()

scenarios = {
    "Lac quan": max(0, leisure_ref * 3 - evening_actual),
    "Co so":    max(0, leisure_ref * 0.5 * 3 - evening_actual),
    "Bi quan":  max(0, leisure_ref * 0.25 * 3 - evening_actual),
}
dow_order  = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_rev    = orders.groupby("dow_name")["Thanh_tien"].sum().reindex(dow_order)
heatmap_df = orders.groupby(["hour", "dow"])["Thanh_tien"].sum().unstack(fill_value=0)


print("\nVe bieu do...")

train_weeks     = pd.to_datetime(tr_w["week_start"].values)
test_weeks      = pd.to_datetime(te_w["week_start"].values)
future_weeks_dt = pd.to_datetime(future_weeks)


n_panels = 5 + (1 if HAS_RUPTURES and cp_indices else 0) + (1 if wf_records else 0)
fig1 = plt.figure(figsize=(22, 5 * n_panels + 2))
fig1.patch.set_facecolor(C["bg"])
gs1  = GridSpec(n_panels, 3, figure=fig1, hspace=0.60, wspace=0.36)
fig1.suptitle(
    f"4R Coffee - Du bao Doanh thu Tuan\n{ens_label} | WF={len(wf_records)} fold",
    fontsize=13, fontweight="bold", y=1.01
)
cur = 0

ax = fig1.add_subplot(gs1[cur, :])
ax.set_facecolor(C["panel"])
all_weeks_dt = pd.to_datetime(wm["week_start"].values)
for r_id in sorted(set(regime_col)):
    seg_mask = np.array([
        int(daily[daily["date"] <= d]["regime"].iloc[-1])
        if len(daily[daily["date"] <= d]) > 0 else 0
        for d in wm["week_start"]
    ]) == r_id
    if seg_mask.sum() > 0:
        s_dates = all_weeks_dt[seg_mask]
        ax.axvspan(s_dates.min(), s_dates.max(), alpha=0.06, color=REGIME_COLORS[r_id % len(REGIME_COLORS)])

ax.fill_between(train_weeks, y_tr / 1e3, alpha=0.08, color=C["blue"])
ax.plot(train_weeks, y_tr / 1e3, "o-", color=C["blue"], lw=1.5, ms=5, alpha=0.5, label="Thuc te (train)")
ax.fill_between(test_weeks, pred_enet_lo / 1e3, pred_enet_hi / 1e3, alpha=0.18, color=C["orange"])
ax.plot(test_weeks, y_te / 1e3, "o-", color=C["blue"], lw=2.5, ms=9, label="Thuc te (test)", zorder=6)
ax.plot(test_weeks, pred_naive / 1e3, "x:", color=C["gray"], lw=1.5, ms=8, alpha=0.8,
        label=f"{naive_label} MAPE={naive_mape:.1f}%")
ax.plot(test_weeks, pred_enet / 1e3, "s-", color=C["orange"], lw=2.2, ms=8,
        label=f"ElasticNet MAPE={res_enet['mape']:.1f}%", zorder=5)
ax.plot(test_weeks, pred_ets / 1e3, "v--", color=C["purple"], lw=1.5, ms=6, alpha=0.8,
        label=f"ETS MAPE={res_ets['mape']:.1f}%", zorder=4)
if USE_PROPHET and pred_prophet is not None:
    ax.plot(test_weeks, pred_prophet / 1e3, "^--", color=C["green"], lw=1.8, ms=7, alpha=0.9,
            label=f"Prophet MAPE={res_prophet['mape']:.1f}%", zorder=4)
ax.plot(test_weeks, pred_ens / 1e3, "*-", color=C["gold"], lw=2.2, ms=11,
        label=f"{ens_label} MAPE={res_ens['mape']:.1f}%", zorder=5)
ax.fill_between(future_weeks_dt, pred_future_ens_lo / 1e3, pred_future_ens_hi / 1e3,
                alpha=0.22, color=C["teal"], label="CI du bao (co gioi han)")
ax.plot(future_weeks_dt, pred_future_ens / 1e3, "D--", color=C["teal"], lw=2.0, ms=8,
        label=f"Du bao +{FORECAST_WEEKS}w", zorder=6)
for i, d_cp in enumerate(cp_dates):
    ax.axvline(d_cp, color=C["cp"], lw=2.0, linestyle="--", alpha=0.85,
               label="Diem gay" if i == 0 else "")
ax.axvline(test_weeks[0],      color="#444",    lw=1.8, linestyle=":", alpha=0.8)
ax.axvline(future_weeks_dt[0], color=C["teal"], lw=1.5, linestyle=":", alpha=0.7)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2, byweekday=0))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)
ax.set_title("Doanh thu tuan trung binh/ngay - Ensemble (ElasticNet + ETS + Prophet)", fontsize=10, pad=8, fontweight="bold")
ax.set_ylabel("Rev/ngay (K VND)", fontsize=9)
ax.legend(fontsize=7.5, ncol=3, loc="upper left", framealpha=0.9)
ax.grid(True, alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
cur += 1

ax = fig1.add_subplot(gs1[cur, 0])
ax.set_facecolor(C["panel"])
resid_enet = y_te - pred_enet
ax.bar(range(len(test_weeks)), resid_enet / 1e3,
       color=[C["orange"] if r < 0 else C["blue"] for r in resid_enet],
       edgecolor="white", alpha=0.88, width=0.6)
ax.axhline(0, color="#555", lw=1.4)
for i, r in enumerate(resid_enet):
    ax.text(i, r / 1e3 + (2 if r >= 0 else -6), f"{r/1e3:+.0f}K",
            ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(range(len(test_weeks)))
ax.set_xticklabels([str(d)[:10] for d in test_weeks], rotation=35, ha="right", fontsize=7)
ax.set_title("Phan du ElasticNet (sau bias correction)", fontsize=9, pad=6, fontweight="bold")
ax.set_ylabel("Sai so (K VND/ngay)", fontsize=8)
ax.text(0.97, 0.97, f"Bias goc = {bias_enet:+.0f} VND",
        transform=ax.transAxes, fontsize=8.5, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDE7", edgecolor="#DDD", alpha=0.95))
ax.grid(True, alpha=0.25, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig1.add_subplot(gs1[cur, 1])
ax.set_facecolor(C["panel"])
all_res_tbl = [
    dict(name=naive_label[:12], mae=naive_mae, mape=naive_mape, wmape=naive_wm, r2=naive_r2, skill=0.0),
    dict(name="ElasticNet", **{k: res_enet[k]    for k in ["mae", "mape", "wmape", "r2", "skill"]}),
    dict(name="ETS",        **{k: res_ets[k]     for k in ["mae", "mape", "wmape", "r2", "skill"]}),
    dict(name="Prophet", mae=res_prophet.get("mae", 0), mape=res_prophet.get("mape", float("nan")),
         wmape=res_prophet.get("wmape", float("nan")), r2=res_prophet.get("r2", 0), skill=res_prophet.get("skill", 0)),
    dict(name="Ensemble", **{k: res_ens[k]       for k in ["mae", "mape", "wmape", "r2", "skill"]}),
]
model_labels = [r["name"] for r in all_res_tbl]
mapes_c      = [r["mape"] for r in all_res_tbl]
bar_colors   = [C["gray"], C["orange"], C["purple"], C["green"], C["gold"]]
x2    = np.arange(len(model_labels))
bars2 = ax.bar(x2, [m if not np.isnan(m) else 0 for m in mapes_c],
               color=bar_colors, alpha=0.87, edgecolor="white", width=0.55)
valid_mapes = [m for m in mapes_c if not np.isnan(m)]
best_idx    = int(np.argmin(valid_mapes)) if valid_mapes else 0
bars2[best_idx].set_edgecolor("#222"); bars2[best_idx].set_linewidth(2.5)
for bar, v in zip(bars2, mapes_c):
    if not np.isnan(v):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x2); ax.set_xticklabels(model_labels, fontsize=7.5, rotation=15, ha="right")
ax.set_title("So sanh MAPE", fontsize=9, pad=6, fontweight="bold")
ax.set_ylabel("MAPE (%)", fontsize=8)
ax.grid(True, alpha=0.22, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig1.add_subplot(gs1[cur, 2])
ax.axis("off")
row_data = [
    [r["name"][:14],
     f"{r['mae']/1e3:.0f}K",
     f"{r['mape']:.1f}%" if not np.isnan(r["mape"]) else "-",
     f"{r.get('wmape', float('nan')):.1f}%" if not np.isnan(r.get("wmape", float("nan"))) else "-",
     f"{r['r2']:.3f}",
     f"{r['skill']:.0f}%"]
    for r in all_res_tbl
]
tbl = ax.table(cellText=row_data, colLabels=["Mo hinh", "MAE", "MAPE", "WMAPE", "R2", "Skill"],
               loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1.1, 1.9)
for j in range(6):
    tbl[0, j].set_facecolor(C["blue"]); tbl[0, j].set_text_props(color="white", fontweight="bold")
best_row_idx = int(np.nanargmin([r["mape"] for r in all_res_tbl])) + 1
for j in range(6):
    tbl[best_row_idx, j].set_facecolor("#FFF9C4")
ax.set_title(f"Tom tat\n{len(FEATURES)} features | {ens_label}", fontsize=8.5, pad=6, fontweight="bold")
cur += 1

ax = fig1.add_subplot(gs1[cur, :])
ax.set_facecolor(C["panel"])
all_dates   = pd.to_datetime(wm["week_start"].values)
all_rpd     = wm["rev_per_day"].values
bar_col_all = [
    C["orange"] if i >= sp_w else "gold" if wm["tet_weight"].values[i] > 0 else C["blue"]
    for i in range(len(all_dates))
]
ax.bar(range(len(all_dates)), all_rpd / 1e3, color=bar_col_all, edgecolor="white", width=0.78, alpha=0.88)
ax.axvline(sp_w - 0.5, color="#444", lw=1.8, linestyle=":", alpha=0.8)
ma4 = pd.Series(all_rpd).rolling(4, min_periods=1).mean().values
ax.plot(range(len(all_dates)), ma4 / 1e3, color=C["red"], lw=1.8, linestyle="--", alpha=0.7, label="MA4w")
for d_cp in cp_dates:
    cp_w_idx = np.searchsorted(
        wm["week_start"].values.astype("datetime64[D]"), np.datetime64(d_cp.date())
    )
    if cp_w_idx < len(all_dates):
        ax.axvline(cp_w_idx, color=C["cp"], lw=2.0, linestyle="--", alpha=0.85)
for i, (_, row) in enumerate(wm.iterrows()):
    if row["is_peak_q1"] == 1:
        ax.axvspan(i - 0.5, i + 0.5, alpha=0.12, color=C["peak"], zorder=0)
ax.set_xticks(range(len(all_dates)))
ax.set_xticklabels([str(d.date())[5:] for d in all_dates], rotation=45, ha="right", fontsize=7)
ax.legend(handles=[
    Patch(color=C["blue"],   label=f"Train ({sp_w}w)"),
    Patch(color=C["orange"], label=f"Test ({n_w - sp_w}w)"),
    Patch(color="gold",      label="Le/Tet"),
    Patch(color=C["peak"],   alpha=0.4, label="Cao diem (T3-4)"),
    Patch(color=C["cp"],     label=f"Diem gay (n={len(cp_dates)})"),
] + ax.get_legend_handles_labels()[0], fontsize=7.5, loc="upper left")
ax.set_title(f"Toan bo chuoi + Mua cao diem + Diem gay (n={len(cp_dates)})", fontsize=9, pad=6, fontweight="bold")
ax.set_ylabel("Rev/ngay (K VND)", fontsize=8)
ax.grid(True, alpha=0.22, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)
cur += 1

if HAS_RUPTURES and cp_indices:
    ax = fig1.add_subplot(gs1[cur, :])
    ax.set_facecolor(C["panel"])
    for r_id in sorted(daily["regime"].unique()):
        seg = daily[daily["regime"] == r_id]
        rc  = REGIME_COLORS[r_id % len(REGIME_COLORS)]
        ax.fill_between(seg["date"], seg["revenue"] / 1e3, alpha=0.25, color=rc)
        ax.plot(seg["date"], seg["revenue"] / 1e3, "o", color=rc, ms=3, alpha=0.7)
        mid = seg["date"].iloc[len(seg) // 2]
        ax.text(mid, seg["revenue"].max() / 1e3 * 1.04,
                f"R{r_id} {seg['revenue'].mean()/1e3:.0f}K",
                fontsize=7.5, color=rc, ha="center", fontweight="bold")
    for d_cp in cp_dates:
        ax.axvline(d_cp, color=C["cp"], lw=2.2, linestyle="--", alpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)
    ax.set_title(f"Phan doan Regime (pen={cp_pen_used}) - {len(cp_dates)} diem gay", fontsize=10, pad=6, fontweight="bold")
    ax.set_ylabel("Doanh thu ngay (K VND)", fontsize=9)
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    cur += 1

if wf_records:
    ax = fig1.add_subplot(gs1[cur, :])
    ax.set_facecolor(C["panel"])
    fold_x = [r["fold"] for r in wf_records]
    x_arr  = np.array(fold_x)
    width  = 0.20
    bars_e = ax.bar(x_arr - 1.5*width, [r["mape_enet"]    for r in wf_records], width, color=C["orange"], alpha=0.85, edgecolor="white", label="ElasticNet")
    bars_t = ax.bar(x_arr - 0.5*width, [r["mape_ets"]     for r in wf_records], width, color=C["purple"], alpha=0.85, edgecolor="white", label="ETS")
    ax.bar(x_arr + 0.5*width,          [r["mape_prophet"] for r in wf_records], width, color=C["green"],  alpha=0.85, edgecolor="white", label="Prophet")
    bars_n = ax.bar(x_arr + 1.5*width, [r["mape_ens"]     for r in wf_records], width, color=C["gold"],   alpha=0.85, edgecolor="white", label="Ensemble")
    for bar, v in zip(bars_e, [r["mape_enet"] for r in wf_records]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    for bar, v in zip(bars_n, [r["mape_ens"] for r in wf_records]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f"{v:.1f}%", ha="center", fontsize=7.5, color=C["orange"], fontweight="bold")
    for r in wf_records:
        ax.text(r["fold"], max(r["mape_enet"], r["mape_ets"]) + 2,
                f"w={r['w_enet']:.2f}/{r['w_ets']:.2f}/{r['w_prophet']:.2f}",
                ha="center", fontsize=6.5, color="#555")
    date_labels = [
        f"Fold {r['fold']}\n{r['d_te_start'].strftime('%m/%d')}-{r['d_te_end'].strftime('%m/%d')}"
        for r in wf_records
    ]
    ax.set_xticks(x_arr); ax.set_xticklabels(date_labels, fontsize=8.5)
    ax.set_xlabel("Fold kiem dinh", fontsize=9); ax.set_ylabel("MAPE (%)", fontsize=9)
    vdf2 = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in wf_records])
    ax.set_title(
        f"Walk-forward CV ({len(wf_records)} fold) | test={WF_TEST_SIZE}w/fold\n"
        f"WF-MAPE: ElasticNet={vdf2['mape_enet'].mean():.1f}%  ETS={vdf2['mape_ets'].mean():.1f}%  Ensemble={vdf2['mape_ens'].mean():.1f}%",
        fontsize=9, pad=6, fontweight="bold"
    )
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.22, axis="y", linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    cur += 1

ax = fig1.add_subplot(gs1[cur, :])
ax.set_facecolor(C["panel"])
rec_weeks = pd.to_datetime(wm["week_start"].values[-8:])
rec_rpd   = wm["rev_per_day"].values[-8:]
ax.plot(rec_weeks, rec_rpd / 1e3, "o-", color=C["blue"], lw=2.0, ms=7, label="Thuc te (8 tuan)", zorder=5)
ax.fill_between(future_weeks_dt, pred_future_ens_lo / 1e3, pred_future_ens_hi / 1e3,
                alpha=0.22, color=C["teal"], label="CI 80% (co gioi han tang)")
ax.plot(future_weeks_dt, pred_future_ens / 1e3,     "D-",  color=C["teal"],   lw=2.3, ms=10, label="Ensemble",     zorder=6)
ax.plot(future_weeks_dt, pred_future_enet / 1e3,    "s--", color=C["orange"], lw=1.6, ms=7,  alpha=0.8, label="ElasticNet")
ax.plot(future_weeks_dt, pred_future_ets / 1e3,     "v--", color=C["purple"], lw=1.6, ms=7,  alpha=0.7, label="ETS")
ax.plot(future_weeks_dt, pred_future_prophet / 1e3, "^--", color=C["green"],  lw=1.6, ms=7,  alpha=0.8, label="Prophet")
for fw, pred in zip(future_weeks_dt, pred_future_ens):
    ax.annotate(f"{pred/1e3:.0f}K", xy=(fw, pred / 1e3), xytext=(0, 12),
                textcoords="offset points", ha="center", fontsize=9, fontweight="bold", color=C["teal"])
ax.axhline(forecast_cap   / 1e3, color=C["red"],  lw=1.0, linestyle=":", alpha=0.6, label=f"Cap ({forecast_cap/1e3:.0f}K)")
ax.axhline(forecast_floor / 1e3, color=C["gray"], lw=1.0, linestyle=":", alpha=0.6, label=f"Floor ({forecast_floor/1e3:.0f}K)")
ax.axvline(rec_weeks[-1], color="#444", lw=1.5, linestyle=":", alpha=0.7)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1, byweekday=0))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)
ax.set_title(f"Du bao {FORECAST_WEEKS} tuan toi - {ens_label} (CI 80%, tang toi da 20%/tuan)", fontsize=10, pad=8, fontweight="bold")
ax.set_ylabel("Rev/ngay (K VND)", fontsize=9)
ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.9)
ax.grid(True, alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)

plt.savefig("weekly_forecast.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
print("  Luu: weekly_forecast.png")
plt.close()


n_p  = len(prod_results)
fig2 = plt.figure(figsize=(22, 6.0 * n_p + 2))
fig2.patch.set_facecolor(C["bg"])
gs2  = GridSpec(n_p, 3, figure=fig2, hspace=0.58, wspace=0.33)
fig2.suptitle("4R Coffee - Du bao Doanh thu theo San pham", fontsize=13, fontweight="bold", y=1.01)
p_colors = [C["orange"], C["purple"], C["green"]]

for row_idx, (prod, res) in enumerate(prod_results.items()):
    pc   = p_colors[row_idx % len(p_colors)]
    tr_d = pd.to_datetime(res["pw_tr"]["week_start"])
    te_d = pd.to_datetime(res["pw_te"]["week_start"])
    y_te_p = res["pw_te"]["rev_per_day"].values

    ax = fig2.add_subplot(gs2[row_idx, 0])
    ax.set_facecolor(C["panel"])
    ax.plot(tr_d, res["pw_tr"]["rev_per_day"] / 1e3, "o-", color=pc, lw=1.4, ms=4, alpha=0.5, label="Train")
    ax.fill_between(te_d, res["lo"] / 1e3, res["hi"] / 1e3, alpha=0.22, color=pc,
                    label=f"CI 80% [{res['coverage']:.0f}%]")
    ax.plot(te_d, y_te_p / 1e3, "o-", color=C["blue"], lw=2.3, ms=7, label="Thuc te", zorder=4)
    ax.plot(te_d, res["pred"] / 1e3, "s--", color=pc, lw=1.9, ms=7,
            label=f"Du bao MAPE={res['mape']:.1f}% [{res.get('method','huber')}]", zorder=3)
    for d_cp in cp_dates:
        ax.axvline(d_cp, color=C["cp"], lw=1.5, linestyle="--", alpha=0.7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2, byweekday=0))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
    ax.set_title(prod[:32], fontsize=10, pad=6, fontweight="bold", color=pc)
    ax.set_ylabel("Rev/ngay (K VND)", fontsize=8)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig2.add_subplot(gs2[row_idx, 1])
    ax.set_facecolor(C["panel"])
    resid_p = y_te_p - res["pred"]
    ax.bar(range(len(te_d)), resid_p / 1e3,
           color=[C["orange"] if r < 0 else pc for r in resid_p],
           edgecolor="white", width=0.65, alpha=0.88)
    ax.axhline(0, color="#555", lw=1.3)
    for i, r in enumerate(resid_p):
        ax.text(i, r / 1e3 + (1 if r >= 0 else -4), f"{r/1e3:+.0f}K",
                ha="center", fontsize=8, fontweight="bold")
    ax.set_title(f"Phan du - {prod[:20]}", fontsize=9, pad=6, fontweight="bold")
    ax.set_ylabel("Sai so (K VND/ngay)", fontsize=8)
    ax.text(0.97, 0.97,
            f"MAE={res['mae']/1e3:.0f}K\nMAPE={res['mape']:.1f}%\nWMAPE={res['wmape']:.1f}%\nR2={res['r2']:.3f}",
            transform=ax.transAxes, fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDE7", edgecolor="#DDD", alpha=0.95))
    ax.grid(True, alpha=0.22, axis="y", linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig2.add_subplot(gs2[row_idx, 2])
    ax.set_facecolor(C["panel"])
    pw_share = pd.concat(
        [res["pw_tr"][["week_start", "revenue"]], res["pw_te"][["week_start", "revenue"]]], ignore_index=True
    ).merge(weekly[["week_start", "revenue"]].rename(columns={"revenue": "total"}), on="week_start", how="left")
    pw_share["share"] = pw_share["revenue"] / pw_share["total"].clip(lower=1) * 100
    all_d_p = pd.to_datetime(pw_share["week_start"])
    ax.plot(all_d_p, pw_share["share"], "o-", color=pc, lw=1.9, ms=5, alpha=0.88)
    ax.fill_between(all_d_p, pw_share["share"], alpha=0.13, color=pc)
    avg_s = pw_share["share"].mean()
    ax.axhline(avg_s, color="#666", lw=1.3, linestyle="--")
    ax.axvline(te_d.iloc[0], color=C["orange"], lw=1.3, linestyle=":", alpha=0.75)
    for d_cp in cp_dates:
        ax.axvline(d_cp, color=C["cp"], lw=1.5, linestyle="--", alpha=0.7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=3, byweekday=0))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
    ax.set_title(f"Ti trong - {prod[:20]}", fontsize=9, pad=6, fontweight="bold")
    ax.set_ylabel("Ti trong (%)")
    ax.set_ylim(0, None)
    ax.text(0.97, 0.06, f"Avg {avg_s:.1f}%", transform=ax.transAxes, fontsize=8, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E3F2FD", alpha=0.85))
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

plt.savefig("product_forecast.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
print("  Luu: product_forecast.png")
plt.close()


fig3 = plt.figure(figsize=(20, 14))
fig3.patch.set_facecolor(C["bg"])
gs3  = GridSpec(3, 3, figure=fig3, hspace=0.52, wspace=0.34)
fig3.suptitle("4R Coffee - Phan tich Kich ban & Hanh vi Khach hang", fontsize=13, fontweight="bold", y=1.01)

ax = fig3.add_subplot(gs3[0, :2])
ax.set_facecolor(C["panel"])
peak_h = [7, 8, 9]; aft_h = list(range(12, 18)); eve_h = [18, 19, 20, 21, 22]
hr_c = [
    C["orange"] if h in peak_h else C["teal"] if h in aft_h
    else C["purple"] if h in eve_h else "#AED6F1"
    for h in hourly["hour"]
]
bars3 = ax.bar(hourly["hour"], hourly["avg_per_day"] / 1e3, color=hr_c, edgecolor="white", width=0.75, alpha=0.9)
for bar, h, r in zip(bars3, hourly["hour"], hourly["avg_per_day"]):
    if r > hourly["avg_per_day"].quantile(0.55):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{r/1e3:.0f}K", ha="center", fontsize=8, fontweight="bold")
ax.set_title("Doanh thu thuc te theo Gio", fontsize=10, pad=8, fontweight="bold")
ax.set_xlabel("Gio"); ax.set_ylabel("Avg Rev/ngay (K VND)", fontsize=9)
ax.set_xticks(hourly["hour"])
ax.legend(handles=[
    Patch(color=C["orange"], label="Peak 7-9h"),
    Patch(color=C["teal"],   label="Chieu 12-17h"),
    Patch(color=C["purple"], label="Toi 18-22h")
], fontsize=8)
ax.grid(True, alpha=0.2, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig3.add_subplot(gs3[0, 2])
ax.set_facecolor(C["panel"])
sc_labels = list(scenarios.keys())
sc_gains  = list(scenarios.values())
bars3b = ax.bar(range(3), [g / 1e3 for g in sc_gains], color=[C["green"], C["gold"], C["red"]],
                edgecolor="white", width=0.6, alpha=0.9)
for bar, v in zip(bars3b, sc_gains):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"+{v/1e3:.0f}K/ngay", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(range(3)); ax.set_xticklabels(sc_labels, fontsize=9)
ax.set_title("Doanh thu tang them / ngay\n(Mo them 18-21h)", fontsize=9, pad=8, fontweight="bold")
ax.set_ylabel("Revenue gain (K VND/ngay)", fontsize=9)
ax.grid(True, alpha=0.2, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig3.add_subplot(gs3[1, :2])
ax.set_facecolor(C["panel"])
months = np.arange(1, 13)
for gain, color, label in zip(sc_gains, [C["green"], C["gold"], C["red"]], sc_labels):
    ax.plot(months, [gain * 30 * m / 1e6 for m in months], color=color, lw=2.2, marker="o", ms=5, label=label)
ax.fill_between(months, [sc_gains[-1] * 30 * m / 1e6 for m in months],
                [sc_gains[0]  * 30 * m / 1e6 for m in months], alpha=0.12, color="gold")
ax.set_title("Luy ke Doanh thu tang them (Mo 18-21h)", fontsize=10, pad=8, fontweight="bold")
ax.set_xlabel("So thang"); ax.set_ylabel("Luy ke (M VND)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2, linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig3.add_subplot(gs3[1, 2])
ax.set_facecolor(C["panel"])
slot_names = ["5-11h (Sang)", "12-17h (Chieu)", "18-21h (De xuat)"]
base_rev3  = [hourly[hourly["hour"].between(5, 11)]["avg_per_day"].sum(), afternoon_rev, evening_actual]
gain_base3 = [0, 0, sc_gains[1]]
x3 = np.arange(3)
ax.bar(x3, [v / 1e3 for v in base_rev3], color=C["blue"], alpha=0.75, edgecolor="white", label="Hien tai", width=0.6)
ax.bar(x3, [v / 1e3 for v in gain_base3], bottom=[v / 1e3 for v in base_rev3],
       color=C["green"], alpha=0.75, edgecolor="white", label="Gain co so", width=0.6)
ax.set_xticks(x3); ax.set_xticklabels(slot_names, fontsize=9)
ax.set_title("Phan bo Ca - Truoc/Sau", fontsize=9, pad=8, fontweight="bold")
ax.set_ylabel("Avg Rev/ngay (K VND)"); ax.legend(fontsize=8)
ax.grid(True, alpha=0.2, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig3.add_subplot(gs3[2, :2])
im = ax.imshow(heatmap_df.values / 1e6, aspect="auto", cmap="YlOrRd", interpolation="nearest")
ax.set_xticks(range(7))
ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize=9)
ax.set_yticks(range(len(heatmap_df.index)))
ax.set_yticklabels([f"{h}h" for h in heatmap_df.index], fontsize=8)
plt.colorbar(im, ax=ax, label="Revenue (M VND)", shrink=0.85)
ax.set_title("Heatmap Gio x Thu", fontsize=10, pad=8, fontweight="bold")
for i in range(heatmap_df.shape[0]):
    for j in range(heatmap_df.shape[1]):
        v = heatmap_df.values[i, j]
        if v > 0:
            ax.text(j, i, f"{v/1e6:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > heatmap_df.values.max() * 0.55 else "#333")

ax = fig3.add_subplot(gs3[2, 2])
ax.set_facecolor(C["panel"])
dow_c = [
    C["orange"] if d == dow_rev.idxmax() else
    C["purple"] if d == dow_rev.idxmin() else "#AED6F1"
    for d in dow_order
]
ax.bar(range(7), dow_rev.values / 1e6, color=dow_c, edgecolor="white", width=0.7, alpha=0.9)
ax.set_xticks(range(7)); ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize=8)
ax.set_title("Doanh thu theo Thu", fontsize=9, pad=6, fontweight="bold")
ax.set_ylabel("Revenue (M VND)")
ax.grid(True, alpha=0.2, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

plt.savefig("whatif_behavior.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
print("  Luu: whatif_behavior.png")
plt.close()


fig4 = plt.figure(figsize=(20, 7))
fig4.patch.set_facecolor(C["bg"])
fig4.suptitle("4R Coffee - Chan doan Hoi quy ElasticNet", fontsize=13, fontweight="bold", y=1.02)

ax4a = fig4.add_subplot(1, 3, 1)
ax4a.set_facecolor(C["panel"])
ax4a.text(0.5, 0.5,
          f"ElasticNet\nAlpha={enet_cv.alpha_:.4f}\nL1={enet_cv.l1_ratio_:.2f}\n\n"
          f"Features hoat dong:\n{len(active)}/{len(FEATURES)}",
          transform=ax4a.transAxes, fontsize=11, va="center", ha="center",
          bbox=dict(boxstyle="round,pad=0.6", facecolor="#E3F2FD", edgecolor=C["blue"], alpha=0.9))
ax4a.axis("off")
ax4a.set_title("Thong so ElasticNet", fontsize=9, pad=8, fontweight="bold")

ax4b = fig4.add_subplot(1, 3, 2)
ax4b.set_facecolor(C["panel"])
coef_sorted = active.sort_values("abs_coef", ascending=True).reset_index(drop=True)
bar_colors_4b = []
for _, r in coef_sorted.iterrows():
    if r["feature"] in FEATURES_CP:    bar_colors_4b.append(C["cp"])
    elif r["feature"] in FEATURES_WX:  bar_colors_4b.append(C["rain"])
    elif r["feature"] == "is_peak_q1": bar_colors_4b.append(C["peak"])
    else: bar_colors_4b.append(C["green"] if r["coef_std"] >= 0 else C["red"])
ax4b.barh(range(len(coef_sorted)), coef_sorted["coef_std"], color=bar_colors_4b, edgecolor="white", height=0.6, alpha=0.85)
ax4b.axvline(0, color="#444", lw=1.0)
for i, (_, r) in enumerate(coef_sorted.iterrows()):
    tag = " [diem gay]" if r["feature"] in FEATURES_CP else " [thoi tiet]" if r["feature"] in FEATURES_WX else ""
    offset = 0.003 if r["coef_std"] >= 0 else -0.003
    ax4b.text(r["coef_std"] + offset, i, f"{r['coef_std']:+.3f}{tag}",
              va="center", ha="left" if r["coef_std"] >= 0 else "right", fontsize=7.5, fontweight="bold")
ax4b.set_yticks(range(len(coef_sorted))); ax4b.set_yticklabels(coef_sorted["feature"], fontsize=8)
ax4b.set_title(f"Features hoat dong ({len(active)}/{len(FEATURES)})", fontsize=9, pad=8, fontweight="bold")
ax4b.set_xlabel("He so chuan hoa", fontsize=8)
ax4b.grid(True, alpha=0.25, axis="x", linestyle="--")
ax4b.spines[["top", "right"]].set_visible(False)

ax4c = fig4.add_subplot(1, 3, 3)
ax4c.set_facecolor(C["panel"])
ax4c.scatter(y_tr / 1e3, pred_enet_tr_adj / 1e3, color=C["blue"],   alpha=0.6, s=50, label="Train", edgecolor="white")
ax4c.scatter(y_te / 1e3, pred_enet / 1e3,         color=C["orange"], alpha=0.8, s=70, label="Test",  edgecolor="white", marker="s")
lims = [min(y_tr.min(), y_te.min()) / 1e3 * 0.9, max(y_tr.max(), y_te.max()) / 1e3 * 1.05]
ax4c.plot(lims, lims, "--", color="#888", lw=1.2, label="Du bao hoan hao")
ax4c.set_xlim(lims); ax4c.set_ylim(lims)
bias_after = (pred_enet - y_te).mean() / 1e3
ax4c.text(0.05, 0.95, f"Bias sau correction: {bias_after:+.0f}K\nOverfit: {overfit_ratio:.2f}x",
          transform=ax4c.transAxes, fontsize=8, va="top",
          bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3CD", alpha=0.9))
ax4c.set_title("Du bao vs Thuc te", fontsize=9, pad=8, fontweight="bold")
ax4c.set_xlabel("Thuc te (K VND/ngay)", fontsize=8); ax4c.set_ylabel("Du bao (K VND/ngay)", fontsize=8)
ax4c.legend(fontsize=8)
ax4c.grid(True, alpha=0.25, linestyle="--")
ax4c.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("elasticnet_diagnostics.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
print("  Luu: elasticnet_diagnostics.png")
plt.close()


fig6 = plt.figure(figsize=(22, 14))
fig6.patch.set_facecolor(C["bg"])
gs6  = GridSpec(3, 3, figure=fig6, hspace=0.55, wspace=0.36)
fig6.suptitle(
    f"4R Coffee - Thoi tiet & Diem gay\n"
    f"PELT (rolling {CP_SMOOTH_DAYS}d) | cascade pen={CP_PEN_CASCADE} -> pen={cp_pen_used} | {len(cp_dates)} diem gay",
    fontsize=13, fontweight="bold", y=1.01
)

ax = fig6.add_subplot(gs6[0, :])
ax.set_facecolor(C["panel"])
for r_id in sorted(daily["regime"].unique()):
    seg = daily[daily["regime"] == r_id]
    ax.fill_between(seg["date"], seg["revenue"] / 1e3, alpha=0.15, color=REGIME_COLORS[r_id % len(REGIME_COLORS)])
ax.plot(daily["date"], daily["revenue"] / 1e3, color=C["blue"], lw=1.2, alpha=0.7, label="Doanh thu ngay")
ax.set_ylabel("Revenue (K VND)", fontsize=9, color=C["blue"])
for d_cp in cp_dates:
    ax.axvline(d_cp, color=C["cp"], lw=2.2, linestyle="--", alpha=0.9)
if HAS_WEATHER:
    ax2 = ax.twinx()
    ax2.fill_between(daily["date"], daily["precip_sum"], alpha=0.35, color=C["rain"], label="Mua (mm)")
    ax2.set_ylabel("Luong mua (mm)", fontsize=9, color=C["rain"])
    ax2.set_ylim(0, daily["precip_sum"].max() * 4)
    heat_days = daily[daily["heat_index"] > 34]
    ax.scatter(heat_days["date"], heat_days["revenue"] / 1e3,
               marker="^", color=C["heat"], s=60, zorder=5, label="HI cao >34", alpha=0.8)
    lines2, labels2 = ax2.get_legend_handles_labels()
else:
    lines2, labels2 = [], []
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)
lines1, labels1 = ax.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, ncol=4, loc="upper left")
ax.set_title(f"Doanh thu ngay + Luong mua | {len(cp_dates)} diem gay (pen={cp_pen_used})", fontsize=10, pad=8, fontweight="bold")
ax.grid(True, alpha=0.2)
ax.spines["top"].set_visible(False)

for col_i, (wx_col, x_label) in enumerate([("precip_sum", "Luong mua (mm)"), ("temp_mean", "Nhiet do (C)")]):
    ax = fig6.add_subplot(gs6[1, col_i])
    ax.set_facecolor(C["panel"])
    if HAS_WEATHER:
        sc_c = [REGIME_COLORS[int(r) % len(REGIME_COLORS)] for r in daily["regime"]]
        ax.scatter(daily[wx_col], daily["revenue"] / 1e3, c=sc_c, alpha=0.6, s=40, edgecolor="white")
        mask_v = daily[wx_col].notna() & daily["revenue"].notna()
        if mask_v.sum() > 5:
            z  = np.polyfit(daily.loc[mask_v, wx_col], daily.loc[mask_v, "revenue"] / 1e3, 1)
            xr = np.linspace(daily[wx_col].min(), daily[wx_col].max(), 50)
            ax.plot(xr, np.poly1d(z)(xr), "--", color="#555", lw=1.5, label=f"Slope={z[0]:.1f}K/{x_label[-2:]}")
            ax.legend(fontsize=8)
        r_val = daily[wx_col].corr(daily["revenue"])
        ax.set_title(f"Revenue vs {x_label.split('(')[0]}\nr={r_val:+.4f}", fontsize=9, pad=6, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "Khong co du lieu thoi tiet", transform=ax.transAxes,
                fontsize=12, va="center", ha="center", color="#aaa")
    ax.set_xlabel(x_label, fontsize=8); ax.set_ylabel("Revenue (K VND)", fontsize=8)
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

ax = fig6.add_subplot(gs6[1, 2])
ax.set_facecolor(C["panel"])
if HAS_WEATHER:
    rain_0 = daily[daily["rain_day"] == 0]["revenue"] / 1e3
    rain_1 = daily[daily["rain_day"] == 1]["revenue"] / 1e3
    bp = ax.boxplot([rain_0.dropna(), rain_1.dropna()], tick_labels=["Khong mua", "Co mua"],
                    patch_artist=True, widths=0.4)
    bp["boxes"][0].set_facecolor(C["gold"]); bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(C["rain"]); bp["boxes"][1].set_alpha(0.7)
    delta = rain_1.mean() - rain_0.mean()
    ax.set_title(f"Revenue: Mua vs Khong mua\nDelta={delta:+.0f}K VND/ngay", fontsize=9, pad=6, fontweight="bold")
    ax.text(0.97, 0.97,
            f"Khong mua: {rain_0.mean():.0f}K (n={len(rain_0)})\nCo mua: {rain_1.mean():.0f}K (n={len(rain_1)})",
            transform=ax.transAxes, fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDE7", edgecolor="#DDD", alpha=0.95))
ax.set_ylabel("Revenue (K VND)", fontsize=8)
ax.grid(True, alpha=0.22, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig6.add_subplot(gs6[2, 0])
ax.set_facecolor(C["panel"])
if HAS_WEATHER:
    corr_cols = ["revenue", "temp_mean", "precip_sum", "humid_mean", "rain_day", "heat_index"]
    corr_cols = [c for c in corr_cols if c in daily.columns]
    corr_m    = daily[corr_cols].corr()
    im6 = ax.imshow(corr_m.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr_cols))); ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr_cols))); ax.set_yticklabels(corr_cols, fontsize=8)
    plt.colorbar(im6, ax=ax, shrink=0.85)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr_m.values[i,j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr_m.values[i, j]) > 0.5 else "#333")
    ax.set_title("Ma tran tuong quan Thoi tiet", fontsize=9, pad=6, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)

ax = fig6.add_subplot(gs6[2, 1])
ax.set_facecolor(C["panel"])
if HAS_RUPTURES and cp_indices:
    regime_ids    = sorted(daily["regime"].unique())
    rev_by_regime = [daily[daily["regime"] == r]["revenue"] / 1e3 for r in regime_ids]
    reg_labels    = [
        f"R{r_id}\n{daily[daily['regime']==r_id]['date'].min().strftime('%m/%d')}"
        f"\n-{daily[daily['regime']==r_id]['date'].max().strftime('%m/%d')}"
        for r_id in regime_ids
    ]
    bp2 = ax.boxplot([r.dropna() for r in rev_by_regime], tick_labels=reg_labels, patch_artist=True, widths=0.45)
    for i, box in enumerate(bp2["boxes"]):
        box.set_facecolor(REGIME_COLORS[i % len(REGIME_COLORS)]); box.set_alpha(0.75)
    for i, rev_seg in enumerate(rev_by_regime):
        ax.text(i + 1, rev_seg.median(), f" {rev_seg.mean():.0f}K", va="center", fontsize=7.5, fontweight="bold")
    ax.set_title(f"Phan phoi theo Regime ({len(regime_ids)} che do)", fontsize=9, pad=6, fontweight="bold")
ax.set_ylabel("Revenue (K VND)", fontsize=8)
ax.grid(True, alpha=0.22, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

ax = fig6.add_subplot(gs6[2, 2])
ax.set_facecolor(C["panel"])
daily["month_label"] = daily["date"].dt.strftime("%Y-%m")
monthly_rev = daily.groupby("month_label")["revenue"].mean() / 1e3
colors_m    = [REGIME_COLORS[0]] * len(monthly_rev)
if HAS_RUPTURES and cp_dates:
    for i, ml in enumerate(monthly_rev.index):
        m_date    = pd.to_datetime(ml + "-01")
        regime_at = daily[daily["date"].dt.to_period("M") == m_date.to_period("M")]["regime"]
        if len(regime_at) > 0:
            colors_m[i] = REGIME_COLORS[int(regime_at.mode()[0]) % len(REGIME_COLORS)]
bars_m = ax.bar(range(len(monthly_rev)), monthly_rev.values, color=colors_m, edgecolor="white", alpha=0.85, width=0.7)
for bar, v in zip(bars_m, monthly_rev.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{v:.0f}K", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(range(len(monthly_rev)))
ax.set_xticklabels(list(monthly_rev.index), rotation=35, ha="right", fontsize=8)
ax.set_title("Doanh thu TB ngay theo Thang", fontsize=9, pad=6, fontweight="bold")
ax.set_ylabel("Avg Rev/ngay (K VND)", fontsize=8)
ax.grid(True, alpha=0.22, axis="y", linestyle="--")
ax.spines[["top", "right"]].set_visible(False)

plt.savefig("weather_cp_dashboard.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
print("  Luu: weather_cp_dashboard.png")
plt.close("all")


print("  Phan ra STL...")
try:
    daily_rev_series = daily.set_index("date")["revenue"].asfreq("D").ffill()
    stl_d = STL(daily_rev_series, period=7, robust=True).fit()

    weekly_rev_series = wm.set_index("week_start")["rev_per_day"]
    has_weekly_stl    = len(weekly_rev_series) >= 10
    stl_w = STL(weekly_rev_series, period=4, robust=True).fit() if has_weekly_stl else None

    fig7 = plt.figure(figsize=(22, 12))
    fig7.patch.set_facecolor(C["bg"])
    gs7  = GridSpec(4, 2, figure=fig7, hspace=0.55, wspace=0.35)
    fig7.suptitle("4R Coffee - Phan ra STL: Xu huong + Mua vu + Phan du", fontsize=13, fontweight="bold", y=1.01)

    for i, (title, series, color) in enumerate([
        ("Quan sat (Ngay)", daily_rev_series, C["blue"]),
        ("Xu huong (Ngay)", stl_d.trend,     C["orange"]),
        ("Mua vu (Ngay)",   stl_d.seasonal,  C["green"]),
        ("Phan du (Ngay)",  stl_d.resid,     C["red"]),
    ]):
        ax = fig7.add_subplot(gs7[i, 0])
        ax.set_facecolor(C["panel"])
        if "Phan du" in title:
            ax.bar(series.index, series.values / 1e3, color=color, alpha=0.7, width=1.0, edgecolor="none")
            ax.axhline(0, color="#555", lw=1.0)
        else:
            ax.plot(series.index, series.values / 1e3, color=color, lw=1.2, alpha=0.85)
            ax.fill_between(series.index, series.values / 1e3, alpha=0.1, color=color)
        for d_cp in cp_dates:
            ax.axvline(d_cp, color=C["cp"], lw=1.5, linestyle="--", alpha=0.7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9, pad=5, fontweight="bold", color=color)
        ax.set_ylabel("K VND", fontsize=8)
        ax.grid(True, alpha=0.2, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)

    if has_weekly_stl and stl_w is not None:
        weekly_idx = pd.to_datetime(weekly_rev_series.index)
        for i, (title, values, color) in enumerate([
            ("Quan sat (Tuan)", weekly_rev_series.values, C["blue"]),
            ("Xu huong (Tuan)", stl_w.trend,             C["orange"]),
            ("Mua vu (Tuan)",   stl_w.seasonal,          C["green"]),
            ("Phan du (Tuan)",  stl_w.resid,             C["red"]),
        ]):
            ax = fig7.add_subplot(gs7[i, 1])
            ax.set_facecolor(C["panel"])
            if "Phan du" in title:
                ax.bar(weekly_idx, values / 1e3, color=color, alpha=0.7, width=5, edgecolor="none")
                ax.axhline(0, color="#555", lw=1.0)
            else:
                ax.plot(weekly_idx, values / 1e3, "o-", color=color, lw=1.8, ms=4, alpha=0.85)
            for d_cp in cp_dates:
                ax.axvline(d_cp, color=C["cp"], lw=1.5, linestyle="--", alpha=0.7)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
            ax.set_title(title, fontsize=9, pad=5, fontweight="bold", color=color)
            ax.set_ylabel("K VND/ngay", fontsize=8)
            ax.grid(True, alpha=0.2, linestyle="--")
            ax.spines[["top", "right"]].set_visible(False)

        var_r             = np.var(stl_w.resid)
        strength_trend    = max(0, 1 - var_r / (np.var(stl_w.trend)    + var_r))
        strength_seasonal = max(0, 1 - var_r / (np.var(stl_w.seasonal) + var_r))
        fig7.axes[-1].text(
            0.02, 0.02,
            f"Do manh xu huong : {strength_trend:.3f}\nDo manh mua vu   : {strength_seasonal:.3f}\n(>0.6 = dang ke)",
            transform=fig7.axes[-1].transAxes, fontsize=9, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F5E9", edgecolor="#AED6F1", alpha=0.95)
        )
        print(f"  STL Tuan - Trend strength={strength_trend:.3f}  Seasonal strength={strength_seasonal:.3f}")

    plt.savefig("stl_decomposition.png", dpi=150, bbox_inches="tight", facecolor=C["bg"])
    print("  Luu: stl_decomposition.png")
    plt.close("all")
except Exception as e:
    print(f"  STL that bai: {e}")


all_model_res = [
    dict(name="Naive",      mape=naive_mape,        wmape=naive_wm,                          skill=0.0),
    dict(name="ElasticNet", mape=res_enet["mape"],  wmape=res_enet["wmape"],                 skill=res_enet["skill"]),
    dict(name="ETS",        mape=res_ets["mape"],   wmape=res_ets.get("wmape", float("nan")),skill=res_ets["skill"]),
    dict(name="Ensemble",   mape=res_ens["mape"],   wmape=res_ens["wmape"],                  skill=res_ens["skill"]),
]
valid_models = [m for m in all_model_res if not np.isnan(m["mape"])]
best_model   = min(valid_models, key=lambda x: x["mape"])

print(f"""
Ket qua tong ket:
  Naive      : MAPE={naive_mape:.1f}%  WMAPE={naive_wm:.1f}%
  ElasticNet : MAPE={res_enet['mape']:.1f}%  WMAPE={res_enet['wmape']:.1f}%  Skill={res_enet['skill']:.0f}%
  ETS        : MAPE={res_ets['mape']:.1f}%  WMAPE={res_ets['wmape']:.1f}%  Skill={res_ets['skill']:.0f}%
  Ensemble   : MAPE={res_ens['mape']:.1f}%  WMAPE={res_ens['wmape']:.1f}%  Skill={res_ens['skill']:.0f}%
  Mo hinh tot nhat: {best_model['name']}  MAPE={best_model['mape']:.1f}%

Features ({len(FEATURES)} sau selection):
  Co so    : {FEATURES_BASE}
  Diem gay : {FEATURES_CP}
  Thoi tiet: {FEATURES_WX}

Diem gay ({len(cp_dates)} diem):
{chr(10).join(f'  {d.date()}' for d in cp_dates)}

Top 3 san pham: {TOP3}
Bias correction (dynamic {BIAS_WINDOW}w): {bias_enet:+.0f} VND/ngay
Naive baseline su dung: {naive_label}
Ensemble weights (dong): ElasticNet={W_ENET:.2f}  ETS={W_ETS:.2f}  Prophet={W_PROPHET:.2f}
""")
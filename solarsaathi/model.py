"""ML layer: learn "sunlight + temperature -> power per kW" from real Indian plant data.

Training data: Kaggle "Solar Power Generation Data" (two plants in India, 34 days,
15-minute readings). Put the four CSVs in data/kaggle/ and run `python train.py`.

Target: each inverter's AC output divided by its own capacity, estimated as its median
output per unit of sunlight under moderate sun (0.3-0.7 kW/m^2, where the inverter never
caps output). Normalising by peak output instead would understate capacity, because
utility plants install more panel kW than inverter kW.

Two stages, both plain linear regressions:
  1. Panel temperature:  T_module = a*T_air + b*G + c   (sunlight heats panels above the air)
  2. Power per kW:       y = k1*G + k2*G*(T_module - 25)
     k2/k1 is the heat penalty per deg C (negative: hot panels are less efficient).
     A G^2 term fits slightly better but soaks up the heat effect (sunlight and panel
     temperature are 0.91 correlated) and pushes it to an unrealistic -0.1%/C, so it is
     left out; without it the plant data gives about -0.44%/C, matching panel datasheets.
Stage 1 is needed because NASA gives air temperature only, while efficiency depends on
panel temperature. Fitting power on air temperature directly gives a wrong-signed heat
effect: in one summer month, sunny hours are also hot hours, so the two get confused.

The plant data gives the shape of the response, not the absolute level: the plant's
nameplate capacity isn't in the dataset. So the model is anchored so that 1 kW of panels
at standard test conditions (G = 1 kW/m^2, panels at 25 C) gives 0.95 kW after the inverter.

Plant 2 is left out by default: ~8% of its full-sun readings are below half output
(faulty or shaded inverters), which also flips the heat effect.

Until a trained model exists, a physics baseline (standard PV temperature model) is used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "yield_model.joblib"
TEMP_FEATURES = ["t_air", "g"]
POWER_FEATURES = ["g", "g_dt"]
STC_AC_OUTPUT = 0.95  # kW out per kW of panels at standard test conditions (inverter + wiring)


def power_features(g_kwm2, t_module) -> pd.DataFrame:
    g = np.asarray(g_kwm2, dtype=float)
    tm = np.asarray(t_module, dtype=float)
    return pd.DataFrame({"g": g, "g_dt": g * (tm - 25.0)})


# --------------------------------------------------------------------------- models

class PhysicsModel:
    """Baseline: P/P_rated = G * (1 + gamma*(T_cell - 25)) * eta, NOCT cell temperature."""

    name = "Physics baseline (no training data yet)"
    trained = False
    gamma = -0.004   # power temperature coefficient, per deg C (crystalline silicon)
    noct = 45.0      # nominal operating cell temperature
    eta = 0.95       # inverter + wiring efficiency

    def predict(self, g_kwm2, temp_c) -> np.ndarray:
        g = np.clip(np.asarray(g_kwm2, dtype=float), 0, None)
        t = np.asarray(temp_c, dtype=float)
        t_cell = t + g * 1000 / 800 * (self.noct - 20)
        out = g * (1 + self.gamma * (t_cell - 25)) * self.eta
        return np.clip(out, 0, 1.05)


@dataclass
class TrainedModel:
    temp_model: LinearRegression    # stage 1: air temp + sun -> panel temp
    power_model: LinearRegression   # stage 2: sun + panel temp -> kW per kW
    metrics: dict
    scale: float = 1.0               # anchors plant units to kW out per kW of panels
    name: str = "Two-stage regression trained on Kaggle Indian plant data"
    trained: bool = True

    def module_temp(self, g_kwm2, temp_c) -> np.ndarray:
        x = pd.DataFrame({"t_air": np.asarray(temp_c, dtype=float), "g": np.asarray(g_kwm2, dtype=float)})
        return self.temp_model.predict(x[TEMP_FEATURES])

    def predict_plant_units(self, g_kwm2, temp_c) -> np.ndarray:
        g = np.clip(np.asarray(g_kwm2, dtype=float), 0, None)
        pred = self.power_model.predict(power_features(g, self.module_temp(g, temp_c))[POWER_FEATURES])
        return np.clip(np.where(g <= 0.005, 0.0, pred), 0, None)  # no sun, no power

    def predict(self, g_kwm2, temp_c) -> np.ndarray:
        """kW out per kW of panels."""
        return np.clip(self.predict_plant_units(g_kwm2, temp_c) * self.scale, 0, 1.05)


def load_model() -> PhysicsModel | TrainedModel:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return PhysicsModel()


# --------------------------------------------------------------------------- data

def _read_time(s: pd.Series) -> pd.Series:
    # Plant 1 generation file uses "15-05-2020 00:00"; the others "2020-05-15 00:00:00".
    # Parse each format explicitly: "mixed" + dayfirst would turn 2020-06-01 into 6 January.
    day_first = pd.to_datetime(s, format="%d-%m-%Y %H:%M", errors="coerce")
    iso = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    out = day_first.fillna(iso)
    if out.isna().any():
        raise ValueError(f"Unrecognised DATE_TIME values, e.g. {s[out.isna()].iloc[0]!r}")
    return out


def load_kaggle(data_dir: Path) -> pd.DataFrame:
    """Merge generation and weather files for both plants into one training table."""
    frames = []
    for plant in (1, 2):
        gen_f = data_dir / f"Plant_{plant}_Generation_Data.csv"
        wx_f = data_dir / f"Plant_{plant}_Weather_Sensor_Data.csv"
        if not (gen_f.exists() and wx_f.exists()):
            continue
        gen = pd.read_csv(gen_f)
        wx = pd.read_csv(wx_f)
        gen["time"] = _read_time(gen["DATE_TIME"])
        wx["time"] = _read_time(wx["DATE_TIME"])
        wx = wx[["time", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]]

        df = gen.merge(wx, on="time", how="inner")
        # Normalise each inverter by its capacity: median output per unit sunlight at
        # moderate sun, where the inverter never caps output.
        mid = df[df["IRRADIATION"].between(0.3, 0.7) & (df["AC_POWER"] > 0)]
        capacity = (mid["AC_POWER"] / mid["IRRADIATION"]).groupby(mid["SOURCE_KEY"]).median()
        df = df[df["SOURCE_KEY"].isin(capacity.index)]
        df["y"] = df["AC_POWER"] / df["SOURCE_KEY"].map(capacity)
        df["plant"] = plant
        frames.append(df[["time", "plant", "SOURCE_KEY", "IRRADIATION",
                          "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "y"]])
    if not frames:
        raise FileNotFoundError(
            f"No Kaggle CSVs found in {data_dir}. Expected Plant_1_Generation_Data.csv, "
            "Plant_1_Weather_Sensor_Data.csv (and the Plant_2 pair)."
        )
    df = pd.concat(frames, ignore_index=True)
    return clean_training_data(df)


def clean_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop inverter outages: sunny readings where an inverter reported ~zero output."""
    df = df.dropna(subset=["IRRADIATION", "AMBIENT_TEMPERATURE", "y"])
    outage = (df["IRRADIATION"] > 0.1) & (df["y"] < 0.02)
    return df[~outage].reset_index(drop=True)


# --------------------------------------------------------------------------- training

def train(df: pd.DataFrame, holdout_days: int = 7, plants: tuple[int, ...] = (1,)) -> TrainedModel:
    """Fit on the first days, test on the last `holdout_days` (time-based split)."""
    if "plant" in df:
        df = df[df["plant"].isin(plants)]
    cutoff = df["time"].max().normalize() - pd.Timedelta(days=holdout_days - 1)
    train_df, test_df = df[df["time"] < cutoff], df[df["time"] >= cutoff]

    # Stage 1 on daylight readings (at night panels cool below the air by radiation).
    day = train_df[train_df["IRRADIATION"] > 0.05]
    x1 = pd.DataFrame({"t_air": day["AMBIENT_TEMPERATURE"], "g": day["IRRADIATION"]})[TEMP_FEATURES]
    temp_model = LinearRegression().fit(x1, day["MODULE_TEMPERATURE"])

    # Stage 2 on measured panel temperature; no intercept (no sun, no power).
    x2 = power_features(train_df["IRRADIATION"], train_df["MODULE_TEMPERATURE"])[POWER_FEATURES]
    power_model = LinearRegression(fit_intercept=False).fit(x2, train_df["y"])

    k = dict(zip(POWER_FEATURES, map(float, power_model.coef_)))
    model = TrainedModel(temp_model=temp_model, power_model=power_model, metrics={},
                         scale=STC_AC_OUTPUT / k["g"])

    # Test the full chain the app uses (air temperature in, power out), in plant units.
    # The physics baseline gets its own best-fit scale on the training days, so the
    # comparison is about the shape of the response, not the unknown plant capacity.
    physics = PhysicsModel()
    tr_base = physics.predict(train_df["IRRADIATION"], train_df["AMBIENT_TEMPERATURE"])
    phys_scale = float(np.dot(tr_base, train_df["y"]) / np.dot(tr_base, tr_base))
    y_te = test_df["y"]
    pred = model.predict_plant_units(test_df["IRRADIATION"], test_df["AMBIENT_TEMPERATURE"])
    base = phys_scale * physics.predict(test_df["IRRADIATION"], test_df["AMBIENT_TEMPERATURE"])
    test_day = test_df["IRRADIATION"] > 0.05
    tm_pred = model.module_temp(test_df.loc[test_day, "IRRADIATION"], test_df.loc[test_day, "AMBIENT_TEMPERATURE"])
    model.metrics = {
        "plants": list(plants),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "train_period": [str(train_df["time"].min()), str(train_df["time"].max())],
        "test_period": [str(test_df["time"].min()), str(test_df["time"].max())],
        "r2": float(r2_score(y_te, pred)),
        "mae": float(mean_absolute_error(y_te, pred)),
        "physics_r2": float(r2_score(y_te, base)),
        "physics_mae": float(mean_absolute_error(y_te, base)),
        "module_temp_r2": float(r2_score(test_df.loc[test_day, "MODULE_TEMPERATURE"], tm_pred)),
        "module_temp_formula": {"t_air": float(temp_model.coef_[0]), "g": float(temp_model.coef_[1]),
                                "intercept": float(temp_model.intercept_)},
        "power_coefficients": k,
        "heat_penalty_pct_per_degC": 100 * k["g_dt"] / k["g"],
    }
    return model


def save_model(model: TrainedModel) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (MODEL_PATH.parent / "metrics.json").write_text(json.dumps(model.metrics, indent=2))


# --------------------------------------------------------------------------- apply to a city

def monthly_yield_per_kw(hourly: pd.DataFrame, model, system_derate: float = 0.90) -> pd.Series:
    """Average kWh per installed kW for each calendar month, across all years fetched.

    `hourly` has columns time, ghi_wm2, temp_c (NASA POWER). Each hourly prediction is
    kW per kW, so summing over the hours of a month gives kWh per kW.
    `system_derate` covers rooftop losses the utility plant didn't have (dust, shading,
    wiring). NASA gives sunlight on flat ground; tilted panels get a little more, which
    this derate partly offsets.
    """
    p = model.predict(hourly["ghi_wm2"] / 1000.0, hourly["temp_c"]) * system_derate
    df = pd.DataFrame({"year": hourly["time"].dt.year, "month": hourly["time"].dt.month, "kwh": p})
    per_year_month = df.groupby(["year", "month"])["kwh"].sum()
    return per_year_month.groupby("month").mean().reindex(range(1, 13))

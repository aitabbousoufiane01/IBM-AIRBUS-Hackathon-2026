"""Data loading, preprocessing and feature engineering.

This module only holds constants and stateless functions. Anything that must
be *fitted* on training data (medians, clipping bounds, pollutant scales) lives
in ``models.HistoryFeatureBuilder``, which calls the functions defined here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "input"
PROCESSED_PATH = INPUT_DIR / "corrosion_environment_training_clean_processed.csv"

KEY_COLUMNS = ["aircraft_id", "year_month"]
DELIVERY_COLUMNS = ["aircraft_id", "aircraft_delivery_year", "aircraft_delivery_month"]

# --------------------------------------------------------------------------- #
# Column groups
# --------------------------------------------------------------------------- #

ENV_NUMERIC_COLUMNS = [
    "total_parking_minutes",
    "metar_temperature_c",
    "metar_relative_humidity",
    "metar_dew_point_c",
    "metar_wind_speed_kn",
    "metar_visibility_mi",
    "metar_hour_precipitation",
    "sea_salt_aerosol_003_05_mixing_ratio",
    "sea_salt_aerosol_05_5_mixing_ratio",
    "sea_salt_aerosol_5_20_mixing_ratio",
    "dust_aerosol_003_055_mixing_ratio",
    "dust_aerosol_055_09_mixing_ratio",
    "dust_aerosol_09_20_mixing_ratio",
    "hydrophilic_organic_matter_aerosol_mixing_ratio",
    "hydrophobic_organic_matter_aerosol_mixing_ratio",
    "hydrophilic_black_carbon_aerosol_mixing_ratio",
    "hydrophobic_black_carbon_aerosol_mixing_ratio",
    "sulphate_aerosol_mixing_ratio",
    "ethane",
    "c3h8",
    "isoprene",
    "carbon_monoxide_mass_mixing_ratio",
    "ozone_mass_mixing_ratio",
    "h2o2",
    "formaldehyde",
    "hno3",
    "nitrogen_monoxide_mass_mixing_ratio",
    "nitrogen_dioxide_mass_mixing_ratio",
    "oh",
    "organic_nitrates",
    "specific_humidity",
    "sulphur_dioxide_mass_mixing_ratio",
    "temperature",
]

SALT_COLUMNS = [
    "sea_salt_aerosol_003_05_mixing_ratio",
    "sea_salt_aerosol_05_5_mixing_ratio",
    "sea_salt_aerosol_5_20_mixing_ratio",
]
SO2_COLUMN = "sulphur_dioxide_mass_mixing_ratio"
OZONE_COLUMN = "ozone_mass_mixing_ratio"
POLLUTANT_SCALE_COLUMNS = [*SALT_COLUMNS, SO2_COLUMN, OZONE_COLUMN]

CALENDAR_COLUMNS = ["month_sin", "month_cos"]
CUMULATED_COLUMNS = ["wetness", "salt_stress", "acid_stress", "physics_dose"]

PHYSICS_COLUMNS = [
    "parking_fraction",
    "wetness",
    "salt_index",
    "salt_stress",
    "acid_stress",
    "physics_dose",
    "cumulative_wetness",
    "cumulative_salt_stress",
    "cumulative_acid_stress",
    "cumulative_physics_dose",
    "aircraft_age_months",
    "history_coverage_months",
]

# Feature sets compared during the analysis.
RAW_FEATURES = [*ENV_NUMERIC_COLUMNS, *CALENDAR_COLUMNS]
COMBINED_FEATURES = [*RAW_FEATURES, *PHYSICS_COLUMNS]
FEATURE_SETS = {
    "raw": RAW_FEATURES,
    "physics": PHYSICS_COLUMNS,
    "combined": COMBINED_FEATURES,
}

# Delivery dates are unavailable for test aircraft, so the exact age cannot be
# used in a deployable model.
TRANSFERABLE_PHYSICS = [
    column for column in PHYSICS_COLUMNS if column != "aircraft_age_months"
]
TRANSFERABLE_FEATURES = [*RAW_FEATURES, *TRANSFERABLE_PHYSICS]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_environment(path: Path) -> pd.DataFrame:
    """Read a monthly environment table with ``year_month`` as a string."""
    environment = pd.read_csv(path)
    environment["year_month"] = environment["year_month"].astype(str)
    return environment


def load_training_data(input_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(corrosion, environment_training)``."""
    input_dir = input_dir or INPUT_DIR
    corrosion = pd.read_csv(input_dir / "corrosions_training.csv")
    environment = load_environment(input_dir / "environment_training.csv")
    return corrosion, environment


def load_test_data(input_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(environment_test, sample_submission)``."""
    input_dir = input_dir or INPUT_DIR
    environment_test = load_environment(input_dir / "environment_test.csv")
    sample = pd.read_csv(input_dir / "sample_submission.csv")
    return environment_test, sample


def load_sample_submission(input_dir: Path | None = None) -> pd.DataFrame:
    return pd.read_csv((input_dir or INPUT_DIR) / "sample_submission.csv")


# --------------------------------------------------------------------------- #
# Labels and delivery dates
# --------------------------------------------------------------------------- #

def reconstruct_labels(
    corrosion: pd.DataFrame, environment: pd.DataFrame
) -> pd.DataFrame:
    """Build the official (0, 1) pairs: observation month -> 1, 24 months before -> 0.

    Only months present in ``environment`` are kept.
    """
    corrosion = corrosion.copy()
    observation = pd.to_datetime(corrosion["observation_date"], errors="raise")

    positive = corrosion.assign(
        reference_observation_date=observation.dt.strftime("%Y-%m-%d"),
        year_month=observation.dt.to_period("M").astype(str),
        corrosion_risk=1,
        label_type="observation",
    )
    
    negative = corrosion.assign(
        reference_observation_date=observation.dt.strftime("%Y-%m-%d"),
        year_month=(observation.dt.to_period("M") - 24).astype(str),
        corrosion_risk=0,
        label_type="healthy_24_months_before",
    )
    labels = pd.concat([positive, negative], ignore_index=True)

    if labels.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate aircraft/month target keys detected.")
    if labels.groupby(KEY_COLUMNS)["corrosion_risk"].nunique().max() > 1:
        raise ValueError("Contradictory labels detected.")

    labels = labels.merge(
        environment[KEY_COLUMNS],
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    
    labels = labels.sort_values(KEY_COLUMNS).reset_index(drop=True)
    labels["row_id"] = np.arange(len(labels))
    return labels[
        [
            "row_id",
            "aircraft_id",
            "year_month",
            "reference_observation_date",
            "aircraft_delivery_year",
            "aircraft_delivery_month",
            "corrosion_risk",
            "label_type",
        ]
    ]


def summarize_labels(labels: pd.DataFrame) -> dict[str, object]:
    """Class balance and how many aircraft have a full (0, 1) pair."""
    per_aircraft = labels.groupby("aircraft_id")["corrosion_risk"].nunique()
    class_counts = labels["corrosion_risk"].value_counts().sort_index().to_dict()
    return {
        "rows": len(labels),
        "aircraft": int(labels["aircraft_id"].nunique()),
        "class_counts": {str(key): int(value) for key, value in class_counts.items()},
        "aircraft_with_both_labels": int((per_aircraft == 2).sum()),
        "aircraft_with_one_label": int((per_aircraft == 1).sum()),
    }


def extract_delivery(corrosion: pd.DataFrame) -> pd.DataFrame:
    """One delivery year/month per training aircraft."""
    return (
        corrosion[DELIVERY_COLUMNS]
        .drop_duplicates("aircraft_id")
        .reset_index(drop=True)
    )


def make_delivery_proxy(history: pd.DataFrame) -> pd.DataFrame:
    """Approximate delivery with the first month of history (test aircraft)."""
    first_month = history.groupby("aircraft_id", as_index=False)["year_month"].min()
    first_date = pd.to_datetime(first_month["year_month"], format="%Y-%m")
    first_month["aircraft_delivery_year"] = first_date.dt.year
    first_month["aircraft_delivery_month"] = first_date.dt.month
    return first_month[DELIVERY_COLUMNS]


def validate_processed_alignment(
    processed: pd.DataFrame,
    labels: pd.DataFrame,
    environment: pd.DataFrame,
) -> None:
    """Check that the reconstructed labels match the pre-processed dataset."""
    reconstructed = labels.merge(
        environment,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    ).sort_values("row_id")

    if processed.shape != (1270, 38):
        raise ValueError(f"Unexpected processed shape: {processed.shape}")
    if len(reconstructed) != len(processed):
        raise ValueError("Processed and reconstructed row counts differ.")
    np.testing.assert_array_equal(
        processed["corrosion_risk"].to_numpy(),
        reconstructed["corrosion_risk"].to_numpy(),
    )

    for column in ENV_NUMERIC_COLUMNS:
        left = processed[column].to_numpy(dtype=float)
        right = reconstructed[column].to_numpy(dtype=float)
        valid = np.isfinite(right)
        np.testing.assert_allclose(left[valid], right[valid], rtol=1e-10, atol=1e-12)


# --------------------------------------------------------------------------- #
# Preprocessing (stateless steps; fitted statistics are passed in)
# --------------------------------------------------------------------------- #

def subset_aircraft(history: pd.DataFrame, aircraft: set[str]) -> pd.DataFrame:
    return history[history["aircraft_id"].isin(aircraft)]


def forward_fill_by_aircraft(history: pd.DataFrame) -> pd.DataFrame:
    """Sort by aircraft/month and carry the last known value forward per aircraft."""
    data = history.sort_values(KEY_COLUMNS).copy()
    data[ENV_NUMERIC_COLUMNS] = data.groupby("aircraft_id")[ENV_NUMERIC_COLUMNS].ffill()
    return data


def compute_fill_values(data: pd.DataFrame) -> pd.Series:
    return data[ENV_NUMERIC_COLUMNS].median()


def compute_clip_bounds(
    filled: pd.DataFrame, lower_q: float = 0.005, upper_q: float = 0.995
) -> tuple[pd.Series, pd.Series]:
    return filled.quantile(lower_q), filled.quantile(upper_q)


def compute_pollutant_scales(clipped: pd.DataFrame) -> dict[str, float]:
    """Median of strictly positive values, used to normalise pollutant levels."""
    scales: dict[str, float] = {}
    for column in POLLUTANT_SCALE_COLUMNS:
        positive = clipped.loc[clipped[column] > 0, column]
        scale = float(positive.median()) if not positive.empty else 1.0
        scales[column] = max(scale, np.finfo(float).tiny)
    return scales


def impute_and_clip(
    data: pd.DataFrame, medians: pd.Series, lower: pd.Series, upper: pd.Series
) -> pd.DataFrame:
    data = data.copy()
    data[ENV_NUMERIC_COLUMNS] = data[ENV_NUMERIC_COLUMNS].fillna(medians)
    data[ENV_NUMERIC_COLUMNS] = data[ENV_NUMERIC_COLUMNS].clip(lower, upper, axis=1)
    return data


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #

def sigmoid_np(values: pd.Series, center: float, scale: float) -> np.ndarray:
    z = np.clip((values.to_numpy(dtype=float) - center) / scale, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))


def log_scaled(values: pd.Series, scale: float) -> np.ndarray:
    """``log(1 + max(x, 0) / scale)``: compresses heavy-tailed pollutant levels."""
    return np.log1p(np.maximum(values.to_numpy(dtype=float), 0) / scale)


def add_calendar_features(data: pd.DataFrame) -> pd.DataFrame:
    """Cyclic month encoding (December is next to January)."""
    month = pd.to_datetime(data["year_month"], format="%Y-%m").dt.month
    data["month_sin"] = np.sin(2 * np.pi * month / 12)
    data["month_cos"] = np.cos(2 * np.pi * month / 12)
    return data


def add_parking_fraction(data: pd.DataFrame) -> pd.DataFrame:
    """Share of the month spent on the ground, in [0, 1]."""
    days_in_month = pd.to_datetime(data["year_month"], format="%Y-%m").dt.days_in_month
    data["parking_fraction"] = np.clip(
        data["total_parking_minutes"] / (days_in_month * 24 * 60), 0, 1
    )
    return data


def add_wetness(
    data: pd.DataFrame, h0: float, tau_h: float, tau_t: float
) -> pd.DataFrame:
    """Time of wetness: parked x humid (above ~h0 %) x not frozen (above 0 degC)."""
    data["wetness"] = (
        data["parking_fraction"]
        * sigmoid_np(data["metar_relative_humidity"], h0, tau_h)
        * sigmoid_np(data["metar_temperature_c"], 0.0, tau_t)
    )
    return data


def add_salt_index(data: pd.DataFrame, scales: dict[str, float]) -> pd.DataFrame:
    """Sum of log-scaled sea-salt concentrations over the three particle sizes."""
    salt_parts = [log_scaled(data[column], scales[column]) for column in SALT_COLUMNS]
    data["salt_index"] = np.sum(salt_parts, axis=0)
    return data


def add_stress_features(
    data: pd.DataFrame, scales: dict[str, float], salt_lambda: float
) -> pd.DataFrame:
    """Salt stress, acid stress (SO2 amplified by ozone) and the combined dose."""
    so2 = log_scaled(data[SO2_COLUMN], scales[SO2_COLUMN])
    ozone = log_scaled(data[OZONE_COLUMN], scales[OZONE_COLUMN])
    data["salt_stress"] = data["wetness"] * np.power(
        np.maximum(data["salt_index"], 0), salt_lambda
    )
    data["acid_stress"] = data["wetness"] * so2 * (1 + ozone)
    data["physics_dose"] = data["salt_stress"] * (1 + data["acid_stress"])
    return data


def add_cumulative_features(
    data: pd.DataFrame, columns: list[str] = CUMULATED_COLUMNS
) -> pd.DataFrame:
    """Running sum per aircraft (data must be sorted by aircraft and month)."""
    for column in columns:
        data[f"cumulative_{column}"] = data.groupby("aircraft_id")[column].cumsum()
    return data


def add_rolling_features(
    data: pd.DataFrame,
    windows: tuple[int, ...] = (12, 24),
    columns: list[str] = CUMULATED_COLUMNS,
) -> pd.DataFrame:
    """Exposure over the last ``window`` months, per aircraft.

    Not used by the current models: available to test whether *recent*
    exposure adds information on top of the lifetime cumulative sums.
    """
    grouped = data.groupby("aircraft_id")
    for window in windows:
        for column in columns:
            data[f"rolling_{window}m_{column}"] = grouped[column].transform(
                lambda values: values.rolling(window, min_periods=1).sum()
            )
    return data


def add_history_coverage(data: pd.DataFrame) -> pd.DataFrame:
    """Number of months of history seen so far for each aircraft."""
    data["history_coverage_months"] = data.groupby("aircraft_id").cumcount() + 1
    return data


def add_aircraft_age(data: pd.DataFrame, delivery: pd.DataFrame) -> pd.DataFrame:
    """Join delivery dates and compute age in months (clipped at 0)."""
    data = data.merge(delivery, on="aircraft_id", how="left", validate="many_to_one")
    month_date = pd.to_datetime(data["year_month"], format="%Y-%m")
    delivery_date = pd.to_datetime(
        {
            "year": data["aircraft_delivery_year"].astype(int),
            "month": data["aircraft_delivery_month"].astype(int),
            "day": 1,
        }
    )
    data["aircraft_age_months"] = (
        (month_date.dt.year - delivery_date.dt.year) * 12
        + month_date.dt.month
        - delivery_date.dt.month
    ).clip(lower=0)
    return data


def check_finite(data: pd.DataFrame) -> None:
    numeric = data.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        bad_columns = [
            column
            for column in numeric
            if not np.isfinite(numeric[column].to_numpy(dtype=float)).all()
        ]
        raise ValueError(f"Non-finite values after feature engineering: {bad_columns}")


# --------------------------------------------------------------------------- #
# Selecting rows
# --------------------------------------------------------------------------- #

def select_labeled(transformed: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Keep only the engineered rows that carry a label, ordered by ``row_id``."""
    selected = labels.merge(
        transformed,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_history"),
    ).sort_values("row_id")
    if selected[PHYSICS_COLUMNS].isna().any().any():
        raise ValueError("Missing engineered features on labeled rows.")
    return selected


def pair_indices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Positional indices of the (healthy, observation) rows of each full pair."""
    old_indices: list[int] = []
    recent_indices: list[int] = []
    local = frame.reset_index(drop=True)
    for _, group in local.groupby("aircraft_id"):
        if set(group["corrosion_risk"]) != {0, 1}:
            continue
        old_indices.append(int(group.index[group["corrosion_risk"] == 0][0]))
        recent_indices.append(int(group.index[group["corrosion_risk"] == 1][0]))
    return np.asarray(old_indices, dtype=int), np.asarray(recent_indices, dtype=int)


# --------------------------------------------------------------------------- #
# Submission helpers
# --------------------------------------------------------------------------- #

def make_submission_ids(environment: pd.DataFrame) -> pd.Series:
    return environment["aircraft_id"].astype(str) + "_" + environment["year_month"].astype(str)


def parse_submission_ids(sample: pd.DataFrame) -> pd.DataFrame:
    """Split ``aircraft_month`` ids and rank the two months of each aircraft."""
    parsed = sample["id"].str.rsplit("_", n=1, expand=True)
    parsed.columns = ["aircraft_id", "year_month"]
    parsed["date"] = pd.to_datetime(parsed["year_month"], format="%Y-%m")
    if not (parsed.groupby("aircraft_id").size() == 2).all():
        raise ValueError("Sample submission is not composed of exact pairs.")
    parsed["rank"] = parsed.groupby("aircraft_id")["date"].rank(method="first")
    return parsed


def create_pair_submission(sample: pd.DataFrame, old_p: float, recent_p: float) -> pd.DataFrame:
    """Older month of each pair -> ``old_p``, more recent month -> ``recent_p``."""
    parsed = parse_submission_ids(sample)
    output = sample[["id"]].copy()
    output["corrosion_risk"] = np.where(parsed["rank"] == 1, old_p, recent_p)
    return output


def create_pair_override(
    sample: pd.DataFrame, old_p: float = 0.10, recent_p: float = 0.90
) -> pd.DataFrame:
    """Same as ``create_pair_submission`` but with a ``pair_probability`` column."""
    overrides = create_pair_submission(sample, old_p, recent_p)
    return overrides.rename(columns={"corrosion_risk": "pair_probability"})

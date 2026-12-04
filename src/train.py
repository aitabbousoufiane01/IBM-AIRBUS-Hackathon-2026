"""Train and evaluate the corrosion models, then write the submissions.

Usage::

    python src/train.py                  # analysis + submission
    python src/train.py --stage analysis # compare models -> output/notebook/
    python src/train.py --stage submission  # final model -> output/final/

Stage ``analysis``: grouped 5-fold CV of the constant baseline, logistic
regression and gradient boosting (raw / physics / combined features) and the
PGNN; writes metrics, OOF predictions, a calibration plot and pair-only
submissions.

Stage ``submission``: grouped CV of the deployable gradient boosting, shrinkage
calibration on OOF predictions, refit on all labels, prediction of every test
row, then a hybrid file where the sample-submission pairs are overridden.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import features as fe
from models import (
    SEED,
    ConstantPrevalenceModel,
    GradientBoostingModel,
    HistoryFeatureBuilder,
    LogisticRegressionModel,
    PGNNModel,
    ProbabilityShrinker,
    set_seed,
    torch,
    torch_device_name,
)


warnings.filterwarnings("ignore")

N_FOLDS = 5
ANALYSIS_DIR = fe.ROOT / "output" / "notebook"
SUBMISSION_DIR = fe.ROOT / "output" / "final"
TARGET = "corrosion_risk"

FoldFrames = list[tuple[pd.DataFrame, pd.DataFrame]]


# --------------------------------------------------------------------------- #
# Cross-validation helpers
# --------------------------------------------------------------------------- #

def make_grouped_folds(labels: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED):
    """Stratified folds where an aircraft never appears in two folds."""
    y = labels[TARGET].to_numpy()
    groups = labels["aircraft_id"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(splitter.split(labels, y, groups))
    for fold, (train_idx, val_idx) in enumerate(folds):
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise ValueError(f"Aircraft leakage in fold {fold}.")
    return folds


def build_fold_frames(
    labels: pd.DataFrame,
    environment: pd.DataFrame,
    delivery: pd.DataFrame,
    folds,
    verbose: bool = True,
) -> FoldFrames:
    """Fit the feature builder on each fold's training aircraft only."""
    groups = labels["aircraft_id"].to_numpy()
    frames: FoldFrames = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        train_history = fe.subset_aircraft(environment, set(groups[train_idx]))
        val_history = fe.subset_aircraft(environment, set(groups[val_idx]))
        builder = HistoryFeatureBuilder().fit(train_history)
        train_frame = fe.select_labeled(
            builder.transform(train_history, delivery), labels.iloc[train_idx]
        )
        val_frame = fe.select_labeled(
            builder.transform(val_history, delivery), labels.iloc[val_idx]
        )
        frames.append((train_frame, val_frame))
        if verbose:
            print(
                f"Fold {fold}: train={len(train_frame)}, validation={len(val_frame)}, "
                f"groups={train_frame.aircraft_id.nunique()}/{val_frame.aircraft_id.nunique()}"
            )
    return frames


def cross_validate(
    make_model: Callable[[int], object],
    fold_frames: FoldFrames,
    columns: list[str],
    n_rows: int,
) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold probabilities (indexed by ``row_id``) and per-fold Brier scores."""
    oof = np.zeros(n_rows, dtype=float)
    fold_briers: list[float] = []
    for fold, (train_frame, val_frame) in enumerate(fold_frames):
        model = make_model(fold)
        model.fit(train_frame[columns], train_frame[TARGET].to_numpy())
        probabilities = model.predict_proba(val_frame[columns])
        oof[val_frame["row_id"].to_numpy(dtype=int)] = probabilities
        fold_briers.append(float(brier_score_loss(val_frame[TARGET], probabilities)))
    return oof, fold_briers


def cross_validate_pgnn(
    fold_frames: FoldFrames, n_rows: int
) -> tuple[np.ndarray, list[float]]:
    """PGNN uses the validation fold for early stopping (score slightly optimistic)."""
    oof = np.zeros(n_rows, dtype=float)
    fold_briers: list[float] = []
    for fold, (train_frame, val_frame) in enumerate(fold_frames):
        model = PGNNModel(
            fe.COMBINED_FEATURES, fe.PHYSICS_COLUMNS, seed=SEED + fold
        ).fit(train_frame, val_frame)
        oof[val_frame["row_id"].to_numpy(dtype=int)] = model.predict_proba(val_frame)
        fold_briers.append(model.best_val_brier_)
        print(f"PGNN fold {fold}: Brier={model.best_val_brier_:.4f}")
    return oof, fold_briers


# --------------------------------------------------------------------------- #
# Metrics and plots
# --------------------------------------------------------------------------- #

def evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    model_name: str,
    fold_briers: list[float],
) -> dict[str, float | str]:
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "model": model_name,
        "brier": float(brier_score_loss(y_true, probabilities)),
        "fold_brier_mean": float(np.mean(fold_briers)),
        "fold_brier_std": float(np.std(fold_briers)),
        "auc": float(roc_auc_score(y_true, probabilities)),
        "logloss": float(log_loss(y_true, probabilities)),
    }


def paired_metrics(labels: pd.DataFrame, probabilities: np.ndarray) -> dict[str, float]:
    """How often P(observation month) > P(24 months before) for the same aircraft."""
    frame = labels[["aircraft_id", "year_month", TARGET]].copy()
    frame["probability"] = probabilities
    margins = []
    for _, group in frame.groupby("aircraft_id"):
        if set(group[TARGET]) != {0, 1}:
            continue
        old = float(group.loc[group[TARGET] == 0, "probability"].iloc[0])
        recent = float(group.loc[group[TARGET] == 1, "probability"].iloc[0])
        margins.append(recent - old)
    margin_array = np.asarray(margins)
    return {
        "paired_aircraft": int(len(margin_array)),
        "pair_accuracy": float(np.mean(margin_array > 0)),
        "pair_margin_mean": float(np.mean(margin_array)),
        "pair_margin_median": float(np.median(margin_array)),
    }


def plot_calibration(y: np.ndarray, predictions: dict[str, np.ndarray], path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for name, probability in predictions.items():
        observed, predicted = calibration_curve(
            y, np.clip(probability, 1e-6, 1 - 1e-6), n_bins=10, strategy="quantile"
        )
        axis.plot(predicted, observed, marker="o", label=name)
    axis.set_xlabel("Predicted probability")
    axis.set_ylabel("Observed frequency")
    axis.set_title("Out-of-fold calibration")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def check_submission_file(path: Path, expected_ids: pd.Series) -> None:
    saved = pd.read_csv(path)
    if (
        len(saved) != len(expected_ids)
        or not saved["id"].is_unique
        or not saved["id"].equals(expected_ids.reset_index(drop=True))
        or saved[TARGET].isna().any()
        or not saved[TARGET].between(0, 1).all()
    ):
        raise ValueError(f"Invalid submission: {path}")


# --------------------------------------------------------------------------- #
# Stage 1: model comparison
# --------------------------------------------------------------------------- #

def run_analysis(output_dir: Path = ANALYSIS_DIR) -> dict[str, object]:
    set_seed(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("HACKS 2026 IBM x Airbus x Telecom - Corrosion analysis")
    print("=" * 80)

    corrosion, environment = fe.load_training_data()
    sample_submission = fe.load_sample_submission()
    labels = fe.reconstruct_labels(corrosion, environment)
    if fe.PROCESSED_PATH.exists():
        processed = pd.read_csv(fe.PROCESSED_PATH)
        fe.validate_processed_alignment(processed, labels, environment)
        print(f"Processed data: {processed.shape}")
    else:
        print(f"Skipping alignment check: {fe.PROCESSED_PATH.name} not found.")
    delivery = fe.extract_delivery(corrosion)
    labels.to_csv(output_dir / "reconstructed_labels.csv", index=False)

    summary = fe.summarize_labels(labels)
    print(f"Class counts: {summary['class_counts']}")
    print(f"Aircraft: {summary['aircraft']}")
    print(f"Aircraft with both labels: {summary['aircraft_with_both_labels']}")
    print(f"Aircraft with one label: {summary['aircraft_with_one_label']}")

    y = labels[TARGET].to_numpy()
    folds = make_grouped_folds(labels)
    fold_frames = build_fold_frames(labels, environment, delivery, folds)

    results: list[dict[str, float | str]] = []
    oof: dict[str, np.ndarray] = {}

    # Constant baseline: computed on fold indices (also covers unlabeled aircraft).
    constant = np.zeros(len(labels), dtype=float)
    constant_folds = []
    for train_idx, val_idx in folds:
        model = ConstantPrevalenceModel().fit(None, y[train_idx])
        constant[val_idx] = model.predict_proba(val_idx)
        constant_folds.append(float(brier_score_loss(y[val_idx], constant[val_idx])))
    results.append(evaluate_predictions(y, constant, "Constant Prevalence", constant_folds))
    oof["Constant Prevalence"] = constant

    model_factories: dict[str, Callable[[int], object]] = {
        "Logistic Regression": lambda fold: LogisticRegressionModel(random_state=SEED),
        "Gradient Boosting": lambda fold: GradientBoostingModel(random_state=SEED),
    }
    for feature_set_name, columns in fe.FEATURE_SETS.items():
        for model_name, factory in model_factories.items():
            predictions, fold_briers = cross_validate(factory, fold_frames, columns, len(labels))
            full_name = f"{model_name} ({feature_set_name})"
            results.append(evaluate_predictions(y, predictions, full_name, fold_briers))
            oof[full_name] = predictions
            print(f"{full_name}: Brier={results[-1]['brier']:.4f}")

    if torch is not None:
        pgnn_predictions, pgnn_folds = cross_validate_pgnn(fold_frames, len(labels))
        results.append(
            evaluate_predictions(
                y, pgnn_predictions, "Physics-Guided Neural Network", pgnn_folds
            )
        )
        oof["Physics-Guided Neural Network"] = pgnn_predictions
    else:
        print("PyTorch unavailable: skipping the PGNN.")

    results_df = pd.DataFrame(results).sort_values("brier").reset_index(drop=True)
    results_df.to_csv(output_dir / "model_results.csv", index=False)

    oof_frame = labels[["row_id", "aircraft_id", "year_month", TARGET]].copy()
    for name, probabilities in oof.items():
        oof_frame[name] = probabilities
    oof_frame.to_csv(output_dir / "oof_predictions.csv", index=False)

    pair_results = {name: paired_metrics(labels, p) for name, p in oof.items()}
    (output_dir / "paired_metrics.json").write_text(
        json.dumps(pair_results, indent=2), encoding="utf-8"
    )

    top_names = results_df.head(4)["model"].tolist()
    plot_calibration(y, {name: oof[name] for name in top_names}, output_dir / "calibration_oof.png")

    for old_p, recent_p in [(0.20, 0.80), (0.15, 0.85), (0.10, 0.90)]:
        submission = fe.create_pair_submission(sample_submission, old_p, recent_p)
        suffix = f"{int(old_p * 100):02d}_{int(recent_p * 100):02d}"
        path = output_dir / f"submission_pair_{suffix}.csv"
        submission.to_csv(path, index=False)
        check_submission_file(path, sample_submission["id"])

    def brier_of(name: str) -> float | None:
        match = results_df.loc[results_df["model"] == name, "brier"]
        return float(match.iloc[0]) if len(match) else None

    report = {
        "rows": summary["rows"],
        "aircraft": summary["aircraft"],
        "class_counts": summary["class_counts"],
        "best_model": str(results_df.iloc[0]["model"]),
        "best_brier": float(results_df.iloc[0]["brier"]),
        "constant_brier": brier_of("Constant Prevalence"),
        "pgnn_brier": brier_of("Physics-Guided Neural Network"),
        "device": torch_device_name(),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nFinal ranking:")
    print(results_df.to_string(index=False))
    print("\nSummary:")
    print(json.dumps(report, indent=2))
    print(f"\nArtifacts: {output_dir}")
    return report


# --------------------------------------------------------------------------- #
# Stage 2: final model and full submission
# --------------------------------------------------------------------------- #

def run_submission(
    output_dir: Path = SUBMISSION_DIR,
    pair_probabilities: tuple[float, float] = (0.10, 0.90),
) -> dict[str, object]:
    set_seed(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = fe.TRANSFERABLE_FEATURES

    corrosion, environment_train = fe.load_training_data()
    environment_test, sample = fe.load_test_data()
    labels = fe.reconstruct_labels(corrosion, environment_train)
    y = labels[TARGET].to_numpy()
    train_delivery = fe.extract_delivery(corrosion)
    test_delivery_proxy = fe.make_delivery_proxy(environment_test)

    # 1. Out-of-fold estimate of the deployable model.
    folds = make_grouped_folds(labels)
    fold_frames = build_fold_frames(labels, environment_train, train_delivery, folds, verbose=False)
    oof, fold_briers = cross_validate(
        lambda fold: GradientBoostingModel(random_state=SEED + fold),
        fold_frames,
        columns,
        len(labels),
    )

    # 2. Shrinkage calibration chosen on OOF predictions.
    shrinker = ProbabilityShrinker().fit(oof, y)
    oof_shrunk = shrinker.transform(oof)

    # 3. Refit on every labeled row and predict the whole test history.
    builder = HistoryFeatureBuilder().fit(environment_train)
    train_features = builder.transform(environment_train, train_delivery)
    test_features = builder.transform(environment_test, test_delivery_proxy)
    train_labeled = fe.select_labeled(train_features, labels)

    model = GradientBoostingModel(random_state=SEED).fit(
        train_labeled[columns], train_labeled[TARGET]
    )
    test_probability = shrinker.transform(model.predict_proba(test_features[columns]))

    ids = fe.make_submission_ids(environment_test)
    base = pd.DataFrame({"id": ids, TARGET: test_probability})
    base_path = output_dir / "submission_full_boosting.csv"
    base.to_csv(base_path, index=False)

    # 4. Hybrid: override the sample-submission pairs with fixed probabilities.
    old_p, recent_p = pair_probabilities
    overrides = fe.create_pair_override(sample, old_p, recent_p)
    hybrid = base.merge(overrides, on="id", how="left", validate="one_to_one")
    override_mask = hybrid["pair_probability"].notna()
    hybrid.loc[override_mask, TARGET] = hybrid.loc[override_mask, "pair_probability"]
    hybrid = hybrid[["id", TARGET]]
    suffix = f"{int(round(old_p * 100)):02d}_{int(round(recent_p * 100)):02d}"
    hybrid_path = output_dir / f"submission_full_hybrid_pair_{suffix}.csv"
    hybrid.to_csv(hybrid_path, index=False)

    for path in [base_path, hybrid_path]:
        check_submission_file(path, ids)

    validation = {
        "expected_rows": len(environment_test),
        "base_rows": len(base),
        "hybrid_rows": len(hybrid),
        "unique_ids": int(hybrid["id"].nunique()),
        "pair_overrides": int(override_mask.sum()),
        "pair_probabilities": [old_p, recent_p],
        "missing_predictions": int(hybrid[TARGET].isna().sum()),
        "min_probability": float(hybrid[TARGET].min()),
        "max_probability": float(hybrid[TARGET].max()),
        "mean_probability": float(hybrid[TARGET].mean()),
        "oof_brier": float(brier_score_loss(y, oof)),
        "oof_brier_shrunk": float(brier_score_loss(y, oof_shrunk)),
        "oof_auc": float(roc_auc_score(y, oof_shrunk)),
        "oof_logloss": float(log_loss(y, oof_shrunk)),
        "fold_briers": fold_briers,
        "best_shrink": shrinker.shrink_,
        "features": columns,
    }
    (output_dir / "full_submission_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, indent=2))
    print(base_path)
    print(hybrid_path)
    return validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        choices=["analysis", "submission", "all"],
        default="all",
        help="which part of the pipeline to run (default: all)",
    )
    args = parser.parse_args()
    if args.stage in ("analysis", "all"):
        run_analysis()
    if args.stage in ("submission", "all"):
        run_submission()


if __name__ == "__main__":
    main()

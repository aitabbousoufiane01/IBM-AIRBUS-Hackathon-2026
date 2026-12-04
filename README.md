# Aircraft Corrosion Risk Prediction — HACKS 2026 (IBM × Airbus)

Predicting the probability that an inspection finds corrosion on an aircraft, from its **monthly ground-exposure history** (weather, sea salt, pollutants, parking time).

Built during the HACKS 2026 hackathon (IBM × Airbus). The approach combines **physics-inspired feature engineering** with leakage-safe machine learning and a **physics-guided neural network**.

## Results

Grouped 5-fold cross-validation on 1,270 labelled aircraft-months (699 aircraft). Lower Brier is better.

| Model | Brier ↓ | ROC-AUC ↑ | Pair accuracy ↑ |
|---|---|---|---|
| Constant baseline | 0.250 | 0.49 | — |
| Logistic regression (raw features) | 0.219 | 0.71 | 72 % |
| Physics-Guided Neural Network | 0.176 | 0.81 | **97.5 %** |
| **Gradient Boosting (raw + physics)** | **0.140** | **0.88** | 90 % |

- **−44 % Brier** versus the baseline; physics features alone take gradient boosting from 0.192 to 0.144.
- *Pair accuracy*: share of aircraft for which the model ranks the corrosion month above the healthy month 24 months earlier. The PGNN, which encodes this constraint in its loss, is the most consistent.
- Final deployable model (no delivery-date feature, shrinkage-calibrated): **OOF Brier 0.149**.

Full metrics: [`outputs/notebook/`](outputs/notebook/) and [`outputs/final/full_submission_validation.json`](outputs/final/full_submission_validation.json).

## The problem

- **Train**: 758 aircraft (delivered 2015–2024) with monthly histories and the date corrosion was first observed.
- **Test**: 142 aircraft delivered in 2014, no observation date — predict a probability for every month (14,303 rows).
- **Target convention** (Airbus): observation month = 1, the month 24 months earlier = 0. Scored with the Brier score on those reference months only.

## Approach

```mermaid
flowchart LR
    A[Monthly histories] --> B[Cleaning<br/>per-aircraft ffill, clipping]
    B --> C[Physics features<br/>wetness · salt · acid]
    C --> D[Cumulative exposure<br/>per aircraft]
    D --> E[Keep labelled months<br/>0 / 1 pairs]
    E --> F[Grouped CV<br/>model comparison]
    F --> G[Gradient Boosting<br/>+ calibration]
    G --> H[Test predictions]
```

**1. Physics-inspired features.** Atmospheric corrosion needs a wet surface and an aggressive agent:
- `wetness` = parked × humid (above ~65 % RH) × not frozen;
- `salt_stress`, `acid_stress` (SO₂ amplified by ozone), combined into a monthly `physics_dose`;
- **cumulative sums** of these doses over the aircraft's life — the key signal, since damage accumulates.

**2. Leakage-safe validation.** Folds are grouped by aircraft, and all preprocessing statistics (medians, clipping bounds, pollutant scales) are refitted inside each fold.

**3. Physics-Guided Neural Network.** A logistic model on physics features with **positive weights** (more exposure can only raise risk), plus a small MLP residual whose influence is bounded. Its loss adds penalties when the corrosion month is not ranked above the healthy one.

**4. Calibration.** Probabilities are shrunk towards 0.5 with a factor tuned on out-of-fold predictions (Brier is harsh on confident mistakes).

Details and diagrams: [`Docs/Architecture.md`](Docs/Architecture.md).

## Repository

```text
src/
  features.py   data loading, labels, preprocessing, feature engineering
  models.py     HistoryFeatureBuilder, baselines, gradient boosting, PGNN, calibration
  train.py      cross-validation, model comparison, submission
tests/          data-contract tests (pytest)
input/          challenge CSV files
outputs/        metrics (JSON) and calibration plot
Docs/           architecture and notes
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                       # data-contract checks
python src/train.py --stage analysis      # compare models  -> outputs/notebook/
python src/train.py --stage submission    # final model     -> outputs/final/
```

The challenge CSV files go in `input/` (`corrosions_training.csv`, `environment_training.csv`, `environment_test.csv`, `sample_submission.csv`).

## Stack

Python · pandas · NumPy · scikit-learn · PyTorch · matplotlib · pytest

## Author

**Soufiane Ait Abbou** — engineering student (2nd year), École des Ponts ParisTech.

*Competition project: results are not an operational aircraft-safety system.*

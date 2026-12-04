# Architecture

A short tour of how the pipeline turns raw monthly histories into a corrosion probability.

## 1. Pipeline at a glance

```mermaid
flowchart LR
    C[corrosions_training.csv<br/>1 row / aircraft] --> L[Labels<br/>obs. month = 1<br/>24 months before = 0]
    E[environment_*.csv<br/>1 row / aircraft / month] --> P[Cleaning<br/>ffill, median, clipping]
    P --> F[Physics features<br/>+ cumulative sums]
    F --> J{Join on<br/>aircraft, month}
    L --> J
    J --> D[Training set<br/>1,270 rows]
    D --> CV[Grouped 5-fold CV<br/>by aircraft]
    CV --> M[Model comparison]
    M --> B[Gradient Boosting<br/>+ shrinkage calibration]
    B --> S[Submission<br/>14,303 test rows]
```

Features are computed on **every month** of history first, so cumulative sums are correct; only then are the two labelled months per aircraft kept.

## 2. Code layout

```mermaid
flowchart TB
    subgraph FEAT["features.py — stateless functions"]
        F1[load / reconstruct_labels]
        F2[ffill, impute, clip]
        F3[add_wetness, add_stress_features,<br/>add_cumulative_features, ...]
        F4[select_labeled, pair helpers]
    end
    subgraph MOD["models.py — classes"]
        M1[HistoryFeatureBuilder<br/>fit on train aircraft only]
        M2[Constant / Logistic /<br/>GradientBoosting models]
        M3[PhysicsGuidedNet + PGNNModel]
        M4[ProbabilityShrinker]
    end
    subgraph TRN["train.py — entry point"]
        T1["--stage analysis"]
        T2["--stage submission"]
    end
    F2 & F3 --> M1
    M1 & M2 & M3 & M4 --> T1 & T2
    F1 & F4 --> T1 & T2
```

## 3. Physics-inspired features

```mermaid
flowchart LR
    PK[parking time] --> W[wetness]
    RH[humidity > ~65 %] --> W
    T[temperature > 0 °C] --> W
    SALT[sea salt x3 sizes] --> SI[salt_index]
    W --> SS[salt_stress]
    SI --> SS
    W --> AS[acid_stress]
    SO2[SO₂] --> AS
    O3[ozone] --> AS
    SS --> PD[physics_dose]
    AS --> PD
    W & SS & AS & PD --> CUM["cumulative_*<br/>running sum per aircraft"]
```

| Feature | Formula (simplified) | Meaning |
|---|---|---|
| `wetness` | parking × σ(humidity) × σ(temperature) | metal surface is wet |
| `salt_stress` | wetness × √salt_index | wet + sea salt |
| `acid_stress` | wetness × SO₂ × (1 + O₃) | wet + acid, ozone as amplifier |
| `physics_dose` | salt_stress × (1 + acid_stress) | monthly aggression |
| `cumulative_*` | Σ from first month to current month | damage accumulated over time |

## 4. Physics-Guided Neural Network

```mermaid
flowchart LR
    X[47 features] --> SEL[12 physics features]
    SEL --> PS["Σ softplus(w) · x<br/>(weights > 0: monotone)"]
    X --> MLP[MLP 47 → 16 → 1]
    MLP --> RS["× 0.25·σ(r)<br/>(bounded residual)"]
    B[intercept] --> SUM((+))
    PS --> SUM
    RS --> SUM
    SUM --> SIG[sigmoid] --> P[corrosion probability]
```

Loss = Brier + 0.01·residual² + 0.5·(pair inversion)² + 0.1·(pair margin < 0.15)².

## 5. Validation

- `StratifiedGroupKFold`, 5 folds: an aircraft is never in both train and validation.
- The feature builder is refitted inside each fold (no leakage of medians / clipping bounds).
- Metrics: Brier (primary), ROC-AUC, log-loss, calibration curve, and **pair accuracy** (share of aircraft where P(observation) > P(24 months before)).

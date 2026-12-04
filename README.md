# Aircraft Corrosion Risk Prediction — HACKS 2026 (IBM × Airbus)

Predicting the probability that an inspection finds corrosion on an aircraft from its **monthly ground-exposure history**. The approach combines **physics-inspired feature engineering**, leakage-safe validation and a **physics-guided neural network**. It was built during the HACKS 2026 hackathon. Our team was the second on the public leaderboard, and the first on the private one.

> What I learned along the way, from cumulative features to physics-guided networks: [**What_I_Learned!.md**](What_I_Learned!.md)

## 1. Data

| File | Granularity | Content |
|---|---|---|
| `environment_training.csv` | 1 row per aircraft × month | ~33 variables for **758 aircraft** delivered 2015–2024 |
| `corrosions_training.csv` | 1 row per aircraft | date corrosion was **first observed**, delivery year / month |
| `environment_test.csv` | 1 row per aircraft × month | same variables for **142 aircraft** delivered in 2014, no observation date |

The environmental variables fall into four groups:
- **operations**: parking minutes per month;
- **airport weather (METAR)**: temperature, relative humidity, dew point, wind, visibility, precipitation;
- **aerosols**: sea salt (3 particle sizes), dust, black carbon, organic matter, sulphate;
- **gaseous pollutants**: SO₂, O₃, NO, NO₂, CO, HNO₃, formaldehyde, etc.

## 2. Objective

Predict a calibrated `corrosion_risk` ∈ [0, 1] for **every month of every test aircraft** (14,303 rows).

The target follows the Airbus convention. For each aircraft:
- the **observation month** has `corrosion_risk = 1`;
- the month **24 months earlier** has `corrosion_risk = 0`.

Only these two reference months are scored, using the **Brier score**:

$$\text{Brier} = \frac{1}{N}\sum_i (p_i - y_i)^2$$

A constant 0.5 prediction scores 0.25.

## 3. Approach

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

### 3.1 Labels
Each observation date becomes two rows, (aircraft, observation month, 1) and (aircraft, month − 24, 0). A row is kept only if that month exists in the history. This gives **1,270 labelled rows for 699 aircraft**: 571 aircraft have a full pair, 128 have a single row.

### 3.2 Preprocessing
Histories are sorted by aircraft and month. Missing values are forward-filled **within each aircraft**, and any value still missing takes the training median. Every variable is then clipped to its [0.5 %, 99.5 %] training quantiles.

All of these statistics are learned on training aircraft only (`HistoryFeatureBuilder.fit`).

### 3.3 Physics-inspired features
Atmospheric corrosion needs a **wet surface** and an **aggressive agent**, and the damage **accumulates**. The features below are computed for every month $t$ of every aircraft. The notation is:
- $\sigma$ is the logistic function;
- $\tilde{c} = \log(1 + c / \text{median}(c))$ is a pollutant concentration put on a common scale.

| Feature | Expression | Meaning |
|---|---|---|
| `parking_fraction` | $f_t = \text{clip}\left(\dfrac{\text{parking minutes}}{\text{minutes in month}}, 0, 1\right)$ | share of the month on the ground |
| `wetness` | $W_t = f_t \cdot \sigma\left(\dfrac{RH_t - 65}{10}\right) \cdot \sigma\left(\dfrac{T_t}{5}\right)$ | parked × humid (critical RH ≈ 65 %) × not frozen |
| `salt_index` | $S_t = \sum_{k=1}^{3} \tilde{s}_{k,t}$ | sea salt over 3 particle sizes |
| `salt_stress` | $SS_t = W_t \cdot \sqrt{S_t}$ | wet + salt, with diminishing returns |
| `acid_stress` | $AS_t = W_t \cdot \widetilde{SO_2}_t \cdot (1 + \tilde{O}_{3,t})$ | wet + acid, ozone as an amplifier |
| `physics_dose` | $D_t = SS_t \cdot (1 + AS_t)$ | monthly aggression |
| `cumulative_*` | $C_t(X) = \sum_{\tau \le t} X_\tau$ for $X \in \lbrace W, SS, AS, D \rbrace$ | **damage accumulated over the aircraft's life** |
| `history_coverage_months` | number of months observed so far | exposure duration |
| `month_sin`, `month_cos` | $\sin(2\pi m/12)$, $\cos(2\pi m/12)$ | seasonality |

The cumulative sums are the key signal. Both months of a pair often have similar weather, but the observation month always carries **24 more months of exposure**. Features are therefore computed on the full history *before* the labelled months are selected.

### 3.4 Validation
- `StratifiedGroupKFold` with 5 folds: an aircraft never appears in both training and validation.
- The feature builder is refitted inside each fold, so medians, clipping bounds and pollutant scales never leak.
- Metrics: Brier (primary), ROC-AUC, log-loss, calibration curve, and **pair accuracy**, the share of aircraft where $p(\text{observation}) > p(\text{24 months before})$.

### 3.5 First model: Gradient Boosting

The first model is a histogram gradient boosting classifier (250 trees, at most 15 leaves each) trained on the raw and physics features. It is a standard model: the physics only enters through the features. Its probabilities are then shrunk slightly towards 0.5 to correct over-confidence.

### 3.6 Physics-Guided Neural Network (PGNN)

**Why this model?** With only ~1,000 training rows, a plain neural network would overfit and could learn physically absurd rules, such as "more sea salt means less corrosion". The PGNN is built so that **physics drives the prediction**. A small neural network is only allowed to *correct* what the physics misses, and the loss makes the model respect the physical reasoning behind the target.

#### Structure

```mermaid
flowchart LR
    X["47 scaled features x̃"] --> SEL["select the 12<br/>physics features"]
    SEL --> PS["physics score<br/>Σ softplus(θⱼ)·x̃ⱼ<br/>(positive weights)"]
    X --> L1["Linear 47 → 16"] --> TH["tanh"] --> DO["dropout 0.1"] --> L2["Linear 16 → 1"]
    L2 --> SC["× α = 0.25·σ(ρ)<br/>(volume knob ≤ 0.25)"]
    B["intercept b"] --> SUM(("+"))
    PS --> SUM
    SC --> SUM
    SUM --> SIG["sigmoid"] --> P["p = corrosion probability"]
```

The two branches are defined in [`src/models.py`](src/models.py):

```python
class PhysicsGuidedNet(nn.Module):
    def __init__(self, n_features: int, physics_indices: list[int]) -> None:
        super().__init__()
        # Positions of the 12 physics columns among the 47 inputs (stored, not learned)
        self.register_buffer("physics_indices", torch.tensor(physics_indices, dtype=torch.long))

        # Physics branch: one weight per physics feature, made positive by softplus
        self.physics_weights_raw = nn.Parameter(torch.full((len(physics_indices),), -1.0))
        self.intercept = nn.Parameter(torch.tensor(0.0))

        # Residual branch: a small MLP (one hidden layer of 16 neurons)...
        self.residual = nn.Sequential(
            nn.Linear(n_features, 16),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )
        # ...whose influence is capped by a learned "volume knob" in (0, 0.25)
        self.residual_scale_raw = nn.Parameter(torch.tensor(-2.0))
```

That is 799 trainable parameters in total: 12 physics weights, 1 intercept, 1 scale, and 785 in the MLP.

#### Forward

$$z = \underbrace{b}_{\text{baseline}} + \underbrace{\sum_{j \in \Phi} \mathrm{softplus}(\theta_j)\,\tilde{x}_j}_{\text{physics score}} + \underbrace{\alpha\, r(\tilde{x})}_{\text{neural correction}}, \qquad p = \sigma(z)$$

- **Physics score**: a weighted sum of the 12 physics features $\Phi$. Because $\mathrm{softplus} > 0$, more exposure can only *increase* the risk.
- **Neural correction**: the MLP $r$ (47 → 16 → 1) sees all features and corrects what the physics misses. Its weight $\alpha = 0.25\,\sigma(\rho)$ stays below 0.25 and starts near 0.03, so physics drives the prediction.
- **Baseline** $b$: the log-odds of a typical aircraft-month, i.e. where the dose-response curve switches from healthy to corroded.

#### Loss

With the pair margin $m_k = p_k^{\text{obs}} - p_k^{-24}$ for each aircraft $k$ (bars denote averages over rows or pairs):

$$\mathcal{L} = \underbrace{\overline{(p - y)^2}}_{\text{Brier}} + 0.01\,\underbrace{\overline{(\alpha r)^2}}_{\text{small correction}} + 0.5\,\underbrace{\overline{\max(0, -m_k)^2}}_{\text{corrosion does not regress}} + 0.1\,\underbrace{\overline{\max(0,\ 0.15 - m_k)^2}}_{\text{clear margin}}$$

The last two terms turn a physical fact into penalties: damage only accumulates, so the observation month must score clearly above the month 24 months earlier. The network is trained with AdamW and early stopping on the validation Brier.

This design pays off on physical consistency: the PGNN ranks the corrosion month above the healthy month for **97.5 % of aircraft**, the best of all models.

## 4. Results

Grouped 5-fold cross-validation on 1,270 labelled rows (699 aircraft):

| Model | Brier ↓ | ROC-AUC ↑ | Pair accuracy ↑ |
|---|---|---|---|
| Constant baseline | 0.250 | 0.49 | — |
| Logistic regression (raw features) | 0.219 | 0.71 | 72 % |
| Logistic regression (raw + physics) | 0.176 | 0.81 | 96 % |
| Physics-Guided Neural Network | 0.176 | 0.81 | **97.5 %** |
| **Gradient Boosting (raw + physics)** | **0.140** | **0.88** | 90 % |

- Gradient boosting reaches a **44 % lower Brier** than the baseline.
- The PGNN, which encodes the pair constraint in its loss, gives the most physically consistent ranking.
- The final deployable model drops the delivery-date feature, which is unavailable for test aircraft, and is shrinkage-calibrated: **OOF Brier 0.149**.

Full metrics are in [`output/notebook/`](output/notebook/) and [`output/final/full_submission_validation.json`](output/final/full_submission_validation.json). Architecture diagrams are in [`Architecture.md`](Architecture.md).

## 5. Repository

```text
src/
  features.py      data loading, labels, preprocessing, feature engineering
  models.py        HistoryFeatureBuilder, baselines, gradient boosting, PGNN, calibration
  train.py         cross-validation, model comparison, submission (--stage analysis | submission)
input/             challenge CSV files
output/            metrics (JSON) and calibration plot
Architecture.md    pipeline, code and model diagrams
What_I_Learned!.md what I learned during this project
```

*Competition project: the results are not an operational aircraft-safety system.*

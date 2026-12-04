# Aircraft Corrosion Risk Prediction — HACKS 2026 (IBM × Airbus)

Predicting the probability that an inspection finds corrosion on an aircraft from its **monthly ground-exposure history**. The approach combines **physics-inspired feature engineering**, leakage-safe validation and a **physics-guided neural network**. It was built during the HACKS 2026 hackathon. Our team was the second on the public leaderboard, and the first on the private one.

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

### 3.5 Gradient Boosting (final model)

**Forward.** The model is an additive ensemble of $M = 250$ regression trees, each with at most 15 leaves, and a learning rate $\eta = 0.04$. For an input $x$ (33 raw features, 2 calendar features and 11 physics features):

$$F(x) = F_0 + \eta \sum_{m=1}^{M} f_m(x), \qquad p(x) = \sigma\big(F(x)\big)$$

**Loss.** Each tree $f_m$ is fitted to the gradient and Hessian of the binary log-loss. Its leaf values are regularised by an L2 penalty ($\lambda = 2$):

$$\mathcal{L}_{GB} = -\frac{1}{N}\sum_i \big[y_i \log p_i + (1-y_i)\log(1-p_i)\big], \qquad w_{\text{leaf}} = -\frac{\sum_{i \in \text{leaf}} g_i}{\sum_{i \in \text{leaf}} h_i + \lambda}$$

Gradient boosting has no physics in its loss: **the physics enters through the features**. On their own, the physics features take it from a Brier of 0.192 to 0.144.

**Calibration.** The out-of-fold probabilities are slightly over-confident. They are shrunk towards 0.5, with $s$ chosen on out-of-fold predictions to minimise the Brier score:

$$p' = 0.5 + s\,(p - 0.5)$$

The optimum is $s_{\text{opt}} = 0.89$, which brings the OOF Brier from 0.1502 to 0.1487.

### 3.6 Physics-Guided Neural Network (PGNN)

**Forward.** The network adds a monotone physics term to a small, bounded neural correction. Let $\tilde{x}$ be the robust-scaled features (47 columns) and $\Phi$ the 12 physics columns:

$$z = b + \underbrace{\sum_{j \in \Phi} \operatorname{softplus}(\theta_j)\,\tilde{x}_j}_{\text{physics score, weights } > 0} + \underbrace{\alpha \, r(\tilde{x})}_{\text{bounded residual}}, \qquad p = \sigma(z)$$

$$r(\tilde{x}) = W_2\,\operatorname{dropout}\big(\tanh(W_1 \tilde{x} + b_1)\big) + b_2 \quad (47 \to 16 \to 1), \qquad \alpha = 0.25\,\sigma(\rho) \in (0, 0.25)$$

- $\operatorname{softplus}(\theta) > 0$ forces **monotonicity**: more wetness, salt, acid or cumulative dose can only increase the risk.
- $\alpha$ caps the influence of the MLP. It starts near 0.03, so the physics term drives the prediction and the MLP only corrects what the physics misses.
- $b$ is the baseline log-odds of a median aircraft-month, i.e. the position of the dose-response threshold.

**Loss.** For each aircraft $k$ with a full pair, let $m_k = p_k^{\text{obs}} - p_k^{-24}$ be its pair margin, over $P$ such aircraft. The loss is:

$$\mathcal{L}_{PGNN} = \underbrace{\frac{1}{N}\sum_i (p_i - y_i)^2}_{\text{Brier}} + 0.01\,\underbrace{\frac{1}{N}\sum_i \big(\alpha\, r_i\big)^2}_{\text{small residual}} + 0.5\,\underbrace{\frac{1}{P}\sum_k \max(0, -m_k)^2}_{\text{corrosion does not regress}} + 0.1\,\underbrace{\frac{1}{P}\sum_k \max(0,\, 0.15 - m_k)^2}_{\text{clear margin between the two months}}$$

The network is trained with AdamW (learning rate $3\cdot10^{-3}$, weight decay $10^{-4}$) and gradient clipping, with early stopping on the validation Brier.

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
```

*Competition project: the results are not an operational aircraft-safety system.*

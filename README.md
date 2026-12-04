# Aircraft Corrosion Risk Prediction — HACKS 2026 (IBM × Airbus)

Predicting the probability that an inspection finds corrosion on an aircraft from its **monthly ground-exposure history**. The approach combines **physics-inspired feature engineering**, leakage-safe validation and a **physics-guided neural network**. It was built during the HACKS 2026 hackathon. Our team was the second on the public leaderboard, and the first on the private one.

> What I learned along the way, from cumulative features to physics-guided networks: [**LEARNINGS.md**](LEARNINGS.md)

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

#### Forward, step by step

Let $\tilde{x}$ be one aircraft-month, i.e. its 47 features after robust scaling (the median maps to 0). Let $\Phi$ be the set of the 12 physics features.

**Step 1: physics score.** This is a weighted sum of the physics features. Each weight goes through $\mathrm{softplus}(\theta) = \log(1 + e^\theta)$, which is **always positive**:

$$s_{\text{phys}} = \sum_{j \in \Phi} \mathrm{softplus}(\theta_j)\,\tilde{x}_j$$

More wetness, salt, acid or cumulative dose can therefore only *increase* the risk. The model learns *how much* each factor matters, never the sign. The weights start at $\mathrm{softplus}(-1) \approx 0.31$.

**Step 2: neural correction.** A small MLP sees all 47 features, including those absent from the physics formula (dust, NO₂, CO…). It outputs one number:

$$r(\tilde{x}) = W_2\,\mathrm{dropout}\big(\tanh(W_1 \tilde{x} + b_1)\big) + b_2 \qquad (47 \to 16 \to 1)$$

**Step 3: cap the correction.** The correction is multiplied by a learned factor that can never exceed 0.25:

$$\alpha = 0.25\,\sigma(\rho) \in (0,\ 0.25)$$

It starts at $0.25\,\sigma(-2) \approx 0.03$, which means the network is almost muted at first. It only "turns the volume up" if that really helps.

**Step 4: add the evidence and convert to a probability.** In logit space, contributions simply add up:

$$z = \underbrace{b}_{\text{baseline}} + \underbrace{s_{\text{phys}}}_{\text{physics}} + \underbrace{\alpha\, r(\tilde{x})}_{\text{small correction}}, \qquad p = \sigma(z) = \frac{1}{1+e^{-z}}$$

The intercept $b$ is the log-odds of a typical (median) aircraft-month: it sets *where* the dose-response S-curve switches from "healthy" to "corroded". Overall, $p = \sigma(z)$ behaves like a **dose-response curve**. It stays low while little damage has accumulated, rises around a threshold, then saturates.

#### Loss, term by term

The loss has four terms. Each one encodes something we know about the problem.

**1. Brier score: be accurate.** This is the competition metric itself:

$$\mathcal{L}_1 = \frac{1}{N}\sum_i (p_i - y_i)^2$$

**2. Keep the correction small.** This term penalises large neural corrections, which is a second safeguard on top of $\alpha$:

$$\mathcal{L}_2 = \frac{1}{N}\sum_i \big(\alpha\, r(\tilde{x}_i)\big)^2$$

**3. Corrosion does not regress.** For each aircraft $k$ that has both labels, define the **pair margin**:

$$m_k = p_k^{\text{observation}} - p_k^{\text{24 months before}}$$

Physically, $m_k$ must be positive, since damage only accumulates. This term is zero when $m_k \ge 0$ and grows quadratically otherwise:

$$\mathcal{L}_3 = \frac{1}{P}\sum_k \max(0,\ -m_k)^2$$

**4. Separate the two months clearly.** Being merely "above" is not enough. We want a margin of at least 0.15:

$$\mathcal{L}_4 = \frac{1}{P}\sum_k \max(0,\ 0.15 - m_k)^2$$

For example, if a pair is predicted at 0.60 (24 months before) and 0.50 (observation), the margin is $m = -0.10$. Then $\mathcal{L}_3 = 0.01$ and $\mathcal{L}_4 = 0.0625$, so the inversion is punished twice.

**Total.**

$$\mathcal{L}_{PGNN} = \mathcal{L}_1 + 0.01\,\mathcal{L}_2 + 0.5\,\mathcal{L}_3 + 0.1\,\mathcal{L}_4$$

**Training.** The network is trained with AdamW (learning rate $3\cdot10^{-3}$, weight decay $10^{-4}$) and gradient clipping, for up to 300 epochs. Early stopping (patience 35) keeps the epoch with the best validation Brier.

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
LEARNINGS.md       what I learned during this project
```

*Competition project: the results are not an operational aircraft-safety system.*

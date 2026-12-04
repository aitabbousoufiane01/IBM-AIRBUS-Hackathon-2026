# What I learned during HACKS 2026 !

This hackathon was one of the most formative experiences I have had so far. We started from a real industrial question: *when does an aircraft start to corrode?* We ended up **first on the private leaderboard** (second on the public one). Along the way, I learned things I am genuinely excited about.

---

> [!IMPORTANT]
> ### Physics-informed neural networks, round two
> This was my **second time working with physics-informed neural networks**.
>
> The first was my **first-year project at École des Ponts ParisTech, in collaboration with the CERMICS lab**. We approximated the solutions of **differential equations** using **variational theory and PINNs (Physics-Informed Neural Networks)**. That project gave me the core idea: a neural network becomes much more trustworthy when the physics is built into it instead of being left for it to discover.
>
> HACKS 2026 let me take that idea much further, on real, noisy, industrial data.

### What was different, and more advanced, this time

In the CERMICS project, the physics lived **in the loss**: the network was trained to satisfy an equation. This time, I put physics **into the architecture itself** as well as into the loss:

- **Structure that enforces physics.** Every physics weight goes through a `softplus`, so it can never be negative. The model *cannot* learn that more salt or more humidity reduces corrosion: it is impossible by construction, not just discouraged.
- **A neural network on a leash.** The MLP only produces a *residual correction*. A learned "volume knob" caps its influence at 0.25, and it starts almost muted (≈ 0.03). Physics speaks first, and the network only nuances.
- **A composite loss.** Instead of a single objective, the loss balances four terms:
  - accuracy (Brier);
  - a small residual;
  - *corrosion does not regress*;
  - *the two months of a pair must be clearly separated*.

  The idea behind every composite of the loss gave me a very instructive way of thinking, and new tricks to come up with interesting loss functions depending on the problem. For exemple, the "corrosion does not regress" composite made the PGNN ranks the corrosion month above the healthy month for **97.5 % of aircraft**, the most physically consistent of all our models. It is very satisfying to watch the physics show up in the metrics.

---

## Cumulative features: a first for me

This was the first time I engineered **cumulative features**, and it completely changed how I think about time series.

The two labelled months of an aircraft (24 months apart) often have very similar weather, so looking at a single month is almost useless. What really distinguishes them is **everything that happened before**. By computing a running sum of a monthly "corrosion dose" (wetness × salt × acid) for each aircraft, I could fit a whole life of exposure into **a single number per row**. That one idea took gradient boosting from a Brier of 0.192 to 0.144.

Things I will remember:
- **Order matters.** Features must be computed on the *full* monthly history *before* keeping the labelled rows. Otherwise the cumulative sums are wrong.
- **A sum forgets *when*.** Two years of sea air at the start or at the end of a life give the same total. A natural next step would be rolling windows (exposure over the last 12 or 24 months).

## Physics-inspired feature engineering

This was one of the hardest parts. This was the first hackathon that taught me that it is very necessary to use research papers to construct interesting features. We spend an hour looking for relations between the raw initial features and corrosion to come up with the efficient physics features.

## Rigorous validation

- **Group by aircraft.** If the healthy month of an aircraft is in training and its corrosion month in validation, the model "recognises" the aircraft and the score is too good to be true.
- **No leakage through preprocessing.** Medians, clipping bounds and scales are refitted inside each fold.
- **Calibration matters.** The Brier score punishes confident mistakes very hard. A simple shrinkage towards 0.5, tuned on out-of-fold predictions, gave a free improvement.
- **Trust your validation, not the public leaderboard.** We finished second on the public leaderboard and **first on the private one**, which confirmed that a robust, honest validation beats chasing the public score.







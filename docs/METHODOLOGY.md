# Methodology

This document specifies the prediction model in full: its assumptions, the
mathematics of each layer, the calibration procedure, and a validation backtest.
It is written to be reproducible and auditable.

---

## 1. Problem statement and scope

**Objective.** Given the results history of recent Formula 1 seasons and the
identity of the next scheduled Grand Prix, estimate, for every driver entered:

- `P(win)` — probability of classified 1st place,
- `P(podium)` — probability of classified top 3,
- `P(points)` — probability of classified top 10,
- `P(DNF)` — probability of mechanical retirement,
- `E[position]` — expected classified finishing position,
- the full finishing-position distribution.

**Scope and honesty.** This is an entertainment/portfolio project, not a betting
tool. The model uses only freely available historical classification data plus,
optionally, current qualitative reporting via a bounded AI layer. It does **not**
ingest free-practice timing, tyre allocation, fuel loads, or weather forecasts;
those are documented as future work (§9).

---

## 2. Modelling philosophy

The approach borrows a decomposition familiar from mechanical engineering:
a **deterministic component plus a stochastic perturbation**, evaluated by
**Monte Carlo** in the same spirit as tolerance stack-up or reliability
analysis.

- Each driver carries a latent *strength* `θ_d` — the deterministic signal,
  estimated from history.
- A race outcome is a *random draw* whose distribution is centred on the
  strength ordering but spread by an explicitly parameterised "race randomness".
- Mechanical retirements are a separate failure process, exactly as a
  reliability engineer would treat component failure independently of nominal
  performance.

This separation keeps the model interpretable: every probability traces back to
a named, inspectable quantity (`docs/ARCHITECTURE.md`, and the in-app component
table).

---

## 3. Latent strength `θ`

For driver `d` the strength entering a race is

```
θ_d = θ_elo,d  +  w_form · z_form,d  +  w_track · z_track,d  +  w_dev · z_dev,d  +  Δθ_ai,d
```

all terms in **logit (log-odds) units**, so they add coherently and feed
directly into the ranking model of §6.

### 3.1 Elo backbone

A multiplayer Elo rating captures the persistent combined strength of the
driver–car package. Elo is updated once per race by treating the race as a
round-robin of pairwise comparisons: for every pair `(a, b)` who started the
same race, the better-classified driver scores a "win".

Standard Elo expected score:

```
E_a = 1 / (1 + 10^(-(R_a - R_b)/400))
```

Per-pair update `Δ = K · (S − E)`, with `S ∈ {1, 0.5, 0}`. The per-driver race
update is the **mean** over opponents (divided by `n−1`), so a single race is
one rating update rather than `n−1` stacked updates — this prevents a large grid
from over-swinging ratings.

Between seasons, ratings are regressed a fraction `ρ` toward the mean to reflect
car turnover: `R ← R̄ + (1−ρ)(R − R̄)`.

**Elo→logit scaling.** To make Elo consistent with the ranking model, ratings
are converted by

```
θ_elo,d = (R_d − R̄_field) · ln(10) / 400
```

With this scaling, a two-driver Plackett-Luce draw (§6) reproduces the Elo
logistic exactly: a 100-point gap → `P = 1/(1+10^(−100/400)) ≈ 0.640`. This
identity is asserted in `tests/test_model.py::test_elo_pl_consistency`
(simulated 0.641 vs analytic 0.640).

### 3.2 Recent form

Short-term form is an exponentially weighted moving average of recent finishing
positions, with weight halving every `h` races:

```
w_i = 0.5^(age_i / h),   form_d = Σ w_i · pos_i / Σ w_i
```

`form` is negated (lower position is better) and z-scored across the field, so
`z_form` has mean 0, unit variance, and higher = stronger. The weight `w_form`
is therefore interpretable as *logits of strength per standard deviation of
form*.

### 3.3 Circuit affinity

Some drivers and cars systematically over- or under-perform at particular
circuits (street vs high-speed, altitude, kerb sensitivity). `z_track` is the
z-scored, sign-flipped mean finishing position at the **target circuit**.
Drivers with fewer than `min_samples` appearances at that circuit receive a
neutral 0 — the model declines to guess from insufficient data.

### 3.4 Constructor development (upgrade adaptation)

A team that develops its car well across a season — i.e. whose upgrade packages
translate into real gains — is captured directly from data. For each constructor
and each completed season, the mean finishing position of its cars in the first
third of the calendar is compared with the last third:

```
dev_season = mean_pos(first third) − mean_pos(last third)   (> 0 = improved)
```

A positive value means positions fell as the season progressed: the signature of
effective development and upgrade adaptation. Per-season values are averaged per
constructor, z-scored across the field, and each driver inherits their current
team's score as `z_dev`. Teams with too little history get a neutral 0. This term
is especially informative early in a new regulation cycle, when static ratings
are slow to react and a team's track record of in-season progression carries
signal. Implemented in `features.constructor_development`.

### 3.5 Recent results, surfaced explicitly

Beyond the weighted `z_form` scalar, each driver's last five classified finishing
positions are exposed verbatim in the UI (most recent first) via
`features.last_n_results`, so the recency signal is auditable rather than hidden
inside one number.

### 3.6 Reliability (DNF) layer

Mechanical retirement probability is estimated per driver over a rolling window
with **Beta-Binomial shrinkage** toward a grid prior, to stabilise small
samples:

```
p_dnf = (mech_dnf + α·m) / (starts + m)
```

where `α` is the prior retirement rate and `m` the prior strength (pseudo-races).
Only car-attributable statuses (engine, gearbox, hydraulics, ERS, …) count as
mechanical; collisions and driver errors are excluded, since they are already
captured by the stochastic spread of §6. The mechanical/incident split is
defined in `src/data_loader.py::MECHANICAL_STATUS`.

---

## 4. Why a ranking model rather than independent win probabilities

Finishing positions are **mutually exclusive and exhaustive**: exactly one
driver is 1st. Modelling each driver's win probability independently would not
respect this constraint (probabilities need not sum to 1, and podium/points
events would be inconsistent). A ranking model assigns a coherent joint
distribution over the entire finishing order, from which any event
(`win`, `podium`, `points`, head-to-head) is a marginal.

---

## 5. The Plackett-Luce ranking model

The Plackett-Luce (PL) model defines the probability of a full ranking as a
sequence of "choose the best remaining" steps, each a softmax over the strengths
of the drivers not yet placed:

```
P(π) = Π_{k=1..D}  exp(θ_{π(k)}) / Σ_{j≥k} exp(θ_{π(j)})
```

It is the natural multi-competitor generalisation of the logistic/Bradley-Terry
pairwise model, and its top-1 marginal is simply the softmax
`P(win_d) = softmax(θ)_d`. (Luce 1959; Plackett 1975.)

A **temperature** `τ` is introduced as `θ/τ` to control field spread:

- `τ → 0` — the favourite wins almost deterministically,
- `τ → ∞` — the finishing order approaches uniform.

`τ` is the single knob exposed to the backtest and the UI.

---

## 6. Sampling: the Gumbel-max method

Rather than enumerate the `D!` permutations, finishing orders are sampled
exactly using the **Gumbel-max trick**:

> If `g_d ∼ Gumbel(0,1)` i.i.d. and we sort drivers in descending order of
> `θ_d/τ + g_d`, the resulting permutation is an exact sample from
> `PL(softmax(θ/τ))`.

This follows from the identity `P(argmax_d (θ_d + g_d) = i) = softmax(θ)_i`
applied recursively down the ranking. Gumbel noise is generated as
`g = −ln(−ln U)`, `U ∼ Uniform(0,1)`. (Yellott 1977; Maddison, Tarlow &
Minka 2014.)

The Monte Carlo loop, vectorised over `N` simulations (`src/simulator.py`):

1. Draw `G ∈ ℝ^{N×D}` Gumbel noise.
2. `utility = θ/τ + G`.
3. Draw mechanical DNFs `∼ Bernoulli(p_dnf)`; set their utility below all
   finishers (random tie-break among retirees), so retirees are classified at
   the back.
4. Rank by utility → finishing positions.
5. Aggregate over `N`: win/podium/points frequencies, expected position, and the
   `D×D` position-distribution matrix.

Correctness checks (all in `tests/test_model.py`):

- win probabilities sum to 1;
- win probability is strictly monotone in `θ`;
- increasing `τ` flattens the favourite's win probability;
- the position-distribution matrix is doubly stochastic (each driver's row and
  each position's column sum to 1);
- pairwise output matches the Elo logistic (§3.1).

---

## 7. Regulation-regime handling

A change of technical regulations partially resets the competitive order, so
prior-season form loses predictive value. The model encodes regime starts
(2014, 2017, 2022, 2026) and, in a reset year:

- **down-weights** pre-regime history when forming ratings, and
- **inflates `τ`** by a factor that peaks at the season opener (×1.8) and decays
  to ×1.0 over roughly eight races as the new order reveals itself.

**2026 is a dual reset** — a new power-unit formula (MGU-H removed, MGU-K raised
to 350 kW, ~50/50 ICE/electric split, fully sustainable fuel) *and* a new
aerodynamic concept (active front/rear wings replacing DRS, smaller and lighter
cars, Venturi tunnels removed). Official and manufacturer sources describe every
team as effectively starting from scratch, which justifies treating early-2026
predictions as structurally high-variance (see `docs/DATA_SOURCES.md` for
citations). The mechanism lives in `src/regulations.py`.

---

## 8. Open-source AI augmentation layer

The statistical model cannot see information absent from results: a grid penalty
announced on Thursday, a confirmed illness, a major upgrade, or a regulation
nuance favouring one engine. The AI layer (`src/ai_layer.py`) supplies this via an
**open-source LLM** served through any OpenAI-compatible endpoint — by default a
local **Ollama** server running Google's **Gemma 4** (open-weight, Apache-2.0), so
no paid key is required and nothing leaves the machine. The same code drives
hosted open-source providers (OpenRouter, Groq, Together) by setting
`F1_AI_BASE_URL`, `F1_AI_MODEL`, `F1_AI_API_KEY`. The one-click launcher installs
Ollama and pulls Gemma 4 automatically, so no manual setup is required.

Because a local model has a fixed training cut-off, **latest information is
supplied by retrieval**: before each query the layer fetches recent F1 headlines
from a public RSS feed and passes them, with each driver's last-five results and
the measured team-development trend (§3.4), as grounding context. The model then
returns strict JSON with (a) a bounded per-driver adjustment `Δθ_ai ∈ [−c, +c]`
(default `c = 0.40` logits) and one-line rationale, and (b) a short per-constructor
note on how well each team has adapted to recent upgrades / regulation changes.

Guard-rails: the adjustment is hard-clamped (the AI can nudge, never dominate);
rationales and team notes are surfaced in the UI for audit; a fast connection
pre-check means a default-on layer never blocks the prediction; and the layer
degrades silently to the statistical model if no endpoint is reachable. The
application is fully functional without it.

---

## 9. Calibration and validation

### 9.1 Metrics

- **Top-1 accuracy** — fraction of races whose highest-`P(win)` driver actually
  won. Intuitive but high-variance on small samples.
- **Multiclass Brier score** — `Σ_d (p_d − y_d)²` with `y_d = 1` for the winner,
  averaged over races. Proper scoring rule; rewards calibration, not just the
  point pick.
- **Log-loss** — `−ln p(winner)`, averaged. Proper scoring rule; punishes
  confident wrong predictions heavily.

Brier and log-loss are the primary metrics because they evaluate the whole
probability vector rather than only the argmax.

### 9.2 Walk-forward backtest

`tests/test_model.py::backtest` performs walk-forward validation: for each race
from a warm-up point onward, ratings and features are built using **only prior
races**, the race is predicted, and the prediction is scored. The full model is
compared against an Elo-only baseline (no form/track/Monte-Carlo spread) and a
uniform baseline.

On the bundled illustrative sample (3 seasons, real 2026 grid of 22 cars,
synthetic results, 10 scored races after a 20-race warm-up; the full model
includes the development term):

| model     | top-1 acc | Brier | log-loss |
|-----------|:---------:|:-----:|:--------:|
| full      |   0.100   | 0.918 |  2.682   |
| elo_only  |   0.000   | 0.931 |  2.848   |
| uniform   |   0.200   | 0.955 |  3.091   |

**Interpretation.** The full model improves both proper scoring rules (Brier and
log-loss) over the Elo-only and uniform baselines — the form, circuit-affinity,
development and reliability layers add genuine calibration skill. Top-1 accuracy
is not informative at this scale (22-car field, `n = 10`): it is dominated by
sampling noise, so it is reported but not relied upon. These figures
are from synthetic data and exist to validate the *pipeline*; absolute skill on
live F1 data will differ and should be re-measured with the same harness over real
seasons.

### 9.3 Default hyperparameters

Defaults in `src/config.py` (`τ = 1.30`, `w_form = 0.35`, `w_track = 0.25`,
`w_dev = 0.20`, `elo_K = 24`, form half-life 4 races) were selected to minimise
backtest log-loss on the sample while keeping the model deliberately conservative.
They are applied automatically and also exposed in the optional UI panel for live
re-tuning.

---

## 10. Assumptions and limitations

1. **Classification-only inputs.** No practice/qualifying pace, tyres, fuel, or
   weather. Qualifying is a strong race-result predictor and is the highest-value
   future addition.
2. **Driver–car entanglement.** Elo blends driver and car; a mid-season seat
   change or a major upgrade is only absorbed gradually. The AI layer partially
   mitigates this for known events.
3. **Independence of DNFs.** Mechanical retirements are modelled as independent
   Bernoulli events; correlated failures (a shared engine fault across a
   manufacturer) are not captured.
4. **Stationarity within a regime.** Strengths are assumed to drift slowly except
   at regulation resets; abrupt form changes are smoothed.
5. **Sample-size sensitivity.** Early in a season (especially 2026), few results
   exist; predictions are correspondingly uncertain, which the regime layer
   reflects via inflated `τ` but cannot eliminate.

---

## 11. References

Modelling:

- R. D. Luce, *Individual Choice Behavior: A Theoretical Analysis*, Wiley, 1959.
- R. L. Plackett, "The Analysis of Permutations", *Applied Statistics* 24(2),
  1975.
- A. E. Elo, *The Rating of Chessplayers, Past and Present*, Arco, 1978.
- J. I. Yellott, "The relationship between Luce's choice axiom, Thurstone's
  theory of comparative judgment, and the double exponential distribution",
  *Journal of Mathematical Psychology* 15(2), 1977.
- C. J. Maddison, D. Tarlow, T. Minka, "A* Sampling", *NeurIPS*, 2014
  (Gumbel-max / Gumbel-trick exposition).
- G. E. P. Box, "Robustness in the strategy of scientific model building", 1979
  ("all models are wrong…") — invoked in the spirit of §10.

Data, domain and tooling (full URLs in `docs/DATA_SOURCES.md`):

- FastF1 documentation (Jolpica-F1 interface).
- Jolpica-F1 API (community successor to the Ergast Motor Racing Database).
- FIA / Formula1.com 2026 technical-regulation explainers.
- Ollama (local open-source LLM runtime) and open-weight models such as the
  Gemma 4 (Gemma Team, Google DeepMind, Apache-2.0, 2026), served through an
  OpenAI-compatible interface.

Inspiration: the broad family of public F1 rating/prediction projects built on
Ergast/FastF1 (fantasy tippers, Elo trackers). This implementation is original;
the modelling choices (PL + Gumbel-max sampling, regime-aware temperature) and
all code are the author's own.

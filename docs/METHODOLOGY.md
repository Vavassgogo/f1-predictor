# Methodology

This document sets out how the prediction model works: its assumptions, the
maths behind each layer, how it is calibrated, and a backtest. The aim is for
someone else to be able to follow it and reproduce the numbers.

---

## 1. Problem statement and scope

**Objective.** Given the results history of recent Formula 1 seasons and the
identity of the next scheduled Grand Prix, estimate, for every driver entered:

- `P(win)` — probability of classified 1st place,
- `P(podium)` — probability of classified top 3,
- `P(points)` — probability of classified top 10,
- `P(DNF)` — probability of retirement (any cause: mechanical, accident, collision),
- `E[position]` — expected classified finishing position,
- the full finishing-position distribution.

**Scope.** The model uses only freely available historical classification data
and, optionally, current qualitative reporting through a bounded AI layer. It does
not look at free-practice timing, tyre allocation, fuel loads, or weather
forecasts; those are listed as future work in §10.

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
θ_d = θ_elo,d  +  w_form · z_form,d  +  w_track · z_track,d  +  w_dev · z_dev,d  +  w_quali · z_quali,d  +  w_wet · p_wet · z_wet,d  +  Δθ_ai,d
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

Retirement probability is estimated per driver over a rolling window with
**Beta-Binomial shrinkage** toward a grid prior, to stabilise small samples:

```
p_dnf = (dnf + α·m) / (starts + m)
```

where `α` is the prior retirement rate (default `0.10`, a realistic all-cause rate
for the modern era) and `m` the prior strength (pseudo-races). A retirement is any
non-finish: mechanical failures, accidents, and collisions all count, since all of
them end a driver's race. This is the `dnf` column from `src/data_loader.py`, which
classifies a result as a DNF whenever its status is neither "Finished" nor a
"+N Lap" classification. A finer `mechanical_dnf` flag is also retained (the
`MECHANICAL_STATUS` subset) for separating car reliability from racing incidents,
and the feature falls back to it for older data without a `dnf` column.

Counting only mechanical failures made this term nearly inert, because modern cars
rarely break and almost every driver collapsed onto the same shrunk prior;
including incidents restores genuine per-driver variation.

### 3.7 Qualifying / grid signal

Starting grid position is one of the strongest single predictors of where a car
finishes, so qualifying gets a dedicated term with a deliberately high weight
(`w_quali = 0.45`). It is sourced in priority order:

1. the **actual grid** for the race being predicted, when it is known: either a
   completed race (the grid is in its own results) or an upcoming race whose
   qualifying has already run (fetched via `data_loader.fetch_qualifying_grid`);
2. otherwise the driver's **recent qualifying pace**, the mean grid slot over the
   last `quali_window` races, which stands in for one-lap pace from history alone.

In both cases the grid is sign-flipped (pole is best) and z-scored across the
field, so `w_quali` reads as logits-of-strength per standard deviation, exactly
like the other feature weights. Grid is a pre-race input set by qualifying, so
using the target race's own grid is not leakage of the result. The fallback path
uses only prior races, which is what the backtest exercises. Implemented in
`features.qualifying_strength`.

### 3.8 Weather (wet-skill) layer

Rain rewards a particular skill, and only some drivers have it. The forecast for
the race (probability of a wet session, `p_wet`) is retrieved from Open-Meteo (free,
no API key; see `docs/DATA_SOURCES.md`). A per-driver wet rating `z_wet` is built
from history: the difference between a driver's mean finishing position in dry and
wet races, shrunk by how many wet races they have so one lucky wet result does not
dominate, then z-scored across the field. It enters `θ` scaled by `p_wet`, so it
contributes nothing in the dry and reaches full weight `w_wet` only in a certainly
wet race. Wet/dry labels come from a `wet` column when present; without it the term
is neutral. Implemented in `src/weather.py::wet_skill`.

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

### 5.1 Track overtaking difficulty

Temperature is where a circuit's character enters the model. `τ` literally
controls how far a race deviates from the strength ordering, which is exactly what
overtaking does, so the track effect is a multiplier on `τ` rather than another
term in `θ`. This avoids double-counting: a hard-to-overtake circuit does not get
both a stronger grid term and a lower temperature, it just gets the lower
temperature, and because the grid is already part of `θ`, a low `τ` makes that
grid order stick.

The difficulty is measured from history as the mean absolute movement between grid
and finish at the circuit, `mean|grid − finish|`. That is standardised across all
circuits seen in the data (more movement = easier to overtake) and squashed into
an "ease" in [0, 1]. For circuits with little history it is blended, by a
shrinkage weight, toward a curated prior (`CIRCUIT_EASE`, e.g. Monaco ≈ 0.05,
Bahrain ≈ 0.80); a circuit with no data at all uses the prior alone. The blended
ease maps linearly to a temperature multiplier clamped to
`[overtaking_tau_lo, overtaking_tau_hi] = [0.70, 1.30]`: below the midpoint the
grid order tends to survive (Monaco), above it the field shuffles freely
(Bahrain). Implemented in `src/tracks.py::overtaking_factor`; the multiplier
stacks with the regulation-regime multiplier of §7.

### 5.2 Weather temperature effect

Rain is an equalizer, so a wet forecast also acts on the temperature, by the same
logic as the track effect. The multiplier is `1 + weather_tau_max_boost · p_wet`,
i.e. it only ever raises `τ` (more shuffling), in proportion to the rain
probability, and leaves a dry race untouched. It stacks multiplicatively with the
regime and track multipliers. Implemented in `src/weather.py::wet_tau_multiplier`.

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

**2026 is a dual reset:** a new power-unit formula (MGU-H removed, MGU-K raised
to 350 kW, a roughly even ICE/electric split, fully sustainable fuel) together
with a new aerodynamic concept (active front and rear wings replacing DRS, smaller
and lighter cars, Venturi tunnels removed). Official and manufacturer sources all
describe the teams as effectively starting from scratch, which is why treating
early-2026 predictions as high-variance is the honest thing to do (see
`docs/DATA_SOURCES.md` for citations). The mechanism lives in `src/regulations.py`.

---

## 8. Open-source AI augmentation layer

The statistical model cannot see information absent from results: a grid penalty
announced on Thursday, a confirmed illness, a major upgrade, or a regulation
nuance favouring one engine. The AI layer (`src/ai_layer.py`) fills that gap with an
open-source LLM served through any OpenAI-compatible endpoint. By default that is a
local Ollama server running Google's Gemma 4 (open-weight, Apache-2.0), so there
is no paid key and nothing leaves the machine. The same code drives
hosted open-source providers (OpenRouter, Groq, Together) by setting
`F1_AI_BASE_URL`, `F1_AI_MODEL`, `F1_AI_API_KEY`. The one-click launcher installs
Ollama and pulls Gemma 4 automatically, so no manual setup is required.

Because a local model has a fixed training cut-off, the latest information has to
come from retrieval: before each query the layer fetches recent F1 headlines
from a public RSS feed and passes them, with each driver's last-five results and
the measured team-development trend (§3.4), as grounding context. The model then
returns strict JSON with (a) a bounded per-driver adjustment `Δθ_ai ∈ [−c, +c]`
(default `c = 0.40` logits) and one-line rationale, and (b) a short per-constructor
note on how well each team has adapted to recent upgrades / regulation changes.

Guard-rails: the adjustment is hard-clamped (the AI can nudge, never dominate);
rationales and team notes are surfaced in the UI for audit; a fast connection
pre-check means a default-on layer never blocks the prediction; and the layer
degrades silently to the statistical model if no endpoint is reachable. The app does
everything else without it.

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
includes the development, qualifying, and track-overtaking layers, with
qualifying taken from recent pace only so the test stays pre-qualifying):

| model     | top-1 acc | Brier | log-loss |
|-----------|:---------:|:-----:|:--------:|
| full      |   0.500   | 0.755 |  1.776   |
| elo_only  |   0.300   | 0.882 |  2.457   |
| uniform   |   0.200   | 0.955 |  3.091   |

**Interpretation.** The full model beats both the Elo-only and uniform baselines
on Brier and log-loss, which says the form, circuit-affinity, development, and
reliability layers are adding real calibration skill rather than noise. Top-1
accuracy is not worth much at this scale (22-car field, `n = 10`): it is mostly
sampling noise, so it is reported but not leaned on. These figures
are from synthetic data and exist to validate the *pipeline*; absolute skill on
live F1 data will differ and should be re-measured with the same harness over real
seasons.

### 9.3 Default hyperparameters

Defaults in `src/config.py` (`τ = 1.30`, `w_form = 0.35`, `w_track = 0.25`,
`w_dev = 0.20`, `w_quali = 0.45`, `w_wet = 0.40`, `elo_K = 24`, form half-life 4
races, overtaking multiplier clamped to `[0.70, 1.30]`, wet τ boost up to +0.35) were selected to minimise backtest log-loss
on the sample while keeping the model deliberately conservative. They are applied
automatically and also exposed in the optional UI panel for live re-tuning.

---

## 10. Assumptions and limitations

1. **Limited inputs.** Qualifying and weather are now modelled (the actual grid
   where known, else recent qualifying pace; the race-day rain forecast from
   Open-Meteo). Practice timing, tyre allocation, and fuel are not. The wet-skill
   term also needs historical wet/dry labels, which the live loader does not yet
   backfill, so on live data only the temperature effect of rain currently
   applies.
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

## Parameter calibration (fitted, not hand-set)

The free parameters — the feature weights `w_form, w_track, w_dev, w_quali` and the
simulator temperature `τ` — are fitted to the data rather than chosen by hand.

The simulator draws finishing orders from a Plackett-Luce model: given strengths
`θ`, the probability of an ordering is the product over positions of
`softmax(θ/τ)` over the runners not yet placed. This is exactly the likelihood of
an observed finishing order, so it can be evaluated in closed form with no Monte
Carlo. For the most recent races we reconstruct `θ` leakage-free (each race uses
only prior results) and minimise the summed negative log-likelihood of the actual
classified finishing orders:

- `τ` is fitted by a 1-D search over `[0.6, 2.5]`.
- the weights are fitted by coordinate descent, lightly regularised toward the
  defaults, at a fixed reference `τ`.

Because a short history can overfit four weights, the weight fit is **guarded by a
held-out split**: roughly a third of the races are withheld, and the fitted weights
are accepted only if they lower the likelihood on those unseen races. Otherwise the
defaults are kept. Both fits run once per data load and are cached, so they add no
per-interaction cost and require no input from the user.

## Validation and calibration

Two distinct questions are answered separately:

1. **Discrimination** — does the model rank the right drivers higher? Measured by
   the Brier score and log-loss of the win probability against the 0/1 outcome,
   and by the top-1 hit rate, each relative to a uniform baseline. The skill score
   `1 - Brier_model / Brier_uniform` is the fraction of the baseline error removed.

2. **Calibration** — are the stated probabilities honest? Measured by a reliability
   diagram: pool every `(driver, race)` win probability from the walk-forward,
   bin by predicted probability, and compare the mean predicted probability in each
   bin to the observed win frequency. Perfect calibration lies on the diagonal;
   points below it indicate over-confidence, above it under-confidence.

All of this is walk-forward (strictly out-of-sample per race) and is surfaced in
the app, so the reported numbers describe the model as deployed rather than a
separate offline experiment.

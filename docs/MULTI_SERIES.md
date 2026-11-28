# Multi-series models (`racepredict/`)

The original F1 app (`app.py`, `src/`) is unchanged. `racepredict/` is the engine
behind the iOS predictor: one model per racing series, built on a shared core.
It reads results from [motorsport-data](https://github.com/Vavassgogo/motorsport-data).

## Shared core

| Part | File | What it does |
|---|---|---|
| Simulator | `core/simulate.py` | Plackett–Luce finishing orders sampled with the Gumbel-max trick, plus an independent retirement layer. Same maths as the F1 app. |
| Elo | `core/elo.py` | Multiplayer Elo inside each class. An entry's rating is the mean of its drivers', so endurance crews work the same way as single-seaters. Ratings are snapshotted before every race, so backtests never see the future. |
| Features | `core/features.py` | Recent form, team/constructor form, track affinity, in-season development, grid, retirement probability, overtaking difficulty. All compare results via a 0–1 class score, so a 12-car class and a 40-car field are on the same footing. |
| Fitting and backtest | `model.py` | Weights and temperature τ fitted by maximum likelihood on the top-10 placings (top-k Plackett–Luce). Fitted weights are kept only if they beat the series defaults on held-out races. |

### Why only the top 10 placings are fitted

The apps show win, podium and points probabilities. Scoring the whole finishing
order of a 40-car NASCAR field lets the noisy mid-pack dominate the fit: τ is
pushed up and the front of the field flattens. Fitting the top 10 placings only
raised MotoGP's win skill from 0.24 to 0.27 and NASCAR Cup's from 0.025 to 0.037
on the same races.

## One model per series

Each series has its own `SeriesModel` (`models/*.py`), with its own features,
defaults, retirement model, sprint rules, regulation-reset years and points depth,
and is calibrated only on its own history.

| Model | Notable choices |
|---|---|
| F1 | Constructor and in-season development count; passing difficulty by circuit; crash vs failure retirements; resets 2014/17/22/26 |
| MotoGP / Moto2 / Moto3 | Heavier track affinity; higher crash prior; Moto3 is more random (slipstream groups) |
| NASCAR Cup / O'Reilly / Truck | Team as the car-side signal (spec cars); track-type affinity; superspeedway randomness from grid-to-flag movement; crash vs failure retirements |
| IMSA / MPC / ELMS / WEC / Asian LMS | Each class predicted on its own; crews; team over manufacturer (Balance of Performance) |
| F2 / F3 | Reversed-grid sprint gets a higher temperature |
| F1 Academy / F4 Spain / Eurocup-3 / IndyCar / Super Formula / Formula E | Spec-series team signal; IndyCar track affinity (ovals vs road); Formula E high randomness, Gen3/Gen4 resets |

## Two sets of weights

Where a series publishes a starting grid, the grid is the strongest single
predictor once qualifying is over. Before qualifying, the model can only use
recent qualifying form. So each model is fitted twice:
- **after qualifying** (`weights`, `tau`)
- **before qualifying** (`before_qualifying`)

The accuracy for each is reported separately.

## Accuracy

`accuracy` is **out of sample**: weights and τ are fitted on the earlier two
thirds of the recent races and scored on the latest third. It reports:
- the win Brier score against a uniform pick
- the skill (1 − Brier / uniform Brier)
- log-loss
- the top-1 hit rate
- a reliability table

## Output

`python -m racepredict --out site/models` writes one `{series}.json` per series:
- fitted weights and τ
- accuracy
- for the next race, the field of each class with every entry's Elo base,
  feature z-scores, retirement probability and simulated win/podium/points
  probabilities

The iOS app re-simulates on the phone when the sliders move, with
θ = base + Σ wₖ·zₖ.

GitHub Actions runs it on Monday and Wednesday afternoons, after the data build,
and publishes to this repo's `gh-pages` branch.

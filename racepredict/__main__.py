"""Calibrate, backtest and predict every series; write one JSON per series.

    python -m racepredict --data https://vavassgogo.github.io/motorsport-data --out site/models
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from .data import DEFAULT_SOURCE, Dataset
from .model import run_series
from .registry import MODELS


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DEFAULT_SOURCE)
    p.add_argument("--out", type=Path, default=Path("site/models"))
    p.add_argument("--series", nargs="*")
    p.add_argument("--races", type=int, default=40, help="recent races used to calibrate and backtest")
    a = p.parse_args(argv)
    ds = Dataset(a.data)
    available = ds.index()["series"]
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for sid in a.series or list(MODELS):
        if sid not in available:
            print(f"[{sid}] not in dataset, skipped")
            continue
        t0 = time.time()
        try:
            df = ds.results(sid)
            if df["race_key"].nunique() < 8:
                print(f"[{sid}] only {df['race_key'].nunique()} races, skipped")
                continue
            out = run_series(MODELS[sid], df, n_races=a.races, upcoming=ds.upcoming(sid), schedule=ds.schedule(sid),
                             official=ds.official(sid, int(df["season"].max())))
        except Exception as e:  # noqa: BLE001
            print(f"[{sid}] failed: {e}", file=sys.stderr)
            traceback.print_exc(limit=3)
            continue
        (a.out / f"{sid}.json").write_text(json.dumps(out, separators=(",", ":")))
        acc = out["accuracy"] or {}
        summary[sid] = {"name": out["name"], "skill": acc.get("skill"), "top1": acc.get("top1"),
                        "races": acc.get("races"), "fitted": out["calibration"]["fitted"],
                        "generated_utc": out["generated_utc"],
                        "next_event": (out["next"].get("event") or {}).get("name"),
                        "championship": bool(out.get("championship") and "error" not in out["championship"])}
        print(f"[{sid}] {time.time() - t0:.0f}s  tau={out['tau']}  weights={out['weights']}  "
              f"skill={acc.get('skill', float('nan')):.3f}  top1={acc.get('top1', float('nan')):.2f} "
              f"(uniform {acc.get('top1_uniform', float('nan')):.2f})  fitted={out['calibration']['fitted']}")
    # A partial run (--series) updates its series and keeps the others.
    idx_path = a.out / "index.json"
    if a.series and idx_path.exists():
        summary = {**json.loads(idx_path.read_text()).get("models", {}), **summary}
    idx_path.write_text(json.dumps({"models": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

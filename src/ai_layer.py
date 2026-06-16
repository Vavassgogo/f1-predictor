"""
Optional AI augmentation layer: an open-source model with retrieved current news.

The quantitative model (Elo + form + development + reliability) cannot see
information that has not yet appeared in results: a power-unit penalty announced
on Thursday, a confirmed driver illness, a major upgrade package, or a
regulation change that structurally favours one engine manufacturer.

This layer complements the model with an **open-source LLM** served through any
OpenAI-compatible endpoint. By default it targets a local **Ollama** server
(`http://localhost:11434/v1`) running Google's Gemma 4 (or another open model
Mistral, so nothing leaves the user's machine and no paid API key is required.
The same code also works against vLLM, llama.cpp, LM Studio, OpenRouter, Groq or
Together by changing two environment variables.

Because a local model has a training cut-off, "latest information" is supplied by
**retrieval**: the layer fetches recent Formula 1 news headlines from a public
RSS feed and passes them, together with the field's recent results and each
team's measured development trend, as grounding context. The model then returns:

    * a bounded per-driver strength adjustment (logit units), and
    * a short per-constructor read on how well the team has adapted to recent
      package upgrades / regulation changes.

Design constraints that keep the core model interpretable and the AI honest:
    * Adjustments are hard-clamped to +/- config.ai_max_adjustment. The model
      can nudge, never dominate.
    * Output is strictly JSON; every non-zero adjustment carries a one-line
      rationale, surfaced in the UI for auditability.
    * The layer degrades gracefully: if no endpoint is reachable, the app runs
      on the statistical model alone.

Configuration (all optional):
    F1_AI_BASE_URL   default http://localhost:11434/v1   (Ollama)
    F1_AI_MODEL      default gemma4:e4b
    F1_AI_API_KEY    default "ollama"  (placeholder; local servers ignore it)

The one-click launcher installs Ollama and pulls Gemma 4 automatically.
Requires `pip install openai` (a generic OpenAI-compatible client) and, for news
retrieval, `pip install feedparser` (optional).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from . import config

# Public F1 news RSS feeds tried in order. First reachable one wins.
NEWS_FEEDS = [
    "https://www.autosport.com/rss/f1/news/",
    "https://www.motorsport.com/rss/f1/news/",
    "https://www.planetf1.com/feed",
]


@dataclass
class AIResult:
    adjustments: dict[str, float] = field(default_factory=dict)
    rationale: dict[str, str] = field(default_factory=dict)
    team_adaptation: dict[str, str] = field(default_factory=dict)
    enabled: bool = False
    status: str = ""
    backend: str = ""
    news_used: int = 0


SYSTEM = (
    "You are a quantitative motorsport analyst. You refine a statistical Formula 1 "
    "race-prediction model using only the qualitative context provided to you "
    "(recent headlines, recent results, and measured team development). Be "
    "conservative: most adjustments should be 0. Output strictly valid JSON and "
    "nothing else."
)

PROMPT_TEMPLATE = """\
Target Grand Prix: {race_name} (season {season}, round {rnd}), circuit "{circuit}".
Active regulation note: {regime_note}
Weather: {weather_note}

RECENT F1 HEADLINES (most recent first):
{news}

FIELD — driver | team | last results (most recent first):
{field}

TEAM DEVELOPMENT (measured in-season trend; + = improves across a season):
{dev}

Tasks:
1. For each driver, give a strength adjustment in LOGIT units within [{lo}, {hi}].
   0 = no material new information. Positive = expected to beat the statistical
   baseline (e.g. confirmed strong upgrade, good reliability, track suits car);
   negative = worse (penalty, illness, upgrade struggles). Use ONLY the context
   above; do not invent facts.
2. For each team, give a <=15 word note on how well it has adapted to recent
   package upgrades / regulation changes, based on the development trend and any
   relevant headline.

Return ONLY this JSON object (driver/team keys exactly as given):
{{"adjustments": {{"<driver_id>": <float>, ...}},
  "rationale": {{"<driver_id>": "<=20 word reason", ...}},
  "team_adaptation": {{"<team>": "<=15 word note", ...}}}}
Include a rationale entry only for non-zero adjustments. No prose, no markdown.
"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in model output")
    return json.loads(text[start:end + 1])


def fetch_news(max_items: int = 12) -> list[str]:
    """Retrieve recent F1 headlines from a public RSS feed. Best-effort."""
    try:
        import feedparser  # optional dependency
    except ImportError:
        return []
    for url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)
            items = []
            for entry in feed.entries[:max_items]:
                title = getattr(entry, "title", "").strip()
                if title:
                    items.append(title)
            if items:
                return items
        except Exception:
            continue
    return []


def _format_field(drivers, names, teams, recent) -> str:
    lines = []
    for d in drivers:
        last = recent.get(d, [])
        last_s = ", ".join(str(x) for x in last) if last else "n/a"
        lines.append(f"- {d} | {names.get(d, d)} | {teams.get(d, '?')} | {last_s}")
    return "\n".join(lines)


def _format_dev(dev_z, teams) -> str:
    # one line per team, using the (shared) z-score of its drivers
    seen, lines = set(), []
    for d, t in teams.items():
        if t in seen or not t:
            continue
        seen.add(t)
        lines.append(f"- {t}: {dev_z.get(d, 0.0):+.2f}")
    return "\n".join(lines) if lines else "- (insufficient history)"


def _endpoint_reachable(base_url: str, timeout: float = 1.5) -> bool:
    """Fast TCP pre-check so a default-on AI layer never hangs on a dead host."""
    import socket
    from urllib.parse import urlparse
    p = urlparse(base_url)
    host = p.hostname or "localhost"
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def augment(
    drivers: list[str],
    names: dict[str, str],
    teams: dict[str, str],
    recent: dict[str, list[int]],
    dev_z: dict[str, float],
    race_name: str,
    season: int,
    rnd: int,
    circuit_id: str,
    regime_note: str,
    weather_note: str = "no weather information",
    cfg: config.ModelConfig = config.DEFAULT,
) -> AIResult:
    """Query the open-source AI layer. Degrades to disabled on any failure."""
    try:
        from openai import OpenAI
    except ImportError:
        return AIResult(enabled=False,
                        status="AI layer off ('openai' client not installed).")

    base_url = os.environ.get("F1_AI_BASE_URL", cfg.ai_base_url)
    model = os.environ.get("F1_AI_MODEL", cfg.ai_model)
    api_key = os.environ.get("F1_AI_API_KEY", "ollama")  # local servers ignore it

    if not _endpoint_reachable(base_url):
        return AIResult(enabled=False, backend=f"{model} @ {base_url}",
                        status=(f"AI layer off: no model server at {base_url}. "
                                "Start Ollama (`ollama serve`) or set F1_AI_BASE_URL."))

    news = fetch_news(cfg.ai_news_items)
    cap = cfg.ai_max_adjustment
    prompt = PROMPT_TEMPLATE.format(
        race_name=race_name, season=season, rnd=rnd, circuit=circuit_id,
        regime_note=regime_note, weather_note=weather_note,
        news="\n".join(f"- {h}" for h in news) if news else "- (no feed reachable)",
        field=_format_field(drivers, names, teams, recent),
        dev=_format_dev(dev_z, teams),
        lo=-cap, hi=cap,
    )

    try:
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = resp.choices[0].message.content or ""
        parsed = _extract_json(text)
    except Exception as e:  # noqa: BLE001 - never crash the app on AI failure
        return AIResult(enabled=False, backend=f"{model} @ {base_url}",
                        news_used=len(news),
                        status=f"AI layer unavailable: {type(e).__name__}. "
                               "Running on the statistical model only.")

    raw_adj = parsed.get("adjustments", {})
    rationale = parsed.get("rationale", {})
    team_adapt = parsed.get("team_adaptation", {})
    clamped = {
        d: max(-cap, min(cap, float(raw_adj.get(d, 0.0))))
        for d in drivers if d in raw_adj
    }
    n_adj = sum(1 for v in clamped.values() if v != 0)
    return AIResult(
        adjustments=clamped,
        rationale={d: str(rationale.get(d, "")) for d in clamped if clamped[d] != 0},
        team_adaptation={str(k): str(v) for k, v in team_adapt.items()},
        enabled=True,
        backend=f"{model} @ {base_url}",
        news_used=len(news),
        status=(f"Open-source layer ({model}) applied to {n_adj} driver(s); "
                f"{len(news)} headline(s) used."),
    )

"""Engineered behavioural features from one session's event log (content-free)."""
from typing import Dict, List
import numpy as np

FEATURE_NAMES = [
    "n_events", "duration_s", "gap_mean_ms", "gap_median_ms", "gap_cv", "gap_min_ms",
    "frac_gap_lt_100ms", "frac_gap_gt_1s", "gap_max_ms", "burst_after_pause",
    "n_clicks", "n_api", "api_ratio", "paste_ratio", "headless", "declared_agent", "ua_automation",
]


def behaviour_features(events: List[dict]) -> np.ndarray:
    """events: time-ordered list of dicts (already validated/sorted by the scorer)."""
    ts = np.array([e["ts_ms"] for e in events], dtype=float)
    gaps = np.diff(ts) if len(ts) > 1 else np.array([0.0])
    n = len(events)
    types = [e.get("type") for e in events]
    n_clicks = sum(t == "click" for t in types)
    n_api = sum(t == "api_call" for t in types)
    inputs = [e for e in events if e.get("type") in ("keystroke", "form_submit")]
    paste = sum((e.get("client") or {}).get("input_mode") == "paste" for e in inputs)
    clients = [(e.get("client") or {}) for e in events]
    headless = float(any(c.get("headless") for c in clients))
    declared = float(any(c.get("agent_id") for c in clients))
    ua = " ".join(str(c.get("ua", "")).lower() for c in clients)
    ua_auto = float(any(k in ua for k in ("python", "headless", "curl", "playwright", "selenium")))
    # long pause (>1 s) followed by >=3 short gaps (<400 ms): "think, then act" pattern
    burst = 0
    for i, g in enumerate(gaps):
        if g > 1000 and i + 3 <= len(gaps) and np.all(gaps[i + 1:i + 4] < 400):
            burst += 1
    mean = float(gaps.mean())
    return np.array([
        n, (ts[-1] - ts[0]) / 1000.0, mean, float(np.median(gaps)),
        float(gaps.std() / mean) if mean > 0 else 0.0, float(gaps.min()),
        float(np.mean(gaps < 100)), float(np.mean(gaps > 1000)), float(gaps.max()), float(burst),
        n_clicks, n_api, n_api / n, paste / len(inputs) if inputs else 0.0, headless, declared, ua_auto,
    ], dtype=float)


def last_transaction(events: List[dict]) -> Dict:
    txns = [e for e in events if e.get("type") == "transaction"]
    return txns[-1] if txns else {}

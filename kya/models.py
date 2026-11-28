"""Actor classifier, intent-risk model and probability calibration.

Uses LightGBM when installed, otherwise scikit-learn's HistGradientBoosting
(same model family; the PoC does not depend on LightGBM being present).
"""
import pickle
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_predict

from .features import behaviour_features, last_transaction
from .mandate import verify_mandate

ACTOR_CLASSES = ["human", "scripted_bot", "llm_agent"]
INTENT_FEATURE_NAMES = [
    "has_mandate", "mandate_valid", "n_violations", "p_human", "p_bot", "p_llm",
    "new_payee", "amount_z", "amount_over_cap", "category_shift", "provenance_mismatch", "has_txn",
]


def make_classifier(seed: int = 0):
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=120, learning_rate=0.08, random_state=seed, verbose=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, random_state=seed)


def declared_agent_id(events: List[dict]):
    for e in events:
        aid = (e.get("client") or {}).get("agent_id")
        if aid:
            return aid
    return None


def intent_features(events, actor_probs, history, issuer_keys) -> (np.ndarray, dict):
    txn = last_transaction(events)
    hist = (history or {}).get(events[0].get("user_id"), {})
    mandate = txn.get("mandate")
    res = verify_mandate(mandate, txn, txn.get("ts_ms", events[-1]["ts_ms"]), issuer_keys, declared_agent_id(events)) \
        if txn else None
    amount = float(txn.get("amount", 0.0)) if txn else 0.0
    z = (amount - hist.get("amount_mean", amount)) / max(hist.get("amount_std", 1.0), 1.0) if txn else 0.0
    cap = float(mandate["payload"]["amount_cap"]) if mandate and "payload" in mandate else 0.0
    cat_shift = float(bool(txn) and hist != {} and txn.get("category") not in hist.get("categories", set()))
    prov = float(bool(mandate) and mandate.get("payload", {}).get("agent_id") != declared_agent_id(events))
    x = np.array([
        float(bool(mandate)), float(bool(res and res.valid)), float(len(res.violations) if res else 0),
        actor_probs[0], actor_probs[1], actor_probs[2],
        float(bool(txn.get("new_payee"))) if txn else 0.0, z, amount / cap if cap else 0.0,
        cat_shift, prov, float(bool(txn)),
    ], dtype=float)
    return x, {"verify": res, "txn": txn, "amount": amount, "z": z}


@dataclass
class Models:
    actor: object
    intent: object
    calibrator: IsotonicRegression


def train(data, history, issuer_keys, seed: int = 0) -> Models:
    """data: list of (events, labels). Calibration uses a held-aside validation slice."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    cut = int(0.8 * len(data))
    tr = [data[i] for i in order[:cut]]
    va = [data[i] for i in order[cut:]]

    Xa = np.vstack([behaviour_features(sorted(e, key=lambda r: r["ts_ms"])) for e, _ in tr])
    ya = np.array([ACTOR_CLASSES.index(l["actor"]) for _, l in tr])
    actor = make_classifier(seed).fit(Xa, ya)
    oof = cross_val_predict(make_classifier(seed), Xa, ya, cv=3, method="predict_proba")  # no leakage into stage 3

    Xi = np.vstack([intent_features(sorted(e, key=lambda r: r["ts_ms"]), oof[i], history, issuer_keys)[0]
                    for i, (e, _) in enumerate(tr)])
    yi = np.array([int(l["malicious"]) for _, l in tr])
    intent = make_classifier(seed).fit(Xi, yi)

    raw, yv = [], []
    for e, l in va:
        e = sorted(e, key=lambda r: r["ts_ms"])
        ap = actor.predict_proba(behaviour_features(e).reshape(1, -1))[0]
        raw.append(intent.predict_proba(intent_features(e, ap, history, issuer_keys)[0].reshape(1, -1))[0, 1])
        yv.append(int(l["malicious"]))
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, yv)
    return Models(actor, intent, calibrator)


def save(models: Models, path: str):
    with open(path, "wb") as f:
        pickle.dump(models, f)


def load(path: str) -> Models:
    with open(path, "rb") as f:
        return pickle.load(f)

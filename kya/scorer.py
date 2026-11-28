"""score(session_json) -> decision. CPU-only, no LLM. Fails safe (never auto-approves on error)."""
import json
import time
from typing import Dict

import numpy as np

from . import mandate as M
from .decision import choose_action
from .features import behaviour_features
from .models import ACTOR_CLASSES, Models, intent_features

REASON_TEXT = {
    "NO_VALID_MANDATE": "An agent session has no valid mandate, so it cannot be auto-approved.",
    "NEW_PAYEE": "Payment is to a payee this customer has never used.",
    "AMOUNT_DEVIATION": "Amount is far outside this customer's usual range.",
    "CATEGORY_SHIFT": "Merchant category differs from this customer's usual categories.",
    "PROVENANCE_MISMATCH": "Declared agent identity does not match the agent named in the mandate.",
    "NON_HUMAN_TIMING": "Timing and interaction pattern look automated, not human.",
    "ELEVATED_RISK_MODEL_SCORE": "Model risk score is elevated without a single dominant cause.",
    "LOW_RISK_NO_ANOMALY": "No anomaly found; behaviour and scope match expectations.",
    "SCORING_ERROR": "Input was malformed or scoring failed; failing safe to step-up.",
    **M.TEXT,
}


def _codes(res, info, ap, p, agent_session, txn_new_payee):
    c = []  # (severity, code)
    if res is not None:
        c += [(100, v) for v in res.violations if v != M.MANDATE_MISSING]
        if not res.valid and agent_session:
            c.append((95, "NO_VALID_MANDATE"))
    elif agent_session:
        c.append((95, "NO_VALID_MANDATE"))
    if info["z"] > 3: c.append((50, "AMOUNT_DEVIATION"))
    if txn_new_payee: c.append((60, "NEW_PAYEE"))
    if ap[0] < 0.5: c.append((20, "NON_HUMAN_TIMING"))
    c.sort(key=lambda t: -t[0])
    codes = [x for _, x in c]
    if not codes:
        codes = ["ELEVATED_RISK_MODEL_SCORE" if p >= 0.2 else "LOW_RISK_NO_ANOMALY"]
    return [{"code": k, "text": REASON_TEXT[k]} for k in dict.fromkeys(codes)]


class Scorer:
    def __init__(self, models: Models, history: Dict[str, dict], issuer_keys: Dict[str, object]):
        self.m, self.history, self.issuer_keys = models, history, issuer_keys

    def score(self, session_json) -> dict:
        t0 = time.perf_counter()
        try:
            events = json.loads(session_json) if isinstance(session_json, (str, bytes)) else session_json
            out = self._score(events)
        except Exception:
            out = self._fail_safe()
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return out

    def _fail_safe(self) -> dict:
        return {"actor_class": "unknown", "trust_score": 0, "action": "step-up", "p_malicious": None,
                "reason_codes": [{"code": "SCORING_ERROR", "text": REASON_TEXT["SCORING_ERROR"]}]}

    def _score(self, events) -> dict:
        if not isinstance(events, list) or not events:
            raise ValueError("empty or non-list event log")
        for e in events:
            if not isinstance(e, dict) or "ts_ms" not in e or "type" not in e:
                raise ValueError("malformed event")
        events = sorted(events, key=lambda e: e["ts_ms"])
        ap = self.m.actor.predict_proba(behaviour_features(events).reshape(1, -1))[0]
        x, info = intent_features(events, ap, self.history, self.issuer_keys)
        raw = self.m.intent.predict_proba(x.reshape(1, -1))[0, 1]
        p = float(np.clip(self.m.calibrator.predict([raw])[0], 0.001, 0.999))
        res, txn = info["verify"], info["txn"]
        agent_session = bool(txn.get("mandate")) or bool(ap[0] < 0.5) or bool(x[10] == 1.0)
        mandate_ok = bool(res and res.valid)
        no_auto = agent_session and not mandate_ok
        action, costs = choose_action(p, info["amount"], no_auto)
        return {
            "actor_class": ACTOR_CLASSES[int(np.argmax(ap))],
            "actor_probs": {k: round(float(v), 4) for k, v in zip(ACTOR_CLASSES, ap)},
            "trust_score": int(round(100 * (1 - p))),
            "p_malicious": round(p, 4),
            "action": action,
            "mandate": {"checked": agent_session, "valid": mandate_ok if agent_session else None,
                        "violations": list(res.violations) if (res and agent_session) else []},
            "reason_codes": _codes(res, info, ap, p, agent_session, bool(txn.get("new_payee"))),
        }

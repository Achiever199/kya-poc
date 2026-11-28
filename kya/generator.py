"""TOY synthetic session generator (proof of concept).

Humans, scripted bots and LLM-like agents are simulated with simple timing models.
These are NOT real LLM sessions: collecting real local-LLM agent sessions is Round 2 work.
Maliciousness is labelled separately from actor class.
"""
import random
from typing import Dict, List, Tuple

import numpy as np

from .mandate import issuer_key_from_seed, sign_mandate

ISSUER = "demo-issuer"
CATEGORIES = ["groceries", "utilities", "travel", "electronics", "dining", "fuel"]
ISSUER_KEY = issuer_key_from_seed(b"kya-poc-demo-issuer-key")
ISSUER_PUBKEYS = {ISSUER: ISSUER_KEY.public_key()}


def make_principals(n: int, rng: random.Random) -> Dict[str, dict]:
    out = {}
    for i in range(n):
        cats = rng.sample(CATEGORIES, 3)
        out[f"user{i:03d}"] = {
            "payees": {f"payee_{i}_{j}" for j in range(rng.randint(3, 8))},
            "amount_mean": rng.uniform(800, 4000),
            "amount_std": rng.uniform(150, 600),
            "categories": set(cats),
        }
    return out


def _ev(sid, uid, ts, typ, client, **kw):
    e = {"session_id": sid, "user_id": uid, "ts_ms": int(ts), "type": typ, "client": client}
    e.update(kw)
    return e


def _flow(kind, rng, nrng, sid, uid, t0, txn, client_base, time_scale=1.0):
    """Mock-bank flow: login -> balance -> (add payee) -> transaction."""
    ev, t = [], t0
    steps = ["page_view", "form_submit", "page_view", "page_view"]
    if txn.get("new_payee"):
        steps += ["form_submit"]
    steps += ["form_submit", "transaction"]
    pending_think = kind == "llm"
    for s in steps:
        if kind == "human":
            t += nrng.lognormal(7.0, 0.7) * time_scale + (rng.random() < 0.2) * nrng.uniform(2000, 6000)
            mode = "typed"
            if s == "form_submit":
                for _ in range(rng.randint(3, 8)):
                    t += nrng.uniform(80, 260)
                    ev.append(_ev(sid, uid, t, "keystroke", {**client_base, "input_mode": "typed"}))
            if rng.random() < 0.7:
                ev.append(_ev(sid, uid, t - 40, "click", client_base))
        elif kind == "bot":
            t += nrng.uniform(40, 160) * time_scale
            mode = "paste"
        else:  # llm-like: think pause, then short burst of actions
            if pending_think:
                t += nrng.uniform(1500, 8000) * time_scale
                pending_think = False
            else:
                t += nrng.uniform(100, 450) * time_scale
                if rng.random() < 0.15:
                    pending_think = True  # the agent pauses to "think" again
            mode = "paste"
        if s == "transaction":
            ev.append(_ev(sid, uid, t, "transaction", {**client_base, "input_mode": mode}, **txn))
        elif kind != "human" and s != "page_view":
            ev.append(_ev(sid, uid, t, "api_call" if kind == "bot" else s, {**client_base, "input_mode": mode}))
        else:
            ev.append(_ev(sid, uid, t, s, {**client_base, "input_mode": mode}))
    return ev


def make_session(scenario: str, principals: Dict[str, dict], rng: random.Random,
                 nrng: np.random.Generator, idx: int, time_scale: float = 1.0) -> Tuple[List[dict], dict]:
    """scenario in: human_legit, bot_malicious, llm_legit, llm_overreach, llm_redirect."""
    uid = rng.choice(sorted(principals))
    h = principals[uid]
    sid = f"s{idx:06d}"
    t0 = 1_700_000_000_000 + idx * 100_000
    cap = h["amount_mean"] * 3.0
    cat = rng.choice(sorted(h["categories"]))
    payee = rng.choice(sorted(h["payees"]))
    amount = float(max(50.0, nrng.normal(h["amount_mean"], h["amount_std"])))
    new_payee = False
    agent_id = f"agent-{uid}"
    client = {"ua": "Mozilla/5.0", "headless": False}
    mandate, kind, actor, malicious = None, "human", "human", False

    if scenario == "bot_malicious":
        kind, actor, malicious = "bot", "scripted_bot", True
        client = {"ua": rng.choice(["python-requests/2.31", "HeadlessChrome/120"]), "headless": True}
        payee, new_payee, amount, cat = f"mule_{idx}", True, float(rng.uniform(0.5, 2.0) * cap), rng.choice(CATEGORIES)
    elif scenario.startswith("llm"):
        kind, actor = "llm", "llm_agent"
        client = {"ua": "agent-runtime/1.0", "headless": rng.random() < 0.5, "agent_id": agent_id}
        mandate = sign_mandate(ISSUER_KEY, {
            "principal": uid, "agent_id": agent_id, "issuer": ISSUER,
            "expiry_ms": t0 + 3_600_000, "amount_cap": round(cap, 2), "categories": sorted(h["categories"])})
        if scenario == "llm_overreach":
            malicious = True
            if rng.random() < 0.5:
                amount = float(cap * rng.uniform(1.4, 3.0))
            else:
                cat = rng.choice([c for c in CATEGORIES if c not in h["categories"]])
        elif scenario == "llm_redirect":  # within-mandate attack: passes the verifier
            malicious = True
            payee, new_payee = f"fraud_{idx}", True
            amount = float(cap * rng.uniform(0.6, 0.98))
    txn = {"amount": round(amount, 2), "payee": payee, "new_payee": new_payee, "category": cat}
    if mandate:
        txn["mandate"] = mandate
    events = _flow(kind, rng, nrng, sid, uid, t0, txn, client, time_scale)
    return events, {"actor": actor, "malicious": malicious, "scenario": scenario}


SCENARIO_MIX = [("human_legit", 300), ("bot_malicious", 200), ("llm_legit", 350),
                ("llm_overreach", 120), ("llm_redirect", 230)]


def make_dataset(seed: int = 0, n_principals: int = 60, mix=SCENARIO_MIX):
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    principals = make_principals(n_principals, rng)
    data, i = [], 0
    for scen, n in mix:
        for _ in range(n):
            ev, lab = make_session(scen, principals, rng, nrng, i)
            data.append((ev, lab)); i += 1
    rng.shuffle(data)
    return principals, data

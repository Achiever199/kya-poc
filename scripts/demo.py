"""Scores three sessions: a human, a legitimate agent, and a within-mandate redirect attack."""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kya.generator import ISSUER_PUBKEYS, make_dataset, make_session
from kya.models import load
from kya.scorer import Scorer

if not os.path.exists("models/poc_models.pkl"):
    sys.exit("Run `python scripts/train.py` first.")
principals, _ = make_dataset(seed=0)
scorer = Scorer(load("models/poc_models.pkl"), principals, ISSUER_PUBKEYS)
rng, nrng = random.Random(123), np.random.default_rng(123)
for i, (title, scen) in enumerate([("HUMAN (legitimate)", "human_legit"),
                                   ("LLM AGENT within mandate (legitimate)", "llm_legit"),
                                   ("LLM AGENT, within-mandate payee redirection (attack)", "llm_redirect")]):
    events, truth = make_session(scen, principals, rng, nrng, 900_000 + i)
    out = scorer.score(json.dumps(events))
    print(f"\n=== {title} ===\nscenario ground truth: {truth}")
    print(json.dumps(out, indent=2))

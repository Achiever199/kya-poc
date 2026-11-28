"""Measures p50/p95 latency of score() on THIS machine. Re-run on your own laptop; numbers are machine-specific."""
import json, os, platform, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kya.generator import ISSUER_PUBKEYS, make_dataset
from kya.models import load
from kya.scorer import Scorer

principals, data = make_dataset(seed=1)
scorer = Scorer(load("models/poc_models.pkl"), principals, ISSUER_PUBKEYS)
payloads = [json.dumps(e) for e, _ in data[:500]]
for p in payloads[:30]: scorer.score(p)                      # warm-up
lat = np.array([scorer.score(p)["latency_ms"] for p in payloads])
print(f"machine: {platform.processor() or platform.machine()}, python {platform.python_version()}")
print(f"n={len(lat)}  p50={np.percentile(lat,50):.2f} ms  p95={np.percentile(lat,95):.2f} ms  max={lat.max():.2f} ms")
print("Budget: p95 < 100 ms (excluding network). This is a toy model on toy data; final numbers come from Round 2.")
